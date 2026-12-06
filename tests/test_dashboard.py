from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
from streamlit.testing.v1 import AppTest

from project_genesis_v2.dashboard_data import DashboardDataError, PARTITIONS, load_dashboard_run
from project_genesis_v2.dashboard_view import timeline_chart

APP = Path(__file__).resolve().parents[1] / "dashboard.py"


@pytest.fixture(scope="module")
def generated_run(tmp_path_factory):
    """Real CLI output, not hand-written successful snapshots."""
    parent = tmp_path_factory.mktemp("dashboard-cli")
    output = parent / "generated"
    child = subprocess.run([sys.executable, "-m", "project_genesis_v2", "--output-directory", str(output)],
                           cwd=parent, capture_output=True, text=True, timeout=60)
    assert child.returncode == 0, child.stdout+child.stderr
    assert json.loads(child.stdout) == json.loads((output / "report.json").read_text())
    return output


def snapshot(directory):
    return {p.relative_to(directory).as_posix(): p.read_bytes() for p in directory.rglob("*") if p.is_file()}


def write_fixture(directory, name, value, *, refresh_digest=True):
    path = directory / name
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
    if name != "report.json" and refresh_digest:
        report = json.loads((directory / "report.json").read_text())
        report["artifact_files_sha256"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
        write_fixture(directory, "report.json", report)


def test_real_cli_output_identity_and_reader_are_read_only(generated_run, monkeypatch):
    before = snapshot(generated_run)
    original, opened = Path.read_bytes, []
    def observed(path):
        opened.append(path.name)
        assert path.name != "weights.pt", "viewer must never load the model weights"
        return original(path)
    monkeypatch.setattr(Path, "read_bytes", observed)
    run = load_dashboard_run(generated_run)
    assert set(opened) == {"report.json", "artificial-m15.json", "predictions.json", "metadata.json"}
    monkeypatch.setattr(Path, "read_bytes", original)
    assert before == snapshot(generated_run)
    assert run.report["format_version"] == 1 and run.report["model_version"] == "0.1.0"
    assert run.report["model_weights_sha256"] == json.loads(before["model/metadata.json"])["weights_sha256"]
    for name, digest in run.report["artifact_files_sha256"].items():
        assert hashlib.sha256(before[name]).hexdigest() == digest


@pytest.mark.parametrize("partition", PARTITIONS)
def test_utc_alignment_keeps_warmup_and_unlabeled_tail(generated_run, partition):
    run = load_dashboard_run(generated_run)
    rows = run.timeline(partition)
    assert len(rows) == 192
    assert all(row["score"] is None for row in rows[:31])
    assert sum(row["score"] is not None for row in rows) == 161
    assert all(row["score"] is not None for row in rows[-16:])
    predictions = {p["anchor"].isoformat(): p for p in run.predictions[partition]}
    for row in rows[31:]:
        actual = predictions[row["anchor"]]
        assert row["available_at"] == actual["available_at"].isoformat()
        assert row["score"] == actual["probability_up"]
        assert row["確定仮定UTC"].endswith("UTC")
    spec = timeline_chart(run, partition).to_dict()
    def chart_unit(panel):
        return panel["layer"][0] if "layer" in panel else panel
    assert spec["resolve"]["scale"]["x"] == "shared"
    assert all(chart_unit(panel)["encoding"]["x"]["scale"]["type"] == "utc" for panel in spec["vconcat"])
    assert chart_unit(spec["vconcat"][1])["encoding"]["detail"]["field"] == "score_segment"


def test_chart_segments_break_at_nulls_and_absent_m15_rows(generated_run):
    run = load_dashboard_run(generated_run)
    part = "test"
    original = run.bars[part]
    missing_prediction = original[60]["timestamp"]
    missing_bar = original[100]["timestamp"]
    # Formatter-only fixture: test gaps without pretending these are new model results.
    modified = replace(run, bars=run.bars | {part: [b for b in original if b["timestamp"] != missing_bar]},
                       predictions=run.predictions | {part: [p for p in run.predictions[part] if p["anchor"] not in (missing_prediction, missing_bar)]})
    rows = {r["anchor"]: r for r in modified.timeline(part)}
    assert rows[missing_prediction.isoformat()]["score"] is None
    assert rows[original[59]["timestamp"].isoformat()]["score_segment"] != rows[original[61]["timestamp"].isoformat()]["score_segment"]
    assert missing_bar.isoformat() not in rows
    assert rows[original[99]["timestamp"].isoformat()]["close_segment"] != rows[original[101]["timestamp"].isoformat()]["close_segment"]
    assert rows[original[99]["timestamp"].isoformat()]["score_segment"] != rows[original[101]["timestamp"].isoformat()]["score_segment"]


def test_baseline_remains_unevaluated_not_zero(generated_run, tmp_path):
    # Preserve the old-output contract: absent results must never become zeros.
    legacy = tmp_path / "legacy"
    shutil.copytree(generated_run, legacy)
    report = json.loads((legacy / "report.json").read_text())
    report.pop("model_comparison")
    write_fixture(legacy, "report.json", report)
    run = load_dashboard_run(legacy)
    rows = run.evaluations("test")
    assert rows[0]["ラベル付き評価件数"] == "145"
    assert rows[0]["正解率"] == f"{run.periods['test']['accuracy_on_labeled_windows']:.2%}"
    assert rows[1] == {"モデル": "基準モデル", "ラベル付き評価件数": "未評価", "正解率": "未評価"}


@pytest.mark.parametrize("name", ["report.json", "artificial-m15.json", "predictions.json", "model/metadata.json"])
def test_missing_json_is_identified(generated_run, tmp_path, name):
    copy = tmp_path / "copy"
    shutil.copytree(generated_run, copy)
    (copy / name).unlink()
    with pytest.raises(DashboardDataError) as error:
        load_dashboard_run(copy)
    assert error.value.code == "missing_file" and name in str(error.value)


@pytest.mark.parametrize("kind,code,message", [
    ("corrupt", "invalid_json", "破損JSON"),
    ("version", "format_mismatch", "format_version"),
    ("object", "format_mismatch", "object"),
    ("count", "format_mismatch", "実際の推論件数"),
    ("nonutc", "format_mismatch", "利用可能時刻"),
    ("content", "artifact_mismatch", "内容照合不一致"),
    ("overflow", "format_mismatch", "GRUスコア"),
])
def test_bad_json_and_mixed_or_inconsistent_content_reject_at_expected_reason(generated_run, tmp_path, kind, code, message):
    copy = tmp_path / "copy"
    shutil.copytree(generated_run, copy)
    if kind == "corrupt":
        (copy / "report.json").write_text("{broken", encoding="utf-8")
    elif kind in ("version", "object"):
        report = json.loads((copy / "report.json").read_text())
        report["format_version"] = 2
        write_fixture(copy, "report.json", report if kind == "version" else [])
    else:
        predictions = json.loads((copy / "predictions.json").read_text())
        if kind == "count":
            predictions["test"].pop()
        elif kind == "nonutc":
            predictions["test"][0]["available_at"] = "2001-02-05T17:00:00+09:00"
        elif kind == "overflow":
            predictions["test"][0]["probability_up"] = 10**1000
        else:
            predictions["test"][0]["probability_up"] = .123
        write_fixture(copy, "predictions.json", predictions, refresh_digest=kind != "content")
    with pytest.raises(DashboardDataError) as error:
        load_dashboard_run(copy)
    assert error.value.code == code and message in str(error.value)


def headline_metrics(report, partition):
    """The four cards, derived from the saved report rather than the design rough."""
    part = next(item for item in report["partitions"] if item["partition"] == partition)
    pnl = next(item for item in report["offline_pnl"]["partitions"] if item["partition"] == partition)
    accuracy = part["accuracy_on_labeled_windows"]
    net = pnl["methods"]["gru"]["realized_pnl_after_costs"]
    return [f"{accuracy:.2%}" if accuracy is not None else "未評価", str(part["labeled_windows"]),
            str(pnl["decision_count"]), f"{net:+.4f}"]


def app_at(directory):
    app = AppTest.from_file(APP, default_timeout=20).run()
    assert not app.exception
    app.text_input(key="run_directory").set_value(str(directory)).run()
    return app


def test_actual_page_shows_model_timeseries_conditions_and_is_read_only(generated_run):
    before = snapshot(generated_run)
    app = app_at(generated_run)
    assert not app.exception and not app.error
    assert app.title[0].value == "Project Genesis V2"
    report = json.loads((generated_run / "report.json").read_text())
    assert [m.value for m in app.metric] == headline_metrics(report, "test")
    assert len(app.get("vega_lite_chart")) == 1
    evaluation = app.dataframe[0].value.to_dict("records")
    assert [r["モデル"] for r in evaluation] == ["GRU", "学習多数派", "1本モメンタム"]
    assert all(r["ラベル付き評価件数"] == "145" and r["正解率"] != "未評価" for r in evaluation)
    conditions = app.dataframe[3].value.to_dict("records")
    assert [p["区間"] for p in conditions] == ["学習", "検証", "テスト"]
    assert all(p["推論件数"] == 161 and p["ラベル付き評価件数"] == 145 for p in conditions)
    captions = " ".join(c.value for c in app.caption)
    assert "モデル実装版 0.1.0" in captions and "入力窓 32 本" in captions and "4時間先ラベル" in captions
    app.selectbox(key="partition").set_value("validation").run()
    assert not app.exception and [m.value for m in app.metric] == headline_metrics(report, "validation")
    assert snapshot(generated_run) == before


@pytest.mark.parametrize("kind,expected", [("missing", "missing_file"), ("corrupt", "invalid_json"), ("format", "format_mismatch")])
def test_page_displays_errors_without_tracebacks_or_stale_metrics(generated_run, tmp_path, kind, expected):
    copy = tmp_path / "copy"
    if kind != "missing":
        shutil.copytree(generated_run, copy)
        if kind == "corrupt":
            (copy / "report.json").write_text("invalid JSON", encoding="utf-8")
        else:
            report = json.loads((copy / "report.json").read_text())
            report.pop("model_version")
            write_fixture(copy, "report.json", report)
    app = app_at(copy)
    assert not app.exception
    assert expected in app.error[0].value
    assert len(app.metric) == 0 and len(app.dataframe) == 0


def test_generated_pnl_table_uses_the_simulation_and_names_the_unit(generated_run):
    run = load_dashboard_run(generated_run)
    assert run.periods["test"]["labeled_windows"] == 145
    table = run.pnl_table("test")
    stored = next(part for part in run.report["offline_pnl"]["partitions"] if part["partition"] == "test")
    assert run.report["offline_pnl"]["price_unit"] == "人工単位"
    assert [row["方式"] for row in table] == ["GRU", "学習多数派", "1本モメンタム", "取引なし"]
    assert all(row["判断時刻数"] == stored["decision_count"] == 161 for row in table)
    assert table[-1]["新規約定"] == table[-1]["決済"] == table[-1]["未決済"] == 0
    assert table[-1]["控除前の実現損益（人工単位）"] == table[-1]["控除後の実現損益（人工単位）"] == 0
    for row, name in zip(table, ("gru", "train_majority", "momentum", "no_trade")):
        item = stored["methods"][name]
        assert row["新規約定"] == item["entry_fills"] == item["settled_count"]+item["unsettled_count"]
        assert row["未決済"] == item["unsettled_count"]
        assert row["控除前の実現損益（人工単位）"] == item["realized_pnl_before_costs"]
        assert row["控除後の実現損益（人工単位）"] == item["realized_pnl_after_costs"]
    app = app_at(generated_run)
    shown = app.dataframe[2].value.to_dict("records")
    assert shown == table
    assert app.dataframe[0].value.to_dict("records")[0]["ラベル付き評価件数"] == "145"
    captions = " ".join(c.value for c in app.caption)
    assert "判断時刻 161 件" in captions and "人工単位" in captions and "実現損益には含めていません" in captions


def test_old_json_without_pnl_keeps_classification_and_says_so(generated_run, tmp_path):
    legacy = tmp_path / "legacy"
    shutil.copytree(generated_run, legacy)
    report = json.loads((legacy / "report.json").read_text())
    report.pop("offline_pnl")
    write_fixture(legacy, "report.json", report)
    run = load_dashboard_run(legacy)
    assert run.pnl_table("test") is None
    assert run.evaluations("test")[0]["ラベル付き評価件数"] == "145"
    app = app_at(legacy)
    assert not app.exception and not app.error
    accuracy = run.periods["test"]["accuracy_on_labeled_windows"]
    assert [m.value for m in app.metric] == [f"{accuracy:.2%}", "145", "なし", "なし"]
    assert [row["モデル"] for row in app.dataframe[0].value.to_dict("records")] == ["GRU", "学習多数派", "1本モメンタム"]
    assert len(app.dataframe) == 3
    assert "損益結果なし" in " ".join(c.value for c in app.caption)


def test_viewer_can_run_without_importing_torch_or_v1(generated_run, tmp_path):
    code = '''
import importlib.abc,sys
class ReadOnly(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name.split('.')[0] in ('torch','fx_trader','MetaTrader5'):
            raise AssertionError('training or broker runtime imported by viewer')
sys.meta_path.insert(0,ReadOnly())
from streamlit.testing.v1 import AppTest
a=AppTest.from_file(sys.argv[1],default_timeout=25).run()
a.text_input(key='run_directory').set_value(sys.argv[2]).run()
assert not a.exception and not a.error
assert a.metric[1].value=='145' and a.metric[2].value=='161'
assert not any(n in sys.modules for n in ('torch','fx_trader','MetaTrader5'))
print('read_only_viewer_passed')
'''
    child = subprocess.run([sys.executable, "-c", code, str(APP), str(generated_run)], cwd=tmp_path,
                           capture_output=True, text=True, timeout=60)
    assert child.returncode == 0, child.stdout+child.stderr
    assert "read_only_viewer_passed" in child.stdout
