import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest
from streamlit.testing.v1 import AppTest

from project_genesis_v2.dashboard_view import SCREEN_A, SCREEN_C
from project_genesis_v2.data import artificial_m15
from project_genesis_v2.quality_data import QualityDataError, load_quality_report

APP = Path(__file__).resolve().parents[1] / "dashboard.py"
COLUMNS = ("timestamp", "open", "high", "low", "close")


def write_csv(path, bars, blanks=(), skip=()):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for index, bar in enumerate(bars):
            if index in skip:
                continue
            close = "" if index in blanks else bar.close
            writer.writerow([bar.timestamp.isoformat(), bar.open, bar.high, bar.low, close])


def inspect_json(tmp_path, bars, name, price_type, source, blanks=(), skip=()):
    csv_path = tmp_path / f"{name}.csv"
    write_csv(csv_path, bars, blanks, skip)
    child = subprocess.run(
        [sys.executable, "-m", "project_genesis_v2", "inspect-saved-csv",
         "--csv", str(csv_path), "--price-type", price_type, "--source", source,
         "--validation-start", bars[192].timestamp.isoformat(),
         "--test-start", bars[384].timestamp.isoformat()],
        capture_output=True, text=True, timeout=30)
    assert child.returncode == 0, child.stderr
    path = tmp_path / f"{name}.json"
    path.write_text(child.stdout, encoding="utf-8")
    return path, json.loads(child.stdout)


def screen_with(json_path):
    app = AppTest.from_file(APP, default_timeout=20).run()
    assert app.radio(key="screen").value == SCREEN_A
    app.radio(key="screen").set_value(SCREEN_C).run()
    app.text_input(key="quality_json").set_value(str(json_path)).run()
    return app


IDENTITY_LABELS = (
    ("csv_sha256", "CSVのSHA-256"),
    ("first_bar_start", "先頭の足開始UTC"),
    ("last_bar_start", "末尾の足開始UTC"),
    ("validation_start", "検証開始UTC"),
    ("test_start", "テスト開始UTC"),
)


def identity_records(report):
    return [{label: report[key] for key, label in IDENTITY_LABELS}]


def unrecorded_identity():
    return [{label: "未記録" for _key, label in IDENTITY_LABELS}]


def test_quality_screen_matches_cli_json_and_keeps_dashboard_selection(tmp_path):
    bars = artificial_m15()
    clean_path, clean = inspect_json(tmp_path, bars, "clean", "bid", "artificial_csv_fixture")
    gapped_path, gapped = inspect_json(
        tmp_path, bars, "gapped", "mid", "gapped_artificial_csv", blanks={50, 231}, skip={423})
    assert clean["missing_count"] == 0
    assert gapped["missing_field_count"] == 2 and gapped["absent_slot_count"] == 1
    assert gapped["missing_count"] == 3
    assert all(row["evaluation_count"] < 145 for row in gapped["partitions"])

    demo = tmp_path / "demo"
    child = subprocess.run(
        [sys.executable, "-m", "project_genesis_v2", "--output-directory", str(demo), "--condition", "baseline"],
        capture_output=True, text=True, timeout=60)
    assert child.returncode == 0, child.stderr
    app = AppTest.from_file(APP, default_timeout=25).run()
    assert app.radio(key="screen").value == SCREEN_A
    app.text_input(key="run_directory").set_value(str(demo)).run()
    app.selectbox(key="partition").set_value("validation").run()
    assert not app.exception and not app.error

    app.radio(key="screen").set_value(SCREEN_C).run()
    app.text_input(key="quality_json").set_value(str(gapped_path)).run()
    assert not app.exception and not app.error
    assert app.title[0].value == "データ品質"
    assert {item.label: item.value for item in app.metric} == {
        "出所": gapped["source"], "価格種別": gapped["price_type"],
        "価格が空欄の行": str(gapped["missing_field_count"]),
        "欠測したM15": str(gapped["absent_slot_count"]),
        "欠損件数": str(gapped["missing_count"])}
    assert app.dataframe[0].value.to_dict("records") == identity_records(gapped)
    assert app.dataframe[1].value.to_dict("records") == [
        {"区間": label, "推論窓数": part["inference_windows"], "分類の評価対象件数": part["evaluation_count"]}
        for label, part in zip(("学習", "検証", "テスト"), gapped["partitions"])]

    app.text_input(key="quality_json").set_value(str(clean_path)).run()
    assert not app.exception and not app.error
    assert {item.label: item.value for item in app.metric}["欠損件数"] == "0"
    assert {item.label: item.value for item in app.metric}["出所"] == clean["source"]
    assert any(item.value == "欠損なし" for item in app.caption)
    assert len(app.dataframe) == 2
    assert app.dataframe[0].value.to_dict("records") == identity_records(clean)
    assert app.dataframe[1].value.to_dict("records") == [
        {"区間": label, "推論窓数": part["inference_windows"], "分類の評価対象件数": part["evaluation_count"]}
        for label, part in zip(("学習", "検証", "テスト"), clean["partitions"])]
    assert all(row["推論窓数"] == 161 and row["分類の評価対象件数"] == 145
               for row in app.dataframe[1].value.to_dict("records"))

    app.radio(key="screen").set_value(SCREEN_A).run()
    assert not app.exception and not app.error
    assert app.title[0].value == "Project Genesis V2"
    assert app.text_input(key="run_directory").value == str(demo)
    assert app.selectbox(key="partition").value == "validation"
    report = json.loads((demo / "report.json").read_text(encoding="utf-8"))
    part = next(item for item in report["partitions"] if item["partition"] == "validation")
    assert app.metric[1].value == str(part["labeled_windows"])


def test_quality_screen_shows_reasons_and_does_not_fill_zeros(tmp_path):
    bars = artificial_m15()
    path, report = inspect_json(tmp_path, bars, "base", "ask", "artificial_csv_fixture")
    app = AppTest.from_file(APP, default_timeout=20).run()
    app.radio(key="screen").set_value(SCREEN_C).run()
    assert "JSON未指定" in app.error[0].value
    assert len(app.metric) == 0 and len(app.dataframe) == 0

    app.text_input(key="quality_json").set_value(str(tmp_path / "missing.json")).run()
    assert not app.exception and "ファイルなし" in app.error[0].value
    assert len(app.metric) == 0 and len(app.dataframe) == 0

    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    app.text_input(key="quality_json").set_value(str(broken)).run()
    assert "invalid_json" in app.error[0].value and "破損JSON" in app.error[0].value
    assert len(app.metric) == 0 and len(app.dataframe) == 0

    incomplete = tmp_path / "incomplete.json"
    report["partitions"][2].pop("evaluation_count")
    incomplete.write_text(json.dumps(report), encoding="utf-8")
    app.text_input(key="quality_json").set_value(str(incomplete)).run()
    assert "format_mismatch" in app.error[0].value and "test.evaluation_count" in app.error[0].value
    assert len(app.metric) == 0 and len(app.dataframe) == 0

    stored = json.loads(path.read_text(encoding="utf-8"))
    stored.pop("missing_count")
    incomplete.write_text(json.dumps(stored), encoding="utf-8")
    app.text_input(key="quality_json").set_value(str(path)).run()
    assert not app.error
    app.text_input(key="quality_json").set_value(str(incomplete)).run()
    assert "missing_count" in app.error[0].value
    assert len(app.metric) == 0 and len(app.dataframe) == 0
    with pytest.raises(QualityDataError) as error:
        load_quality_report(incomplete)
    assert error.value.code == "format_mismatch" and "missing_count" in str(error.value)

    stored = json.loads(path.read_text(encoding="utf-8"))
    stored["missing_fields"] = [{"timestamp": "2001-02-01T12:30:00+00:00", "fields": ["close"]},
                                {"timestamp": "2001-02-03T09:45:00+00:00", "fields": ["close"]}]
    stored["absent_slots"] = ["2001-02-05T09:45:00+00:00"]
    stored["missing_field_count"] = 2
    stored["absent_slot_count"] = 1
    stored["missing_count"] = 0
    incomplete.write_text(json.dumps(stored), encoding="utf-8")
    app.text_input(key="quality_json").set_value(str(incomplete)).run()
    assert "missing_count" in app.error[0].value
    assert len(app.metric) == 0 and len(app.dataframe) == 0
    assert not any(item.value == "0" for item in app.metric)


def test_quality_screen_rejects_partition_counts_outside_bars(tmp_path):
    bars = artificial_m15()
    path, _report = inspect_json(tmp_path, bars, "relation", "bid", "artificial_csv_fixture")
    app = screen_with(path)
    assert not app.exception and not app.error and app.dataframe

    def reject(name, mutate):
        data = json.loads(path.read_text(encoding="utf-8"))
        mutate(data["partitions"][0])
        target = tmp_path / name
        target.write_text(json.dumps(data), encoding="utf-8")
        app.text_input(key="quality_json").set_value(str(target)).run()
        assert not app.exception
        assert "format_mismatch" in app.error[0].value
        assert "evaluation_count <= inference_windows <= bars" in app.error[0].value
        assert len(app.metric) == 0 and len(app.dataframe) == 0
        with pytest.raises(QualityDataError) as error:
            load_quality_report(target)
        assert error.value.code == "format_mismatch"

    reject("eval-over-windows.json", lambda part: part.update(inference_windows=1, evaluation_count=999))
    reject("windows-over-bars.json", lambda part: part.update(bars=10, inference_windows=100, evaluation_count=100))
    app.text_input(key="quality_json").set_value(str(path)).run()
    assert not app.exception and not app.error and app.metric and app.dataframe


def test_quality_screen_does_not_import_csv_inspection(tmp_path):
    bars = artificial_m15()
    path, report = inspect_json(tmp_path, bars, "guard", "bid", "artificial_csv_fixture")
    code = r'''
import importlib.abc, sys
class BlockInspection(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "project_genesis_v2.saved_csv" or name.startswith("project_genesis_v2.saved_csv."):
            raise AssertionError("csv inspection imported by the quality screen")
sys.meta_path.insert(0, BlockInspection())
from streamlit.testing.v1 import AppTest
app = AppTest.from_file(sys.argv[1], default_timeout=25).run()
app.radio(key="screen").set_value("C・データ品質").run()
app.text_input(key="quality_json").set_value(sys.argv[2]).run()
assert not app.exception and not app.error
assert app.title[0].value == "データ品質"
assert {item.label: item.value for item in app.metric}["出所"] == sys.argv[3]
print("quality_without_inspection")
'''
    child = subprocess.run([sys.executable, "-c", code, str(APP), str(path), report["source"]],
                           capture_output=True, text=True, timeout=40)
    assert child.returncode == 0, child.stdout + child.stderr
    assert "quality_without_inspection" in child.stdout


def test_quality_screen_shows_gap_details_from_cli_json(tmp_path):
    bars = artificial_m15()
    path, report = inspect_json(
        tmp_path, bars, "gaps", "mid", "gapped_artificial_csv", blanks={50, 231}, skip={423})
    assert [row["fields"] for row in report["missing_fields"]] == [["close"], ["close"]]
    assert report["absent_slot_count"] == 1
    app = screen_with(path)
    assert not app.exception and not app.error
    assert not any(item.value == "欠損なし" for item in app.caption)
    assert app.dataframe[0].value.to_dict("records") == identity_records(report)
    assert app.dataframe[2].value.to_dict("records") == [
        {"UTC日時": row["timestamp"], "空欄の価格項目": "、".join(row["fields"])}
        for row in report["missing_fields"]]
    assert app.dataframe[3].value.to_dict("records") == [
        {"欠測したM15のUTC日時": stamp} for stamp in report["absent_slots"]]

    broken = tmp_path / "bad-detail.json"
    report["missing_fields"][0]["timestamp"] = "not-a-time"
    broken.write_text(json.dumps(report), encoding="utf-8")
    app.text_input(key="quality_json").set_value(str(broken)).run()
    assert "format_mismatch" in app.error[0].value and "missing_fields[0].timestamp" in app.error[0].value
    assert len(app.metric) == 0 and len(app.dataframe) == 0

    report["missing_fields"][0]["timestamp"] = "2001-02-01T12:30:00+00:00"
    report["missing_fields"][0]["fields"] = ["volume"]
    broken.write_text(json.dumps(report), encoding="utf-8")
    app.text_input(key="quality_json").set_value(str(broken)).run()
    assert "format_mismatch" in app.error[0].value and "missing_fields[0].fields" in app.error[0].value
    assert len(app.metric) == 0 and len(app.dataframe) == 0


def test_quality_screen_shows_csv_identity_and_opens_older_json(tmp_path):
    bars = artificial_m15()
    path, report = inspect_json(tmp_path, bars, "identity", "bid", "artificial_csv_fixture")
    app = screen_with(path)
    assert not app.exception and not app.error
    assert app.dataframe[0].value.to_dict("records") == identity_records(report)
    assert report["csv_sha256"] == hashlib.sha256((tmp_path / "identity.csv").read_bytes()).hexdigest()
    assert report["first_bar_start"].endswith("+00:00")
    assert report["validation_start"].endswith("+00:00") and report["test_start"].endswith("+00:00")

    legacy = tmp_path / "legacy.json"
    older = json.loads(path.read_text(encoding="utf-8"))
    for key, _label in IDENTITY_LABELS:
        older.pop(key)
    legacy.write_text(json.dumps(older), encoding="utf-8")
    loaded = load_quality_report(legacy)
    assert all(key not in loaded for key, _label in IDENTITY_LABELS)
    app.text_input(key="quality_json").set_value(str(legacy)).run()
    assert not app.exception and not app.error
    assert app.dataframe[0].value.to_dict("records") == unrecorded_identity()
    assert {item.label: item.value for item in app.metric}["出所"] == report["source"]
    assert {item.label: item.value for item in app.metric}["欠損件数"] == "0"
    assert app.dataframe[1].value.to_dict("records")[2]["分類の評価対象件数"] == 145

    bad = tmp_path / "bad-sha.json"
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored["csv_sha256"] = stored["csv_sha256"].upper()
    bad.write_text(json.dumps(stored), encoding="utf-8")
    app.text_input(key="quality_json").set_value(str(bad)).run()
    assert "format_mismatch" in app.error[0].value and "csv_sha256" in app.error[0].value
    assert len(app.metric) == 0 and len(app.dataframe) == 0

    stored["csv_sha256"] = report["csv_sha256"]
    stored["first_bar_start"] = report["last_bar_start"]
    stored["last_bar_start"] = report["first_bar_start"]
    bad.write_text(json.dumps(stored), encoding="utf-8")
    app.text_input(key="quality_json").set_value(str(bad)).run()
    assert "first_bar_start <= last_bar_start" in app.error[0].value
    assert len(app.metric) == 0 and len(app.dataframe) == 0

    stored["first_bar_start"] = report["first_bar_start"]
    stored["last_bar_start"] = report["last_bar_start"]
    stored["validation_start"] = report["test_start"]
    stored["test_start"] = report["validation_start"]
    bad.write_text(json.dumps(stored), encoding="utf-8")
    with pytest.raises(QualityDataError) as error:
        load_quality_report(bad)
    assert error.value.code == "format_mismatch" and "validation_start < test_start" in str(error.value)


METHOD_LABELS = {"train_majority": "学習多数派", "momentum": "1本モメンタム", "no_trade": "取引なし"}


def backtest_json(tmp_path, csv_path, report_path):
    child = subprocess.run(
        [sys.executable, "-m", "project_genesis_v2", "backtest-saved-csv",
         "--csv", str(csv_path), "--report", str(report_path)],
        capture_output=True, text=True, timeout=30)
    assert child.returncode == 0 and child.stdout and child.stderr == "", child.stderr
    path = tmp_path / "backtest.json"
    path.write_text(child.stdout, encoding="utf-8")
    return path, json.loads(child.stdout)


def frames_with(app, column):
    return [frame.value.to_dict("records") for frame in app.dataframe if column in frame.value.columns]


def pnl_rows(block):
    return [{"方式": METHOD_LABELS[name], "判断件数": item["decision_count"],
             "取引件数": item["entry_fills"], "費用控除後の実現損益": item["realized_pnl_after_costs"],
             "未決済件数": item["unsettled_count"]}
            for name, item in ((name, block["methods"][name]) for name in (
                "train_majority", "momentum", "no_trade"))]


def test_quality_screen_shows_aligned_saved_csv_backtest(tmp_path):
    bars = artificial_m15()
    inspect_path, inspection = inspect_json(tmp_path, bars, "screen", "bid", "artificial_csv_fixture")
    backtest_path, backtest = backtest_json(tmp_path, tmp_path / "screen.csv", inspect_path)
    assert backtest["csv_sha256"] == inspection["csv_sha256"]
    assert backtest["majority"]["fit_partition"] == "train"
    by_partition = {part["partition"]: part for part in backtest["partitions"]}
    assert by_partition["train"]["methods"]["momentum"]["realized_pnl_after_costs"] != (
        by_partition["test"]["methods"]["momentum"]["realized_pnl_after_costs"])

    app = screen_with(inspect_path)
    assert not app.exception and not app.error
    assert any(item.value == "欠損なし" for item in app.caption)
    assert len(app.dataframe) == 2
    assert any("バックテストJSON未指定" in item.value for item in app.caption)

    app.text_input(key="quality_backtest_json").set_value(str(backtest_path)).run()
    assert not app.exception and not app.error
    assert any(backtest["csv_sha256"] in item.value for item in app.caption)
    assert frames_with(app, "往復費用") == [[{
        "数量": backtest["costs"]["quantity"], "スプレッド": backtest["costs"]["spread"],
        "スリッページ": backtest["costs"]["slippage"],
        "約定ごとの手数料": backtest["costs"]["commission_per_fill"],
        "保有本数": backtest["costs"]["hold_bars"], "往復費用": backtest["costs"]["round_trip_cost"]}]]
    assert app.selectbox(key="quality_pnl_partition").value == "test"
    assert frames_with(app, "方式") == [pnl_rows(by_partition["test"])]
    flat = frames_with(app, "方式")[0][-1]
    assert flat["方式"] == "取引なし"
    assert flat["取引件数"] == flat["未決済件数"] == flat["費用控除後の実現損益"] == 0
    assert len({row["判断件数"] for row in frames_with(app, "方式")[0]}) == 1

    for name in ("train", "validation"):
        app.selectbox(key="quality_pnl_partition").set_value(name).run()
        assert not app.exception and not app.error
        assert frames_with(app, "方式") == [pnl_rows(by_partition[name])]
        assert {item.label: item.value for item in app.metric}["出所"] == inspection["source"]

    same_instant = json.loads(backtest_path.read_text(encoding="utf-8"))
    same_instant["validation_start"] = bars[192].timestamp.strftime("%Y-%m-%dT%H:%M:%SZ")
    same_instant["test_start"] = bars[384].timestamp.strftime("%Y-%m-%dT%H:%M:%SZ")
    zoned = tmp_path / "zoned.json"
    zoned.write_text(json.dumps(same_instant), encoding="utf-8")
    app.text_input(key="quality_backtest_json").set_value(str(zoned)).run()
    assert not app.exception and not app.error
    assert frames_with(app, "方式") == [pnl_rows(by_partition[app.selectbox(key="quality_pnl_partition").value])]

    mismatched = json.loads(backtest_path.read_text(encoding="utf-8"))
    mismatched["csv_sha256"] = "0" * 64
    hash_path = tmp_path / "hash-mismatch.json"
    hash_path.write_text(json.dumps(mismatched), encoding="utf-8")
    app.text_input(key="quality_backtest_json").set_value(str(hash_path)).run()
    assert not app.exception
    assert "saved_csv_backtest_mismatch" in app.error[0].value and "csv_sha256_mismatch" in app.error[0].value
    assert frames_with(app, "方式") == [] and frames_with(app, "往復費用") == []
    assert {item.label: item.value for item in app.metric}["出所"] == inspection["source"]
    assert app.dataframe[0].value.to_dict("records") == identity_records(inspection)

    mismatched["csv_sha256"] = backtest["csv_sha256"]
    mismatched["validation_start"] = bars[128].timestamp.isoformat()
    bound_path = tmp_path / "bound-mismatch.json"
    bound_path.write_text(json.dumps(mismatched), encoding="utf-8")
    app.text_input(key="quality_backtest_json").set_value(str(bound_path)).run()
    assert "validation_start_mismatch" in app.error[0].value
    assert frames_with(app, "方式") == []
    assert app.dataframe[1].value.to_dict("records")[0]["区間"] == "学習"

    legacy = tmp_path / "legacy-inspection.json"
    older = json.loads(inspect_path.read_text(encoding="utf-8"))
    older.pop("csv_sha256")
    legacy.write_text(json.dumps(older), encoding="utf-8")
    app.text_input(key="quality_json").set_value(str(legacy)).run()
    assert "csv_sha256_unrecorded" in app.error[0].value
    assert frames_with(app, "方式") == []
    assert app.dataframe[0].value.to_dict("records")[0]["CSVのSHA-256"] == "未記録"
