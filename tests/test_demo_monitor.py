import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from project_genesis_v2.dashboard_data import load_dashboard_run
from project_genesis_v2.demo_monitor import SNAPSHOT, main, read_snapshot, replay_updates


def test_replay_reveals_only_realized_pnl(default_cli_run, tmp_path):
    run = load_dashboard_run(default_cli_run)
    updates = list(replay_updates(run, 4))
    assert updates[0]["history"] == [{"bar": 4, "pnl": 0.0}]
    assert updates[0]["settled_count"] == 0
    final = updates[-1]
    expected = run.report["offline_pnl"]["partitions"][2]["methods"]["gru"]
    assert final["status"] == "complete"
    assert final["settled_count"] == expected["settled_count"]
    assert final["history"][-1]["pnl"] == expected["realized_pnl_after_costs"]
    assert expected["unsettled_count"] > 0

    output = tmp_path / "monitor"
    command = ["--run-directory", str(default_cli_run), "--output-directory", str(output),
               "--bars-per-update", "192"]
    assert main(command) == 0
    snapshot = read_snapshot(output)
    assert snapshot["status"] == "complete"
    assert snapshot["history"][-1]["pnl"] == expected["realized_pnl_after_costs"]
    saved = (output / SNAPSHOT).read_bytes()
    assert main(command) == 1
    assert (output / SNAPSHOT).read_bytes() == saved


def test_monitor_displays_snapshot_and_read_errors(default_cli_run, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "monitor.py")).run()
    assert not app.exception
    assert app.info[0].value == "監視データの初回保存を待っています。"

    output = tmp_path / "artifacts" / "phone-monitor"
    assert main(["--run-directory", str(default_cli_run), "--output-directory", str(output),
                 "--bars-per-update", "192"]) == 0
    app.run()
    assert not app.exception
    assert app.metric[0].value == "+1.3590"
    assert any(item.value.startswith("最終更新 ") for item in app.caption)
    assert app.get("vega_lite_chart")

    path = output / SNAPSHOT
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    snapshot.update(status="running", total_bars=193, updated_at="2001-02-01T00:00:00+00:00")
    path.write_text(json.dumps(snapshot), encoding="utf-8")
    app.run()
    assert app.warning[0].value.startswith("更新が途絶えています。")

    path.write_text("{", encoding="utf-8")
    app.run()
    assert not app.metric
    assert app.error[0].value == "監視データを読み込めません。"


def test_monitor_records_invalid_demo_as_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "artifacts" / "phone-monitor"
    assert main(["--run-directory", str(tmp_path / "missing"), "--output-directory", str(output)]) == 1
    assert read_snapshot(output)["error"] == "invalid_run"
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "monitor.py")).run()
    assert not app.exception
    assert not app.metric
    assert app.error[0].value == "人工デモの出力を読み込めません。"
