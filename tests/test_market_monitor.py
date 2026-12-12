from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

from project_genesis_v2.demo_monitor import write_snapshot
from project_genesis_v2.market_monitor import SNAPSHOT, collect_market, load_market_snapshot, read_market
from project_genesis_v2.mt5_readonly import InspectionError


@pytest.fixture
def demo_terminal():
    mt5 = Mock()
    mt5.ACCOUNT_TRADE_MODE_DEMO = 0
    mt5.TIMEFRAME_M15 = 15
    mt5.account_info.return_value = SimpleNamespace(login=42, server="Demo", trade_mode=0, margin_mode=2)
    mt5.terminal_info.return_value = SimpleNamespace(connected=True)
    mt5.symbol_info.return_value = SimpleNamespace(name="USDJPY-", currency_base="USD", currency_profit="JPY")
    mt5.copy_rates_from_pos.return_value = [{"time": 1000, "close": 149.51}, {"time": 1900, "close": 149.62}]
    return mt5


def test_market_reads_m15_after_excluding_current_bar(demo_terminal):
    bars = read_market(demo_terminal, Path("terminal64.exe"), 42, "Demo", "USDJPY-", 64)
    demo_terminal.copy_rates_from_pos.assert_called_once_with("USDJPY-", 15, 1, 64)
    demo_terminal.shutdown.assert_called_once()
    demo_terminal.order_send.assert_not_called()
    assert bars[-1] == {"raw_open": 1900, "close": 149.62}


def test_market_rejects_live_account_before_reading(demo_terminal):
    demo_terminal.account_info.return_value.trade_mode = 2
    with pytest.raises(InspectionError, match="unexpected_account_or_not_demo"):
        read_market(demo_terminal, Path("terminal64.exe"), 42, "Demo", "USDJPY-", 64)
    demo_terminal.copy_rates_from_pos.assert_not_called()
    demo_terminal.shutdown.assert_called_once()


def test_market_reports_acquisition_error_without_old_prices(demo_terminal, tmp_path, monkeypatch):
    args = SimpleNamespace(terminal=Path("terminal64.exe"), login=42, server="Demo",
                           symbol="USDJPY-", bars=64, samples=1, interval=15, output_directory=tmp_path)
    monkeypatch.setattr("sys.argv", ["monitor.py", "--market-directory", str(tmp_path)])
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "monitor.py"))
    assert collect_market(demo_terminal, args) == 0
    app.run()
    assert not app.exception
    assert app.metric[0].value == "149.620"
    assert app.get("vega_lite_chart")
    assert "bars" in load_market_snapshot(tmp_path)

    demo_terminal.copy_rates_from_pos.return_value = None
    assert collect_market(demo_terminal, args) == 1
    assert "bars" not in load_market_snapshot(tmp_path)
    app.run()
    assert not app.metric
    assert app.error[0].value == "MT5デモの価格を取得できません。"


def test_market_positions_keep_tickets_distinct_and_handle_empty_or_error(demo_terminal, tmp_path, monkeypatch):
    demo_terminal.POSITION_TYPE_BUY, demo_terminal.POSITION_TYPE_SELL = 0, 1
    account = demo_terminal.account_info.return_value
    account.currency, account.currency_digits = "JPY", 0
    demo_terminal.positions_get.return_value = (
        SimpleNamespace(ticket=103, symbol="USDJPY-", type=1, volume=0.02,
                        price_open=150.0, price_current=149.62, profit=76.0),
        SimpleNamespace(ticket=101, symbol="USDJPY-", type=0, volume=0.01,
                        price_open=149.61, price_current=149.62, profit=1.0),
        SimpleNamespace(ticket=102, symbol="USDJPY-", type=0, volume=0.03,
                        price_open=149.63, price_current=149.62, profit=-3.0),
    )
    args = SimpleNamespace(terminal=Path("terminal64.exe"), login=42, server="Demo", symbol="USDJPY-",
                           bars=64, samples=1, interval=15, output_directory=tmp_path, include_positions=True)
    monkeypatch.setattr("sys.argv", ["monitor.py", "--market-directory", str(tmp_path)])
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "monitor.py"))
    assert collect_market(demo_terminal, args) == 0
    assert [p["ticket"] for p in load_market_snapshot(tmp_path)["position_book"]["positions"]] == [101, 102, 103]
    app.run()
    assert not app.exception
    assert app.metric[1].value == "+74 JPY"
    assert "BUY 0.04 ロット · SELL 0.02 ロット" in app.text[0].value
    assert [line.value for line in app.text if line.value.startswith("チケット")] == [
        "チケット 101", "チケット 102", "チケット 103",
    ]

    demo_terminal.positions_get.return_value = ()
    assert collect_market(demo_terminal, args) == 0
    app.run()
    assert any(header.value == "保有ポジション 0 件" for header in app.subheader)

    demo_terminal.positions_get.return_value = None
    assert collect_market(demo_terminal, args) == 1
    app.run()
    assert len(app.metric) == 1
    assert app.error[0].value == "保有ポジションを取得できません。"
    assert "position_book" not in load_market_snapshot(tmp_path)

    args.include_positions = False
    demo_terminal.positions_get.reset_mock()
    assert collect_market(demo_terminal, args) == 0
    demo_terminal.positions_get.assert_not_called()
    demo_terminal.order_send.assert_not_called()


@pytest.fixture
def collection_run(tmp_path, monkeypatch):
    args = SimpleNamespace(
        terminal=Path("terminal64.exe"), login=42, server="Demo", symbol="USDJPY-",
        bars=64, samples=3, interval=15, output_directory=tmp_path, include_positions=False,
    )
    snapshots = []

    def capture_between_samples(seconds):
        assert seconds == args.interval
        snapshots.append(load_market_snapshot(tmp_path))

    monkeypatch.setattr("project_genesis_v2.market_monitor.time.sleep", capture_between_samples)
    return args, snapshots


@pytest.mark.parametrize("reason", ["initialize_failed", "rates_read_failed"])
def test_market_resumes_after_transient_price_error(demo_terminal, collection_run, reason):
    args, snapshots = collection_run
    initial = demo_terminal.copy_rates_from_pos.return_value
    recovered = [initial[-1], {"time": 2800, "close": 149.70}]
    if reason == "initialize_failed":
        demo_terminal.initialize.side_effect = [True, False, True]
        demo_terminal.copy_rates_from_pos.side_effect = [initial, recovered]
    else:
        demo_terminal.copy_rates_from_pos.side_effect = [initial, None, recovered]

    assert collect_market(demo_terminal, args) == 1
    snapshots.append(load_market_snapshot(args.output_directory))
    assert [snapshot["status"] for snapshot in snapshots] == ["reading", "error", "complete"]
    assert snapshots[0]["bars"][-1]["close"] == 149.62
    assert snapshots[1]["error"] == reason
    assert "bars" not in snapshots[1]
    assert snapshots[2]["bars"][-1]["close"] == 149.70
    assert "error" not in snapshots[2]
    assert demo_terminal.initialize.call_count == 3
    demo_terminal.order_send.assert_not_called()


def test_market_resumes_positions_after_transient_position_error(demo_terminal, collection_run):
    args, snapshots = collection_run
    args.include_positions = True
    account = demo_terminal.account_info.return_value
    account.currency, account.currency_digits = "JPY", 0
    demo_terminal.positions_get.side_effect = [(), None, ()]

    assert collect_market(demo_terminal, args) == 1
    snapshots.append(load_market_snapshot(args.output_directory))
    assert [snapshot["status"] for snapshot in snapshots] == ["reading", "reading", "complete"]
    assert snapshots[0]["position_book"]["positions"] == []
    assert snapshots[1]["position_error"] == "positions_get_failed"
    assert "position_book" not in snapshots[1]
    assert snapshots[1]["bars"][-1]["close"] == 149.62
    assert snapshots[2]["position_book"]["positions"] == []
    assert "position_error" not in snapshots[2]
    demo_terminal.order_send.assert_not_called()


def test_market_stops_without_retry_after_account_mismatch(demo_terminal, collection_run):
    args, snapshots = collection_run
    account = demo_terminal.account_info.return_value
    wrong = SimpleNamespace(login=43, server="Demo", trade_mode=0, margin_mode=2)
    demo_terminal.account_info.side_effect = [account, account, wrong]

    assert collect_market(demo_terminal, args) == 1
    snapshots.append(load_market_snapshot(args.output_directory))
    assert [snapshot["status"] for snapshot in snapshots] == ["reading", "error"]
    assert snapshots[1]["error"] == "unexpected_account_or_not_demo"
    assert "bars" not in snapshots[1]
    assert demo_terminal.initialize.call_count == 2
    demo_terminal.copy_rates_from_pos.assert_called_once()
    demo_terminal.order_send.assert_not_called()


def test_market_screen_warns_when_stale_and_clears_after_update(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["monitor.py", "--market-directory", str(tmp_path)])
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "monitor.py"))
    stale_time = datetime.now(timezone.utc) - timedelta(minutes=5)
    snapshot = {
        "format_version": 1,
        "source_kind": "mt5_demo_m15",
        "symbol": "USDJPY-",
        "interval": 15,
        "status": "reading",
        "updated_at": stale_time.isoformat(),
        "last_bar_change": stale_time.isoformat(),
        "bars": [{"raw_open": 1000, "close": 149.51}, {"raw_open": 1900, "close": 149.62}],
    }
    path = tmp_path / SNAPSHOT
    write_snapshot(path, snapshot)

    app.run()
    assert not app.exception
    assert [message.value for message in app.warning] == [
        "価格の取得処理が途絶えています。表示は最後の取得結果です。",
    ]
    assert app.metric[0].value == "149.620"
    stale_caption = next(c.value for c in app.caption if c.value.startswith("最終取得処理 "))

    fresh_time = datetime.now(timezone.utc).isoformat()
    snapshot.update(
        updated_at=fresh_time,
        last_bar_change=fresh_time,
        bars=[snapshot["bars"][-1], {"raw_open": 2800, "close": 149.70}],
    )
    write_snapshot(path, snapshot)

    app.run()
    assert not app.exception
    assert not app.warning
    assert app.metric[0].value == "149.700"
    fresh_caption = next(c.value for c in app.caption if c.value.startswith("最終取得処理 "))
    assert fresh_caption != stale_caption
