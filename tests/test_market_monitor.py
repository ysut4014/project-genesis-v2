from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

from project_genesis_v2.market_monitor import collect_market, load_market_snapshot, read_market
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
