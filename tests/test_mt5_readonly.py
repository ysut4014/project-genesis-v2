import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from project_genesis_v2.__main__ import main
from project_genesis_v2.mt5_readonly import InspectionError, inspect


SYMBOL = "USDJPY-"
IDENTIFIER = 101


def fake_mt5(*, trade_mode=0, closed=False):
    client = Mock(
        ACCOUNT_TRADE_MODE_DEMO=0, DEAL_ENTRY_IN=0, DEAL_ENTRY_OUT=1,
        DEAL_TYPE_BUY=0, DEAL_TYPE_SELL=1,
    )
    client.initialize.return_value = True
    client.account_info.return_value = SimpleNamespace(
        login=123, server="Demo", trade_mode=trade_mode, margin_mode=2,
    )
    client.terminal_info.return_value = SimpleNamespace(connected=True)
    client.positions_get.return_value = () if closed else (SimpleNamespace(
        identifier=IDENTIFIER, ticket=202, volume=0.01, type=0,
        time_update_msc=42, symbol=SYMBOL,
    ),)
    client.orders_get.return_value = ()
    client.history_orders_get.return_value = tuple(SimpleNamespace(
        ticket=ticket, position_id=IDENTIFIER, symbol=SYMBOL,
    ) for ticket in ((10, 11, 12) if closed else (10, 11)))
    client.history_deals_get.return_value = tuple(SimpleNamespace(
        ticket=order + 100, order=order, position_id=IDENTIFIER,
        symbol=SYMBOL, entry=entry, type=entry, volume=volume,
    ) for order, entry, volume in (((10, 0, 0.02), (11, 1, 0.01), (12, 1, 0.01))
                                    if closed else ((10, 0, 0.02), (11, 1, 0.01))))
    return client


class InspectMt5DemoTest(unittest.TestCase):
    def inspect(self, mt5):
        return inspect(mt5, Path("terminal64.exe"), 123, "Demo", SYMBOL, IDENTIFIER)

    def test_partial_and_full_close_are_matched_by_position_identifier(self):
        for closed in (False, True):
            with self.subTest(closed=closed):
                mt5 = fake_mt5(closed=closed)
                result = self.inspect(mt5)
                self.assertEqual(result["entry_volume"], "0.02")
                self.assertEqual(result["exit_volume"], "0.02" if closed else "0.01")
                self.assertEqual(result["position_volume"], "0" if closed else "0.01")
                self.assertEqual(result["position_visible"], not closed)
                self.assertTrue(result["volume_match"])
                self.assertEqual(result["deals_without_matching_order_ticket"], 0)
                mt5.history_deals_get.assert_called_once_with(position=IDENTIFIER)
                mt5.history_orders_get.assert_called_once_with(position=IDENTIFIER)
                mt5.shutdown.assert_called_once_with()
                mt5.order_send.assert_not_called()

    def test_disconnect_after_history_discards_the_observation(self):
        mt5 = fake_mt5()
        mt5.terminal_info.side_effect = (
            SimpleNamespace(connected=True), SimpleNamespace(connected=False),
        )
        with self.assertRaisesRegex(InspectionError, "terminal_disconnected_after"):
            self.inspect(mt5)
        mt5.shutdown.assert_called_once_with()

    def test_real_account_is_rejected_before_reading_its_positions(self):
        mt5 = fake_mt5(trade_mode=2)
        with self.assertRaisesRegex(InspectionError, "unexpected_account_or_not_demo"):
            self.inspect(mt5)
        mt5.positions_get.assert_not_called()
        mt5.history_deals_get.assert_not_called()
        mt5.shutdown.assert_called_once_with()

    def test_empty_history_remains_indeterminate(self):
        mt5 = fake_mt5(closed=True)
        mt5.history_deals_get.return_value = ()
        mt5.history_orders_get.return_value = ()
        self.assertIsNone(self.inspect(mt5)["volume_match"])

    def test_history_read_failure_is_not_an_empty_result(self):
        mt5 = fake_mt5()
        mt5.history_deals_get.return_value = None
        with self.assertRaisesRegex(InspectionError, "history_deals_get_failed"):
            self.inspect(mt5)
        mt5.shutdown.assert_called_once_with()

    def test_cli_recovers_on_the_next_sample_without_reusing_data(self):
        mt5 = fake_mt5(closed=True)
        mt5.initialize.side_effect = (False, True)
        output = io.StringIO()
        with TemporaryDirectory() as folder:
            terminal = Path(folder) / "terminal64.exe"
            terminal.touch()
            args = ["inspect-mt5-demo", "--terminal", str(terminal), "--login", "123",
                    "--server", "Demo", "--symbol", SYMBOL, "--position-id", str(IDENTIFIER),
                    "--samples", "2", "--interval", "1"]
            with patch.dict(sys.modules, {"MetaTrader5": mt5}), redirect_stdout(output), \
                    patch("project_genesis_v2.mt5_readonly.sleep"):
                self.assertEqual(main(args), 1)
        first, second = json.loads(output.getvalue())["samples"]
        self.assertEqual(first["error"], "initialize_failed")
        self.assertNotIn("volume_match", first)
        self.assertTrue(second["volume_match"])
        self.assertNotIn("login", second)
        self.assertNotIn("position_id", second)
        mt5.order_send.assert_not_called()
