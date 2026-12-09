"""Read the USD/JPY M15 chart from a verified MT5 demo terminal."""
import argparse
from datetime import datetime, timezone
from operator import index
from pathlib import Path
import sys
import time

from .dashboard_data import number, read_json, require
from .demo_monitor import snapshot_utc, write_snapshot
from .mt5_readonly import InspectionError, confirmed_account_info, require_connection
from .position_monitor import load_position_book, read_position_book

SNAPSHOT = "market-monitor.json"


def _valid_bars(bars):
    if type(bars) is not list or not 2 <= len(bars) <= 192:
        return False
    previous = 0
    for bar in bars:
        if type(bar) is not dict:
            return False
        stamp, close = bar.get("raw_open"), bar.get("close")
        if type(stamp) is not int or stamp <= previous or not number(close) or close <= 0:
            return False
        previous = stamp
    return True


def read_market(mt5, terminal, login, server, symbol, count):
    return _read_market_data(mt5, terminal, login, server, symbol, count, False)["bars"]


def _read_market_data(mt5, terminal, login, server, symbol, count, include_positions):
    if not mt5.initialize(str(terminal), timeout=10_000):
        raise InspectionError("initialize_failed")
    try:
        require_connection(mt5, "before")
        account = confirmed_account_info(mt5, login, server)
        info = mt5.symbol_info(symbol)
        if info is None or (info.name, info.currency_base, info.currency_profit) != (symbol, "USD", "JPY"):
            raise InspectionError("usdjpy_symbol_required")
        # Position zero is the terminal's current bar.
        rows = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M15, 1, count)
        position_data = read_position_book(mt5, account) if include_positions else {}
        after = confirmed_account_info(mt5, login, server)
        if after.margin_mode != account.margin_mode:
            raise InspectionError("account_mode_changed")
        if include_positions and any(getattr(after, field, None) != getattr(account, field, None)
                                     for field in ("currency", "currency_digits")):
            raise InspectionError("account_currency_changed")
        require_connection(mt5, "after")
        if rows is None:
            raise InspectionError("rates_read_failed")
        try:
            bars = [{"raw_open": index(row["time"]), "close": float(row["close"])} for row in rows]
        except (ValueError, TypeError, OverflowError, KeyError, IndexError):
            raise InspectionError("invalid_rates") from None
        if len(bars) > count or not _valid_bars(bars):
            raise InspectionError("invalid_rates")
        return {"bars": bars, **position_data}
    finally:
        mt5.shutdown()


def load_market_snapshot(directory):
    snapshot, _ = read_json(directory, SNAPSHOT)
    state, interval = snapshot.get("status"), snapshot.get("interval")
    symbol = snapshot.get("symbol")
    require(type(snapshot.get("format_version")) is int and snapshot["format_version"] == 1
            and snapshot.get("source_kind") == "mt5_demo_m15"
            and type(symbol) is str and 0 < len(symbol) <= 64
            and state in ("reading", "complete", "error")
            and type(interval) is int and 5 <= interval <= 300, "相場監視データ形式")
    snapshot["updated_at"] = snapshot_utc(snapshot.get("updated_at"))
    if state == "error":
        require(type(snapshot.get("error")) is str and bool(snapshot["error"]), "相場監視エラー")
    else:
        require(_valid_bars(snapshot.get("bars")), "相場監視の足")
        load_position_book(snapshot)
        snapshot["last_bar_change"] = snapshot_utc(snapshot.get("last_bar_change"))
        require(snapshot["last_bar_change"] <= snapshot["updated_at"], "足と取得時刻")
    return snapshot


def collect_market(mt5, args):
    last_bar = None
    last_bar_change = None
    failed = False
    for sample in range(1, args.samples + 1):
        stop = False
        snapshot = {
            "format_version": 1, "source_kind": "mt5_demo_m15",
            "symbol": args.symbol, "interval": args.interval,
        }
        try:
            market_data = _read_market_data(mt5, args.terminal, args.login, args.server, args.symbol,
                                            args.bars, getattr(args, "include_positions", False))
        except InspectionError as exc:
            error = str(exc)
            failed = True
            stop = error in ("unexpected_account_or_not_demo", "account_mode_changed",
                             "account_currency_changed", "usdjpy_symbol_required")
            snapshot.update(status="error", error=error)
        now = datetime.now(timezone.utc).isoformat()
        if "error" not in snapshot:
            bars = market_data["bars"]
            failed |= "position_error" in market_data
            if bars[-1] != last_bar:
                last_bar = bars[-1]
                last_bar_change = now
            snapshot.update(status="complete" if sample == args.samples else "reading",
                            last_bar_change=last_bar_change, **market_data)
        write_snapshot(args.output_directory / SNAPSHOT, snapshot | {"updated_at": now})
        if stop:
            break
        if sample < args.samples:
            time.sleep(args.interval)
    return int(failed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terminal", required=True, type=Path)
    parser.add_argument("--login", required=True, type=int)
    parser.add_argument("--server", required=True)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--output-directory", required=True, type=Path)
    parser.add_argument("--include-positions", action="store_true", help="Include open positions from the demo account")
    parser.add_argument("--bars", type=int, choices=range(2, 193), metavar="2-192", default=64)
    parser.add_argument("--samples", type=int, choices=range(1, 289), metavar="1-288", default=20)
    parser.add_argument("--interval", type=int, choices=range(5, 301), metavar="5-300", default=15)
    args = parser.parse_args(argv)
    if args.login <= 0 or not args.terminal.is_file() or not args.server.strip() or not 0 < len(args.symbol) <= 64:
        parser.error("A terminal EXE, positive demo account ID, server, and symbol are required.")
    try:
        import MetaTrader5 as mt5
    except ImportError:
        print("metatrader5_module_unavailable", file=sys.stderr)
        return 1
    try:
        args.output_directory.mkdir(parents=True, exist_ok=False)
        return collect_market(mt5, args)
    except OSError as exc:
        print(f"監視データの保存に失敗しました: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
