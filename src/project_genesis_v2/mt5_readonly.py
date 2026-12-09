"""Inspect one existing MT5 demo position and its history, without submitting orders."""
import argparse
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import sys
from time import monotonic, sleep


class InspectionError(Exception):
    pass


def confirmed_account_info(mt5, login, server):
    info = mt5.account_info()
    if info is None:
        raise InspectionError("account_info_failed")
    if (info.login, info.server, info.trade_mode) != (
        login, server, mt5.ACCOUNT_TRADE_MODE_DEMO
    ):
        raise InspectionError("unexpected_account_or_not_demo")
    return info


def confirmed_account(mt5, login, server):
    return confirmed_account_info(mt5, login, server).margin_mode


def require_connection(mt5, phase):
    info = mt5.terminal_info()
    if info is None:
        raise InspectionError(f"terminal_info_failed_{phase}")
    if info.connected is not True:
        raise InspectionError(f"terminal_disconnected_{phase}")


def volume_summary(mt5, position, deals, stable):
    """Compare observed volumes for ordinary entry and exit deals only."""
    # ENUM_DEAL_ENTRY values in MetaTrader's history records.
    entry = mt5.DEAL_ENTRY_IN
    exit_ = mt5.DEAL_ENTRY_OUT
    remaining = Decimal(str(position[0][1])) if position else Decimal(0)
    totals = {entry: Decimal(0), exit_: Decimal(0)}
    unsupported = 0
    for deal in deals:
        if deal.entry not in totals or deal.type not in (
            mt5.DEAL_TYPE_BUY, mt5.DEAL_TYPE_SELL
        ):
            unsupported += 1
            continue
        volume = Decimal(str(deal.volume))
        if not volume.is_finite() or volume <= 0:
            raise InspectionError("invalid_deal_volume")
        totals[deal.entry] += volume
    if not remaining.is_finite() or remaining < 0 or (position and remaining == 0):
        raise InspectionError("invalid_position_volume")
    expected = totals[entry] - totals[exit_]
    comparable = stable and deals and not unsupported and totals[entry] > 0
    return {
        "entry_volume": str(totals[entry]),
        "exit_volume": str(totals[exit_]),
        "position_volume": str(remaining),
        "unsupported_deals": unsupported,
        "volume_match": expected == remaining if comparable else None,
    }


def inspect(mt5, terminal, login, server, symbol, identifier):
    if not mt5.initialize(str(terminal), timeout=10_000):
        raise InspectionError("initialize_failed")

    def read(api, **filters):
        result = getattr(mt5, api)(**filters)
        if result is None:
            raise InspectionError(f"{api}_failed")
        return result

    def position_snapshot():
        rows = read("positions_get", symbol=symbol)
        selected = tuple(
            (p.ticket, p.volume, p.type, p.time_update_msc)
            for p in rows
            if p.identifier == identifier and p.symbol == symbol
        )
        if len(selected) > 1:
            raise InspectionError("duplicate_position_identifier")
        return selected

    try:
        require_connection(mt5, "before")
        margin_mode = confirmed_account(mt5, login, server)
        before = position_snapshot()
        active = read("orders_get", symbol=symbol)
        orders = read("history_orders_get", position=identifier)
        deals = read("history_deals_get", position=identifier)
        after = position_snapshot()
        if confirmed_account(mt5, login, server) != margin_mode:
            raise InspectionError("account_mode_changed")
        require_connection(mt5, "after")

        if any(row.position_id != identifier or row.symbol != symbol for row in (*orders, *deals)):
            raise InspectionError("unexpected_history_rows")
        if len({o.ticket for o in orders}) != len(orders) or len({d.ticket for d in deals}) != len(deals):
            raise InspectionError("duplicate_history_ticket")
        active_target = tuple(o for o in active if o.position_id == identifier and o.symbol == symbol)
        unmatched = {d.order for d in deals} - {o.ticket for o in (*orders, *active_target)}
        unbound = sum(o.position_id == 0 and o.symbol == symbol for o in active)
        stable = before == after
        volumes = volume_summary(mt5, after, deals, stable and not unmatched
                                 and not active_target and not unbound)
        return {
            **volumes,
            "observed_at_utc": datetime.now(timezone.utc).isoformat(),
            "demo_account_verified": True,
            "terminal_reports_connected_before": True,
            "terminal_reports_connected_after": True,
            "margin_mode": margin_mode,
            "position_visible": bool(after),
            "position_snapshot_unchanged": stable,
            "active_orders_linked": len(active_target),
            "active_orders_on_symbol_without_position_id": unbound,
            "history_orders": len(orders),
            "history_deals": len(deals),
            "deals_without_matching_order_ticket": sum(d.order in unmatched for d in deals),
            "observation_only": True,
        }
    finally:
        mt5.shutdown()


def collect(mt5, args):
    samples = []
    for number in range(1, args.samples + 1):
        started = monotonic()
        started_at = datetime.now(timezone.utc).isoformat()
        try:
            data = inspect(mt5, args.terminal, args.login, args.server, args.symbol, args.position_id)
        except InspectionError as exc:
            data = {"error": str(exc)}
        except InvalidOperation:
            data = {"error": "invalid_volume"}
        samples.append({
            "sample": number,
            "started_at_utc": started_at,
            "elapsed_ms": round((monotonic() - started) * 1000, 1),
            **data,
        })
        if data.get("error") in ("unexpected_account_or_not_demo", "account_mode_changed"):
            break
        if number < args.samples:
            sleep(args.interval)
    return samples


def main(argv=None):
    parser = argparse.ArgumentParser(prog="project_genesis_v2 inspect-mt5-demo", description=__doc__)
    parser.add_argument("--terminal", required=True, type=Path)
    parser.add_argument("--login", required=True, type=int)
    parser.add_argument("--server", required=True)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--position-id", required=True, type=int)
    parser.add_argument("--samples", type=int, choices=range(1, 6), default=3)
    parser.add_argument("--interval", type=int, choices=range(1, 11), default=2)
    args = parser.parse_args(argv)
    if args.login <= 0 or args.position_id <= 0 or not args.terminal.is_file():
        parser.error("A valid local terminal EXE and positive IDs are required.")
    try:
        import MetaTrader5 as mt5
    except ImportError:
        print(json.dumps({"error": "metatrader5_module_unavailable"}), file=sys.stderr)
        return 1
    try:
        samples = collect(mt5, args)
    except KeyboardInterrupt:
        print(json.dumps({"error": "interrupted"}), file=sys.stderr)
        return 130
    print(json.dumps({"samples": samples, "observation_only": True}, indent=2, allow_nan=False))
    return 1 if any("error" in sample for sample in samples) else 0
