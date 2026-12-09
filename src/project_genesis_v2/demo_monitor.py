"""Publish and read a monitor snapshot while replaying a saved artificial test run."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import time

from .dashboard_data import DashboardDataError, count, number, read_json, require, load_dashboard_run
from .data import Bar, Partition
from .trading import simulate_partition

SNAPSHOT = "monitor.json"
STATUSES = ("preparing", "running", "complete", "error")


def replay_updates(run, bars_per_update):
    """Reveal fees and realized P&L only as each simulated exit is reached."""
    require("offline_pnl" in run.report, "損益を含む人工デモ")
    period = run.periods["test"]
    bars = tuple(
        Bar(row["timestamp"], row["open"], row["high"], row["low"], row["price_close"],
            series=row["series"], complete=row["complete"])
        for row in run.bars["test"]
    )
    require(bool(bars), "テスト区間の足")
    partition = Partition("test", period["start"], period["end"], bars)
    decisions = tuple((row["anchor"], row["predicted_class"]) for row in run.predictions["test"])
    trades = simulate_partition(partition, decisions)["trades"]
    exits = iter(trade for trade in trades if trade["settled"])
    next_exit = next(exits, None)
    pnl, settled, history = 0.0, 0, []

    for index, bar in enumerate(bars, 1):
        while next_exit is not None and next_exit["exit_time"] <= bar.timestamp:
            pnl += next_exit["net"]
            settled += 1
            next_exit = next(exits, None)
        complete = index == len(bars)
        if complete or index % bars_per_update == 0:
            history.append({"bar": index, "pnl": pnl})
            yield {
                "status": "complete" if complete else "running",
                "bar": index,
                "total_bars": len(bars),
                "bar_start": bar.timestamp.isoformat(),
                "settled_count": settled,
                "history": history.copy(),
            }


def _publish(directory, interval, **snapshot):
    content = {
        "format_version": 1,
        "source_kind": "artificial_test_replay",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "interval": interval,
        **snapshot,
    }
    write_snapshot(directory / SNAPSHOT, content)


def write_snapshot(destination, content):
    """Replace a snapshot atomically while a dashboard is polling it."""
    temporary = destination.with_name(f".{destination.name}.tmp")
    temporary.write_text(json.dumps(content, allow_nan=False), encoding="utf-8")
    # A concurrent file reader can briefly prevent replacement on Windows.
    for attempt in range(5):
        try:
            temporary.replace(destination)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.05)


def snapshot_utc(value):
    try:
        stamp = datetime.fromisoformat(value)
    except (ValueError, TypeError):
        stamp = None
    require(stamp is not None and stamp.utcoffset() == timedelta(0), "監視時刻（UTC）")
    return stamp


def read_snapshot(directory):
    snapshot, _ = read_json(directory, SNAPSHOT)
    state = snapshot.get("status")
    interval = snapshot.get("interval")
    require(type(snapshot.get("format_version")) is int and snapshot["format_version"] == 1
            and snapshot.get("source_kind") == "artificial_test_replay" and state in STATUSES
            and type(interval) is int and 1 <= interval <= 60, "監視データ形式")
    snapshot["updated_at"] = snapshot_utc(snapshot.get("updated_at"))
    if state == "error":
        require(snapshot.get("error") in ("invalid_run", "interrupted", "write_error"), "監視エラー")
    if state in ("running", "complete"):
        bar, total = snapshot.get("bar"), snapshot.get("total_bars")
        history = snapshot.get("history")
        require(count(bar) and count(total) and 0 < bar <= total
                and (state == "complete") == (bar == total)
                and count(snapshot.get("settled_count")) and snapshot["settled_count"] <= bar
                and type(history) is list and 0 < len(history) <= bar, "再生進捗")
        snapshot_utc(snapshot.get("bar_start"))
        previous = 0
        for point in history:
            require(type(point) is dict and count(point.get("bar"))
                    and previous < point["bar"] <= bar and number(point.get("pnl")), "損益の履歴")
            previous = point["bar"]
        require(previous == bar, "損益の最終足")
    return snapshot


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True, help="New directory for monitor snapshots")
    parser.add_argument("--interval", type=int, default=2, choices=range(1, 61), metavar="1-60")
    parser.add_argument("--bars-per-update", type=int, default=4, choices=range(1, 193), metavar="1-192")
    args = parser.parse_args(argv)
    output = args.output_directory
    try:
        output.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        print(f"監視出力フォルダーを新規作成できません: {exc}", file=sys.stderr)
        return 1
    try:
        _publish(output, args.interval, status="preparing")
        run = load_dashboard_run(args.run_directory)
        for snapshot in replay_updates(run, args.bars_per_update):
            _publish(output, args.interval, **snapshot)
            if snapshot["status"] == "running":
                time.sleep(args.interval)
        return 0
    except KeyboardInterrupt:
        error, exit_code = "interrupted", 130
    except (DashboardDataError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        error, exit_code = "invalid_run", 1
    except OSError as exc:
        print(str(exc), file=sys.stderr)
        error, exit_code = "write_error", 1
    try:
        _publish(output, args.interval, status="error", error=error)
    except OSError as exc:
        print(str(exc), file=sys.stderr)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
