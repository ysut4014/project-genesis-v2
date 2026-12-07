import argparse
import json
import sys
from datetime import datetime

from .saved_csv import _utc_m15, inspect_saved_csv_file, verify_saved_csv_fingerprint

INSPECT_COMMAND = "inspect-saved-csv"
VERIFY_COMMAND = "verify-saved-csv"
BACKTEST_COMMAND = "backtest-saved-csv"
MT5_INSPECT_COMMAND = "inspect-mt5-demo"


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if args[:1] == [INSPECT_COMMAND]:
        return _inspect_saved_csv(args[1:])
    if args[:1] == [VERIFY_COMMAND]:
        return _verify_saved_csv(args[1:])
    if args[:1] == [BACKTEST_COMMAND]:
        return _backtest_saved_csv(args[1:])
    if args[:1] == [MT5_INSPECT_COMMAND]:
        from .mt5_readonly import main as inspect_mt5
        return inspect_mt5(args[1:])
    return _run_demo(args)


def _run_demo(argv):
    from .pipeline import run_demo

    parser = argparse.ArgumentParser(
        description="Artificial-only CPU GRU experiment; NEW output directory required.",
        epilog="Saved CSV: python -m project_genesis_v2 inspect-saved-csv --help; "
               "python -m project_genesis_v2 verify-saved-csv --help; "
               "python -m project_genesis_v2 backtest-saved-csv --help; "
               "MT5 demo: python -m project_genesis_v2 inspect-mt5-demo --help",
    )
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--condition", default="baseline", choices=["baseline", "up", "down", "flat"])
    args = parser.parse_args(argv)
    try:
        report = run_demo(args.output_directory, condition=args.condition)
    except KeyboardInterrupt:
        print(json.dumps({"error": "interrupted"}), file=sys.stderr)
        return 130
    except Exception as exc:
        print(json.dumps({"error_type": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps(report, default=lambda x: x.isoformat() if isinstance(x, datetime) else str(x), allow_nan=False))
    return 0


def _inspect_saved_csv(argv):
    parser = argparse.ArgumentParser(
        prog=f"project_genesis_v2 {INSPECT_COMMAND}",
        description="Offline quality check of one saved USD/JPY M15 CSV. No download, fit, profit, or orders.",
    )
    parser.add_argument("--csv", required=True)
    parser.add_argument("--price-type", required=True, choices=["bid", "ask", "mid"])
    parser.add_argument("--source", required=True)
    parser.add_argument("--validation-start", required=True)
    parser.add_argument("--test-start", required=True)
    args = parser.parse_args(argv)
    try:
        validation_start = _utc_m15(args.validation_start)
        test_start = _utc_m15(args.test_start)
        report = inspect_saved_csv_file(
            args.csv, price_type=args.price_type, source=args.source,
            validation_start=validation_start, test_start=test_start)
    except KeyboardInterrupt:
        print(json.dumps({"error": "interrupted"}), file=sys.stderr)
        return 130
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps(report, allow_nan=False))
    return 0


def _verify_saved_csv(argv):
    parser = argparse.ArgumentParser(
        prog=f"project_genesis_v2 {VERIFY_COMMAND}",
        description="Compare a saved CSV's raw bytes with csv_sha256 in an inspection JSON. "
                    "Does not parse the CSV, download, fit, calculate profit, or place orders.",
    )
    parser.add_argument("--csv", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args(argv)
    try:
        digest = verify_saved_csv_fingerprint(args.csv, args.report)
    except KeyboardInterrupt:
        print(json.dumps({"error": "interrupted"}), file=sys.stderr)
        return 130
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps({"csv_sha256": digest}, allow_nan=False))
    return 0


def _backtest_saved_csv(argv):
    from .saved_csv_backtest import evaluate_saved_csv

    parser = argparse.ArgumentParser(
        prog=f"project_genesis_v2 {BACKTEST_COMMAND}",
        description="Offline P&L of one inspected USD/JPY M15 CSV after its bytes match csv_sha256. "
                    "Compares train majority, one-bar momentum, and no-trade. "
                    "No download, GRU fit, or orders.",
    )
    parser.add_argument("--csv", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args(argv)
    try:
        report = evaluate_saved_csv(args.csv, args.report)
    except KeyboardInterrupt:
        print(json.dumps({"error": "interrupted"}), file=sys.stderr)
        return 130
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps(report, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
