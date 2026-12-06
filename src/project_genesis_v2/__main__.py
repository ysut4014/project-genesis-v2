import argparse
import json
import sys
from datetime import datetime

from .saved_csv import _utc_m15, inspect_saved_csv_file

INSPECT_COMMAND = "inspect-saved-csv"


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if args[:1] == [INSPECT_COMMAND]:
        return _inspect_saved_csv(args[1:])
    return _run_demo(args)


def _run_demo(argv):
    from .pipeline import run_demo

    parser = argparse.ArgumentParser(
        description="Artificial-only CPU GRU experiment; NEW output directory required.",
        epilog="Saved CSV inspection: python -m project_genesis_v2 inspect-saved-csv --help",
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


if __name__ == "__main__":
    raise SystemExit(main())
