import argparse
import json
import sys
from datetime import datetime

from .pipeline import run_demo


def main():
    parser = argparse.ArgumentParser(description="Artificial-only CPU GRU experiment; NEW output directory required.")
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--condition", default="baseline", choices=["baseline", "up", "down", "flat"])
    args = parser.parse_args()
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


if __name__ == "__main__":
    raise SystemExit(main())
