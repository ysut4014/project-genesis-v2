"""Offline P&L for one inspected USD/JPY M15 CSV. No download, GRU fit, or orders."""
import hashlib

from .comparison import fit_majority, momentum_class
from .data import make_windows, split_m15
from .saved_csv import _require_price_and_source, _saved_from_csv_bytes, _utc_m15, matched_inspection
from .trading import (
    COMMISSION_PER_FILL, HOLD_BARS, QUANTITY, SLIPPAGE, SPREAD, settled_cost, simulate_partition,
)

WINDOW_SIZE = 32
LABEL_HORIZON = 16
METHODS = ("train_majority", "momentum", "no_trade")
SUMMARY_FIELDS = ("decision_count", "entry_fills", "realized_pnl_after_costs", "unsettled_count")
INSPECTION_FIELDS = ("price_type", "source", "validation_start", "test_start")


def evaluate_saved_csv(csv_path, report_path):
    """Compare train majority, one-bar momentum, and no-trade on one inspected CSV.

    The CSV is read once. Those bytes are parsed only after they match ``csv_sha256``.
    Price type and the validation and test starts come from the inspection JSON.
    Majority is fit on labeled windows in the training partition only. Every method
    uses the same 32-bar decision times, ``simulate_partition``, and the costs below.
    """
    raw, report = matched_inspection(csv_path, report_path)
    price_type, source, validation_start, test_start = _inspection_bounds(report)
    _require_price_and_source(price_type, source)
    saved = _saved_from_csv_bytes(raw, price_type=price_type, source=source)
    partitions = split_m15(saved.bars, validation_start=validation_start, test_start=test_start)
    majority = fit_majority(partitions[0], window_size=WINDOW_SIZE, horizon=LABEL_HORIZON)
    blocks = [_partition_block(part, majority) for part in partitions]
    return {
        "csv_sha256": hashlib.sha256(raw).hexdigest(),
        "price_type": saved.price_type,
        "source": saved.source,
        "validation_start": validation_start.isoformat(),
        "test_start": test_start.isoformat(),
        "costs": _cost_conditions(),
        "majority": {key: majority[key] for key in (
            "fit_partition", "class_counts", "labeled_count", "predicted_class", "tie_class")},
        "methods": list(METHODS),
        "partitions": blocks,
    }


def _inspection_bounds(report):
    missing = [key for key in INSPECTION_FIELDS if key not in report]
    if missing:
        raise ValueError(f"{missing[0]}_unrecorded")
    validation_start = _utc_m15(report["validation_start"])
    test_start = _utc_m15(report["test_start"])
    return report["price_type"], report["source"], validation_start, test_start


def _cost_conditions():
    return {
        "quantity": QUANTITY,
        "spread": SPREAD,
        "slippage": SLIPPAGE,
        "commission_per_fill": COMMISSION_PER_FILL,
        "hold_bars": HOLD_BARS,
        "round_trip_cost": settled_cost(),
    }


def _partition_block(part, majority):
    windows = make_windows(part, WINDOW_SIZE)
    anchors = tuple(window.anchor for window in windows.windows)
    decisions = {
        "train_majority": tuple((anchor, majority["predicted_class"]) for anchor in anchors),
        "momentum": tuple((window.anchor, momentum_class(window)) for window in windows.windows),
        "no_trade": tuple((anchor, 0) for anchor in anchors),
    }
    simulated = {name: simulate_partition(part, rows) for name, rows in decisions.items()}
    if any(item["decision_anchors"] != anchors for item in simulated.values()):
        raise ValueError("decision_cohort_mismatch")
    return {"partition": part.name, "methods": {
        name: {key: simulated[name][key] for key in SUMMARY_FIELDS} for name in METHODS}}
