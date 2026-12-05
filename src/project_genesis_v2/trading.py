"""Offline long-only simulation on artificial bars. No orders and no refitting.

The constants below are the trading rules. They are not selected from profit.
"""
from .comparison import momentum_class
from .data import STEP, Partition, features

HOLD_BARS = 16
QUANTITY = 1
SPREAD = .02
SLIPPAGE = .005
COMMISSION_PER_FILL = .01
TRADING_METHODS = ("gru", "train_majority", "momentum", "no_trade")


def settled_cost():
    """Round-trip cost in artificial price units: spread plus two slippages and commissions."""
    return SPREAD + 2 * SLIPPAGE + 2 * COMMISSION_PER_FILL


def _pnl(entry_open, exit_open):
    gross = (exit_open - entry_open) * QUANTITY
    return gross, gross - settled_cost()


def _entry_bar(lookup, anchor):
    bar = lookup.get(anchor + STEP)
    if bar is None or features(bar) is None:
        return None
    return bar


def _exit_bar(lookup, entry_time):
    exit_time = entry_time + HOLD_BARS * STEP
    stamp = entry_time
    while stamp <= exit_time:
        if lookup.get(stamp) is None:
            return None
        stamp += STEP
    bar = lookup[exit_time]
    if features(bar) is None:
        return None
    return bar


def simulate_partition(partition, decisions):
    """Buy at most one position. Class 0 never sells and never opens a short.

    A class-1 decision can fill only at the open of the next contiguous bar.
    Settlement is that entry bar's start plus 16 M15 bars, at that bar's open.
    A missing timestamp or an invalid exit bar leaves the position unsettled.
    """
    if type(partition) is not Partition:
        raise ValueError("partition_required")
    parsed = []
    for item in decisions:
        if type(item) is not tuple or len(item) != 2:
            raise ValueError("decision_pair_required")
        anchor, decision = item
        if type(decision) is not int or decision not in (0, 1):
            raise ValueError("binary_decision_required")
        parsed.append((anchor, decision))
    if any(left[0] >= right[0] for left, right in zip(parsed, parsed[1:])):
        raise ValueError("decision_time_order_required")
    lookup = {bar.timestamp: bar for bar in partition.bars}
    if any(anchor not in lookup or features(lookup[anchor]) is None for anchor, _ in parsed):
        raise ValueError("decision_outside_partition")
    trades, open_trade = [], None

    def settle(trade):
        if trade.get("blocked"):
            trades.append(_unsettled(trade))
            return None
        bar = _exit_bar(lookup, trade["entry_time"])
        if bar is None:
            trades.append(_unsettled(trade))
            return None
        gross, net = _pnl(trade["entry_open"], bar.open)
        trades.append({**trade, "exit_time": bar.timestamp, "exit_open": bar.open,
                       "settled": True, "gross": gross, "net": net})
        return None

    for anchor, decision in parsed:
        entry_time = anchor + STEP
        if open_trade is not None:
            planned = open_trade["entry_time"] + HOLD_BARS * STEP
            if planned <= entry_time and not open_trade.get("blocked"):
                if _exit_bar(lookup, open_trade["entry_time"]) is None:
                    open_trade["blocked"] = True
                else:
                    open_trade = settle(open_trade)
        if open_trade is not None or decision != 1:
            continue
        bar = _entry_bar(lookup, anchor)
        if bar is None:
            continue
        open_trade = {"signal_anchor": anchor, "signal_class": decision,
                      "entry_time": bar.timestamp, "entry_open": bar.open}
    if open_trade is not None:
        settle(open_trade)
    settled = [trade for trade in trades if trade["settled"]]
    return {"decision_count": len(parsed),
            "decision_anchors": tuple(anchor for anchor, _ in parsed),
            "entry_fills": len(trades),
            "unsettled_count": sum(not trade["settled"] for trade in trades),
            "settled_count": len(settled),
            "realized_pnl_before_costs": sum(trade["gross"] for trade in settled),
            "realized_pnl_after_costs": sum(trade["net"] for trade in settled),
            "trades": tuple(trades)}


def _unsettled(trade):
    return {key: trade[key] for key in ("signal_anchor", "signal_class", "entry_time", "entry_open")} | {
        "exit_time": None, "exit_open": None, "settled": False, "gross": None, "net": None}


def decision_rows(partition, windows, predictions, majority_class):
    """One row per confirmed input window inside the partition.

    The partition end is the cutoff fixed by the split. A missing label, or a
    missing or invalid price after the anchor, does not add or remove a row.
    """
    if type(partition) is not Partition or getattr(windows, "partition", None) != partition.name:
        raise ValueError("decision_partition_required")
    if type(majority_class) is not int or majority_class not in (0, 1):
        raise ValueError("binary_majority_required")
    by_anchor = {item.anchor: item for item in predictions}
    if len(by_anchor) != len(tuple(predictions)):
        raise ValueError("duplicate_prediction")
    if {window.anchor for window in windows.windows} != set(by_anchor):
        raise ValueError("decision_prediction_mismatch")
    rows = []
    for window in windows.windows:
        anchor = window.anchor
        if not partition.start <= anchor < partition.end:
            raise ValueError("decision_outside_cutoff")
        prediction = by_anchor[anchor]
        if (prediction.available_at != window.available_at
                or type(prediction.predicted_class) is not int
                or prediction.predicted_class not in (0, 1)):
            raise ValueError("decision_prediction_mismatch")
        rows.append({"anchor": anchor, "available_at": window.available_at,
                     "predicted_classes": {"gru": prediction.predicted_class,
                                           "train_majority": majority_class,
                                           "momentum": momentum_class(window)}})
    return tuple(rows)


def simulate_shared(partition, samples):
    """Four methods, one decision clock. ``no_trade`` is class 0 at every anchor."""
    samples = tuple(samples)
    anchors = []
    columns = {name: [] for name in TRADING_METHODS if name != "no_trade"}
    for sample in samples:
        anchor = sample["anchor"]
        classes = sample["predicted_classes"]
        if any(name not in classes for name in columns):
            raise ValueError("shared_decision_classes_required")
        anchors.append(anchor)
        for name in columns:
            columns[name].append((anchor, classes[name]))
    result = {name: simulate_partition(partition, decisions) for name, decisions in columns.items()}
    result["no_trade"] = simulate_partition(partition, tuple((anchor, 0) for anchor in anchors))
    expected = tuple(anchors)
    if any(item["decision_anchors"] != expected for item in result.values()):
        raise ValueError("decision_cohort_mismatch")
    return result
