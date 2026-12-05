from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from project_genesis_v2.data import (
    STEP, Bar, Partition, artificial_m15, label_windows, make_windows, split_m15,
)
from project_genesis_v2.trading import (
    COMMISSION_PER_FILL, HOLD_BARS, QUANTITY, SLIPPAGE, SPREAD, TRADING_METHODS,
    decision_rows, settled_cost, simulate_partition, simulate_shared,
)


def series(opens):
    start = datetime(2001, 3, 1, tzinfo=timezone.utc)
    rows = tuple(Bar(start+i*STEP, open_, open_+1., open_-.5, open_+.25) for i, open_ in enumerate(opens))
    return Partition("test", rows[0].timestamp, rows[-1].timestamp+STEP, rows)


def decisions(part, indexes, classes):
    return tuple((part.bars[index].timestamp, decision) for index, decision in zip(indexes, classes))


def test_rules_are_locked_before_profit_is_used():
    assert (HOLD_BARS, QUANTITY, SPREAD, SLIPPAGE, COMMISSION_PER_FILL) == (16, 1, .02, .005, .01)
    assert settled_cost() == .05
    assert TRADING_METHODS == ("gru", "train_majority", "momentum", "no_trade")


def test_fill_uses_next_bar_open_and_not_the_signal_bar():
    part = series([80.]*20)
    signal = part.bars[0]
    entry = part.bars[1]
    changed = series([80.]+[100.]+[80.]*18)
    # Keep the signal bar's close distinct from the next open.
    result = simulate_partition(changed, ((signal.timestamp, 1),))
    trade = result["trades"][0]
    assert result["entry_fills"] == result["settled_count"] == 1
    assert trade["entry_time"] == entry.timestamp == signal.timestamp+STEP
    assert trade["entry_open"] == 100.
    assert trade["entry_open"] != signal.close
    assert trade["exit_time"] == entry.timestamp+HOLD_BARS*STEP
    assert trade["signal_anchor"] != trade["entry_time"]


def test_missing_next_bar_does_not_fill_on_a_later_bar():
    whole = series([100.]*20)
    kept = tuple(bar for index, bar in enumerate(whole.bars) if index != 1)
    part = Partition("test", whole.bars[0].timestamp, whole.end, kept)
    result = simulate_partition(part, ((whole.bars[0].timestamp, 1),))
    assert result["entry_fills"] == 0 and result["trades"] == ()
    assert whole.bars[2].timestamp not in {trade["entry_time"] for trade in result["trades"]}


def test_gap_before_exit_stays_unsettled_and_blocks_another_entry():
    whole = series([100.]*24)
    kept = tuple(bar for index, bar in enumerate(whole.bars) if index != 10)
    part = Partition("test", whole.bars[0].timestamp, whole.end, kept)
    result = simulate_partition(part, decisions(whole, (0, 18), (1, 1)))
    assert result["entry_fills"] == 1 and result["unsettled_count"] == 1
    assert result["settled_count"] == 0
    assert result["realized_pnl_before_costs"] == result["realized_pnl_after_costs"] == 0.
    assert result["trades"][0]["entry_time"] == whole.bars[1].timestamp


def test_cost_matches_hand_calculation_and_class_zero_does_not_sell():
    opens = [50.]*20
    opens[1] = 100.
    opens[17] = 110.
    part = series(opens)
    result = simulate_partition(part, decisions(part, (0, 1, 2), (1, 0, 0)))
    trade = result["trades"][0]
    gross = 110. - 100.
    net = gross - .02 - .005 - .005 - .01 - .01
    assert result["entry_fills"] == 1 and result["unsettled_count"] == 0
    assert trade["gross"] == gross == 10.
    assert trade["net"] == net == gross - settled_cost()
    assert result["realized_pnl_before_costs"] == gross
    assert result["realized_pnl_after_costs"] == net
    assert all(item["signal_class"] == 1 for item in result["trades"])


def test_second_buy_is_ignored_while_the_single_position_is_open():
    part = series([100.]*40)
    result = simulate_partition(part, decisions(part, (0, 1), (1, 1)))
    assert result["entry_fills"] == 1
    assert result["trades"][0]["signal_anchor"] == part.bars[0].timestamp


def test_shared_clock_keeps_no_trade_flat():
    part = series([100.]*20)
    samples = [{"anchor": part.bars[0].timestamp,
                "predicted_classes": {"gru": 1, "train_majority": 1, "momentum": 0}}]
    result = simulate_shared(part, samples)
    assert [item["decision_anchors"] for item in result.values()] == [(part.bars[0].timestamp,)]*4
    assert result["no_trade"]["entry_fills"] == result["momentum"]["entry_fills"] == 0
    assert result["gru"]["entry_fills"] == result["train_majority"]["entry_fills"] == 1


def grid(count, missing=(), invalid=()):
    start = datetime(2001, 4, 1, tzinfo=timezone.utc)
    rows = []
    for index in range(count):
        if index in missing:
            continue
        close = None if index in invalid else 100.25
        rows.append(Bar(start+index*STEP, 100., 101., 99., close))
    return Partition("test", start, start+count*STEP, tuple(rows))


def predictions_for(windows, predicted_class=0):
    return tuple(SimpleNamespace(anchor=window.anchor, available_at=window.available_at,
                                 predicted_class=predicted_class) for window in windows.windows)


def test_future_gap_and_missing_label_do_not_change_decision_anchors():
    part = grid(48, missing={20})
    windows = make_windows(part, 4)
    labels = label_windows(part, windows, 16)
    rows = decision_rows(part, windows, predictions_for(windows), 1)
    anchors = [row["anchor"] for row in rows]
    labeled = [sample.window.anchor for sample in labels.samples]
    start = part.start
    future_gap_anchor = start + 4*STEP
    unlabeled_tail = start + 32*STEP
    assert anchors == [window.anchor for window in windows.windows]
    assert future_gap_anchor in anchors and future_gap_anchor not in labeled
    assert unlabeled_tail in anchors and unlabeled_tail not in labeled
    assert all(part.start <= anchor < part.end for anchor in anchors)
    assert len(anchors) > len(labeled)
    changed = grid(48, missing={20})
    later = changed.bars[-1]
    replaced = Partition("test", changed.start, changed.end,
                         changed.bars[:-1] + (Bar(later.timestamp, 110., 111., 109., 110.25),))
    again = make_windows(replaced, 4)
    assert [row["anchor"] for row in decision_rows(replaced, again, predictions_for(again), 1)] == anchors


def test_future_bar_edits_keep_earlier_decision_times_and_buy_candidates(monkeypatch):
    import project_genesis_v2.comparison as comparison_module
    import project_genesis_v2.learning as learning
    import project_genesis_v2.pipeline as pipeline
    from project_genesis_v2.artifact import load_model

    def boom(*_args, **_kwargs):
        raise AssertionError("refit")

    monkeypatch.setattr(pipeline, "fit_classifier", boom)
    monkeypatch.setattr(learning.Standardizer, "fit", boom)
    monkeypatch.setattr(comparison_module, "fit_majority", boom)
    root = artificial_m15()
    part = split_m15(root, validation_start=root[192].timestamp, test_start=root[384].timestamp)[2]
    fitted = load_model(Path(__file__).resolve().parents[1]
                        / "artifacts" / "gru-condition-baseline" / "model")
    edited = part.bars[90]
    previous_close = part.bars[89].close
    cutoff = edited.timestamp

    def rows_for(partition):
        windows = make_windows(partition, fitted.hypothesis.window_size)
        return decision_rows(partition, windows, learning.predict(fitted, windows), 1)

    def earlier(rows):
        return tuple((row["anchor"], row["predicted_classes"]["gru"],
                      row["predicted_classes"]["train_majority"],
                      row["predicted_classes"]["momentum"])
                     for row in rows if row["anchor"] < cutoff)

    original = rows_for(part)
    flipped_close = previous_close * (.5 if edited.close > previous_close else 1.5)
    flipped = Bar(edited.timestamp, flipped_close, flipped_close+.03, flipped_close-.03, flipped_close,
                  series=edited.series)
    changed = Partition(part.name, part.start, part.end, tuple(
        flipped if bar.timestamp == cutoff else (
            Bar(bar.timestamp, bar.open+1., bar.high+1., bar.low+1., bar.close+1., series=bar.series)
            if bar.timestamp > cutoff else bar) for bar in part.bars))
    deleted = Partition(part.name, part.start, part.end,
                        tuple(bar for bar in part.bars if bar.timestamp != cutoff))
    truncated = Partition(part.name, part.start, part.end, part.bars[:90])
    changed_rows, deleted_rows, truncated_rows = rows_for(changed), rows_for(deleted), rows_for(truncated)
    past = earlier(original)
    assert earlier(changed_rows) == earlier(deleted_rows) == earlier(truncated_rows) == past
    assert any(item[1] == 1 or item[3] == 1 for item in past)
    assert any(item[1] == 0 or item[3] == 0 for item in past)
    held = part.bars[74].timestamp
    assert held < cutoff == held+16*STEP
    assert held in {anchor for anchor, *_ in earlier(deleted_rows)}
    labeled = {sample.window.anchor for sample in label_windows(deleted, make_windows(deleted, 32), 16).samples}
    assert held not in labeled
    assert cutoff not in {row["anchor"] for row in deleted_rows}
    at_edit = next(row for row in changed_rows if row["anchor"] == cutoff)
    was = next(row for row in original if row["anchor"] == cutoff)
    assert at_edit["predicted_classes"]["momentum"] != was["predicted_classes"]["momentum"]


def test_input_gap_removes_the_decision_and_confirmed_tail_stays():
    part = grid(16, invalid={2})
    windows = make_windows(part, 4)
    rows = decision_rows(part, windows, predictions_for(windows, 1), 0)
    anchors = {row["anchor"] for row in rows}
    blocked = {part.start + index*STEP for index in (2, 3, 4, 5)}
    assert anchors.isdisjoint(blocked)
    assert part.start + 6*STEP in anchors
    assert part.bars[-1].timestamp in anchors


def test_frozen_decisions_use_confirmed_windows_without_refit(monkeypatch):
    import project_genesis_v2.comparison as comparison_module
    import project_genesis_v2.data as data_module
    import project_genesis_v2.learning as learning
    import project_genesis_v2.pipeline as pipeline
    from project_genesis_v2.artifact import load_model

    def boom(*_args, **_kwargs):
        raise AssertionError("refit")

    monkeypatch.setattr(pipeline, "fit_classifier", boom)
    monkeypatch.setattr(learning.Standardizer, "fit", boom)
    monkeypatch.setattr(comparison_module, "fit_majority", boom)
    monkeypatch.setattr(data_module, "label_windows", boom)
    root = artificial_m15()
    parts = split_m15(root, validation_start=root[192].timestamp, test_start=root[384].timestamp)
    fitted = load_model(Path(__file__).resolve().parents[1]
                        / "artifacts" / "gru-condition-baseline" / "model")
    for part in parts:
        windows = make_windows(part, fitted.hypothesis.window_size)
        predictions = learning.predict(fitted, windows)
        rows = decision_rows(part, windows, predictions, 1)
        simulated = simulate_shared(part, rows)
        assert [simulated[name]["decision_count"] for name in TRADING_METHODS] == [161, 161, 161, 161]
        assert [row["anchor"] for row in rows] == [window.anchor for window in windows.windows]
        assert all(part.start <= row["anchor"] < part.end for row in rows)
        assert simulated["no_trade"]["entry_fills"] == 0
        for name in TRADING_METHODS:
            for trade in simulated[name]["trades"]:
                assert trade["entry_time"] == trade["signal_anchor"]+STEP


def test_unseen_switch_series_share_the_confirmed_clock(monkeypatch):
    import project_genesis_v2.comparison as comparison_module
    import project_genesis_v2.data as data_module
    import project_genesis_v2.learning as learning
    from project_genesis_v2.artifact import load_model
    from project_genesis_v2.data import switching_m15, unseen_m15

    def boom(*_args, **_kwargs):
        raise AssertionError("refit")

    monkeypatch.setattr(learning.Standardizer, "fit", boom)
    monkeypatch.setattr(comparison_module, "fit_majority", boom)
    monkeypatch.setattr(data_module, "label_windows", boom)
    fitted = load_model(Path(__file__).resolve().parents[1]
                        / "artifacts" / "gru-condition-baseline" / "model")
    for bars in (switching_m15(), unseen_m15()):
        parts = split_m15(bars, validation_start=bars[192].timestamp, test_start=bars[384].timestamp)
        for part in parts:
            windows = make_windows(part, fitted.hypothesis.window_size)
            rows = decision_rows(part, windows, learning.predict(fitted, windows), 1)
            simulated = simulate_shared(part, rows)
            assert [simulated[name]["decision_count"] for name in TRADING_METHODS] == [161]*4
            assert simulated["no_trade"]["realized_pnl_after_costs"] == 0
            diff = (simulated["gru"]["realized_pnl_after_costs"]
                    - simulated["momentum"]["realized_pnl_after_costs"])
            assert diff == (sum(trade["net"] for trade in simulated["gru"]["trades"] if trade["settled"])
                            - sum(trade["net"] for trade in simulated["momentum"]["trades"] if trade["settled"]))


def test_frozen_baseline_uses_one_clock_without_refit(monkeypatch):
    import project_genesis_v2.comparison as comparison_module
    import project_genesis_v2.learning as learning
    import project_genesis_v2.pipeline as pipeline
    from project_genesis_v2.artifact import load_model
    from project_genesis_v2.pipeline import evaluate_frozen

    def boom(*_args, **_kwargs):
        raise AssertionError("refit")

    monkeypatch.setattr(pipeline, "fit_classifier", boom)
    monkeypatch.setattr(learning.Standardizer, "fit", boom)
    monkeypatch.setattr(comparison_module, "fit_majority", boom)
    root = artificial_m15()
    parts = split_m15(root, validation_start=root[192].timestamp, test_start=root[384].timestamp)
    fitted = load_model(Path(__file__).resolve().parents[1]
                        / "artifacts" / "gru-condition-baseline" / "model")
    frozen = {"fit_partition": "train", "class_counts": [71, 74], "labeled_count": 145,
              "predicted_class": 1, "tie_class": 0}
    scored = evaluate_frozen(fitted, frozen, root)
    assert scored["threshold"] == .5 and scored["majority_predicted_class"] == 1
    for part, block in zip(parts, scored["partitions"]):
        simulated = simulate_shared(part, block["comparison"]["samples"])
        assert [simulated[name]["decision_count"] for name in TRADING_METHODS] == [145, 145, 145, 145]
        assert simulated["no_trade"]["entry_fills"] == simulated["no_trade"]["unsettled_count"] == 0
        assert simulated["no_trade"]["realized_pnl_before_costs"] == 0
        assert simulated["no_trade"]["realized_pnl_after_costs"] == 0
        for name in TRADING_METHODS:
            summary = simulated[name]
            assert summary["entry_fills"] == summary["settled_count"] + summary["unsettled_count"]
            for trade in summary["trades"]:
                assert trade["entry_time"] == trade["signal_anchor"]+STEP
                assert trade["entry_time"] != trade["signal_anchor"]
            settled = [trade for trade in summary["trades"] if trade["settled"]]
            assert summary["realized_pnl_before_costs"] == sum(trade["gross"] for trade in settled)
            assert summary["realized_pnl_after_costs"] == sum(trade["net"] for trade in settled)
            assert all(trade["net"] == trade["gross"]-settled_cost() for trade in settled)
