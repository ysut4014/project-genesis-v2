from dataclasses import replace
from datetime import datetime, timezone

import pytest

import math

from project_genesis_v2.comparison import fit_majority, momentum_class
from project_genesis_v2.data import (
    Bar, CONDITIONS, Partition, STEP, WindowBatch, artificial_m15, features, make_windows,
    label_windows, split_m15, SWITCH_BLOCK, SWITCH_REGIMES, SWITCH_SEED, SWITCH_STEP,
    switching_m15, UNSEEN_BLOCK, UNSEEN_REGIMES, UNSEEN_SEED, UNSEEN_STEP, unseen_m15,
)


def test_split_before_windowing_and_four_hour_availability(parts):
    for part in parts:
        inputs = make_windows(part)
        labels = label_windows(part, inputs)
        assert len(inputs.windows) == 192-31 == 161
        assert len(labels.samples) == 192-31-16 == 145
        assert dict(inputs.excluded) == {"insufficient_history": 31}
        assert dict(labels.excluded) == {"target_outside_partition": 16}
        assert inputs.windows[0].timestamps[0] == part.start
        assert inputs.windows[-1].anchor == part.end-STEP
        for window in inputs.windows:
            assert len(window.values) == len(window.timestamps) == 32
            assert all(part.start <= t < part.end for t in window.timestamps)
            assert window.available_at == window.anchor+STEP
        for sample in labels.samples:
            assert sample.target_start == sample.window.anchor+16*STEP
            assert sample.target_available_at-sample.window.available_at == 16*STEP
            assert part.start <= sample.target_start < part.end


def test_input_gap_is_excluded_and_recovers_without_filling(parts):
    part = parts[0]
    missing = part.bars[50].timestamp
    damaged = replace(part, bars=part.bars[:50]+part.bars[51:])
    windows = make_windows(damaged)
    assert dict(windows.excluded) == {"input_gap": 31, "insufficient_history": 31}
    assert len(windows.windows) == 129
    assert all(missing not in w.timestamps for w in windows.windows)
    assert not any(part.bars[51].timestamp <= w.anchor <= part.bars[81].timestamp for w in windows.windows)
    assert any(w.anchor == part.bars[82].timestamp for w in windows.windows)
    assert all(all(features(row) is not None for row in damaged.bars if row.timestamp in w.timestamps)
               for w in windows.windows)


@pytest.mark.parametrize("field,value", [("close", None), ("close", float("nan")),
    ("high", float("inf")), ("open", True), ("complete", False), ("complete", 1), ("low", 999.)])
def test_missing_invalid_or_unclosed_rows_are_not_zero_filled(parts, field, value):
    part = parts[0]
    row = replace(part.bars[50], **{field: value})
    damaged = replace(part, bars=part.bars[:50]+(row,)+part.bars[51:])
    assert features(row) is None
    windows = make_windows(damaged)
    assert dict(windows.excluded) == {"insufficient_history": 31, "invalid_or_missing_input": 32}
    assert not any(row.timestamp in w.timestamps for w in windows.windows)


def test_future_gap_does_not_move_label_by_row_position(parts):
    part = parts[0]
    missing = part.bars[39].timestamp  # after anchor 31, before its target at 47
    damaged = replace(part, bars=tuple(b for b in part.bars if b.timestamp != missing))
    inputs = make_windows(damaged)
    anchor = part.bars[31].timestamp
    assert anchor in {w.anchor for w in inputs.windows}
    labels = label_windows(damaged, inputs)
    assert anchor not in {s.window.anchor for s in labels.samples}
    assert dict(labels.excluded)["future_gap"] > 0


def test_zero_return_is_class_zero_and_positive_return_class_one():
    start = datetime(2002, 1, 1, tzinfo=timezone.utc)
    rows = tuple(Bar(start+i*STEP, 100., 101., 99., 100.) for i in range(64))
    part = Partition("train", start, start+64*STEP, rows)
    original = label_windows(part, make_windows(part)).samples[0]
    assert original.label == 0 and original.forward_return == 0.
    changed = replace(rows[47], high=111., close=110.)
    other = replace(part, bars=rows[:47]+(changed,)+rows[48:])
    label = label_windows(other, make_windows(other)).samples[0]
    assert label.window == original.window
    assert label.label == 1 and label.forward_return == pytest.approx(.1)


def test_nonfinite_computed_return_is_not_a_positive_label():
    start = datetime(2002, 1, 1, tzinfo=timezone.utc)
    rows = tuple(Bar(start+i*STEP, 1e-300, 2e-300, 1e-301, 1e-300) for i in range(64))
    target = replace(rows[47], open=1e300, high=2e300, low=1e299, close=1e300)
    part = Partition("train", start, start+64*STEP, rows[:47]+(target,)+rows[48:])
    labels = label_windows(part, make_windows(part))
    assert start+31*STEP not in {s.window.anchor for s in labels.samples}
    assert dict(labels.excluded)["nonfinite_return"] > 0


@pytest.mark.parametrize("kind", ["duplicate", "reversed", "series"])
def test_bad_chronology_or_mixed_series_is_not_silently_sorted(bars, kind):
    rows = list(bars)
    if kind == "duplicate":
        rows[1] = rows[0]
    elif kind == "reversed":
        rows[0], rows[1] = rows[1], rows[0]
    else:
        rows[50] = replace(rows[50], series="OTHER_SYNTHETIC_SERIES")
    with pytest.raises(ValueError):
        split_m15(rows, validation_start=bars[192].timestamp, test_start=bars[384].timestamp)


@pytest.mark.parametrize("stamp", [datetime(2001, 1, 1), datetime(2001, 1, 1, 0, 1, tzinfo=timezone.utc)])
def test_naive_or_off_grid_time_rejected(stamp):
    with pytest.raises(ValueError, match="utc_m15_start_required"):
        Bar(stamp, 100., 101., 99., 100.)


def test_baseline_wave_formula_is_unchanged():
    bars = artificial_m15()
    assert bars == artificial_m15(condition="baseline")
    for i in (0, 17, 48, 575):
        close = 150. + .4 * math.sin(2 * math.pi * i / 48) + .12 * math.cos(2 * math.pi * i / 17)
        opening = close - .045 * math.sin(2 * math.pi * i / 13)
        assert bars[i].close == close and bars[i].open == opening
        assert bars[i].high == max(opening, close)+.03
        assert bars[i].low == min(opening, close)-.03


def test_up_down_flat_share_timestamps_and_one_label_sign(bars):
    baseline_times = [bar.timestamp for bar in bars]
    base_parts = split_m15(bars, validation_start=bars[192].timestamp, test_start=bars[384].timestamp)
    baseline_anchors = [[sample.window.anchor for sample in label_windows(part, make_windows(part)).samples]
                        for part in base_parts]
    expected_label = {"up": 1, "down": 0, "flat": 0}
    for condition, label in expected_label.items():
        rows = artificial_m15(condition=condition)
        assert [bar.timestamp for bar in rows] == baseline_times
        closes = [bar.close for bar in rows]
        if condition == "up":
            assert all(b > a for a, b in zip(closes, closes[1:]))
        elif condition == "down":
            assert all(b < a for a, b in zip(closes, closes[1:]))
        else:
            assert set(closes) == {150.} and all(bar.open == bar.high == bar.low == bar.close for bar in rows)
        parts = split_m15(rows, validation_start=rows[192].timestamp, test_start=rows[384].timestamp)
        labeled = [label_windows(part, make_windows(part)) for part in parts]
        assert [[sample.window.anchor for sample in batch.samples] for batch in labeled] == baseline_anchors
        for batch in labeled:
            assert len(batch.samples) == 145
            assert {sample.label for sample in batch.samples} == {label}
            assert {momentum_class(sample.window) for sample in batch.samples} == {label}
        majority = fit_majority(parts[0])
        assert majority["tie_class"] == 0 and majority["predicted_class"] == label
        assert majority["class_counts"] == ([0, 145] if label == 1 else [145, 0])


def test_switching_schedule_is_locked_before_scoring(bars):
    assert (SWITCH_SEED, SWITCH_BLOCK, SWITCH_STEP) == (20261205, 96, .05)
    assert SWITCH_REGIMES == ("up", "down", "flat", "up", "down", "flat")
    rows = switching_m15()
    assert [bar.timestamp for bar in rows] == [bar.timestamp for bar in bars]
    assert all(features(bar) is not None and bar.close > 0 for bar in rows)
    closes = [bar.close for bar in rows]
    for index, regime in enumerate(SWITCH_REGIMES):
        segment = closes[index*SWITCH_BLOCK:(index+1)*SWITCH_BLOCK]
        deltas = [after-before for before, after in zip(segment, segment[1:])]
        if regime == "up":
            assert all(delta > 0 for delta in deltas)
        elif regime == "down":
            assert all(delta < 0 for delta in deltas)
        else:
            assert deltas and all(delta == 0. for delta in deltas)
    assert closes[96] < closes[95] and closes[192] == closes[191] and closes[288] > closes[287]


def test_unseen_series_keeps_both_test_classes_before_scoring(bars):
    assert (UNSEEN_SEED, UNSEEN_BLOCK, UNSEEN_STEP) == (20261205, 64, .05)
    assert UNSEEN_REGIMES == ("up", "down", "flat", "up", "down", "flat", "up", "down", "flat")
    rows = unseen_m15()
    assert [bar.timestamp for bar in rows] == [bar.timestamp for bar in bars]
    assert [bar.close for bar in rows] != [bar.close for bar in switching_m15()]
    closes = [bar.close for bar in rows]
    for index, regime in enumerate(UNSEEN_REGIMES):
        segment = closes[index*UNSEEN_BLOCK:(index+1)*UNSEEN_BLOCK]
        deltas = [after-before for before, after in zip(segment, segment[1:])]
        if regime == "up":
            assert all(delta > 0 for delta in deltas)
        elif regime == "down":
            assert all(delta < 0 for delta in deltas)
        else:
            assert all(delta == 0. for delta in deltas)
    parts = split_m15(rows, validation_start=rows[192].timestamp, test_start=rows[384].timestamp)
    test = parts[2]
    windows = make_windows(test)
    labels = label_windows(test, windows)
    counts = [sum(sample.label == cls for sample in labels.samples) for cls in (0, 1)]
    assert len(windows.windows) == 161 and dict(windows.excluded) == {"insufficient_history": 31}
    assert len(labels.samples) == 145 and dict(labels.excluded) == {"target_outside_partition": 16}
    assert counts == [121, 24]


def test_unknown_artificial_condition_is_rejected():
    with pytest.raises(ValueError, match="invalid_artificial_condition"):
        artificial_m15(condition="live")
    assert CONDITIONS == ("baseline", "up", "down", "flat")


def test_foreign_or_modified_window_cannot_be_used_as_training_label_basis(parts):
    train, val, _ = parts
    with pytest.raises(ValueError, match="invalid_label_input"):
        label_windows(train, make_windows(val))
    batch = make_windows(train)
    bad = replace(batch.windows[0], values=((1., 2., .5, 1.),)*32)
    with pytest.raises(ValueError, match="window_partition_mismatch"):
        label_windows(train, WindowBatch("train", (bad,), ()))
    with pytest.raises(ValueError, match="bar_outside_partition"):
        replace(train, bars=train.bars+(val.bars[0],))
