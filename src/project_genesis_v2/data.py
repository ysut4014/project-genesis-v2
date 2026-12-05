"""Artificial M15 rows, chronological partitions and causal windows.

No repair, imputation, sorting or cross-partition context borrowing is done.
"""
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math

STEP = timedelta(minutes=15)
FEATURES = ("open", "high", "low", "close")
SERIES = "GENESIS_SYNTHETIC_M15"


def check_time(value):
    if (not isinstance(value, datetime) or value.utcoffset() != timedelta(0)
            or value.minute % 15 or value.second or value.microsecond):
        raise ValueError("utc_m15_start_required")


@dataclass(frozen=True)
class Bar:
    timestamp: datetime
    open: float | None
    high: float | None
    low: float | None
    close: float | None
    series: str = SERIES
    complete: bool = True

    def __post_init__(self):
        check_time(self.timestamp)
        if type(self.series) is not str or not self.series:
            raise ValueError("series_required")


def features(bar):
    values = (bar.open, bar.high, bar.low, bar.close)
    if (bar.complete is not True or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0
                                       for x in values)):
        return None
    o, h, l, c = values
    if not l <= min(o, c) <= max(o, c) <= h:
        return None
    return tuple(float(x) for x in values)


@dataclass(frozen=True)
class Partition:
    name: str
    start: datetime
    end: datetime
    bars: tuple[Bar, ...]

    def __post_init__(self):
        check_time(self.start)
        check_time(self.end)
        if self.name not in ("train", "validation", "test") or self.start >= self.end:
            raise ValueError("invalid_partition")
        _check_rows(self.bars)
        if any(not self.start <= b.timestamp < self.end for b in self.bars):
            raise ValueError("bar_outside_partition")


def _check_rows(bars):
    if not bars or any(type(b) is not Bar for b in bars):
        raise ValueError("nonempty_bars_required")
    if len({b.series for b in bars}) != 1:
        raise ValueError("mixed_series")
    if any(a.timestamp >= b.timestamp for a, b in zip(bars, bars[1:])):
        raise ValueError("duplicate_or_reversed_time")


def split_m15(bars, *, validation_start, test_start):
    """Split first; downstream builders receive one partition, never all rows."""
    bars = tuple(bars)
    _check_rows(bars)
    check_time(validation_start)
    check_time(test_start)
    start, end = bars[0].timestamp, bars[-1].timestamp + STEP
    if not start < validation_start < test_start < end:
        raise ValueError("invalid_split_boundaries")
    edges = (start, validation_start, test_start, end)
    return tuple(Partition(name, a, b, tuple(row for row in bars if a <= row.timestamp < b))
                 for name, a, b in zip(("train", "validation", "test"), edges, edges[1:]))


@dataclass(frozen=True)
class Window:
    series: str
    timestamps: tuple[datetime, ...]
    values: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        if not self.series or not self.timestamps or len(self.timestamps) != len(self.values):
            raise ValueError("invalid_window_identity")
        for stamp in self.timestamps:
            check_time(stamp)
        if any(b-a != STEP for a, b in zip(self.timestamps, self.timestamps[1:])):
            raise ValueError("noncontiguous_window")

    @property
    def anchor(self):
        return self.timestamps[-1]

    @property
    def available_at(self):
        # Artificial assumption: a closed bar is available at start + 15 min.
        return self.anchor + STEP


@dataclass(frozen=True)
class WindowBatch:
    partition: str
    windows: tuple[Window, ...]
    excluded: tuple[tuple[str, int], ...]
    feature_names: tuple[str, ...] = FEATURES


def make_windows(partition, size=32):
    if type(partition) is not Partition or type(size) is not int or size < 1:
        raise ValueError("invalid_window_input")
    result, excluded = [], Counter()
    for index, bar in enumerate(partition.bars):
        if index < size - 1:
            excluded["insufficient_history"] += 1
            continue
        rows = partition.bars[index-size+1:index+1]
        if any(b.timestamp-a.timestamp != STEP for a, b in zip(rows, rows[1:])):
            excluded["input_gap"] += 1
            continue
        values = tuple(features(row) for row in rows)
        if any(value is None for value in values):
            excluded["invalid_or_missing_input"] += 1
            continue
        result.append(Window(bar.series, tuple(r.timestamp for r in rows), values))
    return WindowBatch(partition.name, tuple(result), tuple(sorted(excluded.items())))


@dataclass(frozen=True)
class LabeledWindow:
    window: Window
    target_start: datetime
    target_available_at: datetime
    forward_return: float
    label: int


@dataclass(frozen=True)
class LabelBatch:
    samples: tuple[LabeledWindow, ...]
    excluded: tuple[tuple[str, int], ...]


def label_windows(partition, batch, horizon=16):
    """16 M15 close-to-close intervals = four hours after prediction availability."""
    if type(horizon) is not int or horizon < 1 or batch.partition != partition.name:
        raise ValueError("invalid_label_input")
    lookup = {bar.timestamp: bar for bar in partition.bars}
    result, excluded = [], Counter()
    for window in batch.windows:
        current = lookup.get(window.anchor)
        original = tuple(lookup.get(t) for t in window.timestamps)
        if (current is None or window.series != current.series
                or any(t < partition.start or t >= partition.end for t in window.timestamps)
                or any(row is None for row in original)
                or tuple(features(row) for row in original) != window.values):
            raise ValueError("window_partition_mismatch")
        target = window.anchor + horizon * STEP
        if target >= partition.end:
            excluded["target_outside_partition"] += 1
            continue
        future = tuple(lookup.get(window.anchor + step * STEP) for step in range(1, horizon+1))
        if any(row is None for row in future):
            excluded["future_gap"] += 1
            continue
        if features(current) is None or any(features(row) is None for row in future):
            excluded["invalid_or_missing_target_path"] += 1
            continue
        value = future[-1].close / current.close - 1.
        if not math.isfinite(value):
            excluded["nonfinite_return"] += 1
            continue
        result.append(LabeledWindow(window, target, target + STEP, value, int(value > 0)))
    return LabelBatch(tuple(result), tuple(sorted(excluded.items())))


CONDITIONS = ("baseline", "up", "down", "flat")


def artificial_m15(count=576, *, condition="baseline"):
    """Independent deterministic prices; arbitrary artificial units only.

    ``baseline`` is the original bounded wave. ``up``, ``down`` and ``flat``
    keep the same UTC grid and only change the price path. They do not alter
    labels, thresholds or training.
    """
    if type(count) is not int or count < 1:
        raise ValueError("invalid_artificial_count")
    if condition not in CONDITIONS:
        raise ValueError("invalid_artificial_condition")
    start = datetime(2001, 2, 1, tzinfo=timezone.utc)
    result = []
    for i in range(count):
        if condition == "baseline":
            close = 150. + .4 * math.sin(2 * math.pi * i / 48) + .12 * math.cos(2 * math.pi * i / 17)
            opening = close - .045 * math.sin(2 * math.pi * i / 13)
            high, low = max(opening, close)+.03, min(opening, close)-.03
        elif condition == "up":
            close = 100. + .05 * i
            opening = close - .02
            high, low = max(opening, close)+.03, min(opening, close)-.03
        elif condition == "down":
            close = 160. - .05 * i
            opening = close + .02
            high, low = max(opening, close)+.03, min(opening, close)-.03
        else:
            opening = high = low = close = 150.
        result.append(Bar(start+i*STEP, opening, high, low, close))
    return tuple(result)


# Locked before scoring the switching series. The seed is recorded and is not
# used to draw regimes, prices, or the classification threshold.
SWITCH_SEED = 20261205
SWITCH_ORIGIN = 150.
SWITCH_STEP = .05
SWITCH_BLOCK = 96
SWITCH_REGIMES = ("up", "down", "flat", "up", "down", "flat")


def switching_m15(count=576):
    """One continuous artificial path that changes slope by a fixed schedule.

    Blocks of 96 bars repeat up, down, then flat. Prices stay on the baseline
    UTC grid. This does not refit a model or choose the schedule from accuracy.
    """
    if (type(count) is not int or count != len(SWITCH_REGIMES) * SWITCH_BLOCK
            or SWITCH_SEED != 20261205 or not (SWITCH_STEP > 0 and SWITCH_ORIGIN > 0)):
        raise ValueError("invalid_switch_schedule")
    start = datetime(2001, 2, 1, tzinfo=timezone.utc)
    level = SWITCH_ORIGIN
    result = []
    for i in range(count):
        regime = SWITCH_REGIMES[i // SWITCH_BLOCK]
        if regime == "up":
            level += SWITCH_STEP
        elif regime == "down":
            level -= SWITCH_STEP
        close = level
        if regime == "up":
            opening = close - .02
            high, low = max(opening, close)+.03, min(opening, close)-.03
        elif regime == "down":
            opening = close + .02
            high, low = max(opening, close)+.03, min(opening, close)-.03
        else:
            opening = high = low = close
        result.append(Bar(start+i*STEP, opening, high, low, close))
    return tuple(result)


# Locked before scoring this unseen series. The seed is recorded and is not
# used to draw regimes, prices, or the classification threshold.
UNSEEN_SEED = 20261205
UNSEEN_ORIGIN = 150.
UNSEEN_STEP = .05
UNSEEN_BLOCK = 64
UNSEEN_REGIMES = ("up", "down", "flat", "up", "down", "flat", "up", "down", "flat")


def unseen_m15(count=576):
    """A second fixed path, distinct from ``switching_m15``.

    Nine 64-bar blocks cycle up, down, flat. The test partition therefore
    contains all three slopes. The schedule was chosen so that labeled test
    rows can keep both classes; it was not chosen from model accuracy.
    """
    if (type(count) is not int or count != len(UNSEEN_REGIMES) * UNSEEN_BLOCK
            or UNSEEN_SEED != 20261205 or not (UNSEEN_STEP > 0 and UNSEEN_ORIGIN > 0)):
        raise ValueError("invalid_unseen_schedule")
    start = datetime(2001, 2, 1, tzinfo=timezone.utc)
    level = UNSEEN_ORIGIN
    result = []
    for i in range(count):
        regime = UNSEEN_REGIMES[i // UNSEEN_BLOCK]
        if regime == "up":
            level += UNSEEN_STEP
        elif regime == "down":
            level -= UNSEEN_STEP
        close = level
        if regime == "up":
            opening = close - .02
            high, low = max(opening, close)+.03, min(opening, close)-.03
        elif regime == "down":
            opening = close + .02
            high, low = max(opening, close)+.03, min(opening, close)-.03
        else:
            opening = high = low = close
        result.append(Bar(start+i*STEP, opening, high, low, close))
    return tuple(result)
