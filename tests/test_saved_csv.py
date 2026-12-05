import csv
from datetime import timedelta

import pytest

from project_genesis_v2.data import STEP, label_windows, make_windows, split_m15
from project_genesis_v2.saved_csv import (
    COLUMNS, inspect_saved_m15, load_saved_usdjpy_m15,
)
import project_genesis_v2.saved_csv as saved_csv


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        writer.writerows(rows)


def cells(bar, **blank):
    values = {"open": bar.open, "high": bar.high, "low": bar.low, "close": bar.close}
    values.update(blank)
    return [bar.timestamp.isoformat(), *(values[name] for name in ("open", "high", "low", "close"))]


def test_artificial_csv_reports_split_evaluation_counts(bars, tmp_path, monkeypatch):
    path = tmp_path / "usdjpy-m15.csv"
    write_csv(path, [cells(bar) for bar in bars])
    saved = load_saved_usdjpy_m15(path, price_type="bid", source="  artificial_csv_fixture  ")
    assert saved.source == "artificial_csv_fixture"
    assert (saved.instrument, saved.timeframe, saved.price_type, saved.series) == (
        "USDJPY", "M15", "bid", "USDJPY_M15_BID")
    assert [bar.timestamp for bar in saved.bars] == [bar.timestamp for bar in bars]
    assert [(bar.open, bar.high, bar.low, bar.close) for bar in saved.bars] == [
        (bar.open, bar.high, bar.low, bar.close) for bar in bars]
    assert saved.missing_fields == () and saved.absent_slots == ()
    assert all(bar.complete is True and bar.series == "USDJPY_M15_BID" for bar in saved.bars)

    calls = {"split": 0, "windows": 0, "labels": 0}
    real_split, real_windows, real_labels = split_m15, make_windows, label_windows

    def track_split(*args, **kwargs):
        calls["split"] += 1
        return real_split(*args, **kwargs)

    def track_windows(*args, **kwargs):
        calls["windows"] += 1
        return real_windows(*args, **kwargs)

    def track_labels(*args, **kwargs):
        calls["labels"] += 1
        return real_labels(*args, **kwargs)

    monkeypatch.setattr(saved_csv, "split_m15", track_split)
    monkeypatch.setattr(saved_csv, "make_windows", track_windows)
    monkeypatch.setattr(saved_csv, "label_windows", track_labels)
    report = inspect_saved_m15(saved, validation_start=bars[192].timestamp, test_start=bars[384].timestamp)
    assert calls == {"split": 1, "windows": 3, "labels": 3}
    parts = split_m15(saved.bars, validation_start=bars[192].timestamp, test_start=bars[384].timestamp)
    assert [row["partition"] for row in report["partitions"]] == ["train", "validation", "test"]
    for part, row in zip(parts, report["partitions"]):
        windows = make_windows(part)
        labels = label_windows(part, windows)
        assert row["bars"] == 192 and row["expected_m15_slots"] == 192 and row["absent_m15_slots"] == 0
        assert row["inference_windows"] == len(windows.windows) == 161
        assert row["evaluation_count"] == len(labels.samples) == 145
        assert row["input_exclusions"] == {"insufficient_history": 31}
        assert row["label_exclusions"] == {"target_outside_partition": 16}
    assert "torch" not in saved_csv.__dict__ and "fit_classifier" not in saved_csv.__dict__


def test_loader_reuses_chronology_check(bars, tmp_path, monkeypatch):
    path = tmp_path / "ordered.csv"
    write_csv(path, [cells(bar) for bar in bars[:4]])

    def boom(_bars):
        raise RuntimeError("chronology_sentinel")

    monkeypatch.setattr(saved_csv, "_check_rows", boom)
    with pytest.raises(RuntimeError, match="chronology_sentinel"):
        load_saved_usdjpy_m15(path, price_type="ask", source="artificial_csv_fixture")


def test_missing_prices_and_time_gaps_leave_evaluation(bars, tmp_path):
    kept = []
    removed = bars[423]
    for index, bar in enumerate(bars):
        if index == 423:
            continue
        if index == 50:
            kept.append(cells(bar, close=""))
        elif index == 231:
            kept.append(cells(bar, close=""))
        else:
            kept.append(cells(bar))
    path = tmp_path / "gapped.csv"
    write_csv(path, kept)
    saved = load_saved_usdjpy_m15(path, price_type="mid", source="artificial_csv_fixture")
    assert saved.series == "USDJPY_M15_MID"
    assert removed.timestamp not in {bar.timestamp for bar in saved.bars}
    assert saved.absent_slots == (removed.timestamp,)
    assert saved.missing_fields == (
        (bars[50].timestamp, ("close",)), (bars[231].timestamp, ("close",)))
    blank = next(bar for bar in saved.bars if bar.timestamp == bars[50].timestamp)
    assert blank.close is None and blank.open == bars[50].open and blank.complete is False
    report = inspect_saved_m15(saved, validation_start=bars[192].timestamp, test_start=bars[384].timestamp)
    parts = split_m15(saved.bars, validation_start=bars[192].timestamp, test_start=bars[384].timestamp)
    train, validation, test = parts
    train_windows = make_windows(train)
    validation_windows = make_windows(validation)
    validation_labels = label_windows(validation, validation_windows)
    test_windows = make_windows(test)
    test_labels = label_windows(test, test_windows)
    assert bars[50].timestamp not in {window.anchor for window in train_windows.windows}
    assert all(bars[50].timestamp not in window.timestamps for window in train_windows.windows)
    assert dict(train_windows.excluded)["invalid_or_missing_input"] == 32
    future_anchor = validation.bars[31].timestamp
    assert future_anchor in {window.anchor for window in validation_windows.windows}
    assert future_anchor not in {sample.window.anchor for sample in validation_labels.samples}
    assert dict(validation_labels.excluded)["invalid_or_missing_target_path"] > 0
    gap_anchor = bars[384+31].timestamp
    assert gap_anchor in {window.anchor for window in test_windows.windows}
    assert gap_anchor not in {sample.window.anchor for sample in test_labels.samples}
    assert removed.timestamp not in {stamp for window in test_windows.windows for stamp in window.timestamps}
    assert dict(test_labels.excluded)["future_gap"] > 0
    assert [row["evaluation_count"] for row in report["partitions"]] == [
        len(label_windows(train, train_windows).samples), len(validation_labels.samples), len(test_labels.samples)]
    assert all(row["evaluation_count"] < 145 for row in report["partitions"])
    assert report["partitions"][2]["absent_m15_slots"] == 1
    assert report["partitions"][2]["inference_windows"] == len(test_windows.windows)
    assert report["missing_fields"] == [
        {"timestamp": bars[50].timestamp.isoformat(), "fields": ["close"]},
        {"timestamp": bars[231].timestamp.isoformat(), "fields": ["close"]}]
    assert report["absent_slots"] == [removed.timestamp.isoformat()]


@pytest.mark.parametrize("kind", ["duplicate", "reversed"])
def test_duplicate_or_reversed_csv_is_not_sorted(bars, tmp_path, kind):
    rows = [cells(bar) for bar in bars[:4]]
    if kind == "duplicate":
        rows.insert(1, rows[0])
    else:
        rows[0], rows[1] = rows[1], rows[0]
    path = tmp_path / f"{kind}.csv"
    write_csv(path, rows)
    with pytest.raises(ValueError, match="duplicate_or_reversed_time"):
        load_saved_usdjpy_m15(path, price_type="bid", source="artificial_csv_fixture")


@pytest.mark.parametrize("prices", [
    {"high": 90, "low": 100, "open": 95, "close": 95},
    {"close": "nan"},
    {"close": "inf"},
    {"close": "0"},
    {"close": "-1"},
    {"open": "abc"},
    {"low": "None"},
])
def test_invalid_ohlc_csv_is_rejected(bars, tmp_path, prices):
    path = tmp_path / "invalid.csv"
    write_csv(path, [cells(bars[0], **prices)])
    with pytest.raises(ValueError, match="invalid_ohlc"):
        load_saved_usdjpy_m15(path, price_type="bid", source="artificial_csv_fixture")


@pytest.mark.parametrize("stamp", [
    "2001-02-01T00:00:00",
    "2001-02-01T00:00:00+09:00",
    "2001-02-01T00:01:00Z",
    "2001-02-01T00:00:01Z",
    "",
])
def test_non_utc_m15_timestamp_is_rejected(bars, tmp_path, stamp):
    row = cells(bars[0])
    row[0] = stamp
    path = tmp_path / "time.csv"
    write_csv(path, [row])
    with pytest.raises(ValueError, match="utc_m15_start_required"):
        load_saved_usdjpy_m15(path, price_type="bid", source="artificial_csv_fixture")


def test_zulu_timestamp_is_utc_and_not_shifted(bars, tmp_path):
    row = cells(bars[0])
    row[0] = bars[0].timestamp.strftime("%Y-%m-%dT%H:%M:%SZ")
    later = cells(bars[1])
    path = tmp_path / "zulu.csv"
    write_csv(path, [row, later])
    saved = load_saved_usdjpy_m15(path, price_type="bid", source="artificial_csv_fixture")
    assert saved.bars[0].timestamp == bars[0].timestamp
    assert saved.bars[0].timestamp.utcoffset() == timedelta(0)


def test_header_and_provenance_are_required(bars, tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("timestamp,open,high,low\n", encoding="utf-8")
    with pytest.raises(ValueError, match="csv_columns_required"):
        load_saved_usdjpy_m15(path, price_type="bid", source="artificial_csv_fixture")
    extra = tmp_path / "extra.csv"
    with extra.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([*COLUMNS, "volume"])
        writer.writerow([*cells(bars[0]), 1])
    with pytest.raises(ValueError, match="csv_columns_required"):
        load_saved_usdjpy_m15(extra, price_type="bid", source="artificial_csv_fixture")
    empty = tmp_path / "empty.csv"
    write_csv(empty, [])
    with pytest.raises(ValueError, match="nonempty_bars_required"):
        load_saved_usdjpy_m15(empty, price_type="bid", source="artificial_csv_fixture")
    with pytest.raises(ValueError, match="price_type_and_source_required"):
        load_saved_usdjpy_m15(extra, price_type="last", source="artificial_csv_fixture")
    with pytest.raises(ValueError, match="price_type_and_source_required"):
        load_saved_usdjpy_m15(extra, price_type="bid", source="  ")
    with pytest.raises(ValueError, match="csv_file_required"):
        load_saved_usdjpy_m15(tmp_path / "missing.csv", price_type="bid", source="local_file")


def test_mixed_price_types_stay_distinct(bars, tmp_path):
    path = tmp_path / "same.csv"
    write_csv(path, [cells(bar) for bar in bars[:8]])
    bid = load_saved_usdjpy_m15(path, price_type="bid", source="artificial_csv_fixture")
    ask = load_saved_usdjpy_m15(path, price_type="ask", source="artificial_csv_fixture")
    assert bid.series != ask.series
    with pytest.raises(ValueError, match="mixed_series"):
        split_m15(bid.bars[:4]+ask.bars[4:], validation_start=bars[2].timestamp,
                  test_start=bars[4].timestamp)
