"""Offline reader for a saved USD/JPY M15 CSV.

This does not download, sort, impute, or fit a model. Window and label
exclusions are the existing partition checks.
"""
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re

from .data import (
    FEATURES, STEP, Bar, _check_rows, check_time, features, label_windows, make_windows, split_m15,
)

INSTRUMENT = "USDJPY"
TIMEFRAME = "M15"
PRICE_TYPES = ("bid", "ask", "mid")
COLUMNS = ("timestamp", "open", "high", "low", "close")


def _absent_slots(bars):
    absent = []
    for left, right in zip(bars, bars[1:]):
        cursor = left.timestamp + STEP
        while cursor < right.timestamp:
            absent.append(cursor)
            cursor += STEP
    return tuple(absent)


@dataclass(frozen=True)
class SavedM15:
    instrument: str
    timeframe: str
    price_type: str
    source: str
    bars: tuple[Bar, ...]
    missing_fields: tuple[tuple[datetime, tuple[str, ...]], ...]
    absent_slots: tuple[datetime, ...]

    def __post_init__(self):
        if (self.instrument != INSTRUMENT or self.timeframe != TIMEFRAME
                or self.price_type not in PRICE_TYPES or type(self.source) is not str
                or not self.source.strip()):
            raise ValueError("price_type_and_source_required")
        _check_rows(self.bars)
        series = f"{INSTRUMENT}_{TIMEFRAME}_{self.price_type.upper()}"
        if any(bar.series != series for bar in self.bars):
            raise ValueError("series_source_mismatch")
        if any(bar.complete is True and features(bar) is None for bar in self.bars):
            raise ValueError("invalid_ohlc")
        expected_missing = tuple(
            (bar.timestamp, tuple(name for name in FEATURES if getattr(bar, name) is None))
            for bar in self.bars if any(getattr(bar, name) is None for name in FEATURES))
        complete = all(bar.complete is (not any(getattr(bar, name) is None for name in FEATURES))
                       for bar in self.bars)
        if self.missing_fields != expected_missing or not complete:
            raise ValueError("missing_record_mismatch")
        if self.absent_slots != _absent_slots(self.bars):
            raise ValueError("absent_record_mismatch")

    @property
    def series(self):
        return f"{self.instrument}_{self.timeframe}_{self.price_type.upper()}"


def _require_price_and_source(price_type, source):
    if type(price_type) is not str or price_type not in PRICE_TYPES:
        raise ValueError("price_type_and_source_required")
    if type(source) is not str or not source.strip():
        raise ValueError("price_type_and_source_required")


def _read_csv_bytes(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError("csv_file_required")
    return path.read_bytes()


def load_saved_usdjpy_m15(path, *, price_type, source):
    """Read one local CSV. ``source`` is stored and is not contacted."""
    _require_price_and_source(price_type, source)
    return _saved_from_csv_bytes(_read_csv_bytes(path), price_type=price_type, source=source)


def _saved_from_csv_bytes(raw, *, price_type, source):
    series = f"{INSTRUMENT}_{TIMEFRAME}_{price_type.upper()}"
    try:
        with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, restkey="_extra")
            if reader.fieldnames != list(COLUMNS):
                raise ValueError("csv_columns_required")
            bars, missing = [], []
            for row in reader:
                if row.get("_extra"):
                    raise ValueError("csv_columns_required")
                cells = [row.get(name) for name in COLUMNS]
                if all(cell is None or not str(cell).strip() for cell in cells):
                    continue
                stamp = _utc_m15(row.get("timestamp"))
                parsed = tuple(_price(row.get(name)) for name in FEATURES)
                empty = tuple(name for name, value in zip(FEATURES, parsed) if value is None)
                bar = Bar(stamp, *parsed, series=series, complete=not empty)
                if not empty and features(bar) is None:
                    raise ValueError("invalid_ohlc")
                if empty:
                    missing.append((stamp, empty))
                bars.append(bar)
            rows = tuple(bars)
            _check_rows(rows)
            return SavedM15(INSTRUMENT, TIMEFRAME, price_type, source.strip(), rows, tuple(missing),
                            _absent_slots(rows))
    except UnicodeDecodeError:
        raise ValueError("csv_utf8_required") from None


def _utc_m15(text):
    if type(text) is not str or not text.strip():
        raise ValueError("utc_m15_start_required")
    raw = text.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        stamp = datetime.fromisoformat(raw)
    except ValueError:
        raise ValueError("utc_m15_start_required") from None
    if stamp.utcoffset() != timedelta(0):
        raise ValueError("utc_m15_start_required")
    stamp = stamp.astimezone(timezone.utc)
    check_time(stamp)
    return stamp


def _price(cell):
    if cell is None:
        return None
    if type(cell) is not str:
        raise ValueError("invalid_ohlc")
    text = cell.strip()
    if text == "":
        return None
    try:
        value = float(text)
    except ValueError:
        raise ValueError("invalid_ohlc") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError("invalid_ohlc")
    return value


def inspect_saved_m15(saved, *, validation_start, test_start):
    """Split, then count windows and labeled rows. No model and no threshold."""
    if type(saved) is not SavedM15:
        raise ValueError("saved_m15_required")
    partitions = []
    for part in split_m15(saved.bars, validation_start=validation_start, test_start=test_start):
        windows = make_windows(part)
        labels = label_windows(part, windows)
        expected = int((part.end-part.start)/STEP)
        partitions.append({
            "partition": part.name, "bars": len(part.bars), "expected_m15_slots": expected,
            "absent_m15_slots": expected-len(part.bars), "inference_windows": len(windows.windows),
            "evaluation_count": len(labels.samples), "input_exclusions": dict(windows.excluded),
            "label_exclusions": dict(labels.excluded),
        })
    return {"instrument": saved.instrument, "timeframe": saved.timeframe,
            "price_type": saved.price_type, "source": saved.source, "series": saved.series,
            "bars": len(saved.bars),
            "missing_fields": [{"timestamp": stamp.isoformat(), "fields": list(fields)}
                               for stamp, fields in saved.missing_fields],
            "absent_slots": [stamp.isoformat() for stamp in saved.absent_slots],
            "partitions": partitions}


def inspect_saved_csv_file(path, *, price_type, source, validation_start, test_start):
    """Count gaps and labeled windows in one saved CSV. No fit, profit, or orders.

    ``csv_sha256`` is the SHA-256 of the bytes parsed for this report. The path is not read again.
    """
    _require_price_and_source(price_type, source)
    raw = _read_csv_bytes(path)
    saved = _saved_from_csv_bytes(raw, price_type=price_type, source=source)
    report = inspect_saved_m15(saved, validation_start=validation_start, test_start=test_start)
    report["csv_sha256"] = hashlib.sha256(raw).hexdigest()
    report["first_bar_start"] = saved.bars[0].timestamp.isoformat()
    report["last_bar_start"] = saved.bars[-1].timestamp.isoformat()
    report["validation_start"] = validation_start.isoformat()
    report["test_start"] = test_start.isoformat()
    report["missing_field_count"] = len(saved.missing_fields)
    report["absent_slot_count"] = len(saved.absent_slots)
    report["missing_count"] = report["missing_field_count"] + report["absent_slot_count"]
    return report


def matched_inspection(csv_path, report_path):
    """Return the CSV bytes and inspection object when ``csv_sha256`` matches.

    The CSV is read once and is not parsed. A mismatch raises before any caller can evaluate it.
    """
    csv_path = Path(csv_path)
    report_path = Path(report_path)
    if not csv_path.is_file():
        raise ValueError("csv_file_required")
    if not report_path.is_file():
        raise ValueError("report_file_required")
    try:
        raw = csv_path.read_bytes()
    except OSError:
        raise ValueError("csv_file_required") from None
    try:
        text = report_path.read_bytes()
    except OSError:
        raise ValueError("report_file_required") from None
    def invalid_constant(_value):
        raise ValueError("nonfinite_json")
    try:
        data = json.loads(text.decode("utf-8-sig"), parse_constant=invalid_constant)
    except (UnicodeDecodeError, ValueError):
        raise ValueError("invalid_json") from None
    if type(data) is not dict:
        raise ValueError("invalid_json")
    if "csv_sha256" not in data:
        raise ValueError("csv_sha256_unrecorded")
    recorded = data["csv_sha256"]
    if type(recorded) is not str or re.fullmatch(r"[0-9a-f]{64}", recorded) is None:
        raise ValueError("csv_sha256_invalid")
    if hashlib.sha256(raw).hexdigest() != recorded:
        raise ValueError("csv_sha256_mismatch")
    return raw, data


def verify_saved_csv_fingerprint(csv_path, report_path):
    """Hash the CSV bytes and compare them with ``csv_sha256``. Does not parse the CSV."""
    raw, _report = matched_inspection(csv_path, report_path)
    return hashlib.sha256(raw).hexdigest()
