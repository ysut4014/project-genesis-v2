"""Read one JSON file written by inspect-saved-csv. Does not load the CSV again."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re

from .data import FEATURES, check_time

PARTITIONS = ("train", "validation", "test")
PARTITION_LABELS = {"train": "学習", "validation": "検証", "test": "テスト"}
PRICE_TYPES = ("bid", "ask", "mid")
REQUIRED = ("instrument", "timeframe", "price_type", "source", "series", "bars",
            "missing_fields", "absent_slots", "missing_field_count", "absent_slot_count",
            "missing_count", "partitions")


class QualityDataError(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def require(condition, field):
    if not condition:
        raise QualityDataError("format_mismatch", f"形式不一致：{field}")


def count(value):
    return type(value) is int and value >= 0


def parse_utc_m15(value):
    if type(value) is not str or value.strip() == "":
        return None
    raw = value.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        stamp = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if stamp.utcoffset() != timedelta(0):
        return None
    stamp = stamp.astimezone(timezone.utc)
    try:
        check_time(stamp)
    except ValueError:
        return None
    return stamp


def utc_m15_text(value):
    return parse_utc_m15(value) is not None


def optional_stamp(data, key):
    if key not in data:
        return None
    stamp = parse_utc_m15(data[key])
    require(stamp is not None, key)
    return stamp


def load_quality_report(path):
    """Validate a saved inspection report. Missing numbers stay missing."""
    path = Path(path)
    if not path.is_file():
        raise QualityDataError("missing_file", f"ファイルなし：{path.name}。inspect-saved-csv のJSONを指定してください")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise QualityDataError("read_error", f"読込失敗：{path.name}（{type(exc).__name__}）") from None
    def invalid_constant(_value):
        raise ValueError("nonfinite_json")
    try:
        data = json.loads(raw.decode("utf-8-sig"), parse_constant=invalid_constant)
    except (UnicodeDecodeError, ValueError):
        raise QualityDataError("invalid_json", f"破損JSON：{path.name}をUTF-8の有効なJSONとして読めません") from None
    require(type(data) is dict, "トップレベルobject")
    for name in REQUIRED:
        require(name in data, name)
    require(data["instrument"] == "USDJPY" and data["timeframe"] == "M15", "instrumentとtimeframe")
    require(data["price_type"] in PRICE_TYPES, "price_type")
    require(type(data["source"]) is str and data["source"].strip() != "", "source")
    require(data["series"] == f"USDJPY_M15_{data['price_type'].upper()}", "series")
    require(count(data["bars"]), "bars")
    require(type(data["missing_fields"]) is list, "missing_fields")
    for index, row in enumerate(data["missing_fields"]):
        require(type(row) is dict, f"missing_fields[{index}]")
        require(utc_m15_text(row.get("timestamp")), f"missing_fields[{index}].timestamp")
        fields = row.get("fields")
        require(type(fields) is list and fields
                and all(type(name) is str and name in FEATURES for name in fields)
                and len(set(fields)) == len(fields), f"missing_fields[{index}].fields")
    require(type(data["absent_slots"]) is list, "absent_slots")
    for index, slot in enumerate(data["absent_slots"]):
        require(utc_m15_text(slot), f"absent_slots[{index}]")
    require(count(data["missing_field_count"]) and count(data["absent_slot_count"])
            and count(data["missing_count"]), "欠損件数")
    require(data["missing_field_count"] == len(data["missing_fields"]), "missing_field_count")
    require(data["absent_slot_count"] == len(data["absent_slots"]), "absent_slot_count")
    require(data["missing_count"] == data["missing_field_count"] + data["absent_slot_count"], "missing_count")
    parts = data["partitions"]
    require(type(parts) is list and len(parts) == 3, "partitions")
    require(all(type(part) is dict for part in parts), "partitionsの行")
    require(tuple(part.get("partition") for part in parts) == PARTITIONS, "区間名と順序")
    for part in parts:
        for field in ("bars", "inference_windows", "evaluation_count"):
            require(count(part.get(field)), f"{part['partition']}.{field}")
        require(part["evaluation_count"] <= part["inference_windows"] <= part["bars"],
                f"{part['partition']}のevaluation_count <= inference_windows <= bars")
    if "csv_sha256" in data:
        require(type(data["csv_sha256"]) is str
                and re.fullmatch(r"[0-9a-f]{64}", data["csv_sha256"]) is not None, "csv_sha256")
    first = optional_stamp(data, "first_bar_start")
    last = optional_stamp(data, "last_bar_start")
    if first is not None and last is not None:
        require(first <= last, "first_bar_start <= last_bar_start")
    validation = optional_stamp(data, "validation_start")
    test_start = optional_stamp(data, "test_start")
    if validation is not None and test_start is not None:
        require(validation < test_start, "validation_start < test_start")
    return data
