"""Read one JSON file written by inspect-saved-csv. Does not load the CSV again."""
import json
from pathlib import Path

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
    require(all(type(row) is dict and type(row.get("timestamp")) is str
                and type(row.get("fields")) is list and row["fields"]
                and all(type(name) is str and name for name in row["fields"])
                for row in data["missing_fields"]), "missing_fieldsの行")
    require(type(data["absent_slots"]) is list and all(type(item) is str for item in data["absent_slots"]),
            "absent_slots")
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
    return data
