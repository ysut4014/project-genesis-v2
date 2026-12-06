"""Read JSON files for the data-quality screen. Does not load the CSV again."""
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import re

from .data import FEATURES, check_time

PARTITIONS = ("train", "validation", "test")
PARTITION_LABELS = {"train": "学習", "validation": "検証", "test": "テスト"}
PRICE_TYPES = ("bid", "ask", "mid")
BACKTEST_METHODS = ("train_majority", "momentum", "no_trade")
BACKTEST_FIELDS = ("decision_count", "entry_fills", "realized_pnl_after_costs", "unsettled_count")
COST_FIELDS = ("quantity", "spread", "slippage", "commission_per_fill", "hold_bars", "round_trip_cost")
COUNT_FIELDS = ("decision_count", "entry_fills", "unsettled_count")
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


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _load_json_object(path, missing_hint):
    path = Path(path)
    if not path.is_file():
        raise QualityDataError("missing_file", f"ファイルなし：{path.name}。{missing_hint}")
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
    return data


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
    data = _load_json_object(path, "inspect-saved-csv のJSONを指定してください")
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


def load_saved_csv_backtest(path):
    """Validate one backtest-saved-csv JSON. Does not rerun the simulation."""
    data = _load_json_object(path, "backtest-saved-csv のJSONを指定してください")
    require(type(data.get("csv_sha256")) is str
            and re.fullmatch(r"[0-9a-f]{64}", data["csv_sha256"]) is not None, "csv_sha256")
    require(data.get("price_type") in PRICE_TYPES, "price_type")
    require(type(data.get("source")) is str and data["source"].strip() != "", "source")
    require(parse_utc_m15(data.get("validation_start")) is not None, "validation_start")
    require(parse_utc_m15(data.get("test_start")) is not None, "test_start")
    require(parse_utc_m15(data["validation_start"]) < parse_utc_m15(data["test_start"]),
            "validation_start < test_start")
    costs = data.get("costs")
    require(type(costs) is dict and set(costs) == set(COST_FIELDS), "costs")
    require(count(costs["quantity"]) and costs["quantity"] >= 1, "costs.quantity")
    require(count(costs["hold_bars"]) and costs["hold_bars"] >= 1, "costs.hold_bars")
    for name in ("spread", "slippage", "commission_per_fill", "round_trip_cost"):
        require(finite_number(costs[name]), f"costs.{name}")
    majority = data.get("majority")
    require(type(majority) is dict and majority.get("fit_partition") == "train", "majority.fit_partition")
    require(type(majority.get("tie_class")) is int and majority["tie_class"] == 0, "majority.tie_class")
    require(type(majority.get("predicted_class")) is int and majority["predicted_class"] in (0, 1),
            "majority.predicted_class")
    counts = majority.get("class_counts")
    require(type(counts) in (list, tuple) and len(counts) == 2 and all(count(item) for item in counts)
            and count(majority.get("labeled_count")) and sum(counts) == majority["labeled_count"]
            and majority["labeled_count"] > 0, "majority.class_counts")
    require(data.get("methods") == list(BACKTEST_METHODS), "methods")
    parts = data.get("partitions")
    require(type(parts) is list and len(parts) == 3 and all(type(part) is dict for part in parts), "partitions")
    require(tuple(part.get("partition") for part in parts) == PARTITIONS, "区間名と順序")
    for part in parts:
        methods = part.get("methods")
        require(type(methods) is dict and set(methods) == set(BACKTEST_METHODS), f"{part['partition']}.methods")
        for name in BACKTEST_METHODS:
            item = methods[name]
            require(type(item) is dict and set(item) == set(BACKTEST_FIELDS), f"{part['partition']}.{name}")
            for field in COUNT_FIELDS:
                require(count(item[field]), f"{part['partition']}.{name}.{field}")
            require(finite_number(item["realized_pnl_after_costs"]),
                    f"{part['partition']}.{name}.realized_pnl_after_costs")
            require(item["entry_fills"] >= item["unsettled_count"],
                    f"{part['partition']}.{name}の未決済件数")
        decisions = {methods[name]["decision_count"] for name in BACKTEST_METHODS}
        require(len(decisions) == 1, f"{part['partition']}の判断件数")
        flat = methods["no_trade"]
        require(flat["entry_fills"] == flat["unsettled_count"] == 0
                and flat["realized_pnl_after_costs"] == 0, f"{part['partition']}.no_trade")
    return data


def saved_csv_backtest_alignment(inspection, backtest):
    """Require the same CSV bytes and the same validation and test starts."""
    reasons = []
    if "csv_sha256" not in inspection:
        reasons.append("csv_sha256_unrecorded")
    elif inspection["csv_sha256"] != backtest["csv_sha256"]:
        reasons.append("csv_sha256_mismatch")
    for key in ("validation_start", "test_start"):
        if key not in inspection:
            reasons.append(f"{key}_unrecorded")
        elif parse_utc_m15(inspection[key]) != parse_utc_m15(backtest[key]):
            reasons.append(f"{key}_mismatch")
    if reasons:
        raise QualityDataError(
            "saved_csv_backtest_mismatch",
            "同じCSVの結果ではありません（" + "、".join(reasons) + "）")
