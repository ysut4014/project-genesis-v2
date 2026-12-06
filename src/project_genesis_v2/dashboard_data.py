"""Read-only JSON view model. Never imports Torch or the learning pipeline."""
from dataclasses import dataclass
from datetime import datetime, timedelta
import hashlib
import json
import math
from pathlib import Path
import re
from types import SimpleNamespace

from .comparison import MODELS, MODEL_LABELS, RULES, classification_metrics, majority_from_counts
from .data import Bar, Partition, make_windows
from .trading import TRADING_METHODS, decision_rows, simulate_shared

STEP = timedelta(minutes=15)
PARTITIONS = ("train", "validation", "test")
PARTITION_LABELS = {"train": "学習", "validation": "検証", "test": "テスト"}
PNL_LABELS = {**MODEL_LABELS, "no_trade": "取引なし"}
PNL_FIELDS = ("entry_fills", "settled_count", "unsettled_count",
              "realized_pnl_before_costs", "realized_pnl_after_costs")
JSON_FILES = ("artificial-m15.json", "predictions.json", "model/metadata.json")


class DashboardDataError(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def require(condition, field):
    if not condition:
        raise DashboardDataError("format_mismatch", f"形式不一致：{field}")


def count(value):
    return type(value) is int and value >= 0


def number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def timestamp(value, field):
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00")) if type(value) is str else None
        require(stamp is not None and stamp.utcoffset() == timedelta(0)
                and stamp.minute % 15 == stamp.second == stamp.microsecond == 0, field)
        return stamp
    except (ValueError, AttributeError) as exc:
        if isinstance(exc, DashboardDataError):
            raise
        raise DashboardDataError("format_mismatch", f"形式不一致：{field}はUTCのM15時刻が必要です") from None


def utc_text(value):
    return value.strftime("%Y-%m-%d %H:%M UTC")


def read_json(directory, name):
    try:
        raw = (directory / name).read_bytes()
    except FileNotFoundError:
        raise DashboardDataError("missing_file", f"ファイルなし：{name}。デモCLIの出力フォルダーを指定してください") from None
    except OSError as exc:
        raise DashboardDataError("read_error", f"読込失敗：{name}（{type(exc).__name__}）") from None
    def invalid_constant(value):
        raise ValueError("nonfinite_json")
    try:
        data = json.loads(raw.decode("utf-8-sig"), parse_constant=invalid_constant)
    except (UnicodeDecodeError, ValueError):
        raise DashboardDataError("invalid_json", f"破損JSON：{name}をUTF-8の有効なJSONとして読めません") from None
    require(type(data) is dict, name+"のトップレベルobject")
    return data, raw


@dataclass(frozen=True)
class DashboardRun:
    report: dict
    periods: dict
    bars: dict
    predictions: dict

    def timeline(self, partition):
        """Join by anchor identity, plot on closed-bar availability; never fill."""
        require(partition in PARTITIONS, "表示区間")
        predictions = {p["anchor"]: p for p in self.predictions[partition]}
        rows = []
        for bar in self.bars[partition]:
            stamp = bar["timestamp"]
            prediction = predictions.get(stamp)
            rows.append({"anchor": stamp.isoformat(), "available_at": (stamp+STEP).isoformat(),
                         "足開始UTC": utc_text(stamp), "確定仮定UTC": utc_text(stamp+STEP),
                         "close": bar["close"], "score": prediction["probability_up"] if prediction else None})
        # A new detail-group after every null or missing time prevents line bridging.
        for field in ("close", "score"):
            segment, previous = 0, None
            for row in rows:
                stamp = datetime.fromisoformat(row["available_at"])
                if row[field] is None:
                    previous = None
                    row[field+"_segment"] = None
                else:
                    if previous is None or stamp-previous != STEP:
                        segment += 1
                    row[field+"_segment"] = str(segment)
                    previous = stamp
        return rows

    def evaluations(self, partition):
        if "model_comparison" in self.report:
            models = next(p["models"] for p in self.report["model_comparison"]["partitions"] if p["partition"] == partition)
            return [{"モデル": MODEL_LABELS[name], "ラベル付き評価件数": str(m["evaluation_count"]),
                     "正解率": f"{m['accuracy']:.2%}" if m["accuracy"] is not None else "未評価",
                     "正解0/1": f"{m['class_counts'][0]} / {m['class_counts'][1]}",
                     "予測0/1": f"{m['predicted_class_counts'][0]} / {m['predicted_class_counts'][1]}"}
                    for name in MODELS for m in (models[name],)]
        part = self.periods[partition]
        accuracy = part["accuracy_on_labeled_windows"]
        return [{"モデル": "GRU", "ラベル付き評価件数": str(part["labeled_windows"]),
                 "正解率": f"{accuracy:.2%}" if accuracy is not None else "未評価"},
                {"モデル": "基準モデル", "ラベル付き評価件数": "未評価", "正解率": "未評価"}]

    def confusion_rows(self, partition):
        if "model_comparison" not in self.report:
            return [{"正解クラス": str(label), "予測0": row[0], "予測1": row[1]}
                    for label, row in enumerate(self.periods[partition]["confusion_matrix_true_by_predicted"])]
        models = next(p["models"] for p in self.report["model_comparison"]["partitions"] if p["partition"] == partition)
        return [{"モデル": MODEL_LABELS[name], "0→0": matrix[0][0], "0→1": matrix[0][1],
                 "1→0": matrix[1][0], "1→1": matrix[1][1]}
                for name in MODELS for matrix in (models[name]["confusion_matrix_true_by_predicted"],)]

    def pnl_table(self, partition):
        """Four methods from the stored simulation. Missing data stays missing."""
        require(partition in PARTITIONS, "表示区間")
        block = self.report.get("offline_pnl")
        if block is None:
            return None
        part = next(item for item in block["partitions"] if item["partition"] == partition)
        rows = []
        for name in TRADING_METHODS:
            item = part["methods"][name]
            rows.append({"方式": PNL_LABELS[name], "判断時刻数": part["decision_count"],
                         "新規約定": item["entry_fills"], "決済": item["settled_count"],
                         "未決済": item["unsettled_count"],
                         "控除前の実現損益（人工単位）": item["realized_pnl_before_costs"],
                         "控除後の実現損益（人工単位）": item["realized_pnl_after_costs"]})
        return rows


def validate_comparison(report, periods, bars, predictions):
    if "model_comparison" not in report:  # Legacy output: never fabricate baseline results.
        return
    comparison = report["model_comparison"]
    require(type(comparison) is dict and type(comparison.get("format_version")) is int
            and comparison["format_version"] == 1 and comparison.get("rules") == RULES, "比較形式・固定ルール")
    majority = comparison.get("majority")
    counts = periods["train"]["class_counts"]
    require(sum(counts) > 0 and type(majority) is dict and majority.get("class_counts") == counts
            and majority.get("fit_partition") == "train" and type(majority.get("tie_class")) is int
            and majority["tie_class"] == 0 and type(majority.get("predicted_class")) is int
            and majority["predicted_class"] == majority_from_counts(counts)
            and majority.get("labeled_count") == periods["train"]["labeled_windows"], "学習区間だけの多数派")
    parts = comparison.get("partitions")
    require(type(parts) is list and len(parts) == 3 and all(type(p) is dict for p in parts)
            and tuple(p.get("partition") for p in parts) == PARTITIONS, "比較の3区間")
    for comparison_part in parts:
        name = comparison_part["partition"]
        part, rows, models = periods[name], comparison_part.get("samples"), comparison_part.get("models")
        require(type(rows) is list and len(rows) == part["labeled_windows"]
                and type(models) is dict and set(models) == set(MODELS), "共通評価件数・3方式")
        close = {b["timestamp"]: b["close"] for b in bars[name]}
        expected = []
        for prediction in predictions[name]:
            anchor = prediction["anchor"]
            horizon = report["initial_hypotheses"]["horizon"]
            path = [close.get(anchor+i*STEP) for i in range(1, horizon+1)]
            if anchor+horizon*STEP < part["end"] and all(v is not None for v in path):
                expected.append((prediction, int(path[-1]/close[anchor]-1 > 0)))
        require(len(expected) == len(rows), "共通評価UTC時刻の全件対応")
        for row, (prediction, truth) in zip(rows, expected):
            require(type(row) is dict and timestamp(row.get("anchor"), "比較基準UTC") == prediction["anchor"]
                    and timestamp(row.get("available_at"), "比較利用可能UTC") == prediction["available_at"]
                    and type(row.get("true_class")) is int and row["true_class"] == truth, "共通評価UTC時刻・正解ラベル")
            classes = row.get("predicted_classes")
            require(type(classes) is dict and set(classes) == set(MODELS)
                    and all(type(c) is int and c in (0, 1) for c in classes.values()), "比較予測クラス")
            anchor = prediction["anchor"]
            require(close.get(anchor-STEP) is not None
                    and classes == {"gru": prediction["predicted_class"], "train_majority": majority["predicted_class"],
                                    "momentum": int(close[anchor] > close[anchor-STEP])}, "比較予測と固定ルールの対応")
        for model in MODELS:
            expected_metrics = classification_metrics([r["true_class"] for r in rows],
                                                      [r["predicted_classes"][model] for r in rows])
            require(models[model] == expected_metrics, "比較集計・混同行列")
        require(models["gru"]["class_counts"] == part["class_counts"]
                and models["gru"]["accuracy"] == part["accuracy_on_labeled_windows"]
                and models["gru"]["confusion_matrix_true_by_predicted"] == part["confusion_matrix_true_by_predicted"], "既存GRU評価との対応")


def validate_offline_pnl(report, periods, bars, predictions, hypothesis):
    """Absent on old JSON. Present output must match the current simulator."""
    if "offline_pnl" not in report:
        return
    block = report["offline_pnl"]
    require(type(block) is dict and block.get("format_version") == 1
            and block.get("price_unit") == "人工単位"
            and block.get("methods") == list(TRADING_METHODS), "損益形式・人工単位・4方式")
    parts = block.get("partitions")
    require(type(parts) is list and len(parts) == 3 and all(type(p) is dict for p in parts)
            and tuple(p.get("partition") for p in parts) == PARTITIONS, "損益の3区間")
    majority = majority_from_counts(periods["train"]["class_counts"])
    for item in parts:
        name = item["partition"]
        part = periods[name]
        methods = item.get("methods")
        require(count(item.get("decision_count")) and type(methods) is dict
                and list(methods) == list(TRADING_METHODS), "損益の判断時刻と4方式")
        built = Partition(name, part["start"], part["end"], tuple(
            Bar(row["timestamp"], row["open"], row["high"], row["low"], row["price_close"],
                series=row["series"], complete=row["complete"]) for row in bars[name]))
        windows = make_windows(built, hypothesis["window_size"])
        preds = tuple(SimpleNamespace(anchor=p["anchor"], available_at=p["available_at"],
                                      predicted_class=p["predicted_class"]) for p in predictions[name])
        try:
            simulated = simulate_shared(built, decision_rows(built, windows, preds, majority))
        except ValueError as exc:
            raise DashboardDataError("format_mismatch", f"形式不一致：オフライン損益（{exc}）") from None
        require(item["decision_count"] == simulated["gru"]["decision_count"]
                and all(simulated[method]["decision_count"] == item["decision_count"]
                        for method in TRADING_METHODS), "4方式の共通判断時刻")
        for method in TRADING_METHODS:
            stored, fresh = methods[method], simulated[method]
            require(type(stored) is dict and set(stored) == set(PNL_FIELDS), "損益の件数と実現損益")
            require(all(count(stored[key]) for key in PNL_FIELDS[:3])
                    and stored["entry_fills"] == stored["settled_count"]+stored["unsettled_count"]
                    and all(number(stored[key]) for key in PNL_FIELDS[3:]), "未決済件数と実現損益の型")
            require(all(stored[key] == fresh[key] for key in PNL_FIELDS), "保存済み損益と現行シミュレーション")
            settled = [trade for trade in fresh["trades"] if trade["settled"]]
            require(fresh["realized_pnl_before_costs"] == sum(trade["gross"] for trade in settled)
                    and fresh["realized_pnl_after_costs"] == sum(trade["net"] for trade in settled),
                    "未決済を実現損益から除外")


def load_dashboard_run(directory):
    directory = Path(directory)
    report, _ = read_json(directory, "report.json")
    require(type(report.get("format_version")) is int and report["format_version"] == 1,
            "report.jsonのformat_version。現在のCLIで新しい出力を生成してください")
    require(report.get("source_kind") == "artificial_m15", "人工データ区分")
    require(type(report.get("model_version")) is str
            and re.fullmatch(r"[A-Za-z0-9._+\-]{1,64}", report["model_version"]), "モデル実装版")
    require(type(report.get("torch_version")) is str
            and re.fullmatch(r"[A-Za-z0-9._+\-]{1,64}", report["torch_version"]), "PyTorch版")
    require(count(report.get("standardizer_fit_rows")) and report["standardizer_fit_rows"] > 0, "標準化fit件数")
    require(type(report.get("model_weights_sha256")) is str
            and re.fullmatch(r"[0-9a-f]{64}", report["model_weights_sha256"]), "モデル重みhash")
    digests = report.get("artifact_files_sha256")
    require(type(digests) is dict and set(digests) == set(JSON_FILES), "出力セットのJSON照合項目")
    docs = {}
    for name in JSON_FILES:
        docs[name], raw = read_json(directory, name)
        if digests[name] != hashlib.sha256(raw).hexdigest():
            raise DashboardDataError("artifact_mismatch", f"内容照合不一致：{name}。異なる実行のファイル混在や変更を確認してください")
    require(all(report.get(k) is False for k in ("real_data_approved", "operational_approval", "orders_enabled")), "未承認フラグ")
    hypothesis = report.get("initial_hypotheses")
    require(type(hypothesis) is dict and all(type(hypothesis.get(k)) is int and hypothesis[k] > 0
            for k in ("window_size", "hidden_size", "horizon")), "初期仮説")
    parts = report.get("partitions")
    require(type(parts) is list and len(parts) == 3 and all(type(p) is dict for p in parts), "3区間")
    require(tuple(p.get("partition") for p in parts) == PARTITIONS, "区間名と順序")
    periods = {}
    for part in parts:
        a, b = timestamp(part.get("start"), "区間開始"), timestamp(part.get("end"), "区間終了")
        require(a < b, "区間の大小")
        require(all(count(part.get(k)) for k in ("bars", "expected_m15_slots", "absent_m15_slots",
            "inference_windows", "labeled_windows", "predicted_count")), "区間件数")
        require(part["expected_m15_slots"] == int((b-a)/STEP)
                and part["absent_m15_slots"]+part["bars"] == part["expected_m15_slots"], "M15件数")
        for key in ("input_exclusions", "label_exclusions"):
            require(type(part.get(key)) is dict and all(count(v) for v in part[key].values()), key)
        require(part["bars"] == part["inference_windows"]+sum(part["input_exclusions"].values())
                and part["inference_windows"] == part["predicted_count"]
                and part["inference_windows"] == part["labeled_windows"]+sum(part["label_exclusions"].values()), "採用・除外件数の対応")
        matrix = part.get("confusion_matrix_true_by_predicted")
        require(type(matrix) is list and len(matrix) == 2
                and all(type(row) is list and len(row) == 2 and all(count(v) for v in row) for row in matrix), "混同行列")
        require(part.get("class_counts") == [sum(row) for row in matrix]
                and sum(map(sum, matrix)) == part["labeled_windows"], "混同行列と評価件数")
        acc = part.get("accuracy_on_labeled_windows")
        expected = (matrix[0][0]+matrix[1][1])/part["labeled_windows"] if part["labeled_windows"] else None
        require(acc is None if expected is None else number(acc) and acc == expected, "正解率")
        periods[part["partition"]] = part | {"start": a, "end": b}
    require(periods["train"]["end"] == periods["validation"]["start"]
            and periods["validation"]["end"] == periods["test"]["start"], "区間境界")
    metadata = docs["model/metadata.json"]
    scale = metadata.get("standardizer")
    architecture = metadata.get("architecture")
    require(metadata.get("format_version") == 1 and metadata.get("source_kind") == "artificial_m15"
            and metadata.get("weights_sha256") == report["model_weights_sha256"]
            and metadata.get("hypothesis") == hypothesis and metadata.get("torch_version") == report.get("torch_version"), "モデル・レポート対応")
    require(type(architecture) is dict and architecture.get("kind") == "GRU"
            and architecture.get("bidirectional") is False and architecture.get("layers") == 1
            and metadata.get("feature_order") == ["open", "high", "low", "close"], "単方向GRUと特徴量順")
    require(type(scale) is dict and scale.get("fit_partition") == report.get("standardizer_fit_partition") == "train"
            and scale.get("fit_count") == report.get("standardizer_fit_rows")
            and timestamp(scale.get("fit_start"), "標準化fit開始") == periods["train"]["start"]
            and timestamp(scale.get("fit_end"), "標準化fit終了") == periods["train"]["end"], "学習区間専用標準化")
    raw_bars = docs["artificial-m15.json"]
    require(raw_bars.get("source_kind") == "artificial_m15" and type(raw_bars.get("bars")) is list, "人工M15行")
    bars = {name: [] for name in PARTITIONS}
    previous, series = None, None
    for row in raw_bars["bars"]:
        require(type(row) is dict, "M15行object")
        stamp = timestamp(row.get("timestamp"), "足開始")
        require(previous is None or stamp > previous, "足の重複・逆順")
        previous = stamp
        require(type(row.get("series")) is str and row["series"] and (series is None or row["series"] == series), "単一系列")
        series = row["series"]
        require(type(row.get("complete")) is bool, "確定足フラグ")
        require(all(k in row and (row[k] is None or number(row[k])) for k in ("open","high","low","close")), "OHLC型")
        good = row["complete"] and all(number(row[k]) and row[k] > 0 for k in ("open","high","low","close"))
        if good:
            require(row["low"] <= min(row["open"],row["close"]) <= max(row["open"],row["close"]) <= row["high"], "OHLC大小")
        found = [name for name, part in periods.items() if part["start"] <= stamp < part["end"]]
        require(len(found) == 1, "足と区間の対応")
        bars[found[0]].append({"timestamp": stamp, "series": series, "complete": row["complete"],
                               "open": row["open"], "high": row["high"], "low": row["low"],
                               "price_close": row["close"], "close": row["close"] if good else None})
    require(series == scale.get("series"), "人工系列とモデルの対応")
    predictions = docs["predictions.json"]
    require(set(predictions) == set(PARTITIONS), "予測の区間")
    normalized = {}
    for name, part in periods.items():
        require(len(bars[name]) == part["bars"], "実際の足件数")
        rows = predictions[name]
        require(type(rows) is list and len(rows) == part["predicted_count"], "実際の推論件数")
        anchors = {row["timestamp"]: row for row in bars[name]}
        previous, normalized[name] = None, []
        for row in rows:
            require(type(row) is dict, "予測行object")
            anchor = timestamp(row.get("anchor"), "予測の基準足")
            available = timestamp(row.get("available_at"), "予測の利用可能時刻")
            require(anchor in anchors and anchors[anchor]["close"] is not None
                    and anchor >= part["start"]+(hypothesis["window_size"]-1)*STEP
                    and available == anchor+STEP and (previous is None or anchor > previous), "足と予測のUTC対応")
            p = row.get("probability_up")
            require(number(p) and 0 <= p <= 1 and type(row.get("predicted_class")) is int
                    and row["predicted_class"] == int(p >= .5), "GRUスコアと分類")
            normalized[name].append(row | {"anchor": anchor, "available_at": available})
            previous = anchor
    validate_comparison(report, periods, bars, normalized)
    validate_offline_pnl(report, periods, bars, normalized, hypothesis)
    return DashboardRun(report, periods, bars, normalized)
