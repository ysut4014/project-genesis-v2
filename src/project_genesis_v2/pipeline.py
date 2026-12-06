"""One fixed artificial experiment; no tuning from validation/test outcomes."""
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
from pathlib import Path

import torch

from .artifact import PROBABILITY_ATOL, load_model, save_model
from .comparison import RULES, compare_partition, fit_majority
from . import __version__
from .data import STEP, artificial_m15, split_m15, make_windows, label_windows
from .learning import Hypothesis, fit_classifier, predict
from .trading import TRADING_METHODS, decision_rows, simulate_shared


def write_json(path, value):
    def encode(item):
        if isinstance(item, datetime):
            return item.isoformat()
        raise TypeError("json_type_unsupported")
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, default=encode, indent=2, allow_nan=False)
        f.write("\n")


def summarize(partition, windows, labels, predictions):
    lookup = {prediction.anchor: prediction for prediction in predictions}
    matrix = [[0, 0], [0, 0]]  # rows=true class, columns=predicted class
    classes = [0, 0]
    for sample in labels.samples:
        classes[sample.label] += 1
        matrix[sample.label][lookup[sample.window.anchor].predicted_class] += 1
    count = len(labels.samples)
    return {"partition": partition.name, "start": partition.start, "end": partition.end,
            "bars": len(partition.bars), "expected_m15_slots": int((partition.end-partition.start)/STEP),
            "absent_m15_slots": int((partition.end-partition.start)/STEP)-len(partition.bars),
            "inference_windows": len(windows.windows),
            "input_exclusions": dict(windows.excluded), "labeled_windows": count,
            "label_exclusions": dict(labels.excluded), "class_counts": classes,
            "predicted_count": len(predictions), "confusion_matrix_true_by_predicted": matrix,
            "accuracy_on_labeled_windows": (matrix[0][0]+matrix[1][1])/count if count else None}


def offline_pnl(partitions, batches, predictions, majority_class):
    """Store the current long-only simulation. Rules and costs stay in trading.py."""
    blocks = []
    for part, windows, preds in zip(partitions, batches, predictions):
        simulated = simulate_shared(part, decision_rows(part, windows, preds, majority_class))
        blocks.append({"partition": part.name, "decision_count": simulated["gru"]["decision_count"],
                       "methods": {name: {key: simulated[name][key] for key in (
                           "entry_fills", "settled_count", "unsettled_count",
                           "realized_pnl_before_costs", "realized_pnl_after_costs")}
                                   for name in TRADING_METHODS}})
    return {"format_version": 1, "price_unit": "人工単位", "methods": list(TRADING_METHODS),
            "partitions": blocks}


def run_demo(directory, *, condition="baseline"):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)  # fail before training, preserve partial files
    hypothesis = Hypothesis()
    bars = artificial_m15(condition=condition)
    partitions = split_m15(bars, validation_start=bars[192].timestamp, test_start=bars[384].timestamp)
    write_json(directory / "artificial-m15.json", {"source_kind": "artificial_m15", "bars": [asdict(b) for b in bars]})
    fitted = fit_classifier(partitions[0], hypothesis)
    batches = [make_windows(part, hypothesis.window_size) for part in partitions]
    before = [predict(fitted, batch) for batch in batches]
    save_model(fitted, directory / "model")
    restored = load_model(directory / "model")
    after = [predict(restored, batch) for batch in batches]
    differences = [abs(a.probability_up-b.probability_up) for x, y in zip(before, after) for a, b in zip(x, y)]
    max_diff = max(differences, default=0.)
    classes_match = all(tuple(p.predicted_class for p in x) == tuple(p.predicted_class for p in y)
                        for x, y in zip(before, after))
    if max_diff > PROBABILITY_ATOL or not classes_match:
        raise ValueError("restored_predictions_mismatch")
    labels = [label_windows(part, batch, hypothesis.horizon) for part, batch in zip(partitions, batches)]
    results = [summarize(part, batch, labeled, predictions)
               for part, batch, labeled, predictions in zip(partitions, batches, labels, after)]
    majority = fit_majority(partitions[0], hypothesis.window_size, hypothesis.horizon)
    comparison = {"format_version": 1, "rules": RULES, "majority": majority,
                  "partitions": [compare_partition(part, labeled, predictions, majority)
                                 for part, labeled, predictions in zip(partitions, labels, after)]}
    metadata = json.loads((directory / "model/metadata.json").read_text(encoding="utf-8"))
    report = {"format_version": 1, "model_version": __version__,
              "model_weights_sha256": metadata["weights_sha256"],
              "project": "Project Genesis V2", "source_kind": "artificial_m15",
              "generation_condition": condition, "device": "cpu",
              "torch_version": str(torch.__version__), "initial_hypotheses": asdict(hypothesis),
              "target": "close(t+16)/close(t)-1 > 0 => 1; otherwise 0",
              "bar_time_semantics": "start UTC; closed OHLC assumed available at start+15min",
              "standardizer_fit_partition": "train", "standardizer_fit_rows": fitted.standardizer.fit_count,
              "training": fitted.training_record, "partitions": results, "model_comparison": comparison,
              "offline_pnl": offline_pnl(partitions, batches, after, majority["predicted_class"]),
              "reload_check": {"max_probability_absolute_difference": max_diff, "atol": PROBABILITY_ATOL,
                               "rtol": 0., "classes_match": classes_match, "fit_on_reload": False},
              "real_data_approved": False, "operational_approval": False, "orders_enabled": False}
    write_json(directory / "predictions.json", {part.name: [asdict(p) for p in predictions]
                                               for part, predictions in zip(partitions, after)})
    report["artifact_files_sha256"] = {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in ("artificial-m15.json", "predictions.json", "model/metadata.json")}
    write_json(directory / "report.json", report)
    return report


def evaluate_frozen(fitted, majority, bars):
    """Score one UTC grid with a finished baseline model.

    The GRU, its training standardizer, the 0.5 threshold, and the training
    majority class are inputs. This function does not fit either model.
    """
    if (type(majority) is not dict or majority.get("tie_class") != 0
            or majority.get("predicted_class") not in (0, 1)
            or majority.get("fit_partition") != "train"):
        raise ValueError("frozen_majority_required")
    expected = artificial_m15()
    if [bar.timestamp for bar in bars] != [bar.timestamp for bar in expected]:
        raise ValueError("evaluation_timestamps_must_match_baseline")
    hypothesis = fitted.hypothesis
    partitions = split_m15(bars, validation_start=bars[192].timestamp, test_start=bars[384].timestamp)
    batches = [make_windows(part, hypothesis.window_size) for part in partitions]
    predictions = [predict(fitted, batch) for batch in batches]
    labels = [label_windows(part, batch, hypothesis.horizon) for part, batch in zip(partitions, batches)]
    compared = [compare_partition(part, labeled, preds, majority)
                for part, labeled, preds in zip(partitions, labels, predictions)]
    return {"threshold": .5, "majority_predicted_class": majority["predicted_class"],
            "standardizer": {"mean": fitted.standardizer.mean, "scale": fitted.standardizer.scale,
                             "fit_count": fitted.standardizer.fit_count},
            "partitions": [{"summary": summarize(part, batch, labeled, preds), "comparison": compared_part,
                            "probabilities": [item.probability_up for item in preds],
                            "predicted_classes": [item.predicted_class for item in preds]}
                           for part, batch, labeled, preds, compared_part
                           in zip(partitions, batches, labels, predictions, compared)]}
