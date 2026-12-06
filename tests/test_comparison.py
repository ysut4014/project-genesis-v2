from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
from streamlit.testing.v1 import AppTest

from project_genesis_v2.artifact import load_model
from project_genesis_v2.comparison import (MODELS, classification_metrics, compare_partition,
                                          fit_majority, momentum_class)
from project_genesis_v2.dashboard_data import DashboardDataError, load_dashboard_run
from project_genesis_v2.data import (Bar, Partition, STEP, artificial_m15, label_windows,
                                    make_windows, split_m15, switching_m15, unseen_m15)
from project_genesis_v2.learning import Hypothesis, Prediction
from project_genesis_v2.pipeline import evaluate_frozen

APP = Path(__file__).resolve().parents[1] / "dashboard.py"


def small_training(closes):
    start = datetime(2001, 1, 1, tzinfo=timezone.utc)
    rows = tuple(Bar(start+i*STEP, c, c, c, c) for i, c in enumerate(closes))
    return Partition("train", start, start+len(rows)*STEP, rows)


@pytest.mark.parametrize("closes,counts,expected", [
    ([100., 101., 102., 103.], [0, 2], 1),
    ([103., 102., 101., 100.], [2, 0], 0),
    ([100., 101., 100., 101.], [1, 1], 0),
])
def test_majority_uses_training_labeled_windows_with_fixed_zero_tie(closes, counts, expected):
    actual = fit_majority(small_training(closes), window_size=2, horizon=1)
    assert actual == {"fit_partition": "train", "class_counts": counts, "labeled_count": 2,
                      "predicted_class": expected, "tie_class": 0}


@pytest.mark.parametrize("name", ["validation", "test"])
def test_majority_cannot_fit_evaluation_partition(name):
    part = replace(small_training([100., 101., 102., 103.]), name=name)
    with pytest.raises(ValueError, match="majority_requires_training_partition"):
        fit_majority(part, window_size=2, horizon=1)


@pytest.mark.parametrize("closes,expected", [([100., 101.], 1), ([101., 100.], 0), ([100., 100.], 0)])
def test_momentum_uses_last_closed_return_and_zero_is_class_zero(closes, expected):
    window = make_windows(small_training(closes), 2).windows[0]
    assert momentum_class(window) == expected


def test_metrics_have_independent_counts_matrix_and_accuracy():
    assert classification_metrics([0, 0, 1, 1], [0, 1, 1, 1]) == {
        "evaluation_count": 4, "class_counts": [2, 2], "predicted_class_counts": [1, 3],
        "confusion_matrix_true_by_predicted": [[1, 1], [0, 2]], "accuracy": .75}


@pytest.mark.parametrize("failure", ["missing", "different_time"])
def test_comparison_rejects_unaligned_gru_instead_of_silently_changing_cohort(failure):
    part = small_training([100., 101., 100., 101.])
    windows = make_windows(part, 2)
    labels = label_windows(part, windows, 1)
    predictions = tuple(Prediction(w.anchor, w.available_at, .7, 1) for w in windows.windows)
    bad = predictions[1:] if failure == "missing" else (
        replace(predictions[0], available_at=predictions[0].available_at+STEP), *predictions[1:])
    with pytest.raises(ValueError, match="comparison_prediction_identity_mismatch"):
        compare_partition(part, labels, bad, fit_majority(part, 2, 1))


def test_future_label_changes_do_not_select_baseline_predictions():
    # Compare fixed predictions against counterfactual targets; never refit on them.
    part = small_training([100., 101., 100., 101.])
    windows = make_windows(part, 2)
    labels = label_windows(part, windows, 1)
    predictions = tuple(Prediction(w.anchor, w.available_at, .7, 1) for w in windows.windows)
    majority = fit_majority(part, 2, 1)
    counterfactual = replace(labels, samples=tuple(replace(s, label=1-s.label) for s in labels.samples))
    before = compare_partition(part, labels, predictions, majority)
    after = compare_partition(part, counterfactual, predictions, majority)
    assert [r["true_class"] for r in before["samples"]] != [r["true_class"] for r in after["samples"]]
    assert [r["predicted_classes"] for r in before["samples"]] == [r["predicted_classes"] for r in after["samples"]]


@pytest.fixture(scope="module")
def comparison_run(tmp_path_factory):
    parent = tmp_path_factory.mktemp("comparison-cli")
    output = parent / "generated"
    child = subprocess.run([sys.executable, "-m", "project_genesis_v2", "--output-directory", str(output)],
                           cwd=parent, capture_output=True, text=True, timeout=90)
    assert child.returncode == 0, child.stdout+child.stderr
    assert json.loads(child.stdout) == json.loads((output / "report.json").read_text())
    return output


def test_real_cli_compares_exact_same_145_utc_labels_without_reducing_161_predictions(comparison_run):
    report = json.loads((comparison_run / "report.json").read_text())
    predictions = json.loads((comparison_run / "predictions.json").read_text())
    raw = json.loads((comparison_run / "artificial-m15.json").read_text())["bars"]
    close = {datetime.fromisoformat(r["timestamp"]): r["close"] for r in raw}
    comparison = report["model_comparison"]
    # Independent indexing of the original 192 training bars, not the comparison's labels.
    training_truth = [int(raw[i+16]["close"]/raw[i]["close"]-1 > 0) for i in range(31, 176)]
    counts = [training_truth.count(0), training_truth.count(1)]
    chosen = int(counts[1] > counts[0])
    assert counts == report["training"]["class_counts"] == comparison["majority"]["class_counts"]
    assert comparison["majority"]["predicted_class"] == chosen
    for original, part in zip(report["partitions"], comparison["partitions"]):
        name = part["partition"]
        original_predictions = predictions[name]
        assert len(original_predictions) == original["predicted_count"] == 161
        rows = part["samples"]
        assert len(rows) == original["labeled_windows"] == 145
        assert [r["anchor"] for r in rows] == [r["anchor"] for r in original_predictions[:145]]
        assert [r["available_at"] for r in rows] == [r["available_at"] for r in original_predictions[:145]]
        true = []
        for row, gru in zip(rows, original_predictions):
            anchor = datetime.fromisoformat(row["anchor"])
            assert datetime.fromisoformat(row["available_at"]) == anchor+timedelta(minutes=15)
            label = int(close[anchor+timedelta(hours=4)]/close[anchor]-1 > 0)
            assert row["true_class"] == label
            true.append(label)
            assert row["predicted_classes"] == {"gru": gru["predicted_class"], "train_majority": chosen,
                "momentum": int(close[anchor]/close[anchor-STEP]-1 > 0)}
        for model in MODELS:
            actual = part["models"][model]
            guessed = [r["predicted_classes"][model] for r in rows]
            cells = Counter(zip(true, guessed))
            assert actual["evaluation_count"] == 145
            assert actual["class_counts"] == [true.count(0), true.count(1)]
            assert actual["predicted_class_counts"] == [guessed.count(0), guessed.count(1)]
            assert actual["confusion_matrix_true_by_predicted"] == [[cells[(0, 0)], cells[(0, 1)]], [cells[(1, 0)], cells[(1, 1)]]]
            assert actual["accuracy"] == sum(a == b for a, b in zip(true, guessed))/145
        assert part["models"]["gru"]["confusion_matrix_true_by_predicted"] == original["confusion_matrix_true_by_predicted"]


@pytest.mark.parametrize("failure", ["utc", "truth", "missing_model", "metrics", "momentum", "majority", "rules", "null"])
def test_dashboard_rejects_misaligned_or_inconsistent_comparison(comparison_run, tmp_path, failure):
    copy = tmp_path / "copy"
    shutil.copytree(comparison_run, copy)
    report = json.loads((copy / "report.json").read_text())
    comparison = report["model_comparison"]
    row = comparison["partitions"][2]["samples"][0]
    if failure == "utc":
        row["anchor"] = comparison["partitions"][2]["samples"][1]["anchor"]
    elif failure == "truth":
        row["true_class"] = 1-row["true_class"]
    elif failure == "missing_model":
        comparison["partitions"][2]["models"].pop("momentum")
    elif failure == "metrics":
        comparison["partitions"][2]["models"]["momentum"]["confusion_matrix_true_by_predicted"][0][0] += 1
    elif failure == "momentum":
        row["predicted_classes"]["momentum"] = 1-row["predicted_classes"]["momentum"]
    elif failure == "majority":
        comparison["majority"]["fit_partition"] = "test"
    elif failure == "rules":
        comparison["rules"]["gru"] = "probability_up >= 0.7"
    else:
        report["model_comparison"] = None
    (copy / "report.json").write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(DashboardDataError) as error:
        load_dashboard_run(copy)
    assert error.value.code == "format_mismatch"


def test_cli_json_is_visible_in_model_comparison_screen_without_modifying_artifacts(comparison_run):
    before = {p.relative_to(comparison_run): p.read_bytes() for p in comparison_run.rglob("*") if p.is_file()}
    app = AppTest.from_file(APP, default_timeout=25).run()
    app.text_input(key="run_directory").set_value(str(comparison_run)).run()
    assert not app.exception and not app.error
    report = json.loads((comparison_run / "report.json").read_text())
    table = app.dataframe[0].value.to_dict("records")
    assert [r["モデル"] for r in table] == ["GRU", "学習多数派", "1本モメンタム"]
    for row, model in zip(table, MODELS):
        metrics = report["model_comparison"]["partitions"][2]["models"][model]
        assert row["ラベル付き評価件数"] == "145"
        assert row["正解率"] == f"{metrics['accuracy']:.2%}"
        assert row["正解0/1"] == "72 / 73"
        assert row["予測0/1"] == " / ".join(map(str, metrics["predicted_class_counts"]))
    matrix = app.dataframe[1].value.to_dict("records")
    assert len(matrix) == 3
    for i, model in enumerate(MODELS):
        actual = [[matrix[i]["0→0"], matrix[i]["0→1"]], [matrix[i]["1→0"], matrix[i]["1→1"]]]
        assert actual == report["model_comparison"]["partitions"][2]["models"][model]["confusion_matrix_true_by_predicted"]
    assert app.metric[1].value == "145" and app.metric[2].value == "161"
    assert "同じUTC時刻・正解ラベルの 145 件" in " ".join(c.value for c in app.caption)
    assert {p.relative_to(comparison_run): p.read_bytes() for p in comparison_run.rglob("*") if p.is_file()} == before


def test_switching_series_reuses_one_fit_and_one_label(fitted, monkeypatch):
    import project_genesis_v2.comparison as comparison_module
    import project_genesis_v2.learning as learning
    import project_genesis_v2.pipeline as pipeline

    def boom(*_args, **_kwargs):
        raise AssertionError("refit")

    monkeypatch.setattr(pipeline, "fit_classifier", boom)
    monkeypatch.setattr(learning.Standardizer, "fit", boom)
    monkeypatch.setattr(comparison_module, "fit_majority", boom)
    frozen_mean = fitted.standardizer.mean
    frozen = {"fit_partition": "train", "class_counts": [71, 74], "labeled_count": 145,
              "predicted_class": 1, "tie_class": 0}
    result = evaluate_frozen(fitted, frozen, switching_m15())
    assert fitted.standardizer.mean == frozen_mean and result["threshold"] == .5
    assert result["majority_predicted_class"] == 1
    baseline = split_baseline_anchors()
    for block, anchors in zip(result["partitions"], baseline):
        rows = block["comparison"]["samples"]
        assert block["summary"]["inference_windows"] == len(block["probabilities"]) == 161
        assert [row["anchor"] for row in rows] == anchors
        assert len(set(anchors)) == 145
        truth = [row["true_class"] for row in rows]
        assert {row["predicted_classes"]["train_majority"] for row in rows} == {1}
        for model in MODELS:
            metrics = block["comparison"]["models"][model]
            guessed = [row["predicted_classes"][model] for row in rows]
            cells = Counter(zip(truth, guessed))
            assert metrics["evaluation_count"] == 145
            assert metrics["class_counts"] == [truth.count(0), truth.count(1)]
            assert metrics["predicted_class_counts"] == [guessed.count(0), guessed.count(1)]
            assert metrics["confusion_matrix_true_by_predicted"] == [
                [cells[(0, 0)], cells[(0, 1)]], [cells[(1, 0)], cells[(1, 1)]]]


def test_unseen_series_reuses_frozen_class_without_refit(fitted, monkeypatch):
    import project_genesis_v2.comparison as comparison_module
    import project_genesis_v2.learning as learning
    import project_genesis_v2.pipeline as pipeline

    def boom(*_args, **_kwargs):
        raise AssertionError("refit")

    monkeypatch.setattr(pipeline, "fit_classifier", boom)
    monkeypatch.setattr(learning.Standardizer, "fit", boom)
    monkeypatch.setattr(comparison_module, "fit_majority", boom)
    frozen = {"fit_partition": "train", "class_counts": [71, 74], "labeled_count": 145,
              "predicted_class": 1, "tie_class": 0}
    result = evaluate_frozen(fitted, frozen, unseen_m15())
    assert result["threshold"] == .5 and result["majority_predicted_class"] == 1
    test = result["partitions"][2]
    assert test["summary"]["inference_windows"] == 161
    assert test["comparison"]["models"]["gru"]["class_counts"] == [121, 24]
    assert {row["predicted_classes"]["train_majority"] for row in test["comparison"]["samples"]} == {1}
    assert [row["anchor"] for row in test["comparison"]["samples"]] == split_baseline_anchors()[2]


def split_baseline_anchors():
    bars = artificial_m15()
    parts = split_m15(bars, validation_start=bars[192].timestamp, test_start=bars[384].timestamp)
    return [[sample.window.anchor for sample in label_windows(part, make_windows(part)).samples]
            for part in parts]


def test_saved_baseline_predictions_do_not_change():
    root = Path(__file__).resolve().parents[1] / "artifacts" / "gru-condition-baseline"
    fitted = load_model(root / "model")
    assert fitted.hypothesis == Hypothesis()
    saved = json.loads((root / "report.json").read_text(encoding="utf-8"))
    predictions = json.loads((root / "predictions.json").read_text(encoding="utf-8"))
    majority = saved["model_comparison"]["majority"]
    result = evaluate_frozen(fitted, majority, artificial_m15())
    assert result["majority_predicted_class"] == majority["predicted_class"] == 1
    assert result["threshold"] == .5
    for block, name in zip(result["partitions"], ("train", "validation", "test")):
        rows = predictions[name]
        assert block["probabilities"] == [row["probability_up"] for row in rows]
        assert block["predicted_classes"] == [row["predicted_class"] for row in rows]
        assert block["summary"]["confusion_matrix_true_by_predicted"] == saved["partitions"][
            ("train", "validation", "test").index(name)]["confusion_matrix_true_by_predicted"]


def test_legacy_json_has_unevaluated_baseline_in_actual_screen(comparison_run, tmp_path):
    copy = tmp_path / "legacy"
    shutil.copytree(comparison_run, copy)
    report = json.loads((copy / "report.json").read_text())
    report.pop("model_comparison")
    (copy / "report.json").write_text(json.dumps(report), encoding="utf-8")
    app = AppTest.from_file(APP, default_timeout=25).run()
    app.text_input(key="run_directory").set_value(str(copy)).run()
    assert not app.exception and not app.error
    assert app.dataframe[0].value.to_dict("records")[1] == {
        "モデル": "基準モデル", "ラベル付き評価件数": "未評価", "正解率": "未評価"}
