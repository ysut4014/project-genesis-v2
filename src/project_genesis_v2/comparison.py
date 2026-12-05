"""Artificial classification baselines on one shared labeled UTC cohort."""
from .data import FEATURES, label_windows, make_windows

MODELS = ("gru", "train_majority", "momentum")
MODEL_LABELS = {"gru": "GRU", "train_majority": "学習多数派", "momentum": "1本モメンタム"}
RULES = {"gru": "probability_up >= 0.5 => 1; otherwise 0",
         "train_majority": "training labeled windows only; ties => 0",
         "momentum": "close(t)/close(t-1)-1 > 0 => 1; zero or negative => 0"}


def majority_from_counts(counts):
    if (type(counts) not in (list, tuple) or len(counts) != 2
            or any(type(n) is not int or n < 0 for n in counts) or sum(counts) == 0):
        raise ValueError("nonempty_binary_training_counts_required")
    return int(counts[1] > counts[0])  # Predeclared tie policy: class zero.


def fit_majority(training, window_size=32, horizon=16):
    if training.name != "train":
        raise ValueError("majority_requires_training_partition")
    labeled = label_windows(training, make_windows(training, window_size), horizon)
    counts = [sum(sample.label == c for sample in labeled.samples) for c in (0, 1)]
    return {"fit_partition": "train", "class_counts": counts,
            "labeled_count": len(labeled.samples), "predicted_class": majority_from_counts(counts),
            "tie_class": 0}


def momentum_class(window):
    if len(window.values) < 2:
        raise ValueError("momentum_requires_two_closes")
    close = FEATURES.index("close")
    # Valid windows contain positive closes. Comparison is exactly the return sign,
    # without subtractive cancellation when two close floating-point values differ.
    return int(window.values[-1][close] > window.values[-2][close])


def classification_metrics(truth, predicted):
    truth, predicted = tuple(truth), tuple(predicted)
    if len(truth) != len(predicted) or any(type(x) is not int or x not in (0, 1) for x in truth+predicted):
        raise ValueError("aligned_binary_classes_required")
    matrix = [[sum(a == y and b == p for a, b in zip(truth, predicted)) for p in (0, 1)] for y in (0, 1)]
    return {"evaluation_count": len(truth), "class_counts": [truth.count(c) for c in (0, 1)],
            "predicted_class_counts": [predicted.count(c) for c in (0, 1)],
            "confusion_matrix_true_by_predicted": matrix,
            "accuracy": (matrix[0][0]+matrix[1][1])/len(truth) if truth else None}


def compare_partition(partition, labeled, predictions, majority):
    """One sample has one UTC identity/label and three predicted classes.

    Targets select the evaluation cohort only; the baselines never receive a
    future price/label. GRU probabilities have already been generated label-free.
    """
    lookup = {p.anchor: p for p in predictions}
    if len(lookup) != len(predictions):
        raise ValueError("duplicate_gru_prediction")
    samples = []
    for sample in labeled.samples:
        window = sample.window
        prediction = lookup.get(window.anchor)
        if prediction is None or prediction.available_at != window.available_at:
            raise ValueError("comparison_prediction_identity_mismatch")
        samples.append({"anchor": window.anchor, "available_at": window.available_at,
                        "true_class": sample.label,
                        "predicted_classes": {"gru": prediction.predicted_class,
                                              "train_majority": majority["predicted_class"],
                                              "momentum": momentum_class(window)}})
    truth = [s["true_class"] for s in samples]
    return {"partition": partition.name, "samples": samples,
            "models": {name: classification_metrics(truth, [s["predicted_classes"][name] for s in samples])
                       for name in MODELS}}
