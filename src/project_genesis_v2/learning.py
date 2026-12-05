"""CPU-only one-direction GRU, train-only scaling and label-free inference."""
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
import math

import torch
from torch import nn

from .data import FEATURES, STEP, Partition, check_time, features, make_windows, label_windows


@dataclass(frozen=True)
class Hypothesis:
    window_size: int = 32
    hidden_size: int = 32
    horizon: int = 16
    epochs: int = 8
    batch_size: int = 32
    learning_rate: float = .003
    seed: int = 20261205

    def __post_init__(self):
        if any(type(getattr(self, name)) is not int or getattr(self, name) < 1
               for name in ("window_size", "hidden_size", "horizon", "epochs", "batch_size")):
            raise ValueError("invalid_positive_hypothesis")
        if (type(self.seed) is not int or not 0 <= self.seed < 2**63
                or type(self.learning_rate) not in (int, float)
                or not math.isfinite(self.learning_rate) or self.learning_rate <= 0):
            raise ValueError("invalid_training_hypothesis")


@contextmanager
def cpu_execution(seed=None):
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        with torch.random.fork_rng(devices=[]):
            if seed is not None:
                torch.manual_seed(seed)
            yield
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.set_num_threads(threads)


@dataclass(frozen=True)
class Standardizer:
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    fit_count: int
    series: str
    fit_start: datetime
    fit_end: datetime

    def __post_init__(self):
        check_time(self.fit_start)
        check_time(self.fit_end)
        if (len(self.mean) != len(FEATURES) or len(self.scale) != len(FEATURES)
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in self.mean)
                or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in self.scale)
                or type(self.fit_count) is not int or self.fit_count < 1
                or not self.series or self.fit_start >= self.fit_end):
            raise ValueError("invalid_standardizer")

    @classmethod
    def fit(cls, training):
        if type(training) is not Partition or training.name != "train":
            raise ValueError("standardizer_requires_training_partition")
        rows = [features(bar) for bar in training.bars if features(bar) is not None]
        if not rows:
            raise ValueError("no_valid_training_features")
        values = torch.tensor(rows, dtype=torch.float64, device="cpu")
        mean, scale = values.mean(dim=0), values.std(dim=0, correction=0)
        # Constant observed columns map to zero; this does not impute missing rows.
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        return cls(tuple(mean.tolist()), tuple(scale.tolist()), len(rows), training.bars[0].series,
                   training.start, training.end)

    def transform(self, windows, hypothesis, feature_names=FEATURES):
        if tuple(feature_names) != FEATURES:
            raise ValueError("feature_order_mismatch")
        for window in windows:
            if (window.series != self.series or len(window.values) != hypothesis.window_size
                    or len(window.timestamps) != hypothesis.window_size
                    or any(b-a != STEP for a, b in zip(window.timestamps, window.timestamps[1:]))):
                raise ValueError("window_contract_mismatch")
        if not windows:
            return torch.empty((0, hypothesis.window_size, len(FEATURES)), dtype=torch.float32)
        values = torch.tensor([w.values for w in windows], dtype=torch.float64, device="cpu")
        if values.shape != (len(windows), hypothesis.window_size, len(FEATURES)) or not torch.isfinite(values).all():
            raise ValueError("invalid_window_values")
        transformed = (values - torch.tensor(self.mean, dtype=torch.float64)) / torch.tensor(self.scale, dtype=torch.float64)
        result = transformed.to(torch.float32)
        if not torch.isfinite(result).all():
            raise ValueError("nonfinite_standardized_values")
        return result


class GRUClassifier(nn.Module):
    def __init__(self, hypothesis):
        super().__init__()
        self.hypothesis = hypothesis
        self.gru = nn.GRU(len(FEATURES), hypothesis.hidden_size, num_layers=1,
                          batch_first=True, bidirectional=False, dropout=0.)
        self.head = nn.Linear(hypothesis.hidden_size, 1)

    def forward(self, values):
        if values.ndim != 3 or values.shape[1:] != (self.hypothesis.window_size, len(FEATURES)):
            raise ValueError("gru_input_shape_mismatch")
        # No hidden state is carried between windows, batches or inference calls.
        sequence, _ = self.gru(values)
        return self.head(sequence[:, -1, :]).squeeze(-1)


@dataclass
class FittedGRU:
    model: GRUClassifier
    standardizer: Standardizer
    hypothesis: Hypothesis
    training_record: dict


def fit_classifier(training, hypothesis=Hypothesis()):
    if type(training) is not Partition or training.name != "train":
        raise ValueError("fit_requires_training_partition")
    inputs = make_windows(training, hypothesis.window_size)
    labeled = label_windows(training, inputs, hypothesis.horizon)
    if not labeled.samples:
        raise ValueError("no_training_samples")
    standardizer = Standardizer.fit(training)
    values = standardizer.transform(tuple(s.window for s in labeled.samples), hypothesis)
    labels = torch.tensor([s.label for s in labeled.samples], dtype=torch.float32)
    losses = []
    with cpu_execution(hypothesis.seed):
        model = GRUClassifier(hypothesis).to(device="cpu", dtype=torch.float32)
        optimizer = torch.optim.Adam(model.parameters(), lr=hypothesis.learning_rate)
        criterion = nn.BCEWithLogitsLoss()
        model.train()
        for _ in range(hypothesis.epochs):
            total = 0.
            for first in range(0, len(labels), hypothesis.batch_size):
                x, y = values[first:first+hypothesis.batch_size], labels[first:first+hypothesis.batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(x), y)
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite_training_loss")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                total += loss.item() * len(y)
            losses.append(total / len(labels))
        model.eval()
    record = {"partition": "train", "samples": len(labels),
              "class_counts": [int((labels == v).sum()) for v in (0, 1)],
              "loss_per_epoch": losses, "fit_calls": 1}
    return FittedGRU(model, standardizer, hypothesis, record)


@dataclass(frozen=True)
class Prediction:
    anchor: datetime
    available_at: datetime
    probability_up: float
    predicted_class: int


def predict(fitted, inputs):
    """Inputs are causal OHLC windows only. No targets or labels are accepted."""
    values = fitted.standardizer.transform(inputs.windows, fitted.hypothesis, inputs.feature_names)
    if not len(values):
        return ()
    with cpu_execution(), torch.inference_mode():
        fitted.model.eval()
        logits = fitted.model(values)
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite_model_output")
        probabilities = logits.sigmoid().tolist()
    return tuple(Prediction(w.anchor, w.available_at, p, int(p >= .5))
                 for w, p in zip(inputs.windows, probabilities))
