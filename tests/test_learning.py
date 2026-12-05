from dataclasses import replace
import copy
import json

import pytest
import torch

from project_genesis_v2.artifact import PROBABILITY_ATOL
from project_genesis_v2.data import FEATURES, STEP, Partition, make_windows, label_windows, split_m15
from project_genesis_v2.learning import Hypothesis, Standardizer, fit_classifier, predict


def shifted(bar, amount):
    return replace(bar, open=bar.open+amount, high=bar.high+amount, low=bar.low+amount, close=bar.close+amount)


def test_actual_network_is_single_direction_and_stateless(fitted, parts):
    net = fitted.model
    assert isinstance(net.gru, torch.nn.GRU)
    assert net.gru.bidirectional is False
    assert net.gru.hidden_size == 32 and net.gru.num_layers == 1 and net.gru.batch_first
    assert net.gru.dropout == 0.
    batch = make_windows(parts[2])
    first = predict(fitted, batch)
    reverse = predict(fitted, replace(batch, windows=tuple(reversed(batch.windows))))
    torch.testing.assert_close(torch.tensor([p.probability_up for p in first]),
                               torch.tensor([p.probability_up for p in reversed(reverse)]), rtol=0, atol=PROBABILITY_ATOL)
    assert first == predict(fitted, batch)  # no carried hidden state


def test_standardizer_population_statistics_use_only_training_rows(parts):
    train, val, _ = parts
    scaler = Standardizer.fit(train)
    expected = tuple(sum(getattr(b, name) for b in train.bars)/len(train.bars) for name in FEATURES)
    assert scaler.mean == pytest.approx(expected, abs=1e-12)
    assert scaler.fit_count == 192 and scaler.fit_start == train.start and scaler.fit_end == train.end
    for name, mean, scale in zip(FEATURES, scaler.mean, scaler.scale):
        expected_std = (sum((getattr(b, name)-mean)**2 for b in train.bars)/len(train.bars))**.5
        assert scale == pytest.approx(expected_std, abs=1e-12)
    with pytest.raises(ValueError, match="standardizer_requires_training_partition"):
        Standardizer.fit(val)
    with pytest.raises(ValueError, match="fit_requires_training_partition"):
        fit_classifier(val)


def test_evaluation_data_cannot_affect_actual_fit_or_scaler(bars, fitted):
    modified = tuple(b if i < 192 else shifted(b, 50.) for i, b in enumerate(bars))
    parts = split_m15(modified, validation_start=bars[192].timestamp, test_start=bars[384].timestamp)
    other = fit_classifier(parts[0], Hypothesis(epochs=2))
    assert fitted.standardizer == other.standardizer
    assert fitted.training_record == other.training_record
    assert fitted.training_record["samples"] == 145
    assert min(fitted.training_record["class_counts"]) > 0
    for key, value in fitted.model.state_dict().items():
        torch.testing.assert_close(value, other.model.state_dict()[key], rtol=0, atol=0)


def test_future_prices_and_future_labels_do_not_change_past_predictions(fitted, parts, tmp_path):
    part = parts[2]
    batch = make_windows(part)
    baseline = predict(fitted, batch)
    cutoff = part.bars[100].timestamp
    anchor = part.bars[85].timestamp
    original_label = next(s.label for s in label_windows(part, batch).samples if s.window.anchor == anchor)
    delta = -5. if original_label else 5.
    modified = replace(part, bars=tuple(b if b.timestamp <= cutoff else shifted(b, delta) for b in part.bars))
    new_batch = make_windows(modified)
    new_label = next(s.label for s in label_windows(modified, new_batch).samples if s.window.anchor == anchor)
    assert new_label == 1-original_label  # actual future target changed, not merely unused metadata
    before = tuple(p for p in baseline if p.anchor <= cutoff)
    all_after = predict(fitted, new_batch)
    after = tuple(p for p in all_after if p.anchor <= cutoff)
    assert before == after
    assert len({p.probability_up for p in baseline}) > 1
    assert any(a.probability_up != b.probability_up for a, b in zip(baseline, all_after) if a.anchor > cutoff)
    truncated = replace(part, bars=part.bars[:101])
    prefix = predict(fitted, make_windows(truncated))
    assert [p.anchor for p in prefix] == [p.anchor for p in before]
    assert [p.predicted_class for p in prefix] == [p.predicted_class for p in before]
    torch.testing.assert_close(torch.tensor([p.probability_up for p in prefix]),
                               torch.tensor([p.probability_up for p in before]), atol=PROBABILITY_ATOL, rtol=0)
    (tmp_path / "causality-check.json").write_text(json.dumps({
        "past_prediction_count": len(before), "future_target_label_changed": True,
        "future_probabilities_changed": True,
        "past_max_absolute_difference": max(abs(a.probability_up-b.probability_up) for a, b in zip(before, after)),
        "prefix_max_absolute_difference": max(abs(a.probability_up-b.probability_up) for a, b in zip(before, prefix)),
        "atol": PROBABILITY_ATOL, "classes_match": True}), encoding="utf-8")


def test_inference_keeps_last_sixteen_unlabeled_windows(fitted, parts):
    part = parts[2]
    inputs = make_windows(part)
    labels = label_windows(part, inputs)
    assert len(predict(fitted, inputs)) == 161
    assert len(labels.samples) == 145
    unlabeled = {w.anchor for w in inputs.windows}-{s.window.anchor for s in labels.samples}
    assert len(unlabeled) == 16 and part.end-STEP in unlabeled


def test_observed_constant_columns_are_distinct_from_missing_values(parts):
    part = parts[0]
    rows = tuple(replace(b, open=100., high=101., low=99., close=100.) for b in part.bars)
    constant = replace(part, bars=rows)
    scaler = Standardizer.fit(constant)
    assert scaler.scale == (1.,)*4
    values = scaler.transform(make_windows(constant).windows, Hypothesis())
    assert torch.equal(values, torch.zeros_like(values))


def test_feature_order_and_wrong_window_size_are_rejected(fitted, parts):
    batch = make_windows(parts[2])
    with pytest.raises(ValueError, match="feature_order_mismatch"):
        predict(fitted, replace(batch, feature_names=tuple(reversed(FEATURES))))
    with pytest.raises(ValueError, match="window_contract_mismatch"):
        predict(fitted, make_windows(parts[2], 31))
    with pytest.raises(ValueError, match="gru_input_shape_mismatch"):
        fitted.model(torch.zeros(2, 4))


def test_fit_restores_rng_and_global_torch_options(parts):
    rng, threads, deterministic = torch.get_rng_state().clone(), torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
    fit_classifier(parts[0], Hypothesis(epochs=1))
    assert torch.equal(rng, torch.get_rng_state())
    assert threads == torch.get_num_threads()
    assert deterministic == torch.are_deterministic_algorithms_enabled()


def test_no_valid_inputs_returns_no_fabricated_predictions(fitted, parts):
    damaged = replace(parts[2], bars=tuple(replace(b, close=None) for b in parts[2].bars))
    batch = make_windows(damaged)
    assert not batch.windows and dict(batch.excluded)["invalid_or_missing_input"] == 161
    assert predict(fitted, batch) == ()
    with pytest.raises(ValueError, match="no_training_samples"):
        fit_classifier(replace(damaged, name="train"))


def test_nonfinite_model_cannot_emit_a_class(fitted, parts):
    corrupted = replace(fitted, model=copy.deepcopy(fitted.model))
    with torch.no_grad():
        corrupted.model.head.weight.fill_(float("nan"))
    with pytest.raises(ValueError, match="nonfinite_model_output"):
        predict(corrupted, make_windows(parts[2]))
