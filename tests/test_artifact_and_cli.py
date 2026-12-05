from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from project_genesis_v2 import artifact
from project_genesis_v2.data import FEATURES, make_windows, label_windows
from project_genesis_v2.learning import predict


def snapshot(directory):
    return {p.relative_to(directory).as_posix(): p.read_bytes() for p in directory.rglob("*") if p.is_file()}


def test_saved_model_restores_probabilities_and_uses_tensor_only_cpu_load(fitted, parts, tmp_path, monkeypatch):
    directory = tmp_path / "model"
    batch = make_windows(parts[1])
    before = predict(fitted, batch)
    artifact.save_model(fitted, directory)
    content = snapshot(directory)
    calls, original = [], torch.load
    def observed(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)
    monkeypatch.setattr(torch, "load", observed)
    loaded = artifact.load_model(directory)
    after = predict(loaded, batch)
    assert calls == [{"map_location": "cpu", "weights_only": True}]
    assert loaded.standardizer == fitted.standardizer and loaded.hypothesis == fitted.hypothesis
    assert [p.predicted_class for p in before] == [p.predicted_class for p in after]
    torch.testing.assert_close(torch.tensor([p.probability_up for p in before]),
                               torch.tensor([p.probability_up for p in after]), atol=artifact.PROBABILITY_ATOL, rtol=0)
    assert content == snapshot(directory)
    metadata = json.loads(content["metadata.json"])
    assert metadata["feature_order"] == list(FEATURES)
    assert metadata["hypothesis"]["window_size"] == metadata["hypothesis"]["hidden_size"] == 32
    assert metadata["standardizer"]["fit_partition"] == "train"


def test_independent_python_loads_without_fit_or_labels(fitted, parts, tmp_path):
    directory = tmp_path / "model"
    artifact.save_model(fitted, directory)
    part = parts[1]
    assert {s.label for s in label_windows(part, make_windows(part)).samples} == {0, 1}
    payload = {"start": part.start, "end": part.end, "bars": [asdict(b) for b in part.bars]}
    raw = tmp_path / "input.json"
    raw.write_text(json.dumps(payload, default=lambda v: v.isoformat()), encoding="utf-8")
    code = '''
import importlib.abc,json,pathlib,sys
class IndependentOnly(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name.split('.')[0] in ('fx_trader','MetaTrader5'):
            raise AssertionError('v1 or MT5 dependency attempted')
sys.meta_path.insert(0,IndependentOnly())
import torch
from datetime import datetime
from project_genesis_v2 import learning
from project_genesis_v2.artifact import load_model
from project_genesis_v2.data import Bar,Partition,make_windows
fit_attempts=[]
def forbidden(*args,**kwargs):
    fit_attempts.append(True)
    raise AssertionError('fit/refit/optimizer attempted during load/inference')
learning.fit_classifier=forbidden
learning.Standardizer.fit=classmethod(forbidden)
torch.optim.Adam=forbidden
loaded=load_model(sys.argv[1])
p=json.loads(pathlib.Path(sys.argv[2]).read_text(encoding='utf-8'))
rows=tuple(Bar(**(r|{'timestamp':datetime.fromisoformat(r['timestamp'])})) for r in p['bars'])
part=Partition('validation',datetime.fromisoformat(p['start']),datetime.fromisoformat(p['end']),rows)
result=learning.predict(loaded,make_windows(part,loaded.hypothesis.window_size))
assert not fit_attempts
print(json.dumps({'probabilities':[r.probability_up for r in result],
                  'classes':[r.predicted_class for r in result],'fit_attempts':len(fit_attempts)}))
'''
    before_files = snapshot(directory)
    child = subprocess.run([sys.executable, "-c", code, str(directory), str(raw)],
                           cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert child.returncode == 0, child.stdout+child.stderr
    assert child.stderr == ""
    result = json.loads(child.stdout)
    expected = predict(fitted, make_windows(part))
    assert len(result["probabilities"]) == 161 and result["fit_attempts"] == 0
    assert result["classes"] == [p.predicted_class for p in expected]
    torch.testing.assert_close(torch.tensor(result["probabilities"]),
                               torch.tensor([p.probability_up for p in expected]), atol=artifact.PROBABILITY_ATOL, rtol=0)
    assert snapshot(directory) == before_files
    (tmp_path / "reload-process-check.json").write_text(json.dumps({
        "child_exit_code": child.returncode, "prediction_count": len(expected), "fit_attempts": result["fit_attempts"],
        "max_probability_absolute_difference": max(abs(a-b.probability_up) for a, b in zip(result["probabilities"], expected)),
        "classes_match": True, "model_files_unchanged": True, "atol": artifact.PROBABILITY_ATOL}), encoding="utf-8")


@pytest.mark.parametrize("kind", ["feature_order", "bidirectional", "scaler_scope", "invalid_scale"])
def test_malformed_persisted_contract_is_rejected(fitted, tmp_path, kind):
    directory = tmp_path / "model"
    artifact.save_model(fitted, directory)
    path = directory / "metadata.json"
    data = json.loads(path.read_text())
    if kind == "feature_order":
        data["feature_order"] = list(reversed(FEATURES))
    elif kind == "bidirectional":
        data["architecture"]["bidirectional"] = True
    elif kind == "scaler_scope":
        data["standardizer"]["fit_partition"] = "test"
    else:
        data["standardizer"]["scale"][0] = 0.
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        artifact.load_model(directory)


def test_changed_weight_bytes_are_not_loaded(fitted, tmp_path):
    directory = tmp_path / "model"
    artifact.save_model(fitted, directory)
    weights = directory / "weights.pt"
    weights.write_bytes(weights.read_bytes()+b"corrupt")
    with pytest.raises(ValueError, match="weight_digest_mismatch"):
        artifact.load_model(directory)


def test_save_refuses_existing_directory_and_preserves_files(fitted, tmp_path):
    directory = tmp_path / "model"
    artifact.save_model(fitted, directory)
    before = snapshot(directory)
    with pytest.raises(FileExistsError):
        artifact.save_model(fitted, directory)
    assert before == snapshot(directory)


def test_one_command_demo_is_independent_and_preserves_existing_outputs(tmp_path):
    output = tmp_path / "demo"
    code = '''
import importlib.abc,runpy,sys
class IndependentOnly(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name.split('.')[0] in ('fx_trader','MetaTrader5'):
            raise AssertionError('forbidden runtime dependency')
sys.meta_path.insert(0,IndependentOnly())
sys.argv=['project_genesis_v2','--output-directory',sys.argv[1]]
runpy.run_module('project_genesis_v2',run_name='__main__')
'''
    child = subprocess.run([sys.executable, "-c", code, str(output)], cwd=tmp_path,
                           capture_output=True, text=True, timeout=60)
    assert child.returncode == 0, child.stdout+child.stderr
    assert child.stderr == ""
    report = json.loads(child.stdout)
    assert report == json.loads((output / "report.json").read_text())
    assert report["source_kind"] == "artificial_m15"
    assert report["standardizer_fit_rows"] == 192
    for part in report["partitions"]:
        assert part["bars"] == 192 and part["absent_m15_slots"] == 0
        assert part["inference_windows"] == part["predicted_count"] == 161
        assert part["labeled_windows"] == 145
        assert part["input_exclusions"] == {"insufficient_history": 31}
        assert part["label_exclusions"] == {"target_outside_partition": 16}
        assert sum(map(sum, part["confusion_matrix_true_by_predicted"])) == 145
    assert report["reload_check"]["classes_match"] is True
    assert report["reload_check"]["max_probability_absolute_difference"] <= artifact.PROBABILITY_ATOL
    assert report["real_data_approved"] is report["operational_approval"] is report["orders_enabled"] is False
    content = snapshot(output)
    assert set(content) == {"artificial-m15.json", "model/weights.pt", "model/metadata.json", "predictions.json", "report.json"}
    repeat = subprocess.run([sys.executable, "-m", "project_genesis_v2", "--output-directory", str(output)],
                            cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert repeat.returncode == 1 and repeat.stdout == ""
    assert json.loads(repeat.stderr)["error_type"] == "FileExistsError"
    assert snapshot(output) == content
