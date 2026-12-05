"""New-directory state_dict persistence; load performs no optimizer/fit step."""
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
from pathlib import Path

import torch

from .data import FEATURES
from .learning import FittedGRU, GRUClassifier, Hypothesis, Standardizer, cpu_execution

ARCHITECTURE = {"kind": "GRU", "bidirectional": False, "layers": 1,
                "dropout": 0., "input_features": len(FEATURES), "output_logits": 1}
PROBABILITY_ATOL = 1e-6  # float32 comparison, same CPU/PyTorch version; rtol=0.


def save_model(fitted, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    weights = directory / "weights.pt"
    torch.save(fitted.model.state_dict(), weights)
    scale = asdict(fitted.standardizer)
    scale.update(fit_start=scale["fit_start"].isoformat(), fit_end=scale["fit_end"].isoformat(), fit_partition="train")
    metadata = {"format_version": 1, "source_kind": "artificial_m15", "architecture": ARCHITECTURE,
                "feature_order": list(FEATURES), "hypothesis": asdict(fitted.hypothesis),
                "standardizer": scale, "training_record": fitted.training_record,
                "torch_version": str(torch.__version__), "weights_file": "weights.pt",
                "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest()}
    with (directory / "metadata.json").open("x", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, allow_nan=False)
        f.write("\n")


def load_model(directory):
    """Load locally created experiment assets, not arbitrary untrusted files.

    The weight digest checks local bytes, not origin/authenticity of metadata.
    """
    directory = Path(directory)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if (type(metadata.get("format_version")) is not int or metadata.get("format_version") != 1
            or metadata.get("source_kind") != "artificial_m15"
            or metadata.get("architecture") != ARCHITECTURE or metadata.get("feature_order") != list(FEATURES)
            or metadata.get("torch_version") != str(torch.__version__)
            or metadata.get("weights_file") != "weights.pt"):
        raise ValueError("artifact_contract_mismatch")
    hypothesis = Hypothesis(**metadata["hypothesis"])
    scale = dict(metadata["standardizer"])
    if scale.pop("fit_partition", None) != "train":
        raise ValueError("standardizer_training_scope_mismatch")
    scale["mean"], scale["scale"] = tuple(scale["mean"]), tuple(scale["scale"])
    scale["fit_start"], scale["fit_end"] = datetime.fromisoformat(scale["fit_start"]), datetime.fromisoformat(scale["fit_end"])
    standardizer = Standardizer(**scale)
    weights = directory / "weights.pt"
    if hashlib.sha256(weights.read_bytes()).hexdigest() != metadata.get("weights_sha256"):
        raise ValueError("weight_digest_mismatch")
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or any(not isinstance(v, torch.Tensor) or v.dtype != torch.float32 or not torch.isfinite(v).all()
                                          for v in state.values()):
        raise ValueError("invalid_model_weights")
    with cpu_execution():
        model = GRUClassifier(hypothesis).to(device="cpu", dtype=torch.float32)
        model.load_state_dict(state, strict=True)
        model.eval()
    return FittedGRU(model, standardizer, hypothesis, metadata["training_record"])
