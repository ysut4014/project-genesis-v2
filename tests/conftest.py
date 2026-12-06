import json
import subprocess
import sys

import pytest

from project_genesis_v2.data import artificial_m15, split_m15
from project_genesis_v2.learning import Hypothesis, fit_classifier


@pytest.fixture(scope="session")
def bars():
    return artificial_m15()


@pytest.fixture(scope="session")
def parts(bars):
    return split_m15(bars, validation_start=bars[192].timestamp, test_start=bars[384].timestamp)


@pytest.fixture(scope="session")
def fitted(parts):
    return fit_classifier(parts[0], Hypothesis(epochs=2))


@pytest.fixture(scope="session")
def default_cli_run(tmp_path_factory):
    """One default CLI run in a temp directory, finished before any test forbids refitting.

    Callers may reload this model and compare it with the predictions and report
    this process saved. That is not agreement with a historical baseline artifact.
    """
    parent = tmp_path_factory.mktemp("default-cli")
    output = parent / "generated"
    child = subprocess.run([sys.executable, "-m", "project_genesis_v2", "--output-directory", str(output)],
                           cwd=parent, capture_output=True, text=True, timeout=90)
    assert child.returncode == 0, child.stdout + child.stderr
    assert json.loads(child.stdout) == json.loads((output / "report.json").read_text(encoding="utf-8"))
    return output
