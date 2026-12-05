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
