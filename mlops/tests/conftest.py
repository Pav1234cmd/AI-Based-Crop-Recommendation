import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def params():
    from mlops.common import load_params
    return load_params()


@pytest.fixture(scope="session")
def split(params):
    from mlops import data as D
    df = D.load(params)
    return (df, *D.split(df, params))


@pytest.fixture(scope="session")
def model_dir(params):
    from mlops.common import p
    d = p(params["export_dir"])
    if not (d / "model.joblib").exists():
        pytest.skip("no exported model - run  python -m mlops.train  first (CI does)")
    return d


def pytest_configure(config):
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
