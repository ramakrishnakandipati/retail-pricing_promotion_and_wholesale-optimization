import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import load_config, out_dir  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def service(cfg):
    if not (out_dir(cfg, "models") / "nested_logit.pt").exists():
        pytest.skip("no trained artifacts: run scripts/run_e2e.sh")
    from src.serving import Service
    return Service(cfg)
