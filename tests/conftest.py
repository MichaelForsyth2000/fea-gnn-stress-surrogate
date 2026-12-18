"""Shared test fixtures: small 2D and 3D samples, made once per test run.

Everything is generated on the fly from a fixed seed, so the tests need no
data files and never touch the real datasets in data/.
"""
from pathlib import Path

import numpy as np
import pytest

from fea_surrogate.dataset import make_sample
from fea_surrogate.part3d import load_part

EXAMPLES = Path(__file__).parent.parent / "examples"

BAR = {"length": 120.0, "width": 30.0, "thickness": 10.0, "force": 1000.0}


@pytest.fixture(scope="session")
def sample2d():
    """One solved 2D plate with two holes."""
    return make_sample(np.random.default_rng(0), n_holes=2, hole_elements=16)


@pytest.fixture(scope="session")
def bar_mesh():
    """The plain 120 x 30 x 10 mm bar (no holes) from examples/beam.step."""
    return load_part(EXAMPLES / "beam.step", mesh_size=5.0)


@pytest.fixture(scope="session")
def cantilever_config():
    """Left end clamped, 1,000 N down on the right end."""
    return {"material": {"E": 210e3, "nu": 0.3},
            "fixed": [{"axis": "x", "at": "min"}],
            "loads": [{"axis": "x", "at": "max", "force_N": [0, 0, -BAR["force"]]}]}
