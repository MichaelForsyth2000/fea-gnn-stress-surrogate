"""2D and 3D topology optimisation: gradients and the volume constraint."""
import json


from fea_surrogate import topopt, topopt3d
from fea_surrogate.part3d import load_part

from conftest import EXAMPLES


def test_2d_gradient_matches_finite_differences():
    assert topopt.check_gradient() < 1e-4


def test_2d_optimiser_keeps_the_volume_and_gets_stiffer():
    plate = topopt.Plate(nelx=30, nely=12, width=30.0, height=12.0)
    rho, u, c, history = topopt.optimise(plate, volfrac=0.5, iterations=15, verbose=False)
    assert abs(rho.mean() - 0.5) < 0.01
    assert history[-1] < history[0]


def test_3d_gradient_matches_finite_differences():
    mesh = load_part(EXAMPLES / "bracket.step", mesh_size=8.0)
    config = json.loads((EXAMPLES / "bracket_loads.json").read_text())
    assert topopt3d.check_gradient(mesh, config) < 1e-3
