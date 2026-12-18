"""3D import, the tet solver against beam theory, and the fea-run command."""
import json

import numpy as np

from fea_surrogate.cli import run
from fea_surrogate.part3d import (facet_area, load_part, part_volume, select_facets,
                                  stl_is_watertight)
from fea_surrogate.solver3d import solve_part

from conftest import BAR, EXAMPLES

HOLE_VOLUME = np.pi * 6.0**2 * 10.0          # the example bracket's 12 mm hole


def test_step_and_stl_give_the_same_part():
    exact = 120 * 30 * 10 - HOLE_VOLUME
    assert stl_is_watertight(EXAMPLES / "bracket.stl")
    for name in ["bracket.step", "bracket.stl"]:
        mesh = load_part(EXAMPLES / name, mesh_size=6.0)
        assert abs(part_volume(mesh) - exact) / exact < 0.02


def test_face_selector_finds_the_end_face(bar_mesh):
    facets = select_facets(bar_mesh, {"axis": "x", "at": "min"})
    assert np.isclose(facet_area(bar_mesh, facets), 30 * 10)


def test_quadratic_tets_match_beam_theory(bar_mesh, cantilever_config):
    """Tip deflection within 3% of Timoshenko; linear tets lock (too stiff)."""
    E, nu = 210e3, 0.3
    L, B, H, F = BAR["length"], BAR["width"], BAR["thickness"], BAR["force"]
    I, G = B * H**3 / 12, E / (2 * (1 + nu))
    theory = F * L**3 / (3 * E * I) + F * L / (5 / 6 * G * B * H)
    tip = lambda r: -r["u"][bar_mesh.p[0] > L - 1e-6, 2].mean()
    p2 = solve_part(bar_mesh, cantilever_config, order=2)
    p1 = solve_part(bar_mesh, cantilever_config, order=1)
    assert abs(tip(p2) - theory) / theory < 0.03
    assert tip(p1) < 0.9 * theory


def test_fea_run_writes_results(tmp_path):
    summary = run(EXAMPLES / "bracket.step", EXAMPLES / "bracket_loads.json",
                  out=tmp_path, order=1, mesh_size=8.0)
    saved = json.loads((tmp_path / "summary.json").read_text())
    assert saved["original"]["peak_von_mises_MPa"] > 0
    assert saved["original"]["safety_factor"] > 0
    assert (tmp_path / "stress.vtu").exists()
    assert summary["original"]["nodes"] == saved["original"]["nodes"]
