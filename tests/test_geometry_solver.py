"""2D geometry, meshing and the plane-stress solver."""
import numpy as np

from fea_surrogate.geometry import Design, make_mesh, random_design
from fea_surrogate.solver import solve_plate


def mesh_area(mesh):
    p, t = mesh["points"], mesh["triangles"]
    a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    cross = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
    return 0.5 * np.abs(cross).sum()


def test_random_holes_fit_inside_the_plate_and_do_not_touch():
    rng = np.random.default_rng(1)
    for _ in range(20):
        d = random_design(rng, n_holes=3)
        for i, (x, y, r) in enumerate(d.holes):
            assert r + 3 <= x <= d.width - r - 3
            assert r + 3 <= y <= d.height - r - 3
            for x2, y2, r2 in d.holes[i + 1:]:
                assert np.hypot(x - x2, y - y2) > r + r2 + 3


def test_mesh_area_matches_plate_minus_holes():
    d = Design(holes=((30.0, 20.0, 6.0), (70.0, 20.0, 8.0)))
    mesh = make_mesh(d, hole_elements=32)
    exact = d.width * d.height - np.pi * (6.0**2 + 8.0**2)
    assert abs(mesh_area(mesh) - exact) / exact < 0.005
    # node counts differ slightly between platforms, so only check a range
    assert 500 < len(mesh["points"]) < 3000


def test_plain_plate_in_tension_has_uniform_stress():
    mesh = make_mesh(Design())
    r = solve_plate(mesh, load=(100.0, 0.0), support="roller")
    assert np.allclose(r["sxx"], 100.0, rtol=0.01)
    assert np.abs(r["syy"]).max() < 1.0
    assert np.abs(r["sxy"]).max() < 1.0


def test_kirsch_hole_concentration_is_about_three():
    """A small hole in a wide plate in tension: peak stress ~3x the remote stress."""
    d = Design(width=200.0, height=200.0, holes=((100.0, 100.0, 5.0),), mesh_size=10.0)
    r = solve_plate(make_mesh(d, hole_elements=32), load=(100.0, 0.0), support="roller")
    kt = r["sxx"].max() / 100.0
    assert 2.85 < kt < 3.15
