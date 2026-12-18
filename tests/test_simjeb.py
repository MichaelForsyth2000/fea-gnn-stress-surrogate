"""SimJEB helpers on small fake brackets (no download, no real data)."""
import io

import numpy as np
import pytest

pytest.importorskip("torch_geometric")

from fea_surrogate.simjeb import (LOAD_CASES, build_graph_simjeb, coarsen,  # noqa: E402
                                  downsample, from_target, metrics, read_results_csv,
                                  to_target)


@pytest.fixture
def fake_bracket():
    rng = np.random.default_rng(0)
    points = rng.uniform(0, 60, size=(3000, 3))
    return {"points": points, "surf": rng.random(3000) < 0.3,
            "stress": rng.uniform(1, 500, size=(3000, 4)),
            "to_bolt": rng.uniform(0, 50, 3000), "full_nodes": 3000,
            "full_p99": np.full(4, 450.0)}


def test_downsample_keeps_one_node_per_cube(fake_bracket):
    p = fake_bracket["points"]
    keep = downsample(p, cell=10.0)
    cubes = np.floor(p[keep] / 10.0)
    assert len(np.unique(cubes, axis=0)) == len(keep) == len(np.unique(np.floor(p / 10.0), axis=0))


def test_coarsen_keeps_arrays_lined_up(fake_bracket):
    c = coarsen(fake_bracket, cell=10.0)
    n = len(c["points"])
    assert n < 3000
    assert c["surf"].shape == (n,) and c["stress"].shape == (n, 4) and c["to_bolt"].shape == (n,)
    assert c["full_nodes"] == 3000 and c["full_p99"].shape == (4,)
    # every kept node is one of the original nodes, with its own stress
    i = np.flatnonzero((fake_bracket["points"] == c["points"][0]).all(axis=1))[0]
    assert np.allclose(fake_bracket["stress"][i], c["stress"][0])


def test_log_target_round_trip():
    stress = np.array([0.0, 1.0, 100.0, 2500.0])
    assert np.allclose(from_target(to_target(stress)), stress)


def test_graph_shapes(fake_bracket):
    c = coarsen(fake_bracket, cell=5.0)
    g = build_graph_simjeb(c)
    n = len(c["points"])
    assert g.x.shape == (n, 5) and g.edge_attr.shape[1] == 4 and g.y.shape == (n, 4)
    pairs = set(map(tuple, g.edge_index.T.tolist()))
    assert all((b, a) in pairs for a, b in pairs)


def test_metrics(fake_bracket):
    s = fake_bracket["stress"]
    rel, p99 = metrics(s, s)
    assert np.allclose(rel, 0) and np.allclose(p99, 0)
    rel, p99 = metrics(s, 0.8 * s)
    assert np.allclose(rel, 0.2) and np.allclose(p99, -20)


def test_read_results_csv_finds_the_bolted_nodes():
    cols = ["id", "surf", "x", "y", "z"] + [f"{c}_{k}" for c in LOAD_CASES
                                            for k in ["xdisp", "ydisp", "zdisp", "magdisp", "stress"]]
    rows = []
    for i, moves in enumerate([0.0, 0.0, 0.3]):          # nodes 0 and 1 are bolted
        values = [i, 1, i, 0, 0] + [moves, 0, 0, moves, 10 * (i + 1)] * 4
        rows.append(",".join(map(str, values)))
    points, surf, stress, fixed = read_results_csv(io.StringIO("\n".join([",".join(cols)] + rows)))
    assert points.shape == (3, 3) and stress.shape == (3, 4)
    assert fixed.tolist() == [True, True, False]
    assert np.allclose(stress[:, 0], [10, 20, 30])
