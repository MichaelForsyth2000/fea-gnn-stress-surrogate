"""Graph building and network shapes for the 2D, 3D and SimJEB GNNs.

These need the optional gnn extra (torch, torch_geometric); without it they
are skipped rather than failing.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from fea_surrogate.gnn import MeshGNN, build_graph, predict  # noqa: E402
from fea_surrogate.gnn3d import beam_prior, build_graph3d, von_mises6  # noqa: E402
from fea_surrogate.solver3d import solve_part  # noqa: E402

from conftest import BAR  # noqa: E402


def is_symmetric(edge_index):
    pairs = set(map(tuple, edge_index.T.tolist()))
    return all((b, a) in pairs for a, b in pairs)


def test_2d_graph_and_network_shapes(sample2d):
    g = build_graph(sample2d)
    n = len(sample2d["points"])
    assert g.x.shape == (n, 9) and g.edge_attr.shape[1] == 3
    assert g.y.shape == (n, 3) and g.base.shape == (n, 3)
    assert is_symmetric(g.edge_index)
    torch.manual_seed(0)
    model = MeshGNN(hidden=16, n_layers=2)
    assert model(g).shape == (n, 3)
    vm = predict(model, sample2d)
    assert vm.shape == (n,) and np.all(vm >= 0)


def test_physics_gnn_starts_from_the_prior(sample2d):
    """With the decoder zeroed, the physics GNN returns exactly the prior."""
    g = build_graph(sample2d)
    model = MeshGNN(hidden=16, n_layers=2)
    for p in model.decoder.parameters():
        torch.nn.init.zeros_(p)
    assert torch.allclose(model(g), g.base)


def test_3d_graph_and_network_shapes(bar_mesh, cantilever_config):
    r = solve_part(bar_mesh, cantilever_config, order=2)
    sample = {"points": bar_mesh.p.T, "tets": bar_mesh.t.T, "thickness": 10.0,
              "force": np.array([0.0, 0.0, -1000.0]), **r}
    g = build_graph3d(sample)
    n = bar_mesh.p.shape[1]
    assert g.x.shape == (n, 12) and g.edge_attr.shape[1] == 4 and g.y.shape == (n, 6)
    assert is_symmetric(g.edge_index)
    model = MeshGNN(hidden=16, n_layers=2, node_in=12, edge_in=4, out=6)
    assert model(g).shape == (n, 6)


def test_beam_prior_matches_fea_away_from_the_ends(bar_mesh, cantilever_config):
    """The 3D GNN's physics prior is close to FEA on a plain bar."""
    r = solve_part(bar_mesh, cantilever_config, order=2)
    p = bar_mesh.p.T
    prior = von_mises6(beam_prior(p, [0, 0, -BAR["force"]], BAR["thickness"]))
    middle = (p[:, 0] > 30) & (p[:, 0] < 90)
    rel = np.linalg.norm(prior[middle] - r["von_mises"][middle]) / np.linalg.norm(r["von_mises"][middle])
    assert rel < 0.05


def test_von_mises6_simple_cases():
    s = np.zeros((2, 6))
    s[0, 0] = 100.0           # uniaxial tension
    s[1, 3] = 100.0           # pure shear
    assert np.allclose(von_mises6(s), [100.0, 100.0 * np.sqrt(3)])
