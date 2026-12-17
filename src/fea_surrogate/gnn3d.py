"""3D version of the mesh GNN, for the bracket dataset (dataset3d).

Same MeshGraphNet as gnn.py: tet mesh nodes are graph nodes, tet edges are
graph edges. It predicts all six stress components and von Mises comes from them.

Physics prior: instead of reference FEA runs (the thickness changes from design
to design), every node gets the stress from plain cantilever beam theory for
a bar with no holes:
    axial:   sxx = Fx / A
    bending: sxx -= Fz (L - x)(z - t/2) / Iy  and  -= Fy (L - x)(y - b/2) / Iz
    shear:   sxz, sxy = 1.5 F / A * (1 - (2 d / h)^2)   (parabolic)
The network learns the correction for holes, twisting and the clamped end.
"""
import numpy as np
import torch
from skfem import MeshTet
from torch_geometric.data import Data

from .dataset import CLAMP_ZONE_MM
from .dataset3d import FORCE_N, LENGTH, WIDTH
from .gnn import STRESS_SCALE

LENGTH_SCALE = 100.0
COMPONENTS = ["sxx", "syy", "szz", "sxy", "syz", "sxz"]


def beam_prior(points, force, thickness, length=LENGTH, width=WIDTH):
    """(N, 6) beam-theory stresses for a plain bar (no holes), in MPa."""
    x, y, z = points.T
    fx, fy, fz = force
    b, t = width, thickness
    area = b * t
    iy, iz = b * t**3 / 12, t * b**3 / 12
    arm = length - x
    s = np.zeros((len(points), 6))
    s[:, 0] = fx / area - fz * arm * (z - t / 2) / iy - fy * arm * (y - b / 2) / iz
    s[:, 5] = 1.5 * fz / area * (1 - (2 * (z - t / 2) / t) ** 2)     # sxz
    s[:, 3] = 1.5 * fy / area * (1 - (2 * (y - b / 2) / b) ** 2)     # sxy
    return s


def von_mises6(s):
    """von Mises from (N, 6) sxx, syy, szz, sxy, syz, sxz (numpy or torch)."""
    sxx, syy, szz, sxy, syz, sxz = (s[:, k] for k in range(6))
    return (0.5 * ((sxx - syy)**2 + (syy - szz)**2 + (szz - sxx)**2)
            + 3 * (sxy**2 + syz**2 + sxz**2)) ** 0.5


def tet_edges(tets):
    """Unique tet edges (each undirected edge once), shape (E, 2)."""
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    e = np.vstack([tets[:, list(p)] for p in pairs])
    return np.unique(np.sort(e, axis=1), axis=0)


def node_types3d(points, tets, thickness, tol=1e-6):
    """One-hot node type: interior, clamped face, loaded face, outer face, hole surface."""
    mesh = MeshTet(np.ascontiguousarray(points.T), np.ascontiguousarray(tets.T))
    on_boundary = np.zeros(len(points), bool)
    on_boundary[np.unique(mesh.facets[:, mesh.boundary_facets()])] = True
    x, y, z = points.T
    outer = (y < tol * WIDTH) | (y > WIDTH * (1 - tol)) | (z < tol * thickness) | \
        (z > thickness * (1 - tol))
    t = np.zeros(len(points), int)
    t[on_boundary] = 4                      # hole surface
    t[on_boundary & outer] = 3              # top, bottom and sides
    t[x > LENGTH * (1 - tol)] = 2           # loaded end
    t[x < tol * LENGTH] = 1                 # clamped end
    return np.eye(5)[t]


def build_graph3d(sample):
    """Turn one saved 3D design into a PyTorch Geometric graph."""
    p, tets = sample["points"], sample["tets"]
    thickness, force = float(sample["thickness"]), np.asarray(sample["force"])
    edges = tet_edges(tets)
    senders = np.concatenate([edges[:, 0], edges[:, 1]])
    receivers = np.concatenate([edges[:, 1], edges[:, 0]])
    rel = (p[receivers] - p[senders]) / 4.0                 # typical edge ~4 mm
    edge_attr = np.column_stack([rel, np.linalg.norm(rel, axis=1)])
    n = len(p)
    x = np.column_stack([p / LENGTH_SCALE,
                         np.broadcast_to(force / FORCE_N, (n, 3)),
                         np.full(n, thickness / 10.0),
                         node_types3d(p, tets, thickness)])
    y = np.column_stack([sample[k] for k in COMPONENTS]) / STRESS_SCALE
    base = beam_prior(p, force, thickness) / STRESS_SCALE
    f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
    return Data(x=f(x), edge_index=torch.tensor(np.vstack([senders, receivers])),
                edge_attr=f(edge_attr), y=f(y), base=f(base),
                mask=torch.tensor(p[:, 0] > CLAMP_ZONE_MM))


@torch.no_grad()
def predict3d(model, sample, device="cpu"):
    """Predicted von Mises (MPa) at every node of one 3D design."""
    model.eval()
    out = model(build_graph3d(sample).to(device)).cpu().numpy() * STRESS_SCALE
    return von_mises6(out)
