"""MeshGraphNet-style graph neural network for plate stress fields.

The FE mesh *is* the graph: mesh nodes are graph nodes, mesh edges are graph
edges. The network passes messages between neighbouring nodes many times,
a little like force passing from element to element.

It predicts the three stress components (sxx, syy, sxy) at every node and
von Mises is calculated from them. Stress components are smooth and change
linearly with the load, so they are easier to learn than von Mises itself.

Physics-informed option: every node is also given the stress it would have
in the same plate WITHOUT holes (from two reference FEA runs, combined for
this load direction). The network then only learns the correction the holes
cause, the same residual idea as the Kienzle + ML hybrid in my machining repo.
"""
from functools import lru_cache

import numpy as np
import torch
from matplotlib.tri import LinearTriInterpolator, Triangulation
from torch import nn
from torch_geometric.data import Data

from .dataset import CLAMP_ZONE_MM
from .geometry import Design, make_mesh
from .solver import solve_plate

STRESS_SCALE = 100.0   # MPa; targets are divided by this
LENGTH_SCALE = 100.0   # mm; positions are divided by this
LOAD_SCALE = 10.0      # MPa


# ---------- plain-plate physics prior ----------

@lru_cache(maxsize=1)
def _plain_plate():
    """Stress interpolators for a hole-free plate under a pure x load and a
    pure y load (solved once, then reused)."""
    mesh = make_mesh(Design(holes=(), mesh_size=1.0))
    tri = Triangulation(mesh["points"][:, 0], mesh["points"][:, 1], mesh["triangles"])
    fields = []
    for load in [(LOAD_SCALE, 0.0), (0.0, LOAD_SCALE)]:
        r = solve_plate(mesh, load=load)
        fields.append([LinearTriInterpolator(tri, r[k]) for k in ("sxx", "syy", "sxy")])
    return fields


def plain_plate_stress(points, load):
    """(N, 3) stresses at points for a hole-free plate with this load.
    The material is linear, so any load direction is a mix of the two."""
    fx, fy = _plain_plate()
    a, b = np.asarray(load) / LOAD_SCALE
    x, y = points[:, 0], points[:, 1]
    return np.column_stack([np.ma.filled(a * fx[i](x, y) + b * fy[i](x, y), 0.0)
                            for i in range(3)])


# ---------- mesh -> graph ----------

def mesh_edges(triangles):
    """Unique mesh edges (each undirected edge once), shape (E, 2)."""
    e = np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    return np.unique(np.sort(e, axis=1), axis=0)


def node_types(points, triangles, width=100.0, height=40.0, tol=1e-6):
    """One-hot node type: interior, clamped edge, loaded edge, free outer
    edge, hole edge. Boundary edges are the ones used by only one triangle."""
    e = np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    edges, counts = np.unique(np.sort(e, axis=1), axis=0, return_counts=True)
    on_boundary = np.zeros(len(points), bool)
    on_boundary[edges[counts == 1].ravel()] = True
    x, y = points[:, 0], points[:, 1]
    left = x < tol * width
    right = x > width * (1 - tol)
    outer = (y < tol * height) | (y > height * (1 - tol))
    t = np.zeros(len(points), int)                         # 0 interior
    t[on_boundary] = 4                                     # hole edge
    t[on_boundary & outer] = 3                             # free top/bottom edge
    t[right] = 2                                           # loaded edge
    t[left] = 1                                            # clamped edge
    return np.eye(5)[t]


def build_graph(sample):
    """Turn one saved design into a PyTorch Geometric graph."""
    p = sample["points"]
    edges = mesh_edges(sample["triangles"])
    senders = np.concatenate([edges[:, 0], edges[:, 1]])     # both directions
    receivers = np.concatenate([edges[:, 1], edges[:, 0]])
    rel = (p[receivers] - p[senders]) / 2.0                  # typical edge ~2 mm
    edge_attr = np.column_stack([rel, np.linalg.norm(rel, axis=1)])
    load = np.broadcast_to(np.asarray(sample["load"]) / LOAD_SCALE, (len(p), 2))
    x = np.column_stack([p / LENGTH_SCALE, load, node_types(p, sample["triangles"])])
    y = np.column_stack([sample["sxx"], sample["syy"], sample["sxy"]]) / STRESS_SCALE
    base = plain_plate_stress(p, sample["load"]) / STRESS_SCALE
    f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
    return Data(x=f(x), edge_index=torch.tensor(np.vstack([senders, receivers])),
                edge_attr=f(edge_attr), y=f(y), base=f(base),
                mask=torch.tensor(p[:, 0] > CLAMP_ZONE_MM))


# ---------- the network ----------

def mlp(n_in, n_out, hidden=64):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(),
                         nn.Linear(hidden, hidden), nn.SiLU(),
                         nn.Linear(hidden, n_out))


class Processor(nn.Module):
    """One round of message passing (with residual connections)."""

    def __init__(self, h):
        super().__init__()
        self.edge_mlp = mlp(3 * h, h, h)
        self.node_mlp = mlp(2 * h, h, h)
        self.edge_norm = nn.LayerNorm(h)
        self.node_norm = nn.LayerNorm(h)

    def forward(self, x, edge_index, e):
        s, r = edge_index
        e = e + self.edge_norm(self.edge_mlp(torch.cat([e, x[s], x[r]], dim=1)))
        summed = torch.zeros_like(x).index_add_(0, r, e)       # sum incoming messages
        x = x + self.node_norm(self.node_mlp(torch.cat([x, summed], dim=1)))
        return x, e


class MeshGNN(nn.Module):
    """Encode -> process (n_layers rounds) -> decode.

    physics=True: the plain-plate stress is an extra input, and the output
    is plain-plate stress + a learned correction.
    """

    def __init__(self, hidden=64, n_layers=12, node_in=9, edge_in=3, out=3,
                 physics=True):
        super().__init__()
        self.physics = physics
        if physics:
            node_in += out
        self.node_enc = mlp(node_in, hidden, hidden)
        self.edge_enc = mlp(edge_in, hidden, hidden)
        self.layers = nn.ModuleList(Processor(hidden) for _ in range(n_layers))
        self.decoder = mlp(hidden, out, hidden)

    def forward(self, data):
        x = torch.cat([data.x, data.base], dim=1) if self.physics else data.x
        x, e = self.node_enc(x), self.edge_enc(data.edge_attr)
        for layer in self.layers:
            x, e = layer(x, data.edge_index, e)
        out = self.decoder(x)
        return out + data.base if self.physics else out


# ---------- helpers ----------

def von_mises(s):
    """von Mises from (N, 3) sxx, syy, sxy (numpy or torch)."""
    sxx, syy, sxy = s[:, 0], s[:, 1], s[:, 2]
    return (sxx**2 - sxx * syy + syy**2 + 3 * sxy**2) ** 0.5


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")         # Apple GPU
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def predict(model, sample, device="cpu"):
    """Predicted von Mises (MPa) at every node of one design."""
    model.eval()
    out = model(build_graph(sample).to(device)).cpu().numpy() * STRESS_SCALE
    return von_mises(out)