"""SimJEB: 381 real jet-engine bracket designs with published FEA results.

Whalen, Beyene and Mueller (2021), "SimJEB: Simulated Jet Engine Bracket
Dataset", arXiv:2105.03534, Harvard Dataverse doi:10.7910/DVN/XFUWJG.
Data: Open Data Commons Attribution licence. CAD: GrabCAD, non-commercial.
The download script puts it in data/simjeb/ (gitignored): never commit it.

Every bracket is in the same frame with the same bolt and pin positions, and
was solved for four load cases (vertical, horizontal, diagonal, torsion), so a
model can learn "geometry -> von Mises" for each case.

The published meshes have 20,000 to 600,000 nodes, too big for a laptop GNN,
and remeshing the real CAD with gmsh often fails (overlapping or periodic
surfaces). So each bracket is turned into a point cloud instead: one FEA node
per 3 mm cube is kept, with its four stresses, and graph edges join each node
to its 12 nearest neighbours.
"""
import csv
import io
import re
import shutil
import ssl
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch_geometric.data import Data

from .gnn import STRESS_SCALE

DATAVERSE = "https://dataverse.harvard.edu/api/access/datafile/"
FILES = {                                   # file ids on Harvard Dataverse
    "all_bracket_metadata.csv": "4639239?format=original",
    "simresults_csv_firsthalf.zip": "4640686",
    "simresults_csv_secondhalf.zip": "4640716",
}
LOAD_CASES = ["ver", "hor", "dia", "tor"]
CELL_MM = 3.0
NEIGHBOURS = 8
TRAIN_CELL_MM = 5.0


def download(folder="data/simjeb"):
    """Download the metadata and the two result zips (about 3.3 GB)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, file_id in FILES.items():
        path = folder / name
        if path.exists():
            print(f"  already have {name}")
            continue
        print(f"  downloading {name} ...")
        part = path.with_suffix(".part")
        request = urllib.request.Request(DATAVERSE + file_id,
                                         headers={"User-Agent": "fea-surrogate-download"})
        with urllib.request.urlopen(request, context=_ssl_context()) as response, \
                open(part, "wb") as f:
            shutil.copyfileobj(response, f, length=1 << 20)
        part.rename(path)


def _ssl_context():
    """Python from python.org on macOS has no root certificates until
    'Install Certificates.command' is run, so use certifi's if it is installed."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def read_metadata(folder="data/simjeb"):
    """One dict per bracket, keyed by bracket id (category, official splits, ...)."""
    with open(Path(folder) / "all_bracket_metadata.csv") as f:
        return {int(r["id"]): r for r in csv.DictReader(f)}


def downsample(points, cell=CELL_MM):
    """Index of one node per cell x cell x cell cube: the node nearest the
    middle of the nodes in that cube."""
    key = np.floor(points / cell).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    count = np.bincount(inv)
    centre = np.column_stack([np.bincount(inv, points[:, k]) / count for k in range(3)])
    dist = np.linalg.norm(points - centre[inv], axis=1)
    order = np.lexsort((dist, inv))
    return order[np.r_[0, np.flatnonzero(np.diff(inv[order])) + 1]]


def read_results_csv(handle):
    """Positions (N, 3), surface flag (N,), von Mises (N, 4) and the fixed
    (bolted) nodes from one result csv. Fixed nodes are the ones that don't
    move in any load case: they are the boundary condition, known before
    any FEA is run, so the model may use them as an input."""
    data = np.genfromtxt(handle, delimiter=",", names=True)
    points = np.column_stack([data["x"], data["y"], data["z"]])
    stress = np.column_stack([data[f"{case}_stress"] for case in LOAD_CASES])
    moves = np.column_stack([data[f"{case}_magdisp"] for case in LOAD_CASES]).max(axis=1)
    return points, data["surf"].astype(bool), stress, moves < 1e-6


def prepare(folder="data/simjeb", out="data/simjeb/points", cell=CELL_MM):
    """Read every result csv straight out of the zips (no unzipping to disk),
    downsample it and save a small .npz per bracket."""
    folder, out = Path(folder), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    done = 0
    for zip_name in ["simresults_csv_firsthalf.zip", "simresults_csv_secondhalf.zip"]:
        if not (folder / zip_name).exists():
            print(f"  {zip_name} not found, skipping")
            continue
        with zipfile.ZipFile(folder / zip_name) as z:
            for member in z.namelist():
                match = re.search(r"(\d+)[^/]*\.csv$", member)
                if not match:
                    continue
                bracket = int(match.group(1))
                target = out / f"bracket_{bracket}.npz"
                if not target.exists():
                    with z.open(member) as raw:
                        points, surf, stress, fixed = read_results_csv(io.TextIOWrapper(raw))
                    keep = downsample(points, cell)
                    to_bolt, _ = cKDTree(points[fixed]).query(points[keep])
                    np.savez_compressed(target, points=points[keep], surf=surf[keep],
                                        stress=stress[keep], to_bolt=to_bolt,
                                        full_nodes=len(points),
                                        full_p99=np.percentile(stress, 99, axis=0))
                done += 1
                if done % 25 == 0:
                    print(f"  {done} brackets prepared")
    return done


def load_bracket(path):
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def coarsen(sample, cell=TRAIN_CELL_MM):
    """Thin a prepared bracket further, e.g. from 3 mm to 5 mm spacing. At
    3 mm a bracket has ~9k nodes and ~120k edges, which is too much memory per
    training step for a laptop GPU; 5 mm gives ~2.4k nodes and ~21k edges,
    about the size of the 3D tet meshes in 3G-2."""
    keep = downsample(sample["points"], cell)
    n = len(sample["points"])
    out = {k: (v[keep] if np.ndim(v) > 0 and len(v) == n else v) for k, v in sample.items()}
    out["cell"] = cell
    return out


def to_target(stress):
    """Stresses span 1 to 1,000+ MPa with sharp spikes at the bolts, so the
    network learns log(1 + stress / 100) instead of raw MPa."""
    return np.log1p(np.maximum(stress, 0) / STRESS_SCALE)


def from_target(y):
    return STRESS_SCALE * np.expm1(y)


def build_graph_simjeb(sample, k=NEIGHBOURS):
    """Point-cloud graph: nodes = kept FEA nodes, edges = k nearest neighbours
    (both directions). Inputs: position, surface flag and distance to the
    nearest bolted node. Targets: log von Mises for the four load cases."""
    p = sample["points"]
    _, near = cKDTree(p).query(p, k=k + 1)
    senders = near[:, 1:].ravel()
    receivers = np.repeat(np.arange(len(p)), k)
    pairs = np.unique(np.sort(np.column_stack([senders, receivers]), axis=1), axis=0)
    senders = np.concatenate([pairs[:, 0], pairs[:, 1]])
    receivers = np.concatenate([pairs[:, 1], pairs[:, 0]])
    rel = (p[receivers] - p[senders]) / float(sample.get("cell", CELL_MM))
    edge_attr = np.column_stack([rel, np.linalg.norm(rel, axis=1)])
    x = np.column_stack([p / 100.0, sample["surf"].astype(float), sample["to_bolt"] / 50.0])
    f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
    return Data(x=f(x), edge_index=torch.tensor(np.vstack([senders, receivers])),
                edge_attr=f(edge_attr), y=f(to_target(sample["stress"])))


def metrics(true, pred):
    """Per load case: whole-field relative error, and % error of the 99th
    percentile stress (the absolute peak sits on singular bolt-hole edges)."""
    rel = np.linalg.norm(pred - true, axis=0) / np.linalg.norm(true, axis=0)
    p99_true, p99_pred = np.percentile(true, 99, axis=0), np.percentile(pred, 99, axis=0)
    return rel, 100 * (p99_pred - p99_true) / p99_true
