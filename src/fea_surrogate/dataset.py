"""Generate, save and load the 2D plate dataset.

Each design is one .npz file in data/plates/ holding the mesh, the load and
the FEA stress field. data/plates/index.csv has one summary row per design.
"""
import csv
from pathlib import Path

import numpy as np

from .geometry import make_mesh, random_design
from .solver import solve_plate

LOAD_MPA = 10.0       # size of the edge traction; only its direction varies
CLAMP_ZONE_MM = 5.0   # ignore stresses this close to the clamped edge


def peak_stress(points, von_mises, clamp_zone=CLAMP_ZONE_MM):
    """Highest von Mises stress and its node, away from the clamped edge.

    The clamped corners are singular (the stress there grows without limit
    as the mesh is refined), so they are left out, as an engineer would.
    """
    keep = np.where(points[:, 0] > clamp_zone)[0]
    i = keep[np.argmax(von_mises[keep])]
    return von_mises[i], i


def make_sample(rng, n_holes, r_min=3.0, r_max=9.0, hole_elements=32):
    """One random design, meshed and solved. Returns a dict of arrays."""
    design = random_design(rng, n_holes, r_min=r_min, r_max=r_max)
    mesh = make_mesh(design, hole_elements)
    angle = rng.uniform(-180.0, 180.0)                 # load direction, degrees
    load = LOAD_MPA * np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
    result = solve_plate(mesh, load=tuple(load), support="clamped")
    peak, peak_node = peak_stress(mesh["points"], result["von_mises"])
    return {
        **mesh,
        **result,
        "holes": np.array(design.holes).reshape(-1, 3),
        "load": load,
        "load_angle": angle,
        "peak": peak,
        "peak_node": peak_node,
    }


def generate(folder, n_designs, seed, holes=(1, 2, 3), r_min=3.0, r_max=9.0):
    """Make n_designs samples into folder, with index.csv. Returns the index rows."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_designs):
        n_holes = int(rng.choice(holes))
        s = make_sample(rng, n_holes, r_min, r_max)
        name = f"plate_{k:04d}.npz"
        np.savez_compressed(folder / name, **s)
        rows.append({"file": name, "n_holes": n_holes,
                     "min_radius": s["holes"][:, 2].min(),
                     "max_radius": s["holes"][:, 2].max(),
                     "load_angle": round(s["load_angle"], 2),
                     "nodes": len(s["points"]),
                     "peak_mpa": round(float(s["peak"]), 2)})
    with open(folder / "index.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return rows


def load_sample(path):
    """Load one saved design as a dict of numpy arrays."""
    with np.load(path) as data:
        return {key: data[key] for key in data.files}
    