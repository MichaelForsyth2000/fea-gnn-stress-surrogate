"""Generate and save the 3D bracket dataset for the 3D GNN (load with dataset.load_sample).

Each design is a bar 120 mm long and 30 mm wide, with a random thickness
(8-14 mm) and 1-3 random through holes. The left end is clamped and a 1,000 N
force in a random 3D direction acts on the right end, so the stress field
mixes bending in both directions, tension/compression and twisting.
Solved with P2 tets (solver3d), stresses stored at the tet corner nodes.

Each design is one .npz file in data/brackets3d/, plus index.csv.
"""
import csv
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gmsh
import numpy as np

from .dataset import CLAMP_ZONE_MM
from .geometry import random_design
from .part3d import load_part
from .solver3d import solve_part

LENGTH, WIDTH = 120.0, 30.0
FORCE_N = 1000.0
MATERIAL = {"E": 210e3, "nu": 0.3}


def make_bracket(holes, thickness, path):
    """Write a bar with vertical through holes to a CAD file (.brep or .step)."""
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        occ = gmsh.model.occ
        bar = occ.addBox(0, 0, 0, LENGTH, WIDTH, thickness)
        cutters = [(3, occ.addCylinder(x, y, 0, 0, 0, thickness, r)) for x, y, r in holes]
        occ.cut([(3, bar)], cutters)
        occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def random_direction(rng):
    """A random unit vector, uniform over the sphere."""
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def make_sample(rng, n_holes, r_min=3.0, r_max=8.0, mesh_size=4.0, curvature_elements=12):
    """One random 3D bracket, meshed and solved. Returns a dict of arrays."""
    design = random_design(rng, n_holes, width=LENGTH, height=WIDTH, r_min=r_min, r_max=r_max)
    thickness = rng.uniform(8.0, 14.0)
    force = FORCE_N * random_direction(rng)
    with tempfile.TemporaryDirectory() as tmp:
        cad = Path(tmp) / "bracket.brep"
        make_bracket(design.holes, thickness, cad)
        mesh = load_part(cad, mesh_size=mesh_size,
                         curvature_elements=curvature_elements)
    config = {"material": MATERIAL,
              "fixed": [{"axis": "x", "at": "min"}],
              "loads": [{"axis": "x", "at": "max", "force_N": list(force)}]}
    r = solve_part(mesh, config, order=2)
    away = mesh.p[0] > CLAMP_ZONE_MM          # clamped edges are singular, as in 2D
    peak_node = int(np.where(away)[0][np.argmax(r["von_mises"][away])])
    return {
        "points": mesh.p.T, "tets": mesh.t.T,
        "u": r["u"], "von_mises": r["von_mises"],
        **{k: r[k] for k in ["sxx", "syy", "szz", "sxy", "syz", "sxz"]},
        "holes": np.array(design.holes).reshape(-1, 3),
        "thickness": thickness, "force": force,
        "peak": r["von_mises"][peak_node], "peak_node": peak_node,
    }


def _one(job):
    """Worker: one design from its own random seed (so results don't depend on
    how many processes run them)."""
    seed, holes, r_min, r_max = job
    rng = np.random.default_rng(seed)
    n_holes = int(rng.choice(holes))
    return n_holes, make_sample(rng, n_holes, r_min, r_max)


def generate(folder, n_designs, seed, holes=(1, 2, 3), r_min=3.0, r_max=8.0, workers=1):
    """Make n_designs samples into folder, with index.csv. Returns the index rows.

    workers > 1 runs designs in parallel processes (the Mac has several cores)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    seeds = np.random.SeedSequence(seed).spawn(n_designs)
    jobs = [(s, holes, r_min, r_max) for s in seeds]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, (n_holes, s) in enumerate(pool.map(_one, jobs)):
            name = f"bracket_{k:04d}.npz"
            np.savez_compressed(folder / name, **s)
            rows.append({"file": name, "n_holes": n_holes,
                         "min_radius": round(float(s["holes"][:, 2].min()), 2),
                         "max_radius": round(float(s["holes"][:, 2].max()), 2),
                         "thickness": round(float(s["thickness"]), 2),
                         "fx": round(float(s["force"][0]), 1),
                         "fy": round(float(s["force"][1]), 1),
                         "fz": round(float(s["force"][2]), 1),
                         "nodes": len(s["points"]), "peak_mpa": round(float(s["peak"]), 2)})
            if (k + 1) % 50 == 0:
                print(f"  {folder.name}: {k + 1}/{n_designs}")
    with open(folder / "index.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return rows
