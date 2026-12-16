"""Surrogate-assisted design: make the plate as light as possible while
keeping peak stress under a limit, with the GNN doing the screening.

The load case is the cantilever bracket: left edge clamped, 10 MPa
downwards on the right edge. Each candidate has 3 holes; mass saved = hole
area. The GNN screens thousands of candidates, the best few it thinks are
safe are re-checked with real FEA, and we compare against spending the
same computer time on FEA alone.

    python3 scripts/optimise_holes.py --candidates 2000 --limit 200

Writes results/optimisation.csv, results/best_hole_design.json and
figures/optimisation.png
"""
import argparse
import csv
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import torch

from fea_surrogate.dataset import peak_stress
from fea_surrogate.geometry import make_mesh, random_design
from fea_surrogate.gnn import MeshGNN, pick_device, predict
from fea_surrogate.solver import solve_plate

parser = argparse.ArgumentParser()
parser.add_argument("--candidates", type=int, default=2000)
parser.add_argument("--limit", type=float, default=200.0, help="peak stress limit, MPa")
parser.add_argument("--check", type=int, default=20, help="top designs re-checked by FEA")
args = parser.parse_args()
LOAD = (0.0, -10.0)                       # MPa, straight down on the right edge


def hole_area(design):
    return sum(np.pi * r**2 for _, _, r in design.holes)


def fea_peak(design, mesh=None):
    mesh = mesh or make_mesh(design, hole_elements=32)
    result = solve_plate(mesh, load=LOAD)
    return float(peak_stress(mesh["points"], result["von_mises"])[0]), mesh, result


device = pick_device()
model = MeshGNN(n_layers=10).to(device)
model.load_state_dict(torch.load("models/gnn_random.pt", map_location=device))

# 1. GNN screening
rng = np.random.default_rng(42)
start = time.time()
screened = []
for _ in range(args.candidates):
    design = random_design(rng, 3)
    mesh = make_mesh(design, hole_elements=32)
    zeros = np.zeros(len(mesh["points"]))     # no FEA answer here: placeholders
    sample = {**mesh, "load": np.array(LOAD), "sxx": zeros, "syy": zeros, "sxy": zeros}
    vm = predict(model, sample, device)
    screened.append((design, float(peak_stress(mesh["points"], vm)[0])))
screen_time = time.time() - start
print(f"GNN screened {args.candidates} designs in {screen_time:.0f} s")

# 2. FEA check of the lightest designs the GNN thinks are safe
safe = sorted((s for s in screened if s[1] <= args.limit),
              key=lambda s: -hole_area(s[0]))[:args.check]
start = time.time()
checked = [(d, gnn, fea_peak(d)[0]) for d, gnn in safe]
check_time = time.time() - start
really_safe = [c for c in checked if c[2] <= args.limit]
print(f"{len(safe)} lightest 'safe' picks re-checked with FEA in {check_time:.0f} s: "
      f"{len(really_safe)} truly under {args.limit:.0f} MPa")
best_gnn = max(really_safe, key=lambda c: hole_area(c[0])) if really_safe else None
if best_gnn:                                  # saved for the topology optimisation step
    with open("results/best_hole_design.json", "w") as f:
        json.dump({"holes": [[float(v) for v in h] for h in best_gnn[0].holes],
                   "hole_area_mm2": hole_area(best_gnn[0]),
                   "fea_peak_mpa": best_gnn[2]}, f, indent=2)

# 3. Same total time spent on FEA alone (random search)
budget = screen_time + check_time
rng = np.random.default_rng(7)
start, fea_only = time.time(), []
while time.time() - start < budget:
    d = random_design(rng, 3)
    fea_only.append((d, fea_peak(d)[0]))
fea_safe = [s for s in fea_only if s[1] <= args.limit]
best_fea = max(fea_safe, key=lambda s: hole_area(s[0])) if fea_safe else None
print(f"FEA alone in the same {budget:.0f} s: {len(fea_only)} designs")

rows = []
for name, best in [("GNN screen + FEA check", best_gnn), ("FEA-only random search", best_fea)]:
    if best is None:
        rows.append({"method": name, "hole_area_mm2": 0, "fea_peak_mpa": np.nan})
        continue
    rows.append({"method": name, "hole_area_mm2": round(hole_area(best[0]), 1),
                 "fea_peak_mpa": round(best[-1], 1)})
    print(f"{name:24s} best: {hole_area(best[0]):.0f} mm2 of holes "
          f"({100 * hole_area(best[0]) / 4000:.1f}% lighter), FEA peak {best[-1]:.0f} MPa")
rows.append({"method": "budget (s)", "hole_area_mm2": round(budget, 1), "fea_peak_mpa": ""})
with open("results/optimisation.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

# figure: GNN vs FEA on the checked designs, and the best GNN-found design
fig = plt.figure(figsize=(12, 4.2))
ax = fig.add_subplot(1, 2, 1)
g = [c[1] for c in checked]
f = [c[2] for c in checked]
ax.scatter(g, f)
lims = [min(g + f) * 0.95, max(g + f) * 1.05]
ax.plot(lims, lims, "k--", lw=1)
ax.axhline(args.limit, color="r", lw=1, label=f"limit {args.limit:.0f} MPa")
ax.set_xlabel("GNN predicted peak (MPa)")
ax.set_ylabel("FEA peak (MPa)")
ax.set_title("Lightest designs the GNN called safe")
ax.legend()
if best_gnn:
    peak, mesh, result = fea_peak(best_gnn[0])
    p = mesh["points"]
    ax = fig.add_subplot(1, 2, 2)
    tc = ax.tripcolor(p[:, 0], p[:, 1], mesh["triangles"], result["von_mises"],
                      shading="gouraud", cmap="inferno", vmax=args.limit)
    ax.set_title(f"Best verified design: {hole_area(best_gnn[0]):.0f} mm2 removed, "
                 f"FEA peak {peak:.0f} MPa", fontsize=9)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.colorbar(tc, ax=ax, shrink=0.7)
fig.tight_layout()
fig.savefig("figures/optimisation.png", dpi=150)
print("saved results/optimisation.csv and figures/optimisation.png")
