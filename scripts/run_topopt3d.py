"""3D topology optimisation of the example bracket, saved as STEP + STL, then
re-checked with the accurate P2 tet solver.

Uses the same part and JSON config as 3D-1 and 3D-2: left end clamped,
1,000 N down on the right end. Keeps 30% of the material.
"""
import argparse
import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fea_surrogate.part3d import load_config, load_part, part_volume, stl_is_watertight
from fea_surrogate.solver3d import solve_part
from fea_surrogate.topopt3d import Domain, check_gradient, export_solid, optimise, voxel_grid

parser = argparse.ArgumentParser()
parser.add_argument("--part", default="examples/bracket.step")
parser.add_argument("--config", default="examples/bracket_loads.json")
parser.add_argument("--volfrac", type=float, default=0.3)
parser.add_argument("--size", type=float, default=2.0, help="cube size in mm")
parser.add_argument("--iterations", type=int, default=100)
parser.add_argument("--no-projection", action="store_true",
                    help="plain SIMP without the Heaviside projection (the 3D-3 version)")
args = parser.parse_args()

config = load_config(args.config)
part = load_part(args.part, mesh_size=config["mesh_size"])
volume = part_volume(part)
Path("results").mkdir(exist_ok=True)
Path("figures").mkdir(exist_ok=True)

print(f"gradient check (finite differences): worst relative error {check_gradient(part, config):.1e}")

start = time.perf_counter()
domain = Domain(part, config, element_size=args.size)
print(f"{domain.n_elements} cubes ({domain.active.sum()} inside the part), {domain.basis.N} unknowns")
rho, u, c, history = optimise(domain, args.volfrac, iterations=args.iterations,
                              projection=not args.no_projection)
seconds = time.perf_counter() - start
simp_tip = -domain.tip_deflection(u)
grey = ((rho > 0.1) & (rho < 0.9)).sum() / domain.active.sum()

grid = voxel_grid(domain, rho)
export_solid(domain, grid, "results/bracket_topopt.step", "results/bracket_topopt.stl")
watertight = stl_is_watertight("results/bracket_topopt.stl")

# re-check the final solid with quadratic tets, like a real design sign-off
solid = load_part("results/bracket_topopt.step", mesh_size=args.size)
kept = part_volume(solid) / volume
check = solve_part(solid, config, order=2)
tip = -check["u"][:, 2][solid.p[0] > solid.p[0].max() - 1e-6].mean()

# for scale: the original bar slimmed down evenly to the same material (beam theory)
E, nu, L, H, F = config["material"]["E"], config["material"]["nu"], 120.0, 10.0, 1000.0
width = kept * volume / (L * H)
G = E / (2 * (1 + nu))
slim_tip = F * L**3 / (3 * E * width * H**3 / 12) + F * L / (5 / 6 * G * width * H)

print(f"optimised in {seconds:.0f} s; grey cubes {100 * grey:.0f}%")
print(f"final solid: {100 * kept:.1f}% of the material, STL watertight: {watertight}")
print(f"tip deflection: SIMP model {simp_tip:.3f} mm, P2 re-check {tip:.3f} mm")
print(f"same material as an evenly slimmed bar ({width:.1f} mm wide): {slim_tip:.3f} mm "
      f"-> optimised part is {slim_tip / tip:.1f}x stiffer")

with open("results/topopt3d.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["quantity", "value"])
    for row in [("cubes", domain.n_elements), ("unknowns", domain.basis.N),
                ("seconds", round(seconds, 1)), ("grey_pct", round(100 * grey, 1)),
                ("material_kept_pct", round(100 * kept, 1)), ("stl_watertight", watertight),
                ("tip_simp_mm", round(simp_tip, 4)), ("tip_p2_mm", round(tip, 4)),
                ("tip_slim_bar_mm", round(slim_tip, 4)),
                ("peak_von_mises_p2_MPa", round(float(check["von_mises"].max()), 1))]:
        writer.writerow(row)

fig = plt.figure(figsize=(11, 4))
ax = fig.add_subplot(1, 2, 1, projection="3d")
colours = plt.cm.viridis(np.linspace(0.2, 0.9, grid.shape[0]))[:, None, None, :] * np.ones(grid.shape + (1,))
ax.voxels(grid, facecolors=colours, edgecolor="k", linewidth=0.1)
ax.set_box_aspect(grid.shape)
ax.set_title(f"optimised bracket, {100 * kept:.0f}% material\n(clamped at left, load down at right)")
ax.set_axis_off()
ax = fig.add_subplot(1, 2, 2)
ax.plot(history)
ax.set_yscale("log")
ax.set_xlabel("iteration")
ax.set_ylabel("compliance (N mm)")
ax.set_title("SIMP convergence")
fig.tight_layout()
fig.savefig("figures/topopt3d.png", dpi=150)
print("saved results/topopt3d.csv, results/bracket_topopt.step/.stl, figures/topopt3d.png")
