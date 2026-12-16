"""Topology optimisation vs the best hole design (about 30 seconds).

1. Gradient check: analytic sensitivities vs finite differences.
2. SIMP at 50% material (the classic picture).
3. SIMP with exactly the material of the best 3-hole design from step 8,
   then compare stiffness on the same mesh (fair comparison).

Writes results/topopt.csv and figures/topopt.png
"""
import csv
import json

import matplotlib.pyplot as plt
import numpy as np

from fea_surrogate.topopt import Plate, check_gradient, optimise

print(f"gradient check: worst relative difference {check_gradient():.1e}")

plate = Plate()
centres = plate.mesh.p[:, plate.mesh.t].mean(axis=1).T

# the best hole design from step 8, drawn on the same mesh (solid/empty)
best = json.load(open("results/best_hole_design.json"))
holes_density = np.ones(plate.n_elements)
for x, y, r in best["holes"]:
    holes_density[np.hypot(centres[:, 0] - x, centres[:, 1] - y) < r] = 0.0
volfrac = holes_density.mean()
u_holes, c_holes, _ = plate.solve(holes_density)

runs = {}
for name, vf in [("50% material", 0.5), (f"{100 * volfrac:.1f}% material (same as holes)", volfrac)]:
    print(f"SIMP, {name}:")
    rho, u, c, history = optimise(plate, volfrac=vf, iterations=100)
    runs[name] = (rho, u, c, history)

rows = [{"design": "best 3-hole design (step 8)", "material_pct": 100 * volfrac,
         "compliance": c_holes, "end_deflection_mm": plate.end_deflection(u_holes),
         "grey_pct": 0.0}]
for name, (rho, u, c, _) in runs.items():
    rows.append({"design": f"topology optimised, {name}", "material_pct": 100 * rho.mean(),
                 "compliance": c, "end_deflection_mm": plate.end_deflection(u),
                 "grey_pct": 100 * np.mean((rho > 0.1) & (rho < 0.9))})

print(f"\n{'design':52s} {'material':>8s} {'deflection mm':>14s} {'grey %':>7s}")
for r in rows:
    print(f"{r['design']:52s} {r['material_pct']:7.1f}% {r['end_deflection_mm']:14.4f} "
          f"{r['grey_pct']:7.1f}")
same = rows[2]
print(f"\nAt equal material the optimised layout deflects "
      f"{100 * (1 - same['end_deflection_mm'] / rows[0]['end_deflection_mm']):.0f}% less "
      f"than the best hole design.")

with open("results/topopt.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    for r in rows:
        writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})

fig, axes = plt.subplots(2, 2, figsize=(12, 5.5))
pictures = [("Best 3-hole design (step 8)", holes_density)] + \
           [(f"Topology optimised, {n}", runs[n][0]) for n in runs]
for ax, (title, dens) in zip(axes.flat, pictures):
    ax.tripcolor(plate.mesh.p[0], plate.mesh.p[1], plate.mesh.t.T, facecolors=dens,
                 cmap="gray_r", vmin=0, vmax=1)
    ax.set_title(title, fontsize=10)
    ax.set_aspect("equal")
    ax.axis("off")
ax = axes.flat[3]
for n, (_, _, _, history) in runs.items():
    ax.plot(history, label=n)
ax.axhline(c_holes, color="k", ls="--", label="best 3-hole design")
ax.set_yscale("log")
ax.set_xlabel("iteration")
ax.set_ylabel("compliance (lower = stiffer)")
ax.legend(fontsize=8)
fig.suptitle("Topology optimisation (SIMP): clamped left, 10 MPa down on the right edge")
fig.tight_layout()
fig.savefig("figures/topopt.png", dpi=150)
print("saved results/topopt.csv and figures/topopt.png")
