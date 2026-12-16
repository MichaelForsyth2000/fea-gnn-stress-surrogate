"""Check the 3D solver against beam theory on a plain cantilever.

Bar 120 x 30 x 10 mm, left end clamped, 1,000 N down on the right end.
Timoshenko beam theory (bending + shear) gives the tip deflection, and
sigma = M c / I gives the bending stress on the top face away from the wall.
Then solve the example bracket (same bar with a 12 mm hole) and save it for ParaView.
"""
import csv
import time
from pathlib import Path

import gmsh
import matplotlib.pyplot as plt
import numpy as np

from fea_surrogate.part3d import load_config, load_part, write_vtu
from fea_surrogate.solver3d import point_value, solve_part

L, B, H, F = 120.0, 30.0, 10.0, 1000.0
config = load_config("examples/bracket_loads.json")
E, nu = config["material"]["E"], config["material"]["nu"]

I = B * H**3 / 12
G = E / (2 * (1 + nu))
tip_theory = F * L**3 / (3 * E * I) + F * L / (5 / 6 * G * B * H)
x_check = 30.0
stress_theory = F * (L - x_check) * (H / 2) / I

# plain bar as a STEP file, so it goes through the same import route as a real part
Path("examples").mkdir(exist_ok=True)
gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
gmsh.model.occ.addBox(0, 0, 0, L, B, H)
gmsh.model.occ.synchronize()
gmsh.write("examples/beam.step")
gmsh.finalize()

rows = []
for order in [1, 2]:
    for size in [10.0, 6.0, 4.0, 3.0]:
        mesh = load_part("examples/beam.step", mesh_size=size)
        start = time.perf_counter()
        r = solve_part(mesh, config, order=order)
        seconds = time.perf_counter() - start
        tip = -r["u"][:, 2][mesh.p[0] > L - 1e-6].mean()
        stress = point_value(mesh, r["sxx"], (x_check, B / 2, H))
        rows.append({"order": order, "mesh_size": size, "dofs": r["dofs"],
                     "tip_mm": round(tip, 4), "tip_err_pct": round(100 * (tip / tip_theory - 1), 2),
                     "sxx_MPa": round(stress, 1),
                     "sxx_err_pct": round(100 * (stress / stress_theory - 1), 2),
                     "seconds": round(seconds, 2)})
        print(f"P{order} size {size:4.1f}: {r['dofs']:7d} dofs  tip {tip:.4f} mm "
              f"({rows[-1]['tip_err_pct']:+.1f}%)  sxx {stress:6.1f} MPa "
              f"({rows[-1]['sxx_err_pct']:+.1f}%)  {seconds:.1f} s")
print(f"beam theory: tip {tip_theory:.4f} mm, sxx at x = {x_check:.0f} mm {stress_theory:.1f} MPa")

Path("results").mkdir(exist_ok=True)
with open("results/cantilever_check.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

# the example bracket with its hole, P2 at the finest size
mesh = load_part("examples/bracket.step", mesh_size=3.0)
r = solve_part(mesh, config, order=2)
hole = (mesh.p[0] > 45) & (mesh.p[0] < 75)
peak_hole = r["von_mises"][hole].max()
nominal = F * (L - 60) * (H / 2) / I
print(f"bracket: tip {-r['u'][:, 2][mesh.p[0] > L - 1e-6].mean():.4f} mm, "
      f"peak von Mises near the hole {peak_hole:.1f} MPa (plain bar there {nominal:.1f} MPa)")
write_vtu("results/bracket_stress.vtu", mesh,
          {"displacement": r["u"], "von_mises": r["von_mises"]})

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for order, marker in [(1, "o"), (2, "s")]:
    sub = [row for row in rows if row["order"] == order]
    axes[0].plot([row["dofs"] for row in sub], [row["tip_mm"] for row in sub],
                 marker=marker, label=f"P{order} tets")
    axes[1].plot([row["dofs"] for row in sub], [row["sxx_MPa"] for row in sub],
                 marker=marker, label=f"P{order} tets")
axes[0].axhline(tip_theory, color="k", ls="--", label="beam theory")
axes[1].axhline(stress_theory, color="k", ls="--", label="beam theory")
axes[0].set_ylabel("tip deflection (mm)")
axes[1].set_ylabel(f"bending stress at x = {x_check:.0f} mm (MPa)")
for ax in axes:
    ax.set_xscale("log")
    ax.set_xlabel("unknowns (DOFs)")
    ax.legend()
fig.suptitle("3D cantilever: linear tets lock, quadratic tets match beam theory")
fig.tight_layout()
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/cantilever_check.png", dpi=150)
print("saved results/cantilever_check.csv, results/bracket_stress.vtu, figures/cantilever_check.png")
