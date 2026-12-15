"""Check the solver against the textbook plate-with-a-hole result.

A 200 x 200 mm plate with a 10 mm hole in the middle, pulled with 100 MPa.
Theory (Kirsch, infinite plate): the stress at the top of the hole is 3x
the applied stress. For this finite plate (d/W = 0.05) Howland's correction
gives 3.00. We refine the mesh around the hole and watch the error shrink.

Writes results/kirsch_check.csv and figures/kirsch_check.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fea_surrogate.geometry import Design, make_mesh
from fea_surrogate.solver import solve_plate

STRESS = 100.0                      # MPa applied
d_over_w = 10 / 200
kt_net = 3 - 3.14 * d_over_w + 3.667 * d_over_w**2 - 1.527 * d_over_w**3
KT_THEORY = kt_net / (1 - d_over_w)  # convert net-section Kt to gross stress

design = Design(width=200, height=200, holes=((100, 100, 5),), mesh_size=5)
rows = []
for hole_elements in [16, 32, 64, 128]:
    mesh = make_mesh(design, hole_elements)
    result = solve_plate(mesh, load=(STRESS, 0), support="roller")
    p = mesh["points"]
    top = np.argmin(np.hypot(p[:, 0] - 100, p[:, 1] - 105))   # node at top of hole
    kt = result["sxx"][top] / STRESS
    error = 100 * (kt - KT_THEORY) / KT_THEORY
    rows.append((hole_elements, len(p), kt, error))
    print(f"{hole_elements:4d} elements round hole, {len(p):5d} nodes: "
          f"Kt = {kt:.3f}  (theory {KT_THEORY:.3f}, error {error:+.1f}%)")

Path("results").mkdir(exist_ok=True)
np.savetxt("results/kirsch_check.csv", rows, delimiter=",", fmt="%.4f",
           header="hole_elements,nodes,kt_fea,error_pct", comments="")

# picture of the finest run: zoom on the hole
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
tc = ax[0].tripcolor(p[:, 0], p[:, 1], mesh["triangles"], result["sxx"],
                     shading="gouraud", cmap="viridis")
ax[0].set_xlim(80, 120)
ax[0].set_ylim(80, 120)
ax[0].set_aspect("equal")
ax[0].set_title("sigma_xx near the hole (MPa), 100 MPa applied")
fig.colorbar(tc, ax=ax[0])
n = [r[1] for r in rows]
ax[1].plot(n, [r[2] for r in rows], "o-", label="FEA")
ax[1].axhline(KT_THEORY, color="k", ls="--", label=f"theory {KT_THEORY:.2f}")
ax[1].set_xlabel("number of nodes")
ax[1].set_ylabel("stress concentration factor Kt")
ax[1].set_title("Mesh convergence")
ax[1].legend()
fig.tight_layout()
fig.savefig("figures/kirsch_check.png", dpi=150)
print("saved results/kirsch_check.csv and figures/kirsch_check.png")
