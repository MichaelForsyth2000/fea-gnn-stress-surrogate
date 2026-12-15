"""Solve the six random designs from step 1 and plot von Mises stress.

Left edge clamped, right edge pulled down with 10 MPa (a cantilever bracket).
Writes figures/stress_examples.png
"""
import time

import matplotlib.pyplot as plt
import numpy as np

from fea_surrogate.geometry import make_mesh, random_design
from fea_surrogate.solver import solve_plate

rng = np.random.default_rng(0)
fig, axes = plt.subplots(3, 2, figsize=(10, 6))
for ax, n_holes in zip(axes.flat, [0, 1, 1, 2, 2, 3]):
    mesh = make_mesh(random_design(rng, n_holes))
    start = time.time()
    result = solve_plate(mesh, load=(0.0, -10.0), support="clamped")
    seconds = time.time() - start
    p, vm = mesh["points"], result["von_mises"]
    tc = ax.tripcolor(p[:, 0], p[:, 1], mesh["triangles"], vm,
                      shading="gouraud", cmap="inferno")
    peak = np.argmax(vm)
    ax.plot(*p[peak], "c+", ms=10)
    ax.set_title(f"peak {vm.max():.0f} MPa, solved in {seconds:.2f} s", fontsize=9)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.colorbar(tc, ax=ax, shrink=0.8)
fig.suptitle("Von Mises stress (MPa), left edge clamped, 10 MPa shear on right edge (+ = peak)")
fig.tight_layout()
fig.savefig("figures/stress_examples.png", dpi=150)
print("saved figures/stress_examples.png")
