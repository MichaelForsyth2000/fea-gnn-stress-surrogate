"""Plot six random designs and their meshes -> figures/designs.png"""
import matplotlib.pyplot as plt
import numpy as np

from fea_surrogate.geometry import make_mesh, random_design

rng = np.random.default_rng(0)
fig, axes = plt.subplots(3, 2, figsize=(10, 6))
for ax, n_holes in zip(axes.flat, [0, 1, 1, 2, 2, 3]):
    mesh = make_mesh(random_design(rng, n_holes))
    p, t = mesh["points"], mesh["triangles"]
    ax.triplot(p[:, 0], p[:, 1], t, lw=0.3, color="0.3")
    ax.plot(*p[mesh["left"]].T, "b.", ms=3)
    ax.plot(*p[mesh["right"]].T, "r.", ms=3)
    label = "hole" if n_holes == 1 else "holes"
    ax.set_title(f"{n_holes} {label}: {len(p)} nodes, {len(t)} triangles", fontsize=9)
    ax.set_aspect("equal")
    ax.axis("off")
fig.suptitle("Random plate designs (blue = clamped edge, red = loaded edge)")
fig.tight_layout()
fig.savefig("figures/designs.png", dpi=150)
print("saved figures/designs.png")
