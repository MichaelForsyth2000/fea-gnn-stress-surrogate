"""Summary plots of the dataset -> figures/dataset_overview.png"""
import csv

import matplotlib.pyplot as plt

from fea_surrogate.dataset import load_sample


def read_index(folder):
    with open(f"{folder}/index.csv") as f:
        return list(csv.DictReader(f))


main = read_index("data/plates/main")
big = read_index("data/plates/big_holes")

fig = plt.figure(figsize=(12, 7))
ax = fig.add_subplot(2, 2, 1)
for n in (1, 2, 3):
    peaks = [float(r["peak_mpa"]) for r in main if int(r["n_holes"]) == n]
    ax.hist(peaks, bins=30, alpha=0.6, label=f"{n} hole{'s' if n > 1 else ''}")
ax.hist([float(r["peak_mpa"]) for r in big], bins=30, alpha=0.6, label="big holes")
ax.set_xlabel("peak von Mises (MPa), away from clamp")
ax.set_ylabel("designs")
ax.legend()

ax = fig.add_subplot(2, 2, 2)
ax.scatter([float(r["load_angle"]) for r in main],
           [float(r["peak_mpa"]) for r in main], s=6)
ax.set_xlabel("load direction (degrees, 0 = pulling right, -90 = down)")
ax.set_ylabel("peak von Mises (MPa)")

for j, k in enumerate([0, 1]):
    s = load_sample(f"data/plates/main/plate_{k:04d}.npz")
    p = s["points"]
    ax = fig.add_subplot(2, 2, 3 + j)
    tc = ax.tripcolor(p[:, 0], p[:, 1], s["triangles"], s["von_mises"],
                      shading="gouraud", cmap="inferno")
    ax.plot(*p[s["peak_node"]], "c+", ms=10)
    ax.set_title(f"plate_{k:04d}: load at {float(s['load_angle']):.0f} deg, "
                 f"peak {float(s['peak']):.0f} MPa (+)", fontsize=9)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.colorbar(tc, ax=ax, shrink=0.7)
fig.tight_layout()
fig.savefig("figures/dataset_overview.png", dpi=150)
print("saved figures/dataset_overview.png")