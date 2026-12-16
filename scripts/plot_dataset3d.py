"""Overview of the 3D bracket dataset: peak stress by hole count, and two
example designs coloured by von Mises stress."""
import csv

import matplotlib.pyplot as plt
import numpy as np
from skfem import MeshTet

from fea_surrogate.dataset import load_sample


def read_index(folder):
    with open(f"{folder}/index.csv") as f:
        return list(csv.DictReader(f))


main = read_index("data/brackets3d")
big = read_index("data/brackets3d_big_holes")

fig = plt.figure(figsize=(13, 4))
ax = fig.add_subplot(1, 3, 1)
groups = [[float(r["peak_mpa"]) for r in main if int(r["n_holes"]) == h] for h in (1, 2, 3)]
groups.append([float(r["peak_mpa"]) for r in big])
ax.boxplot(groups)
ax.set_xticks([1, 2, 3, 4], ["1 hole", "2 holes", "3 holes", "big holes"])
ax.set_ylabel("peak von Mises (MPa)")
ax.set_title(f"{len(main)} + {len(big)} designs")

for k, name in enumerate(["bracket_0000.npz", "bracket_0001.npz"]):
    s = load_sample(f"data/brackets3d/{name}")
    mesh = MeshTet(np.ascontiguousarray(s["points"].T), np.ascontiguousarray(s["tets"].T))
    tri = mesh.facets[:, mesh.boundary_facets()].T
    ax = fig.add_subplot(1, 3, k + 2, projection="3d")
    surf = ax.plot_trisurf(*s["points"].T, triangles=tri, linewidth=0, antialiased=False)
    surf.set_array(s["von_mises"][tri].mean(axis=1))
    surf.set_cmap("inferno")
    fx, fy, fz = s["force"]
    ax.set_title(f"{len(s['holes'])} holes, t = {float(s['thickness']):.1f} mm\n"
                 f"force ({fx:.0f}, {fy:.0f}, {fz:.0f}) N")
    ax.set_box_aspect(np.ptp(s["points"], axis=0))
    ax.set_axis_off()
    fig.colorbar(surf, ax=ax, shrink=0.6, label="von Mises (MPa)")
fig.tight_layout()
fig.savefig("figures/dataset3d_overview.png", dpi=150)
print("saved figures/dataset3d_overview.png")
