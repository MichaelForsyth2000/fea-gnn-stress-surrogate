"""Import the example bracket from STEP and from STL, pick the faces from the
JSON config, and check both routes give the same part."""
import argparse
import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fea_surrogate.part3d import (facet_area, load_config, load_part, part_volume,
                                  select_facets, write_vtu)

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="examples/bracket_loads.json")
args = parser.parse_args()
config = load_config(args.config)

Path("results").mkdir(exist_ok=True)
Path("figures").mkdir(exist_ok=True)

rows = []
meshes = {}
for name in ["bracket.step", "bracket.stl"]:
    start = time.perf_counter()
    mesh = load_part(Path("examples") / name, mesh_size=config["mesh_size"])
    seconds = time.perf_counter() - start
    fixed = np.concatenate([select_facets(mesh, s) for s in config["fixed"]])
    loaded = np.concatenate([select_facets(mesh, s) for s in config["loads"]])
    volume = part_volume(mesh)
    rows.append({
        "file": name,
        "nodes": mesh.p.shape[1],
        "tets": mesh.t.shape[1],
        "volume_mm3": round(volume, 1),
        "fixed_area_mm2": round(facet_area(mesh, fixed), 1),
        "loaded_area_mm2": round(facet_area(mesh, loaded), 1),
        "seconds": round(seconds, 2),
    })
    meshes[name] = (mesh, fixed, loaded)
    print(f"{name:13s} {rows[-1]['nodes']:6d} nodes {rows[-1]['tets']:6d} tets  "
          f"volume {volume:8.1f} mm3  fixed {rows[-1]['fixed_area_mm2']} mm2  "
          f"loaded {rows[-1]['loaded_area_mm2']} mm2  ({seconds:.2f} s)")

exact = 120 * 30 * 10 - np.pi * 6**2 * 10
print(f"exact volume {exact:.1f} mm3 (both routes should be within ~1%)")

with open("results/part_import.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

mesh, fixed, loaded = meshes["bracket.step"]
write_vtu("results/bracket_mesh.vtu", mesh)

fig = plt.figure(figsize=(10, 4))
for k, name in enumerate(meshes):
    mesh, fixed, loaded = meshes[name]
    ax = fig.add_subplot(1, 2, k + 1, projection="3d")
    boundary = mesh.boundary_facets()
    for facets, colour in [(boundary, "lightgrey"), (fixed, "tab:blue"), (loaded, "tab:red")]:
        tri = mesh.facets[:, facets].T
        ax.plot_trisurf(*mesh.p, triangles=tri, color=colour, linewidth=0.1,
                        edgecolor="k", alpha=1.0 if colour != "lightgrey" else 0.35)
    ax.set_title(f"{name}: blue = fixed, red = loaded")
    ax.set_box_aspect((120, 30, 10))
    ax.set_axis_off()
fig.tight_layout()
fig.savefig("figures/part_import.png", dpi=150)
print("saved results/part_import.csv, results/bracket_mesh.vtu, figures/part_import.png")
