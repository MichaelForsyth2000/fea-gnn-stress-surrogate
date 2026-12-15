"""How much faster is the GNN than FEA? (about 1 minute)

Times each stage for 50 test designs:
  mesh       gmsh meshing (both FEA and the GNN need a mesh)
  fea        scikit-fem assembly + solve + stress recovery
  graph      turning the mesh into a GNN graph (incl. plain-plate prior)
  gnn_one    one GNN forward pass for one design
  gnn_batch  GNN forward pass per design when 50 designs go in one batch

Writes results/speed.csv and figures/speed.png
"""
import csv
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch_geometric.data import Batch

from fea_surrogate.baselines import load_folder, make_splits
from fea_surrogate.geometry import Design, make_mesh
from fea_surrogate.gnn import MeshGNN, build_graph, pick_device
from fea_surrogate.solver import solve_plate

main, main_rows = load_folder("data/plates/main")
test = [main[i] for i in make_splits(main_rows)["random"][1]][:50]
build_graph(test[0])                         # warm up (solves the plain-plate prior once)


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()             # wait for the GPU to really finish


def timed(fn):
    start = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - start


t = {k: [] for k in ["mesh", "fea", "graph"]}
graphs = []
for s in test:
    design = Design(holes=tuple(map(tuple, s["holes"])))
    mesh, dt = timed(lambda: make_mesh(design, hole_elements=32))
    t["mesh"].append(dt)
    _, dt = timed(lambda: solve_plate(mesh, load=tuple(s["load"])))
    t["fea"].append(dt)
    g, dt = timed(lambda: build_graph(s))
    t["graph"].append(dt)
    graphs.append(g)

rows = [{"stage": k, "device": "cpu", "ms_per_design": 1000 * np.median(v)}
        for k, v in t.items()]

devices = [torch.device("cpu")] + ([pick_device()] if pick_device().type != "cpu" else [])
for device in devices:
    model = MeshGNN(n_layers=10).to(device).eval()
    model.load_state_dict(torch.load("models/gnn_random.pt", map_location=device))
    with torch.no_grad():
        one = [g.to(device) for g in graphs]
        for g in one[:3]:
            model(g)                         # warm up
        sync(device)
        times = []
        for g in one:
            _, dt = timed(lambda: (model(g), sync(device)))
            times.append(dt)
        batch = Batch.from_data_list(one)
        model(batch)
        sync(device)
        _, dt = timed(lambda: (model(batch), sync(device)))
    rows.append({"stage": "gnn_one", "device": device.type,
                 "ms_per_design": 1000 * np.median(times)})
    rows.append({"stage": "gnn_batch", "device": device.type,
                 "ms_per_design": 1000 * dt / len(one)})

print(f"{'stage':10s} {'device':6s} {'ms per design':>14s}")
for r in rows:
    print(f"{r['stage']:10s} {r['device']:6s} {r['ms_per_design']:14.2f}")

fea = next(r["ms_per_design"] for r in rows if r["stage"] == "fea")
graph = next(r["ms_per_design"] for r in rows if r["stage"] == "graph")
best = min(r["ms_per_design"] for r in rows if r["stage"].startswith("gnn"))
print(f"\nFEA solve vs GNN (graph + best forward pass): "
      f"{fea:.1f} ms vs {graph + best:.1f} ms -> {fea / (graph + best):.1f}x")

with open("results/speed.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    for r in rows:
        writer.writerow({**r, "ms_per_design": round(r["ms_per_design"], 2)})

fig, ax = plt.subplots(figsize=(8, 3.5))
labels = [f"{r['stage']} ({r['device']})" for r in rows]
ax.barh(labels, [r["ms_per_design"] for r in rows])
ax.set_xscale("log")
ax.set_xlabel("milliseconds per design (log scale)")
ax.set_title("Time per 2D design: FEA vs GNN")
ax.invert_yaxis()
fig.tight_layout()
fig.savefig("figures/speed.png", dpi=150)
print("saved results/speed.csv and figures/speed.png")
