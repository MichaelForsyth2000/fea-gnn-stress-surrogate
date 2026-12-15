"""Does the GNN still work on a finer mesh than it was trained on?

Takes 40 test designs from the random split, re-meshes each one about twice
as finely (mesh size 1.25 mm instead of 2.5, 64 elements round each hole),
solves it with FEA, and compares the trained GNN on both meshes.
Real users won't always mesh exactly as the training data did.

Writes results/finer_mesh.csv
"""
import csv

import numpy as np
import torch

from fea_surrogate.baselines import field_metrics, load_folder, make_splits, summarise
from fea_surrogate.dataset import peak_stress
from fea_surrogate.geometry import Design, make_mesh
from fea_surrogate.gnn import MeshGNN, pick_device, predict
from fea_surrogate.solver import solve_plate

main, main_rows = load_folder("data/plates/main")
test = [main[i] for i in make_splits(main_rows)["random"][1]][:40]

device = pick_device()
model = MeshGNN(n_layers=10).to(device)
model.load_state_dict(torch.load("models/gnn_random.pt", map_location=device))

coarse, fine = [], []
for s in test:
    coarse.append(field_metrics(s, predict(model, s, device)))
    design = Design(holes=tuple(map(tuple, s["holes"])), mesh_size=1.25)
    mesh = make_mesh(design, hole_elements=64)
    result = solve_plate(mesh, load=tuple(s["load"]), support="clamped")
    f = {**mesh, **result, "load": s["load"]}
    f["peak"], f["peak_node"] = peak_stress(mesh["points"], result["von_mises"])
    fine.append(field_metrics(f, predict(model, f, device)))

rows = []
for name, m in [("training mesh (2.5 mm)", coarse), ("finer mesh (1.25 mm)", fine)]:
    r = summarise(m)
    rows.append({"mesh": name, **{k: round(float(v), 1) for k, v in r.items()}})
    print(f"{name:24s} field error {r['rel_l2_pct']:.1f}%  peak error "
          f"{r['peak_abs_err_pct']:.1f}%  peak within 5 mm {r['peak_within_5mm_pct']:.0f}%")

with open("results/finer_mesh.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print("saved results/finer_mesh.csv")
