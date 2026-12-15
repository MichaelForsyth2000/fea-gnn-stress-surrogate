"""Train the mesh GNN on one split and test it on unseen designs.

    python3 scripts/train_gnn.py --split random
    python3 scripts/train_gnn.py --split held_out_3_holes
    python3 scripts/train_gnn.py --split big_holes
    add --pure to train without the plain-plate physics prior

Writes models/gnn_<name>.pt, results/gnn_<name>.csv and
figures/gnn_<name>_example.png, where <name> is the split (+ "_pure")
"""
import argparse
import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch_geometric.loader import DataLoader

from fea_surrogate.baselines import field_metrics, load_folder, make_splits, summarise
from fea_surrogate.gnn import MeshGNN, build_graph, pick_device, predict

parser = argparse.ArgumentParser()
parser.add_argument("--split", default="random",
                    choices=["random", "held_out_3_holes", "big_holes"])
parser.add_argument("--epochs", type=int, default=60)
parser.add_argument("--layers", type=int, default=10)
parser.add_argument("--hidden", type=int, default=64)
parser.add_argument("--pure", action="store_true",
                    help="no plain-plate physics prior")
args = parser.parse_args()
name = args.split + ("_pure" if args.pure else "")
torch.manual_seed(0)

main, main_rows = load_folder("data/plates/main")
splits = make_splits(main_rows)
if args.split == "random":
    train = [main[i] for i in splits["random"][0]]
    test = [main[i] for i in splits["random"][1]]
elif args.split == "held_out_3_holes":
    train = [main[i] for i in splits["held_out_3"][0]]
    test = [main[i] for i in splits["held_out_3"][1]]
else:
    train, test = main, load_folder("data/plates/big_holes")[0]

device = pick_device()
print(f"{name}: {len(train)} train, {len(test)} test designs, on {device}")
loader = DataLoader([build_graph(s) for s in train], batch_size=8, shuffle=True)
model = MeshGNN(hidden=args.hidden, n_layers=args.layers,
                physics=not args.pure).to(device)
optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
schedule = torch.optim.lr_scheduler.OneCycleLR(
    optimiser, max_lr=1e-3, total_steps=args.epochs * len(loader))

start = time.time()
for epoch in range(1, args.epochs + 1):
    model.train()
    total = 0.0
    for batch in loader:
        batch = batch.to(device)
        error = (model(batch) - batch.y)[batch.mask]     # skip nodes by the clamp
        loss = (error ** 2).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
        total += loss.item()
    if epoch % 5 == 0 or epoch == 1:
        print(f"epoch {epoch:3d}  loss {total / len(loader):.5f}  "
              f"({time.time() - start:.0f} s)")

Path("models").mkdir(exist_ok=True)
torch.save(model.state_dict(), f"models/gnn_{name}.pt")

# test on designs the model has never seen
predictions = [predict(model, s, device) for s in test]
metrics = [field_metrics(s, p) for s, p in zip(test, predictions)]
summary = summarise(metrics)
print(f"\nGNN ({name}): field error {summary['rel_l2_pct']:.1f}%, "
      f"peak error {summary['peak_abs_err_pct']:.1f}%, "
      f"peak within 5 mm {summary['peak_within_5mm_pct']:.0f}%")

with open(f"results/gnn_{name}.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["design", "rel_l2", "peak_err_pct", "peak_dist_mm"])
    for k, m in enumerate(metrics):
        writer.writerow([k, round(m["rel_l2"], 4), round(m["peak_err"], 2),
                         round(m["peak_dist"], 2)])

# picture: the test design with the median field error
k = int(np.argsort([m["rel_l2"] for m in metrics])[len(metrics) // 2])
s, pred = test[k], predictions[k]
p, tri = s["points"], s["triangles"]
fig, axes = plt.subplots(3, 1, figsize=(7, 8))
vmax = s["von_mises"][p[:, 0] > 5].max()
for ax, field, title in [(axes[0], s["von_mises"], "FEA (truth)"),
                         (axes[1], pred, "GNN prediction"),
                         (axes[2], pred - s["von_mises"], "GNN minus FEA")]:
    if title.startswith("GNN minus"):
        lim = np.abs(field).max()
        tc = ax.tripcolor(p[:, 0], p[:, 1], tri, field, shading="gouraud",
                          cmap="RdBu_r", vmin=-lim, vmax=lim)
    else:
        tc = ax.tripcolor(p[:, 0], p[:, 1], tri, field, shading="gouraud",
                          cmap="inferno", vmin=0, vmax=vmax)
    ax.set_title(f"{title} (MPa)", fontsize=10)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.colorbar(tc, ax=ax, shrink=0.8)
fig.suptitle(f"Typical unseen design ({name}): field error "
             f"{100 * metrics[k]['rel_l2']:.1f}%, peak error {metrics[k]['peak_err']:+.1f}%")
fig.tight_layout()
fig.savefig(f"figures/gnn_{name}_example.png", dpi=150)
print(f"saved models/gnn_{name}.pt, results/gnn_{name}.csv, "
      f"figures/gnn_{name}_example.png")