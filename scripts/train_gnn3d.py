"""Train the 3D mesh GNN on one split and test it on unseen brackets.

    python3 scripts/train_gnn3d.py --split random
    python3 scripts/train_gnn3d.py --split held_out_3_holes
    python3 scripts/train_gnn3d.py --split big_holes
    add --pure to train without the beam-theory prior

Writes models/gnn3d_<name>.pt, results/gnn3d_<name>.csv and
figures/gnn3d_<name>_example.png
"""
import argparse
import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from skfem import MeshTet
from torch_geometric.loader import DataLoader

from fea_surrogate.baselines import field_metrics, load_folder, make_splits, summarise
from fea_surrogate.gnn import MeshGNN, pick_device
from fea_surrogate.gnn3d import beam_prior, build_graph3d, predict3d, von_mises6

parser = argparse.ArgumentParser()
parser.add_argument("--split", default="random",
                    choices=["random", "held_out_3_holes", "big_holes"])
parser.add_argument("--epochs", type=int, default=40)
parser.add_argument("--layers", type=int, default=10)
parser.add_argument("--hidden", type=int, default=64)
parser.add_argument("--batch", type=int, default=4)
parser.add_argument("--pure", action="store_true", help="no beam-theory prior")
parser.add_argument("--limit", type=int, default=None, help="use only this many designs (quick test)")
args = parser.parse_args()
name = args.split + ("_pure" if args.pure else "")
torch.manual_seed(0)

main, main_rows = load_folder("data/brackets3d")
if args.limit:
    main, main_rows = main[:args.limit], main_rows[:args.limit]
splits = make_splits(main_rows)
if args.split == "random":
    train = [main[i] for i in splits["random"][0]]
    test = [main[i] for i in splits["random"][1]]
elif args.split == "held_out_3_holes":
    train = [main[i] for i in splits["held_out_3"][0]]
    test = [main[i] for i in splits["held_out_3"][1]]
else:
    train, test = main, load_folder("data/brackets3d_big_holes")[0]
    if args.limit:
        test = test[:max(2, args.limit // 5)]

device = pick_device()
print(f"3D {name}: {len(train)} train, {len(test)} test designs, on {device}")
loader = DataLoader([build_graph3d(s) for s in train], batch_size=args.batch, shuffle=True)
model = MeshGNN(hidden=args.hidden, n_layers=args.layers, node_in=12, edge_in=4, out=6,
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
torch.save(model.state_dict(), f"models/gnn3d_{name}.pt")

# test on designs the model has never seen, and compare with beam theory alone
predictions = [predict3d(model, s, device) for s in test]
metrics = [field_metrics(s, p) for s, p in zip(test, predictions)]
beam = [field_metrics(s, von_mises6(beam_prior(s["points"], s["force"], float(s["thickness"]))))
        for s in test]
summary, beam_summary = summarise(metrics), summarise(beam)
print(f"\nbeam theory only: field error {beam_summary['rel_l2_pct']:.1f}%, "
      f"peak error {beam_summary['peak_abs_err_pct']:.1f}%, "
      f"peak within 5 mm {beam_summary['peak_within_5mm_pct']:.0f}%")
print(f"3D GNN ({name}): field error {summary['rel_l2_pct']:.1f}%, "
      f"peak error {summary['peak_abs_err_pct']:.1f}%, "
      f"peak bias {np.mean([m['peak_err'] for m in metrics]):+.1f}%, "
      f"peak within 5 mm {summary['peak_within_5mm_pct']:.0f}%")

Path("results").mkdir(exist_ok=True)
with open(f"results/gnn3d_{name}.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["design", "rel_l2", "peak_err_pct", "peak_dist_mm",
                     "beam_rel_l2", "beam_peak_err_pct"])
    for k, (m, b) in enumerate(zip(metrics, beam)):
        writer.writerow([k, round(m["rel_l2"], 4), round(m["peak_err"], 2),
                         round(m["peak_dist"], 2), round(b["rel_l2"], 4), round(b["peak_err"], 2)])

# picture: the test design with the median field error, top surface view
k = int(np.argsort([m["rel_l2"] for m in metrics])[len(metrics) // 2])
s, pred = test[k], predictions[k]
mesh = MeshTet(np.ascontiguousarray(s["points"].T), np.ascontiguousarray(s["tets"].T))
tri = mesh.facets[:, mesh.boundary_facets()].T
vmax = s["von_mises"][s["points"][:, 0] > 5].max()
fig = plt.figure(figsize=(13, 4))
for j, (field, title) in enumerate([(s["von_mises"], "FEA (truth)"), (pred, "3D GNN prediction"),
                                    (pred - s["von_mises"], "GNN minus FEA")]):
    ax = fig.add_subplot(1, 3, j + 1, projection="3d")
    surf = ax.plot_trisurf(*s["points"].T, triangles=tri, linewidth=0, antialiased=False)
    surf.set_array(field[tri].mean(axis=1))
    if j == 2:
        lim = np.abs(field).max()
        surf.set_cmap("RdBu_r")
        surf.set_clim(-lim, lim)
    else:
        surf.set_cmap("inferno")
        surf.set_clim(0, vmax)
    ax.set_box_aspect(np.ptp(s["points"], axis=0))
    ax.set_axis_off()
    ax.set_title(f"{title} (MPa)", fontsize=10)
    fig.colorbar(surf, ax=ax, shrink=0.6)
fig.suptitle(f"Typical unseen 3D bracket ({name}): field error "
             f"{100 * metrics[k]['rel_l2']:.1f}%, peak error {metrics[k]['peak_err']:+.1f}%")
fig.tight_layout()
Path("figures").mkdir(exist_ok=True)
fig.savefig(f"figures/gnn3d_{name}_example.png", dpi=150)
print(f"saved models/gnn3d_{name}.pt, results/gnn3d_{name}.csv, figures/gnn3d_{name}_example.png")

