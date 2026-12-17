"""Train the mesh GNN on real SimJEB brackets and test on unseen ones.

    python3 scripts/train_simjeb.py --split official      # authors' test_split_0 (77 brackets)
    python3 scripts/train_simjeb.py --split category      # train on all other shapes, test on one category

There is no beam-theory prior here (the shapes are too varied), so the GNN is
compared with a tree model that sees the same node inputs (position, surface
flag, distance to the bolts) but not the neighbouring geometry. Any gain is
then what message passing over the shape adds.
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from torch_geometric.loader import DataLoader

from fea_surrogate.gnn import MeshGNN, pick_device
from fea_surrogate.simjeb import (LOAD_CASES, build_graph_simjeb, from_target, load_bracket,
                                  coarsen, metrics, read_metadata, to_target)

parser = argparse.ArgumentParser()
parser.add_argument("--split", default="official", choices=["official", "category"])
parser.add_argument("--category", default="butterfly", help="held-out shape for --split category")
parser.add_argument("--epochs", type=int, default=40)
parser.add_argument("--layers", type=int, default=10)
parser.add_argument("--hidden", type=int, default=64)
parser.add_argument("--batch", type=int, default=2)
parser.add_argument("--cell", type=float, default=5.0, help="node spacing in mm used for training")
parser.add_argument("--limit", type=int, default=0, help="use only the first N brackets (quick test)")
args = parser.parse_args()
name = args.split if args.split == "official" else f"category_{args.category}"
torch.manual_seed(0)

meta = read_metadata()
files = sorted(Path("data/simjeb/points").glob("bracket_*.npz"))
if args.limit:
    files = files[:args.limit]
ids = [int(f.stem.split("_")[1]) for f in files]
if args.split == "official":
    is_test = [meta[i]["test_split_0"] == "True" for i in ids]
else:
    is_test = [meta[i]["category"] == args.category for i in ids]
train = [coarsen(load_bracket(f), args.cell) for f, t in zip(files, is_test) if not t]
test = [coarsen(load_bracket(f), args.cell) for f, t in zip(files, is_test) if t]
device = pick_device()
nodes = int(np.median([len(s["points"]) for s in train]))
print(f"SimJEB {name}: {len(train)} train, {len(test)} test brackets, "
      f"median {nodes} nodes at {args.cell:g} mm, on {device}")


def node_inputs(s):
    """Baseline inputs: the GNN's node inputs, without any neighbouring geometry."""
    return np.column_stack([s["points"], s["surf"], s["to_bolt"]])


# baseline: one tree model per load case, also on log stress
t0 = time.time()
rng = np.random.default_rng(0)
picks = [rng.choice(len(s["points"]), 500) for s in train]
X = np.vstack([node_inputs(s)[k] for s, k in zip(train, picks)])
Y = np.vstack([to_target(s["stress"][k]) for s, k in zip(train, picks)])
trees = [HistGradientBoostingRegressor(max_iter=300, random_state=0).fit(X, Y[:, c])
         for c in range(4)]


print(f"tree baseline fitted ({time.time() - t0:.0f} s)")


def tree_predict(s):
    return from_target(np.column_stack([t.predict(node_inputs(s)) for t in trees]))


loader = DataLoader([build_graph_simjeb(s) for s in train], batch_size=args.batch, shuffle=True)
model = MeshGNN(hidden=args.hidden, n_layers=args.layers, node_in=5, edge_in=4, out=4,
                physics=False).to(device)
optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
schedule = torch.optim.lr_scheduler.OneCycleLR(
    optimiser, max_lr=1e-3, total_steps=args.epochs * len(loader))
start = time.time()
for epoch in range(1, args.epochs + 1):
    model.train()
    total = 0.0
    for batch in loader:
        batch = batch.to(device)
        loss = ((model(batch) - batch.y) ** 2).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
        total += loss.item()
    print(f"epoch {epoch:3d}  loss {total / len(loader):.5f}  ({time.time() - start:.0f} s)")
Path("models").mkdir(exist_ok=True)
torch.save(model.state_dict(), f"models/gnn_simjeb_{name}.pt")

rows = []
model.eval()
with torch.no_grad():
    for s in test:
        pred = from_target(model(build_graph_simjeb(s).to(device)).cpu().numpy())
        g_rel, g_p99 = metrics(s["stress"], pred)
        t_rel, t_p99 = metrics(s["stress"], tree_predict(s))
        rows.append([*g_rel, *g_p99, *t_rel, *t_p99])
rows = np.array(rows)
print(f"\n{'load case':10s} {'tree field':>10s} {'GNN field':>10s} {'tree p99':>9s} {'GNN p99':>9s}")
for c, case in enumerate(LOAD_CASES):
    print(f"{case:10s} {100 * rows[:, 8 + c].mean():9.1f}% {100 * rows[:, c].mean():9.1f}% "
          f"{np.abs(rows[:, 12 + c]).mean():8.1f}% {np.abs(rows[:, 4 + c]).mean():8.1f}%")

Path("results").mkdir(exist_ok=True)
with open(f"results/simjeb_{name}.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([f"{m}_{k}_{c}" for m in ["gnn", "tree"] for k in ["rel_l2", "p99_err_pct"]
                     for c in LOAD_CASES])
    for r in rows:
        writer.writerow(np.round(r, 4))
print(f"saved models/gnn_simjeb_{name}.pt and results/simjeb_{name}.csv")
