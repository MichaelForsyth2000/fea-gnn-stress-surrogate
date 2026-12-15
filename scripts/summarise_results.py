"""Headline table and figure: every model on every test split.

Reads results/baselines.csv and results/gnn_<split>[_pure].csv
Writes results/headline.csv and figures/headline.png
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SPLITS = ["random", "held_out_3_holes", "big_holes"]
rows = []

with open("results/baselines.csv") as f:
    for r in csv.DictReader(f):
        if r["model"].startswith("peak-only"):
            continue                      # peak-only has no field error
        rows.append({"split": r["split"], "model": "trees: " + r["model"],
                     "field_err_pct": float(r["rel_l2_pct"]),
                     "peak_err_pct": float(r["peak_abs_err_pct"]),
                     "peak_within_5mm_pct": float(r["peak_within_5mm_pct"])})

for split in SPLITS:
    for suffix, model in [("_pure", "GNN (pure)"), ("", "GNN + plain-plate prior")]:
        path = Path(f"results/gnn_{split}{suffix}.csv")
        if not path.exists():
            print(f"missing {path}, skipped")
            continue
        with open(path) as f:
            d = list(csv.DictReader(f))
        rows.append({"split": split, "model": model,
                     "field_err_pct": 100 * np.mean([float(x["rel_l2"]) for x in d]),
                     "peak_err_pct": np.mean([abs(float(x["peak_err_pct"])) for x in d]),
                     "peak_within_5mm_pct": 100 * np.mean([float(x["peak_dist_mm"]) <= 5
                                                           for x in d])})

with open("results/headline.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    for r in rows:
        writer.writerow({k: round(v, 1) if isinstance(v, float) else v for k, v in r.items()})

print(f"{'split':18s} {'model':40s} {'field %':>8s} {'peak %':>7s} {'<5mm %':>7s}")
for r in rows:
    print(f"{r['split']:18s} {r['model']:40s} {r['field_err_pct']:8.1f} "
          f"{r['peak_err_pct']:7.1f} {r['peak_within_5mm_pct']:7.0f}")

models = list(dict.fromkeys(r["model"] for r in rows))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
width = 0.8 / len(models)
x = np.arange(len(SPLITS))
for ax, key, label in [(axes[0], "field_err_pct", "whole-field error (%)"),
                       (axes[1], "peak_err_pct", "mean |peak stress error| (%)")]:
    for j, model in enumerate(models):
        vals = [next((r[key] for r in rows if r["split"] == s and r["model"] == model),
                     np.nan) for s in SPLITS]
        ax.bar(x + (j - (len(models) - 1) / 2) * width, vals, width, label=model)
    ax.set_xticks(x, SPLITS)
    ax.set_ylabel(label)
axes[0].legend(fontsize=8)
fig.suptitle("Unseen designs: random split vs genuinely new geometry")
fig.tight_layout()
fig.savefig("figures/headline.png", dpi=150)
print("\nsaved results/headline.csv and figures/headline.png")