"""Conformal safety margin on the GNN's peak stress (about 2-3 minutes).

The GNN sometimes underestimates peak stress (2 of 20 'safe' picks in step 8
were really over the limit). Split conformal prediction gives a calibrated
margin: on held-back designs, look at true_peak / predicted_peak, and take
the ceil((n+1)(1-alpha))-th smallest ratio as q. Then 'predicted x q' is an
upper bound that holds for about (1-alpha) of new designs - IF they are like
the calibration designs (exchangeable). We test that assumption honestly on
big holes the model never saw.

Then step 8 is re-run with the margin: a design only counts as safe if
predicted peak x q <= limit.

Writes results/conformal.csv and figures/conformal.png
"""
import csv
import time

import matplotlib.pyplot as plt
import numpy as np
import torch

from fea_surrogate.baselines import load_folder, make_splits
from fea_surrogate.dataset import peak_stress
from fea_surrogate.geometry import make_mesh, random_design
from fea_surrogate.gnn import MeshGNN, pick_device, predict
from fea_surrogate.solver import solve_plate

ALPHA = 0.1                      # 90% one-sided bound
LIMIT, LOAD = 200.0, (0.0, -10.0)

device = pick_device()
model = MeshGNN(n_layers=10).to(device)
model.load_state_dict(torch.load("models/gnn_random.pt", map_location=device))


def ratios(samples):
    """true peak / predicted peak for each design (> 1 means the GNN was low)."""
    out = []
    for s in samples:
        pred, _ = peak_stress(s["points"], predict(model, s, device))
        out.append(float(s["peak"]) / pred)
    return np.array(out)


def conformal_q(r, alpha=ALPHA):
    k = int(np.ceil((len(r) + 1) * (1 - alpha)))
    return np.sort(r)[min(k, len(r)) - 1]


# 1. ratios on designs the random-split model never trained on
main, main_rows = load_folder("data/plates/main")
test = [main[i] for i in make_splits(main_rows)["random"][1]]   # 140, same distribution
big, _ = load_folder("data/plates/big_holes")                   # 100, bigger holes
r_test, r_big = ratios(test), ratios(big)

# 2. coverage, averaged over 200 random calibration / test halves
rng = np.random.default_rng(0)
cover_in, cover_big, qs = [], [], []
for _ in range(200):
    order = rng.permutation(len(r_test))
    cal, held = r_test[order[:70]], r_test[order[70:]]
    q = conformal_q(cal)
    qs.append(q)
    cover_in.append(np.mean(held <= q))
    cover_big.append(np.mean(r_big <= q))
q_all = conformal_q(r_test)                      # final margin uses all 140
print(f"margin q (90%): {q_all:.3f}  (median over halves {np.median(qs):.3f})")
print(f"coverage on unseen designs like the training ones: {100 * np.mean(cover_in):.1f}%")
print(f"coverage on bigger holes than ever trained on:     {100 * np.mean(cover_big):.1f}%")

# 3. step 8 again, with the margin
rng = np.random.default_rng(42)                  # same 2000 candidates as step 8
start = time.time()
screened = []
for _ in range(2000):
    design = random_design(rng, 3)
    mesh = make_mesh(design, hole_elements=32)
    zeros = np.zeros(len(mesh["points"]))
    sample = {**mesh, "load": np.array(LOAD), "sxx": zeros, "syy": zeros, "sxy": zeros}
    pred = float(peak_stress(mesh["points"], predict(model, sample, device))[0])
    screened.append((design, pred))
area = lambda d: sum(np.pi * r**2 for _, _, r in d.holes)

rows = [{"check": "margin q (90%)", "value": round(q_all, 3)},
        {"check": "coverage, same-distribution designs (%)", "value": round(100 * np.mean(cover_in), 1)},
        {"check": "coverage, bigger holes (%)", "value": round(100 * np.mean(cover_big), 1)}]
for label, margin in [("no margin", 1.0), ("conformal margin", q_all)]:
    picks = sorted((s for s in screened if s[1] * margin <= LIMIT),
                   key=lambda s: -area(s[0]))[:20]
    fea = []
    for d, _ in picks:
        m = make_mesh(d, hole_elements=32)
        fea.append(float(peak_stress(m["points"], solve_plate(m, load=LOAD)["von_mises"])[0]))
    safe = [(d, p) for (d, _), p in zip(picks, fea) if p <= LIMIT]
    best = max((area(d) for d, _ in safe), default=0.0)
    print(f"{label:17s}: {len(safe)}/{len(picks)} lightest picks truly safe, "
          f"best verified {best:.0f} mm2 removed")
    rows += [{"check": f"{label}: picks checked", "value": len(picks)},
             {"check": f"{label}: truly safe", "value": len(safe)},
             {"check": f"{label}: best verified hole area mm2", "value": round(best, 1)}]
print(f"(screening + checks took {time.time() - start:.0f} s)")

with open("results/conformal.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["check", "value"])
    writer.writeheader()
    writer.writerows(rows)

fig, ax = plt.subplots(figsize=(8, 4))
bins = np.linspace(min(r_test.min(), r_big.min()), max(r_test.max(), r_big.max()), 40)
ax.hist(r_test, bins, alpha=0.6, label="unseen, same kind of designs")
ax.hist(r_big, bins, alpha=0.6, label="unseen, bigger holes")
ax.axvline(q_all, color="k", ls="--", label=f"90% margin q = {q_all:.2f}")
ax.axvline(1.0, color="0.5", lw=1)
ax.set_xlabel("true peak / GNN predicted peak  (>1: GNN too low, unsafe side)")
ax.set_ylabel("designs")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("figures/conformal.png", dpi=150)
print("saved results/conformal.csv and figures/conformal.png")
