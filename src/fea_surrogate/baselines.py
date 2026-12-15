"""Train/test splits, error metrics and non-GNN baseline models.

The GNN has to beat these to be worth having.
"""
import csv
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .dataset import CLAMP_ZONE_MM, load_sample, peak_stress

MAX_HOLES = 3


# ---------- data and splits ----------

def load_folder(folder):
    """All designs in a folder, plus their index rows."""
    with open(Path(folder) / "index.csv") as f:
        rows = list(csv.DictReader(f))
    return [load_sample(Path(folder) / r["file"]) for r in rows], rows


def make_splits(main_rows, seed=0, test_fraction=0.2):
    """Index lists for the two splits that use only the main set.

    random:      shuffle all 700 designs, 80% train / 20% test
    held_out_3:  train on 1-2 hole designs, test on every 3-hole design
    (the third test, big holes, trains on all of main and tests on big_holes)
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(main_rows))
    n_test = int(test_fraction * len(main_rows))
    holes = np.array([int(r["n_holes"]) for r in main_rows])
    return {
        "random": (order[n_test:], order[:n_test]),
        "held_out_3": (np.where(holes < 3)[0], np.where(holes == 3)[0]),
    }


# ---------- metrics ----------

def field_metrics(sample, predicted):
    """Errors an engineer cares about, for one design.

    rel_l2      whole-field error, ||pred - true|| / ||true||, away from the clamp
    peak_err    signed % error in the peak von Mises stress
    peak_dist   mm between where the model puts the peak and where FEA does
    """
    p, true = sample["points"], sample["von_mises"]
    keep = p[:, 0] > CLAMP_ZONE_MM
    rel_l2 = np.linalg.norm(predicted[keep] - true[keep]) / np.linalg.norm(true[keep])
    true_peak, i_true = peak_stress(p, true)
    pred_peak, i_pred = peak_stress(p, predicted)
    return {"rel_l2": rel_l2,
            "peak_err": 100 * (pred_peak - true_peak) / true_peak,
            "peak_dist": float(np.linalg.norm(p[i_pred] - p[i_true]))}


def summarise(metrics):
    """Average a list of field_metrics dicts (peak error as mean absolute)."""
    return {"rel_l2_pct": 100 * np.mean([m["rel_l2"] for m in metrics]),
            "peak_abs_err_pct": np.mean([abs(m["peak_err"]) for m in metrics]),
            "peak_within_5mm_pct": 100 * np.mean([m["peak_dist"] <= 5 for m in metrics])}


# ---------- baseline 1 and 2: per-node models ----------

def node_features(sample, use_holes=True):
    """One row of features per mesh node.

    Without holes: position and load only (it can learn the plain-plate
    bending pattern but not hole effects).
    With holes: also distance to the nearest hole edge, that hole's radius,
    the direction from its centre, and how many holes there are. These
    are hand-made 'stress concentration' features.
    """
    p = sample["points"]
    load = np.broadcast_to(sample["load"], (len(p), 2))
    cols = [p, load]
    if use_holes:
        h = sample["holes"]                                    # (n, 3) x, y, r
        d = np.hypot(p[:, None, 0] - h[None, :, 0], p[:, None, 1] - h[None, :, 1])
        k = np.argmin(d - h[None, :, 2], axis=1)               # nearest hole
        rows = np.arange(len(p))
        gap = d[rows, k] - h[k, 2]
        dx, dy = p[:, 0] - h[k, 0], p[:, 1] - h[k, 1]
        cols += [np.column_stack([gap, h[k, 2], dx / d[rows, k], dy / d[rows, k],
                                  np.full(len(p), len(h))])]
    return np.column_stack(cols)


def fit_node_model(samples, use_holes=True, nodes_per_design=300, seed=0):
    """Gradient-boosted trees: node features -> von Mises.

    Uses a random subset of nodes from each design to keep training quick.
    """
    rng = np.random.default_rng(seed)
    X, y = [], []
    for s in samples:
        pick = rng.choice(len(s["points"]), nodes_per_design, replace=False)
        X.append(node_features(s, use_holes)[pick])
        y.append(s["von_mises"][pick])
    model = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.1,
                                          random_state=seed)
    return model.fit(np.vstack(X), np.concatenate(y))


def predict_field(model, sample, use_holes=True):
    return np.maximum(model.predict(node_features(sample, use_holes)), 0.0)


# ---------- baseline 3: peak stress only, from design parameters ----------

def design_vector(sample):
    """Fixed-length design description: load + up to 3 holes (x, y, r),
    sorted left to right, with zeros for missing holes.

    This is the usual way to feed a design to a standard ML model, and its
    weakness: a model trained on 1-2 holes has never seen the third slot used.
    """
    h = sample["holes"][np.argsort(sample["holes"][:, 0])]
    padded = np.zeros((MAX_HOLES, 3))
    padded[:len(h)] = h
    return np.concatenate([sample["load"], [len(h)], padded.ravel()])


def fit_peak_model(samples, seed=0):
    X = np.array([design_vector(s) for s in samples])
    y = np.array([float(s["peak"]) for s in samples])
    model = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05,
                                          random_state=seed)
    return model.fit(X, y)
