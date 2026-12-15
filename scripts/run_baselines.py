"""Run the three baselines on the three test splits (about 1 minute).

Writes results/baselines.csv and figures/baselines.png
"""
import csv
import time

import matplotlib.pyplot as plt
import numpy as np

from fea_surrogate.baselines import (field_metrics, fit_node_model,
                                     fit_peak_model, design_vector,
                                     load_folder, make_splits, predict_field,
                                     summarise)

main, main_rows = load_folder("data/plates/main")
big, _ = load_folder("data/plates/big_holes")
splits = make_splits(main_rows)
tests = {
    "random": ([main[i] for i in splits["random"][0]], [main[i] for i in splits["random"][1]]),
    "held_out_3_holes": ([main[i] for i in splits["held_out_3"][0]],
                         [main[i] for i in splits["held_out_3"][1]]),
    "big_holes": (main, big),
}

results = []
for split, (train, test) in tests.items():
    start = time.time()
    for name, use_holes in [("position + load only", False),
                            ("+ nearest-hole features", True)]:
        model = fit_node_model(train, use_holes)
        m = [field_metrics(s, predict_field(model, s, use_holes)) for s in test]
        results.append({"split": split, "model": name, **summarise(m)})

    peak_model = fit_peak_model(train)
    pred = peak_model.predict(np.array([design_vector(s) for s in test]))
    true = np.array([float(s["peak"]) for s in test])
    results.append({"split": split, "model": "peak-only (design vector)",
                    "rel_l2_pct": np.nan,
                    "peak_abs_err_pct": np.mean(100 * np.abs(pred - true) / true),
                    "peak_within_5mm_pct": np.nan})
    print(f"{split}: {len(train)} train, {len(test)} test, {time.time() - start:.0f} s")

print(f"\n{'split':18s} {'model':28s} {'field err %':>11s} {'peak err %':>10s} {'peak <5mm %':>11s}")
for r in results:
    print(f"{r['split']:18s} {r['model']:28s} {r['rel_l2_pct']:11.1f} "
          f"{r['peak_abs_err_pct']:10.1f} {r['peak_within_5mm_pct']:11.0f}")

with open("results/baselines.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    for r in results:
        writer.writerow({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})

# bar chart of peak error per split and model
fig, ax = plt.subplots(figsize=(9, 4))
models = list(dict.fromkeys(r["model"] for r in results))
x = np.arange(len(tests))
for j, model in enumerate(models):
    vals = [r["peak_abs_err_pct"] for r in results if r["model"] == model]
    ax.bar(x + (j - 1) * 0.27, vals, width=0.27, label=model)
ax.set_xticks(x, list(tests))
ax.set_ylabel("mean |peak stress error| (%)")
ax.set_title("Baselines: peak von Mises error on unseen designs")
ax.legend()
fig.tight_layout()
fig.savefig("figures/baselines.png", dpi=150)
print("\nsaved results/baselines.csv and figures/baselines.png")