"""Build the 2D plate dataset (about 2 minutes).

data/plates/main/       700 designs, 1-3 holes, radius 3-9 mm
data/plates/big_holes/  100 designs, 1-2 holes, radius 9-12 mm
                        (bigger than anything in training: an extrapolation test)

Fixed seeds, so anyone re-running this gets the same data.
"""
import time
from collections import Counter

from fea_surrogate.dataset import generate

start = time.time()
main = generate("data/plates/main", 700, seed=1)
big = generate("data/plates/big_holes", 100, seed=2, holes=(1, 2),
               r_min=9.0, r_max=12.0)
print(f"made {len(main) + len(big)} designs in {time.time() - start:.0f} s")

for name, rows in [("main", main), ("big_holes", big)]:
    nodes = [r["nodes"] for r in rows]
    peaks = [r["peak_mpa"] for r in rows]
    counts = dict(sorted(Counter(r["n_holes"] for r in rows).items()))
    print(f"{name:10s} holes per design {counts}  "
          f"nodes {min(nodes)}-{max(nodes)}  peak {min(peaks):.0f}-{max(peaks):.0f} MPa")