"""Make the 3D bracket datasets.

main:      600 designs, 1-3 holes, radius 3-8 mm   (train + random test + held-out 3 holes)
big_holes: 100 designs, 1-2 holes, radius 8-11 mm  (bigger holes than ever trained on)

Runs in parallel; about 15-25 min on a laptop with --workers 8.
"""
import argparse
import os
import time

from fea_surrogate.dataset3d import generate

if __name__ == "__main__":       # needed for parallel workers on macOS
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--n-main", type=int, default=600)
    parser.add_argument("--n-big", type=int, default=100)
    args = parser.parse_args()

    start = time.perf_counter()
    main = generate("data/brackets3d", args.n_main, seed=11, workers=args.workers)
    big = generate("data/brackets3d_big_holes", args.n_big, seed=12, holes=(1, 2),
                   r_min=8.0, r_max=11.0, workers=args.workers)
    minutes = (time.perf_counter() - start) / 60
    for name, rows in [("main", main), ("big_holes", big)]:
        nodes = [r["nodes"] for r in rows]
        peaks = [r["peak_mpa"] for r in rows]
        counts = {h: sum(r["n_holes"] == h for r in rows) for h in (1, 2, 3)}
        print(f"{name}: {len(rows)} designs, holes {counts}, nodes {min(nodes)}-{max(nodes)}, "
              f"peak {min(peaks):.0f}-{max(peaks):.0f} MPa")
    print(f"done in {minutes:.1f} min with {args.workers} workers")
    