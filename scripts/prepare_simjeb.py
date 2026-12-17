"""Download SimJEB results (~3.3 GB) and turn each bracket into a small point cloud.

    python3 scripts/prepare_simjeb.py

Everything goes in data/simjeb/ (gitignored). The zips can be deleted
afterwards; the prepared files in data/simjeb/points/ are all that's needed.
"""
import time

from fea_surrogate.simjeb import download, prepare

start = time.perf_counter()
download()
n = prepare()
print(f"{n} brackets prepared in {(time.perf_counter() - start) / 60:.1f} min")
