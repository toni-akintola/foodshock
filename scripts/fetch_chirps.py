"""Fetch CHIRPS v2.0 monthly rainfall (5 km BIL rasters, 2011-2025) at all 3,248 IPC GPS centroids.

Streams each ~3.2 MB monthly tarball into memory, averages a 5x5 pixel window (~25 km)
around each district centroid (ignoring nodata < 0), and saves a compact .npz file.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import io
from pathlib import Path
import tarfile
import time
import urllib.request

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CENTROIDS_CSV = DATA_DIR / "ipc_centroids.csv"
OUT_NPZ = DATA_DIR / "chirps_monthly_2011_2025.npz"
BASE_URL = "https://data.chc.ucsb.edu/products/CHIRPS/v2.0/global_monthly/bils/v2p0chirps{ym}.tar.gz"

NROWS = 2000
NCOLS = 7200
ULX = -179.975
ULY = 49.975
RES = 0.05


def load_centroids():
    countries, areas, lats, lons = [], [], [], []
    with open(CENTROIDS_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            countries.append(r["country"].strip())
            areas.append(r["area"].strip())
            lats.append(float(r["lat"]))
            lons.append(float(r["lon"]))
    return (
        np.array(countries),
        np.array(areas),
        np.array(lats, dtype=np.float32),
        np.array(lons, dtype=np.float32),
    )


def fetch_one_month(year: int, month: int, rows: np.ndarray, cols: np.ndarray, in_bounds: np.ndarray):
    ym_str = f"{year:04d}{month:02d}"
    url = BASE_URL.format(ym=ym_str)
    last_err = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "foodshock/1.0"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                raw = resp.read()
            with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
                bil_member = next(m for m in tf.getmembers() if m.name.endswith(".bil"))
                buf = tf.extractfile(bil_member).read()
            grid = np.frombuffer(buf, dtype="<i2").reshape(NROWS, NCOLS)
            vals = np.full(len(rows), np.nan, dtype=np.float32)
            for i in np.flatnonzero(in_bounds):
                r0 = max(0, int(rows[i]) - 2)
                r1 = min(NROWS, int(rows[i]) + 3)
                c0 = max(0, int(cols[i]) - 2)
                c1 = min(NCOLS, int(cols[i]) + 3)
                patch = grid[r0:r1, c0:c1]
                valid = patch[patch >= 0]
                if valid.size > 0:
                    vals[i] = float(valid.mean())
            return year, month, vals
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {ym_str}: {last_err}")


def main():
    t0 = time.time()
    countries, areas, lats, lons = load_centroids()
    rows = np.rint((ULY - lats) / RES).astype(np.int32)
    cols = np.rint((lons - ULX) / RES).astype(np.int32)
    in_bounds = (rows >= 0) & (rows < NROWS) & (cols >= 0) & (cols < NCOLS)
    print(f"Loaded {len(lats):,} centroids ({in_bounds.sum():,} inside CHIRPS [-50, 50] lat bounds)")

    months = [(y, m) for y in range(2011, 2026) for m in range(1, 13)]
    yms = np.array([y * 12 + m for y, m in months], dtype=np.int32)
    rain_mm = np.full((len(lats), len(months)), np.nan, dtype=np.float32)
    idx_map = {(y, m): idx for idx, (y, m) in enumerate(months)}

    done = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(fetch_one_month, y, m, rows, cols, in_bounds) for y, m in months]
        for fut in as_completed(futs):
            y, m, vals = fut.result()
            rain_mm[:, idx_map[(y, m)]] = vals
            done += 1
            if done % 30 == 0 or done == len(months):
                print(f"  {done:3d}/{len(months)} months done ({time.time() - t0:.1f}s)")

    valid_frac = float(np.isfinite(rain_mm).mean())
    np.savez_compressed(
        OUT_NPZ,
        countries=countries,
        areas=areas,
        lats=lats,
        lons=lons,
        yms=yms,
        rain_mm=rain_mm,
    )
    print(f"Saved {OUT_NPZ} ({OUT_NPZ.stat().st_size / 1e6:.2f} MB), valid coverage={100*valid_frac:.1f}%")


if __name__ == "__main__":
    main()
