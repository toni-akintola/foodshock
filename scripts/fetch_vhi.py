"""Download NOAA STAR Blended 16 km Vegetation Health Product (2019-2025, 1 snapshot/month)
at all 3,248 IPC GPS centroids:
  - VCI: Vegetation Condition Index (satellite NDVI greenness anomaly, 0-100; <35 = crop stress)
  - TCI: Thermal Condition Index (land surface temperature heatwave stress, 0-100; <35 = heatwave)
  - VHI: Vegetation Health Index (combined crop health, 0-100; <35 = drought/crop failure)

Saves: data/noaa_vhi_monthly_2019_2025.npz (~1.5 MB)
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import io
from pathlib import Path
import time
import urllib.request

import h5py
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CENTROIDS_CSV = DATA_DIR / "ipc_centroids.csv"
OUT_NPZ = DATA_DIR / "noaa_vhi_monthly_2019_2025.npz"
BASE = "https://www.star.nesdis.noaa.gov/pub/corp/scsb/wguo/data/Blended_VH_16km/VH/"

# Representative mid-month ISO week for months 1..12
MONTH_TO_WEEK = {
    1: 2, 2: 6, 3: 11, 4: 15, 5: 19, 6: 24,
    7: 28, 8: 33, 9: 37, 10: 41, 11: 46, 12: 50,
}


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


def decode_var(ds):
    raw = ds[:]
    fill = ds.attrs.get("_FillValue", -9999)
    if isinstance(fill, np.ndarray):
        fill = fill.item()
    sf = ds.attrs.get("scale_factor", 1.0)
    if isinstance(sf, np.ndarray):
        sf = float(sf.item())
    ao = ds.attrs.get("add_offset", 0.0)
    if isinstance(ao, np.ndarray):
        ao = float(ao.item())
    arr = raw.astype(np.float32) * sf + ao
    arr[raw == fill] = np.nan
    arr[(arr < 0.0) | (arr > 100.0)] = np.nan
    return arr


def fetch_one_month(year: int, month: int, lats: np.ndarray, lons: np.ndarray):
    wk = MONTH_TO_WEEK[month]
    # Try j01 first, then npp, and adjacent weeks if a week is missing
    candidates = []
    for dw in (0, -1, 1):
        w = max(1, min(52, wk + dw))
        for sat in ("j01", "npp"):
            candidates.append(f"VHP.G16.C07.{sat}.P{year:04d}{w:03d}.VH.nc")

    raw = None
    for fname in candidates:
        url = BASE + fname
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "famine-ew-research/1.0"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                raw = resp.read()
            break
        except Exception:
            continue
    if raw is None:
        raise RuntimeError(f"Could not fetch NOAA VHI for {year}-{month:02d}")

    with h5py.File(io.BytesIO(raw), "r") as f:
        grid_lat = f["latitude"][:].astype(np.float32)
        grid_lon = f["longitude"][:].astype(np.float32)
        vci = decode_var(f["VCI"])
        tci = decode_var(f["TCI"])
        vhi = decode_var(f["VHI"])

    H, W = vhi.shape
    # Map each centroid lat/lon to nearest row/col (grid_lat is typically descending, grid_lon ascending)
    rows = np.abs(grid_lat[None, :] - lats[:, None]).argmin(axis=1)
    cols = np.abs(grid_lon[None, :] - lons[:, None]).argmin(axis=1)

    out_vci = np.full(len(lats), np.nan, dtype=np.float32)
    out_tci = np.full(len(lats), np.nan, dtype=np.float32)
    out_vhi = np.full(len(lats), np.nan, dtype=np.float32)

    for i in range(len(lats)):
        r0, r1 = max(0, int(rows[i]) - 1), min(H, int(rows[i]) + 2)
        c0, c1 = max(0, int(cols[i]) - 1), min(W, int(cols[i]) + 2)
        p_vci = vci[r0:r1, c0:c1]
        p_tci = tci[r0:r1, c0:c1]
        p_vhi = vhi[r0:r1, c0:c1]
        if np.isfinite(p_vci).any():
            out_vci[i] = float(np.nanmean(p_vci))
        if np.isfinite(p_tci).any():
            out_tci[i] = float(np.nanmean(p_tci))
        if np.isfinite(p_vhi).any():
            out_vhi[i] = float(np.nanmean(p_vhi))

    return year, month, out_vci, out_tci, out_vhi


def main():
    t0 = time.time()
    countries, areas, lats, lons = load_centroids()
    months = [(y, m) for y in range(2019, 2026) for m in range(1, 13)]
    yms = np.array([y * 12 + m for y, m in months], dtype=np.int32)
    N, T = len(lats), len(months)
    vci_arr = np.full((N, T), np.nan, dtype=np.float32)
    tci_arr = np.full((N, T), np.nan, dtype=np.float32)
    vhi_arr = np.full((N, T), np.nan, dtype=np.float32)
    idx_map = {(y, m): idx for idx, (y, m) in enumerate(months)}

    done = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(fetch_one_month, y, m, lats, lons) for y, m in months]
        for fut in as_completed(futs):
            y, m, ov, ot, oh = fut.result()
            ti = idx_map[(y, m)]
            vci_arr[:, ti] = ov
            tci_arr[:, ti] = ot
            vhi_arr[:, ti] = oh
            done += 1
            if done % 12 == 0 or done == T:
                print(f"  {done:2d}/{T} months done ({time.time()-t0:.1f}s)", flush=True)

    np.savez_compressed(
        OUT_NPZ,
        countries=countries,
        areas=areas,
        lats=lats,
        lons=lons,
        yms=yms,
        vci=vci_arr,
        tci=tci_arr,
        vhi=vhi_arr,
    )
    print(
        f"Saved {OUT_NPZ} ({OUT_NPZ.stat().st_size/1e6:.2f} MB), "
        f"valid VHI={100*np.isfinite(vhi_arr).mean():.1f}%, "
        f"mean VHI={np.nanmean(vhi_arr):.1f}, VCI={np.nanmean(vci_arr):.1f}, TCI={np.nanmean(tci_arr):.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
