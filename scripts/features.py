"""Shared causal feature loaders and geospatial utilities for FoodShock Benchmark v2.

Provides:
  - Geospatial helpers: latlon_to_xyz, km_to_chord, load_centroids, snapshot KD-trees
  - IPC helpers: parse_ym, area_phase, CSV_PATH
  - UCDP conflict: load_ucdp_2010_2025, query_ucdp, CachedUCDP, CachedMonthlyUCDP
  - CHIRPS drought: load_chirps_features, query_chirps, chirps_8
  - WFP food prices: WFPPriceLookup, CachedWFP5, CachedMonthlyWFP
  - NOAA satellite VHI: VHILookup
  - Space-Time sequence builder: make_node_vec30, build_seq
"""

import collections
import csv
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CSV_PATH = DATA_DIR / "ipc_global_area_long.csv"
CENTROIDS_CSV = DATA_DIR / "ipc_centroids.csv"
UCDP_FULL = DATA_DIR / "ucdp_2010_2025.csv"
CHIRPS_NPZ = DATA_DIR / "chirps_monthly_2011_2025.npz"
WFP_NPZ = DATA_DIR / "wfp_global_monthly_2011_2025.npz"
VHI_NPZ = DATA_DIR / "noaa_vhi_monthly_2019_2025.npz"
FEWS_CS = DATA_DIR / "fewsnet_cs_2011_2023.csv"
FEWS_CENT = DATA_DIR / "fewsnet_centroids.csv"

EARTH_KM = 6371.0
T_STEPS = 12


def parse_ym(s: str) -> int:
    return int(s[:4]) * 12 + int(s[5:7])


def area_phase(d: dict) -> int:
    """Standard IPC 20% population rule for Area Phase classification (1..5)."""
    p5, p4, p3, p2 = d.get("5", 0.0), d.get("4", 0.0), d.get("3", 0.0), d.get("2", 0.0)
    if p5 >= 0.20:
        return 5
    if p5 + p4 >= 0.20:
        return 4
    if p5 + p4 + p3 >= 0.20 or d.get("3+", 0.0) >= 0.20:
        return 3
    if p5 + p4 + p3 + p2 >= 0.20:
        return 2
    return 1


def latlon_to_xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def km_to_chord(km: float) -> float:
    return 2.0 * math.sin(km / (2.0 * EARTH_KM))


R50 = km_to_chord(50.0)
R150 = km_to_chord(150.0)
R500 = km_to_chord(500.0)


def load_centroids():
    c_map, c_norm = {}, {}
    with open(CENTROIDS_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            c, a = r["country"].strip(), r["area"].strip()
            lat, lon = float(r["lat"]), float(r["lon"])
            c_map[(c, a)] = (lat, lon)
            c_norm[(c, a.lower())] = (lat, lon)
    return c_map, c_norm


# --- Spatial snapshot KD-trees ---

def build_gps_snapshot_trees(snaps_by_ym):
    trees = {}
    for ym, lst in snaps_by_ym.items():
        if not lst:
            continue
        xyz = np.asarray([x[0] for x in lst], dtype=np.float64)
        phs = np.asarray([x[1] for x in lst], dtype=np.float32)
        keys = [x[2] for x in lst]
        trees[ym] = (cKDTree(xyz), phs, keys)
    return trees


def build_snap_trees(snaps_by_ym):
    trees = {}
    for ym, lst in snaps_by_ym.items():
        if not lst:
            continue
        xyz = np.asarray([x[0] for x in lst], dtype=np.float64)
        trees[ym] = (cKDTree(xyz), lst)
    return trees


def query_gps_neighbors(snap_trees, xyz, ym0, self_key, r150, r300):
    """Causal GPS-distance neighbor summary in [ym0-2, ym0]."""
    p150, p300 = [], []
    for k in range(0, 3):
        rec = snap_trees.get(ym0 - k)
        if rec is None:
            continue
        tree, phs, keys = rec
        i300 = tree.query_ball_point(xyz, r300)
        if not i300:
            continue
        for idx in i300:
            if keys[idx] != self_key:
                p300.append(float(phs[idx]))
        for idx in tree.query_ball_point(xyz, r150):
            if keys[idx] != self_key:
                p150.append(float(phs[idx]))
    if p150:
        n150 = float(len(p150))
        cr150 = sum(1 for p in p150 if p >= 3.0) / n150
        mn150 = sum(p150) / n150
        mx150 = max(p150)
    else:
        n150 = cr150 = mn150 = mx150 = np.nan
    if p300:
        n300 = float(len(p300))
        cr300 = sum(1 for p in p300 if p >= 3.0) / n300
        mn300 = sum(p300) / n300
    else:
        n300 = cr300 = mn300 = np.nan
    return [cr150, mn150, mx150, n150, cr300, mn300, n300]


# --- UCDP Conflict ---

def load_ucdp_2010_2025():
    by_m = collections.defaultdict(list)
    with open(UCDP_FULL, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            dt = r["date_start"].strip()
            if len(dt) < 7:
                continue
            try:
                lat, lon = float(r["latitude"]), float(r["longitude"])
                fat = float(r["best"] or 0)
                tov = int(float(r["type_of_violence"] or 0))
            except ValueError:
                continue
            by_m[parse_ym(dt)].append((lat, lon, fat, fat if tov == 3 else 0.0))
    out = {}
    for ym, lst in by_m.items():
        arr = np.asarray(lst, dtype=np.float64)
        out[ym] = (cKDTree(latlon_to_xyz(arr[:, 0], arr[:, 1])), arr[:, 2], arr[:, 3])
    return out


def query_ucdp(ucdp_m, xyz, cutoff, r50, r150, r300):
    """12 causal UCDP conflict features ending at cutoff - 1."""
    def win(start_back, months):
        e50 = f50 = e150 = f150 = c150 = e300 = f300 = 0.0
        for k in range(start_back, start_back + months):
            rec = ucdp_m.get(cutoff - k)
            if rec is None:
                continue
            tree, fat, civ = rec
            i300 = tree.query_ball_point(xyz, r300)
            if not i300:
                continue
            e300 += len(i300)
            f300 += float(fat[i300].sum())
            i150 = tree.query_ball_point(xyz, r150)
            if i150:
                e150 += len(i150)
                f150 += float(fat[i150].sum())
                c150 += float(civ[i150].sum())
                i50 = tree.query_ball_point(xyz, r50)
                if i50:
                    e50 += len(i50)
                    f50 += float(fat[i50].sum())
        return e50, f50, e150, f150, c150, e300, f300

    e50_3, f50_3, e150_3, f150_3, c150_3, e300_3, f300_3 = win(1, 3)
    _, f50_p, _, f150_p, _, _, f300_p = win(4, 3)
    return [
        math.log1p(e50_3), math.log1p(f50_3), math.log1p(f50_3) - math.log1p(f50_p),
        math.log1p(e150_3), math.log1p(f150_3), math.log1p(c150_3), math.log1p(f150_3) - math.log1p(f150_p),
        math.log1p(e300_3), math.log1p(f300_3), math.log1p(f300_3) - math.log1p(f300_p),
        math.log1p(f50_3 + f50_p), math.log1p(f150_3 + f150_p),
    ]


class CachedUCDP:
    def __init__(self, ucdp_m):
        self.ucdp_m = ucdp_m
        self.cache = {}

    def get(self, lat, lon, xyz, cutoff):
        key = (round(lat, 2), round(lon, 2), cutoff)
        v = self.cache.get(key)
        if v is not None:
            return v

        def win(start_back, months):
            e50 = f50 = e150 = f150 = c150 = 0.0
            for k in range(start_back, start_back + months):
                rec = self.ucdp_m.get(cutoff - k)
                if rec is None:
                    continue
                tree, fat, civ = rec
                i150 = tree.query_ball_point(xyz, R150)
                if not i150:
                    continue
                e150 += len(i150)
                f150 += float(fat[i150].sum())
                c150 += float(civ[i150].sum())
                i50 = tree.query_ball_point(xyz, R50)
                if i50:
                    e50 += len(i50)
                    f50 += float(fat[i50].sum())
            return e50, f50, e150, f150, c150

        e50_3, f50_3, e150_3, f150_3, c150_3 = win(1, 3)
        _, f50_p, _, f150_p, _ = win(4, 3)
        res = (
            math.log1p(e50_3), math.log1p(f50_3), math.log1p(f50_3) - math.log1p(f50_p),
            math.log1p(e150_3), math.log1p(f150_3), math.log1p(c150_3), math.log1p(f150_3) - math.log1p(f150_p),
        )
        self.cache[key] = res
        return res


class CachedMonthlyUCDP:
    def __init__(self, ucdp_m):
        self.ucdp_m = ucdp_m
        self.cache = {}

    def get_month(self, lat, lon, xyz, ym):
        key = (round(lat, 2), round(lon, 2), ym)
        v = self.cache.get(key)
        if v is not None:
            return v
        rec = self.ucdp_m.get(ym)
        if rec is None:
            res = (0.0, 0.0, 0.0, 0.0)
        else:
            tree, fat, civ = rec
            i150 = tree.query_ball_point(xyz, R150)
            if not i150:
                res = (0.0, 0.0, 0.0, 0.0)
            else:
                f150 = float(fat[i150].sum())
                c150 = float(civ[i150].sum())
                i50 = tree.query_ball_point(xyz, R50)
                e50 = float(len(i50)) if i50 else 0.0
                f50 = float(fat[i50].sum()) if i50 else 0.0
                res = (math.log1p(e50), math.log1p(f50), math.log1p(f150), math.log1p(c150))
        self.cache[key] = res
        return res


# --- CHIRPS Rainfall & Drought Anomalies ---

def load_chirps_features():
    """Precompute causal monthly drought/rain features (2011-2019 climatology baseline)."""
    d = np.load(CHIRPS_NPZ, allow_pickle=False)
    countries, areas, lats, lons, yms = d["countries"], d["areas"], d["lats"], d["lons"], d["yms"]
    rain = d["rain_mm"].astype(np.float64)
    N, T = rain.shape

    def rolling_sum(arr, w):
        out = np.full_like(arr, np.nan)
        cs = np.cumsum(np.where(np.isfinite(arr), arr, 0.0), axis=1)
        valid = np.cumsum(np.isfinite(arr).astype(np.int32), axis=1)
        for t in range(w - 1, T):
            s = cs[:, t] - (cs[:, t - w] if t >= w else 0.0)
            v = valid[:, t] - (valid[:, t - w] if t >= w else 0)
            out[:, t] = np.where(v == w, s, np.nan)
        return out

    r1, r3, r6, r12 = rain, rolling_sum(rain, 3), rolling_sum(rain, 6), rolling_sum(rain, 12)
    cal_m = (yms - 1) % 12 + 1
    base_mask = ((yms - 1) // 12) <= 2019

    def compute_spi_and_ratio(r_arr):
        log_r = np.log1p(np.maximum(0.0, r_arr))
        spi = np.full_like(r_arr, np.nan)
        ratio = np.full_like(r_arr, np.nan)
        norm_mean = np.full((N, 12), np.nan)
        with np.errstate(all="ignore"):
            for m in range(1, 13):
                bm = base_mask & (cal_m == m)
                am = cal_m == m
                mu_log = np.nanmean(log_r[:, bm], axis=1, keepdims=True)
                sd_log = np.maximum(np.nanstd(log_r[:, bm], axis=1, keepdims=True), 0.20)
                mu_raw = np.nanmean(r_arr[:, bm], axis=1, keepdims=True)
                norm_mean[:, m - 1] = mu_raw[:, 0]
                spi[:, am] = np.clip((log_r[:, am] - mu_log) / sd_log, -4.0, 4.0)
                ratio[:, am] = np.clip(r_arr[:, am] / np.maximum(5.0, mu_raw), 0.0, 3.0)
        return spi, ratio, norm_mean

    spi1, _, norm1 = compute_spi_and_ratio(r1)
    spi3, rat3, _ = compute_spi_and_ratio(r3)
    spi6, rat6, _ = compute_spi_and_ratio(r6)
    spi12, rat12, _ = compute_spi_and_ratio(r12)

    dry_m = np.zeros((N, T), dtype=np.float32)
    for t in range(T):
        nm = norm1[:, int(cal_m[t]) - 1]
        dry_m[:, t] = np.where((nm >= 15.0) & (r1[:, t] < 0.5 * nm), 1.0, 0.0)
    dry_count6 = rolling_sum(dry_m, 6)

    xyz = latlon_to_xyz(lats, lons)
    nbrs = cKDTree(xyz).query_ball_point(xyz, R150)
    nbr_spi3 = np.full((N, T), np.nan, dtype=np.float32)
    nbr_spi6 = np.full((N, T), np.nan, dtype=np.float32)
    with np.errstate(all="ignore"):
        for i, js in enumerate(nbrs):
            others = [j for j in js if j != i]
            if others:
                nbr_spi3[i] = np.nanmean(spi3[others], axis=0)
                nbr_spi6[i] = np.nanmean(spi6[others], axis=0)

    return {
        "idx_exact": {(str(c), str(a)): i for i, (c, a) in enumerate(zip(countries, areas))},
        "idx_norm": {(str(c), str(a).lower()): i for i, (c, a) in enumerate(zip(countries, areas))},
        "ym_to_t": {int(ym): t for t, ym in enumerate(yms)},
        "r3": r3, "r6": r6,
        "spi1": spi1, "spi3": spi3, "spi6": spi6, "spi12": spi12,
        "rat3": rat3, "rat6": rat6, "rat12": rat12,
        "dry_count6": dry_count6, "nbr_spi3": nbr_spi3, "nbr_spi6": nbr_spi6,
    }


def query_chirps(ch, ci, cutoff):
    ti = ch["ym_to_t"].get(cutoff - 1)
    if ci is None or ti is None or not np.isfinite(ch["spi3"][ci, ti]):
        return [np.nan] * 14
    ti_prev = ch["ym_to_t"].get(cutoff - 13)
    yoy3 = (
        math.log1p(max(0.0, ch["r3"][ci, ti])) - math.log1p(max(0.0, ch["r3"][ci, ti_prev]))
        if ti_prev is not None and np.isfinite(ch["r3"][ci, ti_prev]) else np.nan
    )
    yoy6 = (
        math.log1p(max(0.0, ch["r6"][ci, ti])) - math.log1p(max(0.0, ch["r6"][ci, ti_prev]))
        if ti_prev is not None and np.isfinite(ch["r6"][ci, ti_prev]) else np.nan
    )
    return [
        float(ch["spi1"][ci, ti]), float(ch["spi3"][ci, ti]), float(ch["spi6"][ci, ti]), float(ch["spi12"][ci, ti]),
        float(ch["rat3"][ci, ti]), float(ch["rat6"][ci, ti]), float(ch["rat12"][ci, ti]),
        math.log1p(max(0.0, float(ch["r3"][ci, ti]))), math.log1p(max(0.0, float(ch["r6"][ci, ti]))),
        float(ch["dry_count6"][ci, ti]), yoy3, yoy6,
        float(ch["nbr_spi3"][ci, ti]), float(ch["nbr_spi6"][ci, ti]),
    ]


def chirps_8(ch, ci, cutoff):
    ti = ch["ym_to_t"].get(cutoff - 1)
    if ci is None or ti is None or not np.isfinite(ch["spi3"][ci, ti]):
        return (0.0,) * 9
    return (
        1.0,
        float(ch["spi1"][ci, ti]), float(ch["spi3"][ci, ti]), float(ch["spi6"][ci, ti]), float(ch["spi12"][ci, ti]),
        float(ch["rat3"][ci, ti]), float(ch["rat6"][ci, ti]), float(ch["rat12"][ci, ti]),
        float(ch["dry_count6"][ci, ti]) / 6.0,
    )


# --- Global WFP Food Prices ---

class WFPPriceLookup:
    def __init__(self):
        d = np.load(WFP_NPZ, allow_pickle=False)
        self.ym_to_t = {int(ym): t for t, ym in enumerate(d["yms"])}
        self.mkt_tree = cKDTree(latlon_to_xyz(d["mkt_lats"], d["mkt_lons"]))
        self.rel_local = d["rel_local"]
        self.usd_yoy = d["usd_yoy"]
        self.usd_3m = d["usd_3m"]
        self.loc_3m_rel = d["loc_3m_rel"]
        self.usd_z = d["usd_z"]
        self.cnt_to_i = {str(c): i for i, c in enumerate(d["cnt_names"])}
        self.cnt_usd_yoy = d["cnt_usd_yoy"]
        self.cnt_usd_3m = d["cnt_usd_3m"]
        self.cnt_usd_z = d["cnt_usd_z"]
        self._nbr_cache = {}

    def _get_mkts(self, lat, lon, xyz):
        key = (round(lat, 2), round(lon, 2))
        v = self._nbr_cache.get(key)
        if v is None:
            v = self.mkt_tree.query_ball_point(xyz, R150)
            self._nbr_cache[key] = v
        return v

    def query(self, country, lat, lon, xyz, cutoff):
        ts = [self.ym_to_t[cutoff - k] for k in (1, 2, 3) if (cutoff - k) in self.ym_to_t]
        if not ts:
            return [np.nan] * 10
        ci = self.cnt_to_i.get(country)
        if ci is not None:
            cy, c3, cz = self.cnt_usd_yoy[ci, ts], self.cnt_usd_3m[ci, ts], self.cnt_usd_z[ci, ts]
            f_cy = float(np.nanmean(cy)) if np.isfinite(cy).any() else np.nan
            f_c3 = float(np.nanmean(c3)) if np.isfinite(c3).any() else np.nan
            f_cz = float(np.nanmean(cz)) if np.isfinite(cz).any() else np.nan
        else:
            f_cy = f_c3 = f_cz = np.nan

        if xyz is None:
            return [np.nan] * 7 + [f_cy, f_c3, f_cz]
        mkts = self._get_mkts(lat, lon, xyz)
        if not mkts:
            return [np.nan] * 7 + [f_cy, f_c3, f_cz]

        def nm(a):
            return float(np.nanmean(a)) if np.isfinite(a).any() else np.nan

        def nx(a):
            return float(np.nanmax(a)) if np.isfinite(a).any() else np.nan

        return [
            nm(self.rel_local[mkts][:, ts]), nm(self.usd_yoy[mkts][:, ts]),
            nm(self.usd_3m[mkts][:, ts]), nm(self.loc_3m_rel[mkts][:, ts]),
            nm(self.usd_z[mkts][:, ts]), nx(self.usd_yoy[mkts][:, ts]),
            nx(self.usd_z[mkts][:, ts]), f_cy, f_c3, f_cz,
        ]


class CachedWFP5:
    def __init__(self, wfp: WFPPriceLookup):
        self.wfp = wfp
        self.cache = {}

    def get(self, country, lat, lon, xyz, cutoff):
        key = (country, round(lat, 2), round(lon, 2), cutoff)
        v = self.cache.get(key)
        if v is not None:
            return v
        raw = self.wfp.query(country, lat, lon, xyz, cutoff)
        rl = raw[0] if np.isfinite(raw[0]) else 0.0
        uy = raw[1] if np.isfinite(raw[1]) else (raw[7] if np.isfinite(raw[7]) else np.nan)
        u3 = raw[2] if np.isfinite(raw[2]) else (raw[8] if np.isfinite(raw[8]) else np.nan)
        uz = raw[4] if np.isfinite(raw[4]) else (raw[9] if np.isfinite(raw[9]) else np.nan)
        has_w = 1.0 if (np.isfinite(uy) or np.isfinite(u3) or np.isfinite(uz)) else 0.0
        res = (has_w, float(rl), float(uy) if np.isfinite(uy) else 0.0, float(u3) if np.isfinite(u3) else 0.0, float(uz) if np.isfinite(uz) else 0.0)
        self.cache[key] = res
        return res


class CachedMonthlyWFP:
    def __init__(self, wfp: WFPPriceLookup):
        self.wfp = wfp
        self.cache = {}

    def get_month(self, country, lat, lon, xyz, ym):
        key = (country, round(lat, 2) if lat is not None else -999, round(lon, 2) if lon is not None else -999, ym)
        v = self.cache.get(key)
        if v is not None:
            return v
        t = self.wfp.ym_to_t.get(ym)
        if t is None:
            self.cache[key] = (0.0, 0.0, 0.0, 0.0)
            return self.cache[key]
        rl = uy = uz = np.nan
        if xyz is not None:
            mkts = self.wfp._get_mkts(lat, lon, xyz)
            if mkts:
                a_rl, a_uy, a_uz = self.wfp.rel_local[mkts, t], self.wfp.usd_yoy[mkts, t], self.wfp.usd_z[mkts, t]
                if np.isfinite(a_rl).any():
                    rl = float(np.nanmean(a_rl))
                if np.isfinite(a_uy).any():
                    uy = float(np.nanmean(a_uy))
                if np.isfinite(a_uz).any():
                    uz = float(np.nanmean(a_uz))
        ci = self.wfp.cnt_to_i.get(country)
        if ci is not None:
            if not np.isfinite(uy) and np.isfinite(self.wfp.cnt_usd_yoy[ci, t]):
                uy = float(self.wfp.cnt_usd_yoy[ci, t])
            if not np.isfinite(uz) and np.isfinite(self.wfp.cnt_usd_z[ci, t]):
                uz = float(self.wfp.cnt_usd_z[ci, t])
        has_w = 1.0 if (np.isfinite(rl) or np.isfinite(uy) or np.isfinite(uz)) else 0.0
        res = (has_w, float(rl) if np.isfinite(rl) else 0.0, float(uy) if np.isfinite(uy) else 0.0, float(uz) if np.isfinite(uz) else 0.0)
        self.cache[key] = res
        return res


# --- NOAA STAR Satellite Vegetation Health ---

class VHILookup:
    def __init__(self):
        d = np.load(VHI_NPZ, allow_pickle=False)
        self.ym_to_t = {int(ym): t for t, ym in enumerate(d["yms"])}
        self.vci, self.tci, self.vhi = d["vci"], d["tci"], d["vhi"]
        xyz = latlon_to_xyz(d["lats"], d["lons"])
        self.tree = cKDTree(xyz)
        self.r100 = km_to_chord(100.0)
        N, T = self.vhi.shape
        self.nbr_vhi = np.full((N, T), np.nan, dtype=np.float32)
        with np.errstate(all="ignore"):
            for i, js in enumerate(self.tree.query_ball_point(xyz, R150)):
                others = [j for j in js if j != i]
                if others:
                    self.nbr_vhi[i] = np.nanmean(self.vhi[others], axis=0)
        self.idx_exact = {(str(c), str(a)): i for i, (c, a) in enumerate(zip(d["countries"], d["areas"]))}
        self.idx_norm = {(str(c), str(a).lower()): i for i, (c, a) in enumerate(zip(d["countries"], d["areas"]))}
        self._snap_cache = {}

    def _find_idx(self, country, area, lat, lon, xyz):
        if area is not None:
            i = self.idx_exact.get((country, area))
            if i is None:
                i = self.idx_norm.get((country, area.lower()))
            if i is not None:
                return i
        if xyz is None:
            return None
        key = (round(lat, 2), round(lon, 2))
        v = self._snap_cache.get(key)
        if v is None:
            dist, idx = self.tree.query(xyz, k=1)
            v = int(idx) if dist <= self.r100 else -1
            self._snap_cache[key] = v
        return None if v == -1 else v

    def query(self, country, area, lat, lon, xyz, cutoff):
        ci = self._find_idx(country, area, lat, lon, xyz)
        t1 = self.ym_to_t.get(cutoff - 1)
        if ci is None or t1 is None:
            return [np.nan] * 11
        ts3 = [self.ym_to_t[cutoff - k] for k in (1, 2, 3) if (cutoff - k) in self.ym_to_t]
        t4 = self.ym_to_t.get(cutoff - 4)
        v1, tc1, vh1 = float(self.vci[ci, t1]), float(self.tci[ci, t1]), float(self.vhi[ci, t1])

        def nm(a):
            return float(np.nanmean(a)) if np.isfinite(a).any() else np.nan

        def nmin(a):
            return float(np.nanmin(a)) if np.isfinite(a).any() else np.nan

        d_vh = (vh1 - float(self.vhi[ci, t4])) if (t4 is not None and np.isfinite(vh1) and np.isfinite(self.vhi[ci, t4])) else np.nan
        d_vc = (v1 - float(self.vci[ci, t4])) if (t4 is not None and np.isfinite(v1) and np.isfinite(self.vci[ci, t4])) else np.nan
        return [
            v1, tc1, vh1,
            nm(self.vci[ci, ts3]), nm(self.tci[ci, ts3]), nm(self.vhi[ci, ts3]),
            nmin(self.vhi[ci, ts3]), nmin(self.tci[ci, ts3]),
            d_vh, d_vc, nm(self.nbr_vhi[ci, ts3]),
        ]


# --- Space-Time Node & Sequence Builders ---

def make_node_vec30(ph, has_pct, pcts, u7, c9, w5):
    return [
        (ph - 1.0) / 4.0, 1.0 if ph >= 3 else 0.0, has_pct,
        pcts[0], pcts[1], pcts[2], pcts[3], pcts[4], pcts[5],
        u7[0], u7[1], u7[2], u7[3], u7[4], u7[5], u7[6],
        c9[0], c9[1], c9[2], c9[3], c9[4], c9[5], c9[6], c9[7], c9[8],
        w5[0], w5[1], w5[2], w5[3], w5[4],
    ]


def build_seq(ym_end, hist_pts, country, lat, lon, xyz, ci, ch, rain_raw, ucdp_c, wfp_c):
    """Build [12, 18] causal monthly trajectory ending at ym_end (inclusive)."""
    seq = np.zeros((T_STEPS, 18), dtype=np.float32)
    h_idx, cur_ph = 0, None
    for k in range(T_STEPS):
        m = ym_end - (T_STEPS - 1 - k)
        cal_m = (m - 1) % 12 + 1
        seq[k, 0] = math.sin(2.0 * math.pi * cal_m / 12.0)
        seq[k, 1] = math.cos(2.0 * math.pi * cal_m / 12.0)
        seq[k, 2] = (m - ym_end) / 12.0
        ti = ch["ym_to_t"].get(m)
        if ci is not None and ti is not None and np.isfinite(rain_raw[ci, ti]):
            seq[k, 3] = 1.0
            seq[k, 4] = math.log1p(max(0.0, float(rain_raw[ci, ti]))) / 6.0
            s1, s3, r3 = ch["spi1"][ci, ti], ch["spi3"][ci, ti], ch["rat3"][ci, ti]
            seq[k, 5] = float(s1) if np.isfinite(s1) else 0.0
            seq[k, 6] = float(s3) if np.isfinite(s3) else 0.0
            seq[k, 7] = float(r3) if np.isfinite(r3) else 0.0
        if xyz is not None:
            e50, f50, f150, c150 = ucdp_c.get_month(lat, lon, xyz, m)
            seq[k, 8], seq[k, 9], seq[k, 10], seq[k, 11] = e50, f50, f150, c150
        hw, rl, uy, uz = wfp_c.get_month(country, lat, lon, xyz, m)
        seq[k, 12], seq[k, 13], seq[k, 14], seq[k, 15] = hw, rl, uy, uz
        while h_idx < len(hist_pts) and hist_pts[h_idx][0] <= m:
            cur_ph = hist_pts[h_idx][1]
            h_idx += 1
        if cur_ph is not None:
            seq[k, 16] = (cur_ph - 1.0) / 4.0
            seq[k, 17] = 1.0
    return seq
