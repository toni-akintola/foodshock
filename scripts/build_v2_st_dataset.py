"""Build the Benchmark v2 Space-Time dataset for ST-MapTransformer.

Protocol:
  - Forecast origin: t_issue = max(From, Date of analysis)
  - Train: t_target_issue <= 2023-12 (5,878 IPC + 147,410 FEWS NET = 153,288 transitions)
  - Test:  t_issue in [2024-01, 2025-12] (3,863 IPC transitions, 490 shocks, zero overlap)
  - External lag: UCDP, CHIRPS, and WFP features use data <= t_issue - 1
  - Spatial neighbors: K=24 nearest within 500 km with t_issue_nbr in [t_issue-3, t_issue]
  - No future gap, sin_t, cos_t, or raw lat/lon in ctx_x

Saves:
  - data/v2_space_k24.npz
  - data/v2_time12.npz
"""

import collections
import csv
import math
import time

import numpy as np
from scipy.spatial import cKDTree

from benchmark_v2_clean import parse_doa
from features import (
    CSV_PATH,
    DATA_DIR,
    FEWS_CENT,
    FEWS_CS,
    R500,
    CachedMonthlyUCDP,
    CachedMonthlyWFP,
    CachedUCDP,
    CachedWFP5,
    WFPPriceLookup,
    area_phase,
    build_seq,
    build_snap_trees,
    chirps_8,
    km_to_chord,
    latlon_to_xyz,
    load_centroids,
    load_chirps_features,
    load_ucdp_2010_2025,
    make_node_vec30,
    parse_ym,
)
OUT_SPACE = DATA_DIR / "v2_space_k24.npz"
OUT_TIME = DATA_DIR / "v2_time12.npz"
K = 24
CUTOFF_2023 = 2023 * 12 + 12
TEST_LO = 2024 * 12 + 1
TEST_HI = 2025 * 12 + 12


def query_k_nbrs_v2(snap_trees, xyz, iss0, self_key, ucdp_c, ch, wfp_c):
    """K nearest neighbors with t_issue_nbr in [iss0-3, iss0]; external signals <= iss0-1."""
    ext_cutoff = iss0  # query_* uses ext_cutoff - 1 == iss0 - 1
    best_by_key = {}
    for lag in range(0, 4):
        rec = snap_trees.get(iss0 - lag)
        if rec is None:
            continue
        tree, lst = rec
        for idx in tree.query_ball_point(xyz, R500):
            item = lst[idx]
            ukey = item[1]
            if ukey == self_key or ukey in best_by_key:
                continue
            d = float(np.linalg.norm(xyz - item[0]))
            best_by_key[ukey] = (d, float(lag), item)
    if not best_by_key:
        return []
    ranked = sorted(best_by_key.values(), key=lambda x: x[0])[:K]
    out = []
    for d, lag, item in ranked:
        n_xyz, _, lat, lon, cid, c_iso, ph, has_pct, pcts, ci = item
        u7 = ucdp_c.get(lat, lon, n_xyz, ext_cutoff)
        c9 = chirps_8(ch, ci, ext_cutoff)
        w5 = wfp_c.get(c_iso, lat, lon, n_xyz, ext_cutoff)
        vec = make_node_vec30(ph, has_pct, pcts, u7, c9, w5)
        out.append((vec, n_xyz, cid, lag))
    return out


def main():
    t0 = time.time()
    c_map, c_norm = load_centroids()
    ucdp_m = load_ucdp_2010_2025()
    ucdp_c = CachedUCDP(ucdp_m)
    ucdp_mc = CachedMonthlyUCDP(ucdp_m)
    ch = load_chirps_features()
    d_ch = np.load(DATA_DIR / "chirps_monthly_2011_2025.npz", allow_pickle=False)
    rain_raw = d_ch["rain_mm"]
    ipc_ch_tree = cKDTree(latlon_to_xyz(d_ch["lats"], d_ch["lons"]))
    r100 = km_to_chord(100.0)
    wfp_base = WFPPriceLookup()
    wfp_c = CachedWFP5(wfp_base)
    wfp_mc = CachedMonthlyWFP(wfp_base)

    # 1. Load IPC with Date of analysis
    by_rec = collections.defaultdict(dict)
    pop_rec, doa_rec = {}, {}
    with open(CSV_PATH, newline="", encoding="utf-8-sig") as f:
        for i, r in enumerate(csv.DictReader(f)):
            if i == 0 and any(str(v).startswith("#") for v in r.values()):
                continue
            ph = r.get("Phase", "").strip()
            c, l1, area = r.get("Country", "").strip(), r.get("Level 1", "").strip(), r.get("Area", "").strip()
            val = r.get("Validity period", "").strip().lower()
            df, dt = r.get("From", "").strip(), r.get("To", "").strip()
            doa = parse_doa(r.get("Date of analysis", ""))
            if not (c and area and df and dt) or doa is None:
                continue
            key = (c, l1, area, val, df, dt)
            if ph == "all":
                try:
                    pop_rec[(c, l1, area, df)] = float(r.get("Number", "0") or 0)
                except ValueError:
                    pass
                doa_rec[key] = max(doa_rec.get(key, 0), doa)
                continue
            if ph not in ("1", "2", "3", "4", "5", "3+"):
                continue
            try:
                pct = float(r.get("Percentage", "").strip())
            except ValueError:
                continue
            by_rec[key][ph] = pct
            doa_rec[key] = max(doa_rec.get(key, 0), doa)

    cur_by_area = collections.defaultdict(list)
    proj_by_area = collections.defaultdict(list)
    reg_snaps = collections.defaultdict(list)
    cnt_snaps = collections.defaultdict(list)
    ipc_snaps = collections.defaultdict(list)
    countries = sorted({k[0] for k in by_rec})
    c_to_id = {c: i + 1 for i, c in enumerate(countries)}

    for key, pd in by_rec.items():
        c, l1, area, val, df, dt = key
        ph = area_phase(pd)
        m_from, m_to = parse_ym(df), parse_ym(dt)
        doa = doa_rec[key]
        t_issue = max(m_from, doa)
        p1, p2, p3, p4, p5 = pd.get("1", 0.0), pd.get("2", 0.0), pd.get("3", 0.0), pd.get("4", 0.0), pd.get("5", 0.0)
        p3p = pd.get("3+", p3 + p4 + p5)
        if val == "current":
            pop = pop_rec.get((c, l1, area, df), 0.0)
            cur_by_area[(c, l1, area)].append((m_from, m_to, t_issue, df, ph, p1, p2, p3, p4, p5, p3p, pop))
            reg_snaps[(c, l1, t_issue)].append((area, ph, p3p))
            cnt_snaps[(c, t_issue)].append((area, ph))
            pt = c_map.get((c, area)) or c_norm.get((c, area.lower()))
            if pt is not None:
                ci = ch["idx_exact"].get((c, area))
                if ci is None:
                    ci = ch["idx_norm"].get((c, area.lower()))
                xyz = latlon_to_xyz(pt[0], pt[1])
                ipc_snaps[t_issue].append((xyz, (c, l1, area), pt[0], pt[1], c_to_id[c], c, ph, 1.0, (p1, p2, p3, p4, p5, p3p), ci))
        elif "projection" in val:
            proj_by_area[(c, l1, area)].append((m_from, m_to, doa, ph, p3p))

    ipc_trees = build_snap_trees(ipc_snaps)

    # 2. Load FEWS NET 2011-2023
    fn_cent = {}
    with open(FEWS_CENT, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lat, lon = float(r["lat"]), float(r["lon"])
            xyz = latlon_to_xyz(lat, lon)
            dist, idx = ipc_ch_tree.query(xyz, k=1)
            ci = int(idx) if dist <= r100 else None
            c = r["country"]
            if c not in c_to_id:
                c_to_id[c] = len(c_to_id) + 1
            fn_cent[r["fnid"]] = (lat, lon, xyz, ci, c_to_id[c], c)

    fn_by_unit = collections.defaultdict(dict)
    with open(FEWS_CS, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            df = r["date_from"]
            if len(df) < 7:
                continue
            yr = int(df[:4])
            if yr < 2011 or yr > 2023:
                continue
            ym = parse_ym(df)
            ph = int(r["phase"])
            k = (r["country"], r["fnid"])
            if ym not in fn_by_unit[k] or ph > fn_by_unit[k][ym]:
                fn_by_unit[k][ym] = ph

    fn_snaps = collections.defaultdict(list)
    fn_cnt_snaps = collections.defaultdict(list)
    for (c, fnid), ym_map in fn_by_unit.items():
        cent = fn_cent.get(fnid)
        for ym, ph in ym_map.items():
            fn_cnt_snaps[(c, ym)].append((fnid, ph))
            if cent is not None:
                lat, lon, xyz, ci, cid, c_iso = cent
                fn_snaps[ym].append((xyz, fnid, lat, lon, cid, c_iso, ph, 0.0, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), ci))
    fn_trees = build_snap_trees(fn_snaps)

    node_x_l, time_x_l, node_xyz_l, node_cid_l, node_lag_l, node_mask_l = [], [], [], [], [], []
    ctx_x_l, y_bin_l, y_p3p_l, is_ipc_l, is_test_l, is_h_l, hp3p_l = [], [], [], [], [], [], []
    gap_l, iss0_l, cnt_l = [], [], []

    def add_row(t_vec, seq, t_xyz, t_cid, nbrs, ctx, yb, yp3p, is_ipc, is_test, is_h, hp3p, gap, i0, c_str):
        S = 1 + K
        nx = np.zeros((S, 30), dtype=np.float32)
        nxyz = np.zeros((S, 3), dtype=np.float32)
        ncid = np.zeros(S, dtype=np.int16)
        nlag = np.zeros(S, dtype=np.float32)
        nmask = np.zeros(S, dtype=bool)
        nx[0] = t_vec
        if t_xyz is not None:
            nxyz[0] = t_xyz
        ncid[0] = t_cid
        nmask[0] = True
        for j, (vec, xyz_j, cid_j, lag_j) in enumerate(nbrs, start=1):
            nx[j] = vec
            nxyz[j] = xyz_j
            ncid[j] = cid_j
            nlag[j] = lag_j
            nmask[j] = True
        node_x_l.append(nx)
        time_x_l.append(seq)
        node_xyz_l.append(nxyz)
        node_cid_l.append(ncid)
        node_lag_l.append(nlag)
        node_mask_l.append(nmask)
        ctx_x_l.append(ctx)
        y_bin_l.append(yb)
        y_p3p_l.append(yp3p)
        is_ipc_l.append(is_ipc)
        is_test_l.append(is_test)
        is_h_l.append(is_h)
        hp3p_l.append(hp3p)
        gap_l.append(gap)
        iss0_l.append(i0)
        cnt_l.append(c_str)

    # 3. Emit IPC train (iss1 <= CUTOFF_2023) and test (TEST_LO <= iss0 <= TEST_HI)
    n_tr_ipc = n_te_ipc = 0
    for (c, l1, area), pts in cur_by_area.items():
        pts.sort(key=lambda x: (x[0], x[2]))
        projs = proj_by_area.get((c, l1, area), [])
        pt = c_map.get((c, area)) or c_norm.get((c, area.lower()))
        lat, lon = (pt[0], pt[1]) if pt is not None else (None, None)
        xyz = latlon_to_xyz(lat, lon) if pt is not None else None
        ci = ch["idx_exact"].get((c, area))
        if ci is None:
            ci = ch["idx_norm"].get((c, area.lower()))
        cid = c_to_id[c]
        hist_all = [(p[2], p[4]) for p in pts]  # (t_issue, ph)

        for i in range(1, len(pts)):
            f0, t0_m, iss0, df0, ph0, p1_0, p2_0, p3_0, p4_0, p5_0, p3p_0, pop0 = pts[i - 1]
            f1, t1_m, iss1, df1, ph1, _, _, _, _, _, p3p_1, _ = pts[i]
            gap = f1 - f0
            if gap <= 0 or gap > 14 or iss1 <= iss0 or ph0 > 2:
                continue
            in_train = iss1 <= CUTOFF_2023
            in_test = TEST_LO <= iss0 <= TEST_HI
            if not (in_train or in_test):
                continue

            if i >= 2:
                _, _, _, _, ph_m2, _, p2_m2, _, _, _, p3p_m2, _ = pts[i - 2]
                d_ph = float(ph0 - ph_m2)
                d_p3p = p3p_0 - p3p_m2
                d_p2 = p2_0 - p2_m2
                ever_cr = float(any(pts[j][4] >= 3 for j in range(i)))
                prev_cr = sum(1 for j in range(i) if pts[j][4] >= 3) / i
            else:
                d_ph = d_p3p = d_p2 = ever_cr = prev_cr = 0.0

            m_0 = (iss0 - 1) % 12 + 1
            sibs, csibs = [], []
            for lag in range(0, 4):
                for a, ph, p3p in reg_snaps.get((c, l1, iss0 - lag), []):
                    if a != area:
                        sibs.append((ph, p3p))
                for a, ph in cnt_snaps.get((c, iss0 - lag), []):
                    if a != area:
                        csibs.append(ph)
            reg_cr = (sum(1 for ph, _ in sibs if ph >= 3) / len(sibs)) if sibs else 0.0
            reg_p3p_m = (sum(p3p for _, p3p in sibs) / len(sibs)) if sibs else 0.0
            reg_p3p_x = max(p3p for _, p3p in sibs) if sibs else 0.0
            has_reg = 1.0 if sibs else 0.0
            cnt_cr = (sum(1 for ph in csibs if ph >= 3) / len(csibs)) if csibs else 0.0

            ext_cutoff = iss0  # external feeds use <= iss0 - 1
            if xyz is not None:
                u7 = ucdp_c.get(lat, lon, xyz, ext_cutoff)
                w5 = wfp_c.get(c, lat, lon, xyz, ext_cutoff)
                nbrs = query_k_nbrs_v2(ipc_trees, xyz, iss0, (c, l1, area), ucdp_c, ch, wfp_c)
                has_gps = 1.0
            else:
                u7, w5, nbrs, has_gps = (0.0,) * 7, (0.0,) * 5, [], 0.0
            c9 = chirps_8(ch, ci, ext_cutoff)
            t_vec = make_node_vec30(ph0, 1.0, (p1_0, p2_0, p3_0, p4_0, p5_0, p3p_0), u7, c9, w5)
            # 12-month history ending at iss0 - 1 (1-month external lag)
            seq = build_seq(iss0 - 1, hist_all[:i], c, lat, lon, xyz, ci, ch, rain_raw, ucdp_mc, wfp_mc)
            # 15 causal context features (no gap, sin_t, cos_t, or raw lat/lon)
            ctx = [
                d_ph, ever_cr, prev_cr,
                math.sin(2 * math.pi * m_0 / 12.0), math.cos(2 * math.pi * m_0 / 12.0),
                d_p3p, d_p2, math.log1p(max(0.0, pop0)) / 15.0,
                has_gps, 1.0,
                has_reg, reg_cr, reg_p3p_m, reg_p3p_x, cnt_cr,
            ]
            matched_h = [
                (p_ph, p_p3p) for pf, pt_m, p_doa, p_ph, p_p3p in projs
                if pf <= t1_m and pt_m >= f1 and pf >= f0 and p_doa <= iss0
            ]
            is_h = bool(matched_h)
            hp3p = max(x[1] for x in matched_h) if matched_h else -1.0
            if in_test:
                n_te_ipc += 1
            else:
                n_tr_ipc += 1
            add_row(t_vec, seq, xyz, cid, nbrs, ctx, 1 if ph1 >= 3 else 0, float(p3p_1), True, in_test, is_h, float(hp3p), gap, iss0, c)

    print(f"Built v2 IPC: train={n_tr_ipc:,}, test={n_te_ipc:,} ({time.time()-t0:.1f}s)")

    # 4. Emit FEWS NET train (f1 <= CUTOFF_2023)
    n_fn = 0
    for (c, fnid), ym_map in fn_by_unit.items():
        cent = fn_cent.get(fnid)
        if cent is None:
            continue
        lat, lon, xyz, ci, cid, c_iso = cent
        pts = sorted(ym_map.items())
        for i in range(1, len(pts)):
            f0, ph0 = pts[i - 1]
            f1, ph1 = pts[i]
            gap = f1 - f0
            if gap <= 0 or gap > 14 or ph0 > 2 or f1 > CUTOFF_2023:
                continue
            if i >= 2:
                d_ph = float(ph0 - pts[i - 2][1])
                ever_cr = float(any(pts[j][1] >= 3 for j in range(i)))
                prev_cr = sum(1 for j in range(i) if pts[j][1] >= 3) / i
            else:
                d_ph = ever_cr = prev_cr = 0.0
            m_0 = (f0 - 1) % 12 + 1
            csibs = []
            for lag in range(0, 4):
                for u, ph in fn_cnt_snaps.get((c, f0 - lag), []):
                    if u != fnid:
                        csibs.append(ph)
            cnt_cr = (sum(1 for ph in csibs if ph >= 3) / len(csibs)) if csibs else 0.0

            ext_cutoff = f0
            u7 = ucdp_c.get(lat, lon, xyz, ext_cutoff)
            c9 = chirps_8(ch, ci, ext_cutoff)
            w5 = wfp_c.get(c_iso, lat, lon, xyz, ext_cutoff)
            nbrs = query_k_nbrs_v2(fn_trees, xyz, f0, fnid, ucdp_c, ch, wfp_c)
            t_vec = make_node_vec30(ph0, 0.0, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), u7, c9, w5)
            seq = build_seq(f0 - 1, pts[:i], c, lat, lon, xyz, ci, ch, rain_raw, ucdp_mc, wfp_mc)
            ctx = [
                d_ph, ever_cr, prev_cr,
                math.sin(2 * math.pi * m_0 / 12.0), math.cos(2 * math.pi * m_0 / 12.0),
                0.0, 0.0, 0.0,
                1.0, 0.0,
                0.0, 0.0, 0.0, 0.0, cnt_cr,
            ]
            n_fn += 1
            add_row(t_vec, seq, xyz, cid, nbrs, ctx, 1 if ph1 >= 3 else 0, -1.0, False, False, False, -1.0, gap, f0, c)

    node_x = np.nan_to_num(np.asarray(node_x_l, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)
    time_x = np.nan_to_num(np.asarray(time_x_l, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)
    node_xyz = np.asarray(node_xyz_l, dtype=np.float16)
    node_cid = np.asarray(node_cid_l, dtype=np.int16)
    node_lag = np.asarray(node_lag_l, dtype=np.float16)
    node_mask = np.asarray(node_mask_l, dtype=bool)
    ctx_x = np.nan_to_num(np.asarray(ctx_x_l, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y_bin = np.asarray(y_bin_l, dtype=np.int8)
    y_p3p = np.asarray(y_p3p_l, dtype=np.float32)
    is_ipc = np.asarray(is_ipc_l, dtype=bool)
    is_test = np.asarray(is_test_l, dtype=bool)
    is_human = np.asarray(is_h_l, dtype=bool)
    human_p3p = np.asarray(hp3p_l, dtype=np.float32)

    np.savez_compressed(
        OUT_SPACE,
        node_x=node_x, node_xyz=node_xyz, node_cid=node_cid, node_lag=node_lag, node_mask=node_mask,
        ctx_x=ctx_x, y_bin=y_bin, y_p3p=y_p3p, is_ipc=is_ipc, is_test=is_test,
        is_human=is_human, human_p3p=human_p3p,
        gaps=np.asarray(gap_l, dtype=np.int16),
        iss0=np.asarray(iss0_l, dtype=np.int32),
        countries=np.asarray(cnt_l),
    )
    np.savez_compressed(OUT_TIME, time_x=time_x)
    print(
        f"Saved {OUT_SPACE} ({OUT_SPACE.stat().st_size/1e6:.1f} MB) + {OUT_TIME} ({OUT_TIME.stat().st_size/1e6:.1f} MB)\n"
        f"N={len(y_bin):,} (train={(~is_test).sum():,}, test={is_test.sum():,}, human={is_human[is_test].sum()}) in {time.time()-t0:.1f}s"
    )


if __name__ == "__main__":
    main()
