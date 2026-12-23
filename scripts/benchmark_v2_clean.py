"""Benchmark v2: Publication-lag-adjusted rolling-origin evaluation of subnational food-crisis onset.

Protocol:
  1. Forecast origin: t_issue = max(From, Date of analysis).
  2. External publication lag: UCDP, CHIRPS, WFP, and NOAA VHI use data <= t_issue - 1.
  3. Temporally disjoint splits:
       For each test year Y in (2023, 2024, 2025):
         - Train: target realization t_target_issue <= (Y-1)-12
         - Test:  forecast origin t_issue in [Y-01, Y-12] (zero overlap with train)
  4. No realized horizon leakage: drops future gap, sin_t, and cos_t from features.
     Reports scores overall and by realized forecast lead (f1 - t_issue: 3-5, 6-8, 9-14 mo).
  5. Operational metrics: matured validation-frozen threshold from prior year, plus fixed
     alert budgets (Recall@Top-10%, Top-20%).
  6. Clustered uncertainty: paired cluster bootstrap (B=2,000) resampling (country, origin_quarter).
  7. Human IPC comparison: vintage-matched projections only (proj_doa <= t_issue),
     comparing ranking (PR-AUC, ROC) and binary alert F1/P/R (no Brier on Ph3+ %).
"""

import collections
import csv
import math
import time

from catboost import CatBoostClassifier
import lightgbm as lgb
import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score
import xgboost as xgb

from features import (
    CSV_PATH,
    DATA_DIR,
    FEWS_CENT,
    FEWS_CS,
    VHILookup,
    WFPPriceLookup,
    area_phase,
    build_gps_snapshot_trees,
    km_to_chord,
    latlon_to_xyz,
    load_centroids,
    load_chirps_features,
    load_ucdp_2010_2025,
    parse_ym,
    query_chirps,
    query_gps_neighbors,
    query_ucdp,
)
MONTH_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}


def parse_doa(s: str):
    """Parse 'Sep 2024' or '2024-09-01' into year*12 + month."""
    s = (s or "").strip()
    if len(s) >= 7 and s[:4].isdigit() and s[4] == "-":
        return int(s[:4]) * 12 + int(s[5:7])
    parts = s.split()
    if len(parts) >= 2:
        m = MONTH_MAP.get(parts[0][:3].lower())
        if m is not None and parts[-1][:4].isdigit():
            return int(parts[-1][:4]) * 12 + m
    return None


def recall_at_top_k(y, p, frac):
    n = len(y)
    k = max(1, int(round(n * frac)))
    top_idx = np.argsort(-p)[:k]
    return float(y[top_idx].sum() / max(1, y.sum()))


def prec_rec_f1_at_thr(y, p, thr):
    yp = (p >= thr).astype(int)
    tp = int(((yp == 1) & (y == 1)).sum())
    fp = int(((yp == 1) & (y == 0)).sum())
    fn = int(((yp == 0) & (y == 1)).sum())
    pr = tp / max(1, tp + fp)
    rc = tp / max(1, tp + fn)
    f1 = 2 * pr * rc / max(1e-9, pr + rc)
    return pr, rc, f1, tp, fp, fn


def best_f1_thr(y, p):
    precs, recs, thrs = precision_recall_curve(y, p)
    f1s = 2 * precs * recs / np.maximum(1e-9, precs + recs)
    i = int(np.argmax(f1s))
    return float(thrs[min(i, len(thrs) - 1)])


def cluster_bootstrap(y, models_dict, clusters, B=2000, seed=42):
    """Paired cluster bootstrap resampling (country, origin_quarter) blocks."""
    rng = np.random.default_rng(seed)
    by_cl = collections.defaultdict(list)
    for i, cl in enumerate(clusters):
        by_cl[cl].append(i)
    cl_arrays = [np.asarray(v, dtype=np.int32) for v in by_cl.values()]
    n_cl = len(cl_arrays)

    point = {}
    for k, p in models_dict.items():
        pc = np.clip(p, 0.0, 1.0)
        point[k] = {
            "pr": float(average_precision_score(y, pc)),
            "roc": float(roc_auc_score(y, pc)),
            "brier": float(brier_score_loss(y, pc)),
            "r10": recall_at_top_k(y, pc, 0.10),
            "r20": recall_at_top_k(y, pc, 0.20),
        }

    smp = {k: {"pr": [], "roc": [], "brier": []} for k in models_dict}
    done = 0
    while done < B:
        chosen = rng.integers(0, n_cl, size=n_cl)
        ix = np.concatenate([cl_arrays[c] for c in chosen])
        yi = y[ix]
        s = yi.sum()
        if s == 0 or s == len(yi):
            continue
        for k, p in models_dict.items():
            pi = np.clip(p[ix], 0.0, 1.0)
            smp[k]["pr"].append(average_precision_score(yi, pi))
            smp[k]["roc"].append(roc_auc_score(yi, pi))
            smp[k]["brier"].append(brier_score_loss(yi, pi))
        done += 1

    for k in models_dict:
        for m in ("pr", "roc", "brier"):
            arr = np.asarray(smp[k][m])
            point[k][f"{m}_lo"] = float(np.percentile(arr, 2.5))
            point[k][f"{m}_hi"] = float(np.percentile(arr, 97.5))
            smp[k][m] = arr
    return point, smp, n_cl


def load_ipc_vintage_clean(c_map, c_norm, ucdp_m, ch, wfp, vhi, r50, r150, r300, *, phase_task=False):
    """Loads IPC calm transitions with true vintage t_issue = max(From, Date of analysis)
    and ZERO future horizon features (no gap, sin_t, cos_t)."""
    by_rec = collections.defaultdict(dict)
    pop_rec = {}
    doa_rec = {}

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
    # Vintage-indexed spatial snapshots: keyed by t_issue (strictly available at t_issue!)
    gps_snaps = collections.defaultdict(list)
    reg_snaps = collections.defaultdict(list)  # (c, l1, t_issue) -> [(area, ph, p3p, p2)]
    cnt_snaps = collections.defaultdict(list)  # (c, t_issue) -> [(area, ph, p3p)]

    for key, pd in by_rec.items():
        c, l1, area, val, df, dt = key
        ph = area_phase(pd)
        m_from, m_to = parse_ym(df), parse_ym(dt)
        doa = doa_rec[key]
        t_issue = max(m_from, doa)  # TRUE availability month
        p1, p2, p3, p4, p5 = pd.get("1", 0.0), pd.get("2", 0.0), pd.get("3", 0.0), pd.get("4", 0.0), pd.get("5", 0.0)
        p3p = pd.get("3+", p3 + p4 + p5)
        if val == "current":
            pop = pop_rec.get((c, l1, area, df), 0.0)
            cur_by_area[(c, l1, area)].append((m_from, m_to, t_issue, df, ph, p1, p2, p3, p4, p5, p3p, pop))
            reg_snaps[(c, l1, t_issue)].append((area, ph, p3p, p2))
            cnt_snaps[(c, t_issue)].append((area, ph, p3p))
            pt = c_map.get((c, area)) or c_norm.get((c, area.lower()))
            if pt is not None:
                gps_snaps[t_issue].append((latlon_to_xyz(pt[0], pt[1]), ph, (c, l1, area)))
        elif "projection" in val:
            proj_by_area[(c, l1, area)].append((m_from, m_to, doa, ph, p3p))

    gps_trees = build_gps_snapshot_trees(gps_snaps)
    countries = sorted({k[0] for k in cur_by_area})
    c_to_id = {c: i for i, c in enumerate(countries)}

    # Separate feature blocks for controlled modality ablation (ZERO future gap/sin_t/cos_t!)
    blk_own, blk_sp, blk_ucdp, blk_ch, blk_wfp, blk_vhi = [], [], [], [], [], []
    meta = []  # (t_issue_0, t_issue_1, gap, c, area_key, y_bin, h_ph, h_p3p)

    for (c, l1, area), pts in cur_by_area.items():
        pts.sort(key=lambda x: (x[0], x[2]))
        projs = proj_by_area.get((c, l1, area), [])
        pt = c_map.get((c, area)) or c_norm.get((c, area.lower()))
        lat, lon = (pt[0], pt[1]) if pt is not None else (None, None)
        xyz = latlon_to_xyz(lat, lon) if pt is not None else None
        ci = ch["idx_exact"].get((c, area))
        if ci is None:
            ci = ch["idx_norm"].get((c, area.lower()))

        for i in range(1, len(pts)):
            f0, t0_m, iss0, df0, ph0, p1_0, p2_0, p3_0, p4_0, p5_0, p3p_0, pop0 = pts[i - 1]
            f1, t1_m, iss1, df1, ph1, *_ = pts[i]
            gap = f1 - f0
            # Require strictly future target realization (iss1 > iss0) and calm origin (ph0 <= 2)
            if gap <= 0 or gap > 14 or iss1 <= iss0 or (ph0 > 2 and not phase_task):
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
            sin_0, cos_0 = math.sin(2 * math.pi * m_0 / 12.0), math.cos(2 * math.pi * m_0 / 12.0)

            # Own IPC + origin season only (NO future gap, NO future target month!)
            f_own = [
                float(ph0), d_ph, ever_cr, prev_cr,
                sin_0, cos_0, float(c_to_id[c]),
                p1_0, p2_0, p3_0, p4_0, p5_0, p3p_0, d_p3p, d_p2, math.log1p(max(0.0, pop0)),
            ]

            # Strictly vintage-clean spatial neighbors: ONLY t_issue_nbr in [iss0 - 3, iss0]
            sibs = []
            csibs = []
            for lag in range(0, 4):
                for a, ph, p3p, p2 in reg_snaps.get((c, l1, iss0 - lag), []):
                    if a != area:
                        sibs.append((ph, p3p, p2))
                for a, ph, p3p in cnt_snaps.get((c, iss0 - lag), []):
                    if a != area:
                        csibs.append((ph, p3p))
            if sibs:
                reg_cr = sum(1 for ph, _, _ in sibs if ph >= 3) / len(sibs)
                reg_p3p_m = sum(p3p for _, p3p, _ in sibs) / len(sibs)
                reg_p3p_x = max(p3p for _, p3p, _ in sibs)
                reg_p2_m = sum(p2 for _, _, p2 in sibs) / len(sibs)
                reg_n = float(len(sibs))
            else:
                reg_cr = reg_p3p_m = reg_p3p_x = reg_p2_m = reg_n = np.nan
            if csibs:
                cnt_cr = sum(1 for ph, _ in csibs if ph >= 3) / len(csibs)
                cnt_p3p_m = sum(p3p for _, p3p in csibs) / len(csibs)
            else:
                cnt_cr = cnt_p3p_m = np.nan

            # Strictly causal external cutoff: <= iss0 - 1 (accounts for 1-month publication lag!)
            ext_cutoff = iss0  # query_* uses ext_cutoff - 1 == iss0 - 1!
            if xyz is not None:
                gps_nbr = query_gps_neighbors(gps_trees, xyz, iss0, (c, l1, area), r150, r300)
                f_ucdp = query_ucdp(ucdp_m, xyz, ext_cutoff, r50, r150, r300)
            else:
                gps_nbr = [np.nan] * 7
                f_ucdp = [np.nan] * 12

            f_sp = [reg_cr, reg_p3p_m, reg_p3p_x, reg_p2_m, reg_n, cnt_cr, cnt_p3p_m] + gps_nbr
            f_ch = query_chirps(ch, ci, ext_cutoff)
            f_wfp = wfp.query(c, lat, lon, xyz, ext_cutoff)
            f_vhi = vhi.query(c, area, lat, lon, xyz, ext_cutoff)

            # Vintage-matched human projection ONLY: proj_doa <= iss0 (published at or before origin!)
            matched_h = [
                (p_ph, p_p3p) for pf, pt_m, p_doa, p_ph, p_p3p in projs
                if pf <= t1_m and pt_m >= f1 and pf >= f0 and p_doa <= iss0
            ]
            h_ph = max(x[0] for x in matched_h) if matched_h else None
            h_p3p = max(x[1] for x in matched_h) if matched_h else None

            blk_own.append(f_own)
            blk_sp.append(f_sp)
            blk_ucdp.append(f_ucdp)
            blk_ch.append(f_ch)
            blk_wfp.append(f_wfp)
            blk_vhi.append(f_vhi)
            meta.append((iss0, iss1, f1 - iss0, c, (c, l1, area), 1 if ph1 >= 3 else 0, h_ph, h_p3p))
            if phase_task:
                meta[-1] += (ph0, ph1)

    return (
        {
            "own": np.asarray(blk_own, dtype=np.float32),
            "sp": np.asarray(blk_sp, dtype=np.float32),
            "ucdp": np.asarray(blk_ucdp, dtype=np.float32),
            "ch": np.asarray(blk_ch, dtype=np.float32),
            "wfp": np.asarray(blk_wfp, dtype=np.float32),
            "vhi": np.asarray(blk_vhi, dtype=np.float32),
        },
        meta,
        c_to_id,
    )


def load_fewsnet_vintage_clean(c_to_id, ucdp_m, ch, wfp, vhi, r50, r150, r300):
    """Loads FEWS NET 2011-2023 calm transitions with identical vintage-clean schema (no gap/sin_t)."""
    d_ch = np.load(DATA_DIR / "chirps_monthly_2011_2025.npz", allow_pickle=False)
    ch_tree = cKDTree(latlon_to_xyz(d_ch["lats"], d_ch["lons"]))
    r100 = km_to_chord(100.0)

    fn_cent = {}
    with open(FEWS_CENT, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lat, lon = float(r["lat"]), float(r["lon"])
            xyz = latlon_to_xyz(lat, lon)
            dist, idx = ch_tree.query(xyz, k=1)
            ci = int(idx) if dist <= r100 else None
            fn_cent[r["fnid"]] = (lat, lon, xyz, ci)

    by_unit = collections.defaultdict(dict)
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
            prev = by_unit[k].get(ym)
            if prev is None or ph > prev:
                by_unit[k][ym] = ph

    gps_snaps = collections.defaultdict(list)
    cnt_snaps = collections.defaultdict(list)
    for (c, fnid), ym_map in by_unit.items():
        cent = fn_cent.get(fnid)
        for ym, ph in ym_map.items():
            cnt_snaps[(c, ym)].append((fnid, ph))
            if cent is not None:
                gps_snaps[ym].append((cent[2], ph, fnid))
    gps_trees = build_gps_snapshot_trees(gps_snaps)

    blk_own, blk_sp, blk_ucdp, blk_ch, blk_wfp, blk_vhi = [], [], [], [], [], []
    iss1_l, y_l = [], []

    for (c, fnid), ym_map in by_unit.items():
        cent = fn_cent.get(fnid)
        if cent is None:
            continue
        lat, lon, xyz, ci = cent
        cid = float(c_to_id.get(c, -1))
        pts = sorted(ym_map.items())
        for i in range(1, len(pts)):
            f0, ph0 = pts[i - 1]
            f1, ph1 = pts[i]
            gap = f1 - f0
            if gap <= 0 or gap > 14 or ph0 > 2:
                continue
            if i >= 2:
                d_ph = float(ph0 - pts[i - 2][1])
                ever_cr = float(any(pts[j][1] >= 3 for j in range(i)))
                prev_cr = sum(1 for j in range(i) if pts[j][1] >= 3) / i
            else:
                d_ph = ever_cr = prev_cr = 0.0
            m_0 = (f0 - 1) % 12 + 1
            sin_0, cos_0 = math.sin(2 * math.pi * m_0 / 12.0), math.cos(2 * math.pi * m_0 / 12.0)

            csibs = []
            for lag in range(0, 4):
                for u, ph in cnt_snaps.get((c, f0 - lag), []):
                    if u != fnid:
                        csibs.append(ph)
            cnt_cr = (sum(1 for ph in csibs if ph >= 3) / len(csibs)) if csibs else np.nan

            ext_cutoff = f0  # strictly <= f0 - 1 (1-month publication lag)
            gps_nbr = query_gps_neighbors(gps_trees, xyz, f0, fnid, r150, r300)
            f_ucdp = query_ucdp(ucdp_m, xyz, ext_cutoff, r50, r150, r300)
            f_ch = query_chirps(ch, ci, ext_cutoff)
            f_wfp = wfp.query(c, lat, lon, xyz, ext_cutoff)
            f_vhi = vhi.query(c, None, lat, lon, xyz, ext_cutoff)

            blk_own.append([
                float(ph0), d_ph, ever_cr, prev_cr, sin_0, cos_0, cid,
                np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan,
            ])
            blk_sp.append([np.nan, np.nan, np.nan, np.nan, np.nan, cnt_cr, np.nan] + gps_nbr)
            blk_ucdp.append(f_ucdp)
            blk_ch.append(f_ch)
            blk_wfp.append(f_wfp)
            blk_vhi.append(f_vhi)
            iss1_l.append(f1)
            y_l.append(1 if ph1 >= 3 else 0)

    return (
        {
            "own": np.asarray(blk_own, dtype=np.float32),
            "sp": np.asarray(blk_sp, dtype=np.float32),
            "ucdp": np.asarray(blk_ucdp, dtype=np.float32),
            "ch": np.asarray(blk_ch, dtype=np.float32),
            "wfp": np.asarray(blk_wfp, dtype=np.float32),
            "vhi": np.asarray(blk_vhi, dtype=np.float32),
        },
        np.asarray(iss1_l, dtype=np.int32),
        np.asarray(y_l, dtype=np.int32),
    )


def concat_blocks(d, keys):
    return np.concatenate([d[k] for k in keys], axis=1)


def fit_gbdt_trio(X_tr, y_tr, w_tr, X_te):
    mx = xgb.XGBClassifier(
        n_estimators=500, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.7,
        min_child_weight=12, reg_lambda=12.0, random_state=0, eval_metric="logloss", n_jobs=-1,
    ).fit(X_tr, y_tr, sample_weight=w_tr)
    ml = lgb.LGBMClassifier(
        n_estimators=500, num_leaves=23, max_depth=6, learning_rate=0.03,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
        min_child_samples=40, reg_lambda=12.0, random_state=0, n_jobs=-1, verbose=-1,
    ).fit(X_tr, y_tr, sample_weight=w_tr)
    mc = CatBoostClassifier(
        iterations=800, depth=5, learning_rate=0.04, l2_leaf_reg=10.0,
        random_seed=0, thread_count=-1, verbose=0,
    ).fit(X_tr, y_tr, sample_weight=w_tr)
    px = mx.predict_proba(X_te)[:, 1]
    pl = ml.predict_proba(X_te)[:, 1]
    pc = mc.predict_proba(X_te)[:, 1]
    return px, pl, pc, (px + pl + pc) / 3.0


def main():
    t0 = time.time()
    c_map, c_norm = load_centroids()
    ucdp_m = load_ucdp_2010_2025()
    ch = load_chirps_features()
    wfp = WFPPriceLookup()
    vhi = VHILookup()
    r50, r150, r300 = km_to_chord(50), km_to_chord(150), km_to_chord(300)

    ipc_d, meta, c_to_id = load_ipc_vintage_clean(c_map, c_norm, ucdp_m, ch, wfp, vhi, r50, r150, r300)
    fn_d, fn_iss1, fn_y = load_fewsnet_vintage_clean(c_to_id, ucdp_m, ch, wfp, vhi, r50, r150, r300)
    print(f"Built Benchmark v2 datasets (IPC={len(meta):,}, FEWS NET={len(fn_y):,}) in {time.time()-t0:.1f}s\n")

    iss0 = np.array([m[0] for m in meta], dtype=np.int32)
    iss1 = np.array([m[1] for m in meta], dtype=np.int32)
    leads = np.array([m[2] for m in meta], dtype=np.int32)
    countries = np.array([m[3] for m in meta])
    y_ipc = np.array([m[5] for m in meta], dtype=np.int32)
    has_h = np.array([m[6] is not None for m in meta])
    h_p3p_all = np.array([m[7] if m[7] is not None else -1.0 for m in meta], dtype=np.float32)

    # 1. Rolling-origin historical backtest (2023, 2024, 2025; zero temporal overlap)
    print("=== 1. ROLLING-ORIGIN HISTORICAL BACKTEST (ZERO TEMPORAL OVERLAP) ===")
    all_keys = ["own", "sp", "ucdp", "ch", "wfp", "vhi"]
    X_ipc_wb = concat_blocks(ipc_d, ["own"])
    X_ipc_all = concat_blocks(ipc_d, all_keys)
    X_fn_all = concat_blocks(fn_d, all_keys)

    prev_val_thr_ours = 0.25

    for test_yr in (2023, 2024, 2025):
        cutoff = (test_yr - 1) * 12 + 12  # Dec of (test_yr - 1)
        ym_lo = test_yr * 12 + 1
        ym_hi = test_yr * 12 + 12

        tr_ipc = iss1 <= cutoff
        tr_fn = fn_iss1 <= cutoff
        te = (iss0 >= ym_lo) & (iss0 <= ym_hi)
        if tr_ipc.sum() < 100 or te.sum() < 50:
            continue

        # World Bank-style single-district XGB (IPC only, own features)
        m_wb = xgb.XGBClassifier(
            n_estimators=400, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=0, eval_metric="logloss", n_jobs=-1,
        ).fit(X_ipc_wb[tr_ipc], y_ipc[tr_ipc])
        p_wb = m_wb.predict_proba(X_ipc_wb[te])[:, 1]

        # Ours: 6-Mod GBDT Trio trained on FEWS NET + IPC (strictly target <= cutoff)
        Xtr = np.concatenate([X_fn_all[tr_fn], X_ipc_all[tr_ipc]], axis=0)
        ytr = np.concatenate([fn_y[tr_fn], y_ipc[tr_ipc]], axis=0)
        wtr = np.concatenate([np.ones(tr_fn.sum(), dtype=np.float32), np.full(tr_ipc.sum(), 4.0, dtype=np.float32)])
        px, pl, pc, p_trio = fit_gbdt_trio(Xtr, ytr, wtr, X_ipc_all[te])

        yt = y_ipc[te]
        pr_wb, roc_wb, br_wb = average_precision_score(yt, p_wb), roc_auc_score(yt, p_wb), brier_score_loss(yt, p_wb)
        pr_o, roc_o, br_o = average_precision_score(yt, p_trio), roc_auc_score(yt, p_trio), brier_score_loss(yt, p_trio)
        r10_wb, r20_wb = recall_at_top_k(yt, p_wb, 0.10), recall_at_top_k(yt, p_wb, 0.20)
        r10_o, r20_o = recall_at_top_k(yt, p_trio, 0.10), recall_at_top_k(yt, p_trio, 0.20)
        _, _, f1_frozen_o, *_ = prec_rec_f1_at_thr(yt, p_trio, prev_val_thr_ours)

        print(
            f"Year {test_yr} (train_ipc={tr_ipc.sum():4d}, train_fn={tr_fn.sum():6d}, test={te.sum():4d}, shocks={yt.sum():3d}={100*yt.mean():4.1f}%):"
        )
        print(
            f"  WB-style Single XGB : PR-AUC={pr_wb:.3f} | ROC={roc_wb:.3f} | Brier={br_wb:.4f} | R@Top10%={100*r10_wb:4.1f}% | R@Top20%={100*r20_wb:4.1f}%"
        )
        print(
            f"  Ours 6-Mod GBDT Trio: PR-AUC={pr_o:.3f} | ROC={roc_o:.3f} | Brier={br_o:.4f} | R@Top10%={100*r10_o:4.1f}% | R@Top20%={100*r20_o:4.1f}% | Frozen-Thr F1={f1_frozen_o:.3f} (thr={prev_val_thr_ours:.2f})"
        )
        # Freeze threshold from prior-year out-of-sample rows whose target realized by year-end
        next_cutoff = test_yr * 12 + 12
        matured = iss1[te] <= next_cutoff
        if matured.sum() >= 50 and 0 < yt[matured].sum() < matured.sum():
            prev_val_thr_ours = best_f1_thr(yt[matured], p_trio[matured])

    # 2. Main 2024-2025 evaluation (modality ablation, realized leads, cluster bootstrap)
    cutoff23 = 2023 * 12 + 12
    tr_ipc = iss1 <= cutoff23
    tr_fn = fn_iss1 <= cutoff23
    te = (iss0 >= 2024 * 12 + 1) & (iss0 <= 2025 * 12 + 12)
    yt = y_ipc[te]
    cl_te = [(countries[i], (iss0[i] - 1) // 3) for i in np.flatnonzero(te)]

    print(
        f"\n=== 2. MAIN 2024-2025 SPLIT (ZERO OVERLAP, NO FUTURE GAP) ==="
        f"\nTrain: IPC={tr_ipc.sum():,} (target <= 2023-12) + FEWS NET={tr_fn.sum():,} | "
        f"Test: {te.sum():,} transitions (origin in 2024-2025), {yt.sum():,} shocks ({100*yt.mean():.1f}%), "
        f"{len(set(cl_te))} country-quarter clusters\n"
    )

    # Controlled modality ablation (XGBoost fixed hyperparams for clean attribution)
    xgb_p = dict(
        n_estimators=500, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.7,
        min_child_weight=12, reg_lambda=12.0, random_state=0, eval_metric="logloss", n_jobs=-1,
    )
    preds = {}
    # 0. WB-style single-district (IPC only)
    m_wb = xgb.XGBClassifier(**xgb_p).fit(X_ipc_wb[tr_ipc], y_ipc[tr_ipc])
    preds["0_WB_Single_IPC"] = m_wb.predict_proba(X_ipc_wb[te])[:, 1]

    # 1. IPC only + Spatial Neighbors (no FEWS NET)
    X_ipc_sp = concat_blocks(ipc_d, ["own", "sp"])
    m_sp = xgb.XGBClassifier(**xgb_p).fit(X_ipc_sp[tr_ipc], y_ipc[tr_ipc])
    preds["1_IPC_plus_Spatial"] = m_sp.predict_proba(X_ipc_sp[te])[:, 1]

    # 2. + FEWS NET 2011-2023 (own + spatial)
    ytr = np.concatenate([fn_y[tr_fn], y_ipc[tr_ipc]], axis=0)
    wtr = np.concatenate([np.ones(tr_fn.sum(), dtype=np.float32), np.full(tr_ipc.sum(), 4.0, dtype=np.float32)])
    for name, keys in [
        ("2_plus_FEWSNET_Sp", ["own", "sp"]),
        ("3_plus_UCDP", ["own", "sp", "ucdp"]),
        ("4_plus_CHIRPS", ["own", "sp", "ucdp", "ch"]),
        ("5_plus_WFP", ["own", "sp", "ucdp", "ch", "wfp"]),
        ("6_plus_VHI_All6", ["own", "sp", "ucdp", "ch", "wfp", "vhi"]),
    ]:
        Xtr = np.concatenate([concat_blocks(fn_d, keys)[tr_fn], concat_blocks(ipc_d, keys)[tr_ipc]], axis=0)
        Xte = concat_blocks(ipc_d, keys)[te]
        m = xgb.XGBClassifier(**xgb_p).fit(Xtr, ytr, sample_weight=wtr)
        preds[name] = m.predict_proba(Xte)[:, 1]

    # 7. Full 6-Mod GBDT Trio (XGB + LGB + CB)
    Xtr_all = np.concatenate([X_fn_all[tr_fn], X_ipc_all[tr_ipc]], axis=0)
    _, _, _, preds["7_All6_GBDT_Trio"] = fit_gbdt_trio(Xtr_all, ytr, wtr, X_ipc_all[te])

    res, smp, n_cl = cluster_bootstrap(yt, preds, cl_te, B=2000, seed=42)
    print(f"Country-Quarter Cluster Bootstrap (n_clusters={n_cl}, B=2,000):")
    for k, r in res.items():
        print(
            f"  {k:20s} | PR-AUC={r['pr']:.3f} [{r['pr_lo']:.3f}, {r['pr_hi']:.3f}] | "
            f"ROC={r['roc']:.3f} [{r['roc_lo']:.3f}, {r['roc_hi']:.3f}] | "
            f"Brier={r['brier']:.4f} | R@Top10%={100*r['r10']:4.1f}% | R@Top20%={100*r['r20']:4.1f}%"
        )

    # Paired cluster bootstrap significance vs WB-style baseline
    print("\nPaired Cluster Bootstrap Diff vs 0_WB_Single_IPC:")
    for k in ("2_plus_FEWSNET_Sp", "5_plus_WFP", "7_All6_GBDT_Trio"):
        for m, lb in (("pr", False), ("roc", False), ("brier", True)):
            d = smp[k][m] - smp["0_WB_Single_IPC"][m]
            lo, hi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
            pw = float((d < 0).mean() if lb else (d > 0).mean())
            print(f"  {k:20s} ({m:5s}): diff={d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] | P(beats WB)={100*pw:.1f}%")

    # 3. Performance by realized forecast lead (f1 - t_issue)
    print("\n=== 3. PERFORMANCE BY REALIZED FORECAST LEAD (f1 - t_issue, NO FUTURE GAP IN FEATURES) ===")
    leads_te = leads[te]
    for label, lo, hi in [("<=2 months", -12, 2), ("3-5 months", 3, 5), ("6-8 months", 6, 8), ("9-14 months", 9, 14)]:
        bm = (leads_te >= lo) & (leads_te <= hi)
        if bm.sum() < 20 or yt[bm].sum() < 5:
            continue
        pwb_b = preds["0_WB_Single_IPC"][bm]
        po_b = preds["7_All6_GBDT_Trio"][bm]
        print(
            f"  {label:12s} (n={bm.sum():4d}, shocks={yt[bm].sum():3d}): "
            f"WB PR-AUC={average_precision_score(yt[bm], pwb_b):.3f} (ROC={roc_auc_score(yt[bm], pwb_b):.3f}) -> "
            f"Ours PR-AUC={average_precision_score(yt[bm], po_b):.3f} (ROC={roc_auc_score(yt[bm], po_b):.3f}, "
            f"R@Top20%={100*recall_at_top_k(yt[bm], po_b, 0.20):.1f}%)"
        )

    # =========================================================================
    # 4. VINTAGE-MATCHED HUMAN IPC COMPARISON (proj_doa <= iss0, ranking & binary alert ONLY)
    # =========================================================================
    te_h = te & has_h
    print(f"\n=== 4. VINTAGE-MATCHED HUMAN IPC COMPARISON (proj_doa <= t_issue, n={te_h.sum()}, shocks={y_ipc[te_h].sum()}) ===")
    if te_h.sum() >= 10 and 0 < y_ipc[te_h].sum() < te_h.sum():
        # Map te_h indices inside te
        te_idx_full = np.flatnonzero(te)
        h_in_te = has_h[te_idx_full]
        yh = yt[h_in_te]
        hp = h_p3p_all[te_idx_full][h_in_te]
        c_h = collections.Counter(countries[te_idx_full][h_in_te])
        print("  Countries in vintage-matched human subset:", dict(c_h.most_common()))
        h_pr, h_rc, h_f1, h_tp, h_fp, h_fn = prec_rec_f1_at_thr(yh, hp, 0.20)
        print(
            f"  Human IPC Projections : PR-AUC={average_precision_score(yh, hp):.3f} | "
            f"ROC={roc_auc_score(yh, hp):.3f} | Binary Alert (Ph3+>=20%) F1={h_f1:.3f} (P={h_pr:.2f}, R={h_rc:.2f}, TP={h_tp}, FP={h_fp}, FN={h_fn})"
        )
        for nm in ("0_WB_Single_IPC", "5_plus_WFP", "7_All6_GBDT_Trio"):
            pm = preds[nm][h_in_te]
            print(
                f"  {nm:21s} : PR-AUC={average_precision_score(yh, pm):.3f} | "
                f"ROC={roc_auc_score(yh, pm):.3f} | R@Top20%={100*recall_at_top_k(yh, pm, 0.20):.1f}%"
            )

    print(f"\nCompleted Benchmark v2 in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
