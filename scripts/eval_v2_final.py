"""Final Benchmark v2 evaluation.

Combines ST-MapTransformer (v2_st_transformer_preds.npz) with WB-style XGBoost
and the 6-modality GBDT Trio on the 3,863-row 2024-2025 test set (zero overlap,
78 country-quarter clusters).
"""

import time

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import xgboost as xgb

from benchmark_v2_clean import (
    cluster_bootstrap,
    concat_blocks,
    fit_gbdt_trio,
    load_fewsnet_vintage_clean,
    load_ipc_vintage_clean,
    prec_rec_f1_at_thr,
    recall_at_top_k,
)
from features import (
    DATA_DIR,
    VHILookup,
    WFPPriceLookup,
    km_to_chord,
    load_centroids,
    load_chirps_features,
    load_ucdp_2010_2025,
)


def main():
    t0 = time.time()
    st = np.load(DATA_DIR / "v2_st_transformer_preds.npz")
    p_st = st["probs"]
    y_st = st["y_te"]

    c_map, c_norm = load_centroids()
    ucdp_m = load_ucdp_2010_2025()
    ch = load_chirps_features()
    wfp = WFPPriceLookup()
    vhi = VHILookup()
    r50, r150, r300 = km_to_chord(50), km_to_chord(150), km_to_chord(300)

    ipc_d, meta, c_to_id = load_ipc_vintage_clean(c_map, c_norm, ucdp_m, ch, wfp, vhi, r50, r150, r300)
    fn_d, fn_iss1, fn_y = load_fewsnet_vintage_clean(c_to_id, ucdp_m, ch, wfp, vhi, r50, r150, r300)

    iss0 = np.array([m[0] for m in meta], dtype=np.int32)
    iss1 = np.array([m[1] for m in meta], dtype=np.int32)
    leads = np.array([m[2] for m in meta], dtype=np.int32)
    countries = np.array([m[3] for m in meta])
    y_ipc = np.array([m[5] for m in meta], dtype=np.int32)
    has_h = np.array([m[6] is not None for m in meta])
    h_p3p_all = np.array([m[7] if m[7] is not None else -1.0 for m in meta], dtype=np.float32)

    cutoff23 = 2023 * 12 + 12
    tr_ipc = iss1 <= cutoff23
    tr_fn = fn_iss1 <= cutoff23
    te = (iss0 >= 2024 * 12 + 1) & (iss0 <= 2025 * 12 + 12)
    yt = y_ipc[te]
    assert len(yt) == len(y_st) and (yt == y_st).all(), "Benchmark v2 alignment mismatch!"
    cl_te = [(countries[i], (iss0[i] - 1) // 3) for i in np.flatnonzero(te)]

    all_keys = ["own", "sp", "ucdp", "ch", "wfp", "vhi"]
    X_ipc_wb = concat_blocks(ipc_d, ["own"])
    X_ipc_all = concat_blocks(ipc_d, all_keys)
    X_fn_all = concat_blocks(fn_d, all_keys)

    m_wb = xgb.XGBClassifier(
        n_estimators=500, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.7,
        min_child_weight=12, reg_lambda=12.0, random_state=0, eval_metric="logloss", n_jobs=-1,
    ).fit(X_ipc_wb[tr_ipc], y_ipc[tr_ipc])
    p_wb = m_wb.predict_proba(X_ipc_wb[te])[:, 1]

    Xtr = np.concatenate([X_fn_all[tr_fn], X_ipc_all[tr_ipc]], axis=0)
    ytr = np.concatenate([fn_y[tr_fn], y_ipc[tr_ipc]], axis=0)
    wtr = np.concatenate([np.ones(tr_fn.sum(), dtype=np.float32), np.full(tr_ipc.sum(), 4.0, dtype=np.float32)])
    px, pl, pc, p_trio = fit_gbdt_trio(Xtr, ytr, wtr, X_ipc_all[te])

    p_4fam = 0.70 * p_trio + 0.30 * p_st

    models = {
        "WB_Single_IPC": p_wb,
        "V2_ST_MapTransformer": p_st,
        "V2_GBDT_Trio": p_trio,
        "V2_4Fam_Ens": p_4fam,
    }
    res, smp, n_cl = cluster_bootstrap(yt, models, cl_te, B=2000, seed=42)

    print(f"=== FINAL BENCHMARK V2 (n={len(yt):,}, shocks={yt.sum()}, clusters={n_cl}, B=2,000) ===")
    for k, r in res.items():
        print(
            f"  {k:22s} | PR-AUC={r['pr']:.3f} [{r['pr_lo']:.3f}, {r['pr_hi']:.3f}] | "
            f"ROC={r['roc']:.3f} [{r['roc_lo']:.3f}, {r['roc_hi']:.3f}] | "
            f"Brier={r['brier']:.4f} | R@Top10%={100*r['r10']:4.1f}% | R@Top20%={100*r['r20']:4.1f}%"
        )

    print("\nPaired Cluster Bootstrap Significance:")
    for a, b in [("V2_GBDT_Trio", "WB_Single_IPC"), ("V2_4Fam_Ens", "WB_Single_IPC"), ("V2_4Fam_Ens", "V2_GBDT_Trio")]:
        for m, lb in (("pr", False), ("roc", False), ("brier", True)):
            d = smp[a][m] - smp[b][m]
            lo, hi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
            pw = float((d < 0).mean() if lb else (d > 0).mean())
            print(f"  {a:14s} vs {b:14s} ({m:5s}): diff={d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] | P(A beats B)={100*pw:.1f}%")

    print("\n=== PERFORMANCE BY REALIZED FORECAST LEAD (f1 - t_issue) ===")
    leads_te = leads[te]
    for label, lo, hi in [("<=2 months", -12, 2), ("3-5 months", 3, 5), ("6-8 months", 6, 8), ("9-14 months", 9, 14)]:
        bm = (leads_te >= lo) & (leads_te <= hi)
        if bm.sum() < 20 or yt[bm].sum() < 5:
            continue
        print(
            f"  {label:12s} (n={bm.sum():4d}, shocks={yt[bm].sum():3d}): "
            f"WB={average_precision_score(yt[bm], p_wb[bm]):.3f} (ROC={roc_auc_score(yt[bm], p_wb[bm]):.3f}) | "
            f"GBDT={average_precision_score(yt[bm], p_trio[bm]):.3f} (ROC={roc_auc_score(yt[bm], p_trio[bm]):.3f}) | "
            f"4Fam={average_precision_score(yt[bm], p_4fam[bm]):.3f} (ROC={roc_auc_score(yt[bm], p_4fam[bm]):.3f}, "
            f"R@Top20%={100*recall_at_top_k(yt[bm], p_4fam[bm], 0.20):.1f}%)"
        )

    te_idx = np.flatnonzero(te)
    h_in_te = has_h[te_idx]
    yh = yt[h_in_te]
    hp = h_p3p_all[te_idx][h_in_te]
    print(f"\n=== VINTAGE-MATCHED HUMAN IPC SUBSET (n={len(yh)}, shocks={yh.sum()}) ===")
    h_pr, h_rc, h_f1, *_ = prec_rec_f1_at_thr(yh, hp, 0.20)
    print(f"  Human IPC Projections  | PR-AUC={average_precision_score(yh, hp):.3f} | ROC={roc_auc_score(yh, hp):.3f} | Alert F1={h_f1:.3f}")
    for nm, p in models.items():
        pm = p[h_in_te]
        print(f"  {nm:22s} | PR-AUC={average_precision_score(yh, pm):.3f} | ROC={roc_auc_score(yh, pm):.3f} | R@Top20%={100*recall_at_top_k(yh, pm, 0.20):.1f}%")

    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
