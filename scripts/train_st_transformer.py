"""Spatio-Temporal Distance-Biased Map Transformer (37-token Space-Time Attention).

Token layout:
  - Token 0:       Target district state at origin t_issue
  - Tokens 1..12:  Target district 12-month history (t_issue-12 .. t_issue-1):
                   CHIRPS rain/SPI, UCDP conflict, WFP prices, past IPC/FEWS phase, calendar month
  - Tokens 13..36: 24 nearest spatial neighbor districts within 500 km (including cross-border)

Each pair (u, v) in the 37x37 attention matrix receives a learned per-head bias from:
  [dist_km/200, log1p(dist_km)/6, signed_dt/12, |dt|/12, same_country, is_time_time, is_space_space]
"""

import argparse
import copy
import math
import time

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F


def score_probs(name, y_true, probs):
    pr_auc = average_precision_score(y_true, probs)
    roc_auc = roc_auc_score(y_true, probs)
    brier = brier_score_loss(y_true, np.clip(probs, 0.0, 1.0))
    precs, recs, _ = precision_recall_curve(y_true, probs)
    f1s = 2 * precs * recs / np.maximum(1e-9, precs + recs)
    best_i = int(np.argmax(f1s))
    ok50 = np.where(precs >= 0.50)[0]
    rec_at_50p = float(recs[ok50].max()) if len(ok50) else 0.0
    print(
        f"{name:38s} | PR-AUC={pr_auc:.3f} | ROC={roc_auc:.3f} | "
        f"Best-F1={f1s[best_i]:.3f} (P={precs[best_i]:.2f}, R={recs[best_i]:.2f}) | "
        f"R@50%P={rec_at_50p:.3f} | Brier={brier:.4f}",
        flush=True,
    )
    return pr_auc


class PeriodicEmbedding(nn.Module):
    def __init__(self, n_features: int, k_freq: int = 4, d_out: int = 64, sigma: float = 0.5):
        super().__init__()
        self.freqs = nn.Parameter(torch.randn(n_features, k_freq) * sigma)
        in_dim = n_features * (1 + 2 * k_freq)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d_out),
            nn.LayerNorm(d_out),
            nn.SiLU(),
            nn.Linear(d_out, d_out),
        )

    def forward(self, x):
        angles = 2.0 * math.pi * x.unsqueeze(-1) * self.freqs
        feats = torch.cat([x.unsqueeze(-1), torch.sin(angles), torch.cos(angles)], dim=-1)
        return self.proj(feats.flatten(-2))


class SpatioTemporalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 3),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 3, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, st_bias, key_mask):
        B, S, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, S, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head) + st_bias
        logits = logits.masked_fill(~key_mask[:, None, None, :], -1e9)
        attn = self.drop(F.softmax(logits, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, S, D)
        x = x + self.drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


class SpatioTemporalMapTransformer(nn.Module):
    def __init__(self, f_node: int = 30, f_time: int = 18, f_ctx: int = 18, d_model: int = 64, n_heads: int = 4, n_layers: int = 3, dropout: float = 0.25):
        super().__init__()
        self.node_enc = PeriodicEmbedding(f_node, k_freq=4, d_out=d_model)
        self.time_enc = PeriodicEmbedding(f_time, k_freq=4, d_out=d_model)
        self.role_emb = nn.Embedding(3, d_model)  # 0=target, 1=time_step, 2=spatial_neighbor
        self.time_pos = nn.Parameter(torch.randn(1, 12, d_model) * 0.02)

        self.st_edge_mlp = nn.Sequential(
            nn.Linear(7, 32),
            nn.SiLU(),
            nn.Linear(32, n_heads),
        )
        self.blocks = nn.ModuleList([SpatioTemporalBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d_model)

        self.ctx_enc = PeriodicEmbedding(f_ctx, k_freq=4, d_out=64)
        self.ctx_drop = nn.Dropout(dropout)
        self.tab_skip = nn.Sequential(
            nn.Linear(d_model + 64, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(dropout), nn.Linear(64, 2)
        )
        # Readout: h_target + h_time_recent (last 3m) + h_time_early (m-11..m-4) + h_nbr_near (<150km) + h_nbr_far + ctx
        self.head = nn.Sequential(
            nn.Linear(d_model * 5 + 64, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 2),
        )

    def build_st_bias(self, node_xyz, node_cid, node_lag):
        # node_xyz: [B, 25, 3], node_cid: [B, 25], node_lag: [B, 25]
        # Construct unified 37-token coordinates: [target(0), time(1..12), nbrs(13..36)]
        B = node_xyz.shape[0]
        dev = node_xyz.device
        dtype = node_xyz.dtype

        t_xyz = node_xyz[:, 0:1, :].expand(B, 12, 3)
        full_xyz = torch.cat([node_xyz[:, 0:1, :], t_xyz, node_xyz[:, 1:, :]], dim=1)  # [B, 37, 3]

        t_cid = node_cid[:, 0:1].expand(B, 12)
        full_cid = torch.cat([node_cid[:, 0:1], t_cid, node_cid[:, 1:]], dim=1)  # [B, 37]

        # Signed time coordinate (months relative to ym0):
        # target=0, time tokens = -11..-0, neighbors = -lag (0..-3)
        t_coord = torch.arange(-11, 1, device=dev, dtype=dtype).unsqueeze(0).expand(B, 12)
        full_t = torch.cat([torch.zeros((B, 1), device=dev, dtype=dtype), t_coord, -node_lag[:, 1:]], dim=1)  # [B, 37]

        chord = torch.cdist(full_xyz, full_xyz).clamp(min=0.0, max=1.9999)
        dist_km = 2.0 * 6371.0 * torch.asin(chord * 0.5)
        dt = (full_t[:, :, None] - full_t[:, None, :]) / 12.0  # signed time difference
        same_c = (full_cid[:, :, None] == full_cid[:, None, :]).float()

        # Token type flags for pair_type features
        is_time = torch.zeros(37, device=dev, dtype=dtype)
        is_time[1:13] = 1.0
        is_nbr = torch.zeros(37, device=dev, dtype=dtype)
        is_nbr[13:] = 1.0
        tt = (is_time[:, None] * is_time[None, :]).unsqueeze(0).expand(B, 37, 37)
        ss = (is_nbr[:, None] * is_nbr[None, :]).unsqueeze(0).expand(B, 37, 37)

        e = torch.stack([
            dist_km / 200.0,
            torch.log1p(dist_km) / 6.0,
            dt,
            torch.abs(dt),
            same_c,
            tt,
            ss,
        ], dim=-1)  # [B, 37, 37, 7]
        bias = self.st_edge_mlp(e).permute(0, 3, 1, 2).contiguous()  # [B, H, 37, 37]
        return bias, dist_km[:, 0, 13:]  # dist from target to 24 neighbors

    def forward(self, node_x, time_x, node_xyz, node_cid, node_lag, node_mask, ctx_x):
        B = node_x.shape[0]
        dev = node_x.device

        h_nodes = self.node_enc(node_x)  # [B, 25, D]
        h_time = self.time_enc(time_x) + self.time_pos  # [B, 12, D]
        c = self.ctx_drop(self.ctx_enc(ctx_x))
        skip_out = self.tab_skip(torch.cat([h_nodes[:, 0], c], dim=-1))

        # Assemble 37 tokens: [target(0), time(1..12), neighbors(13..36)]
        r0 = self.role_emb(torch.zeros((B, 1), dtype=torch.long, device=dev))
        r1 = self.role_emb(torch.ones((B, 12), dtype=torch.long, device=dev))
        r2 = self.role_emb(torch.full((B, 24), 2, dtype=torch.long, device=dev))

        x = torch.cat([h_nodes[:, 0:1] + r0, h_time + r1, h_nodes[:, 1:] + r2], dim=1)  # [B, 37, D]
        full_mask = torch.cat([node_mask[:, 0:1], torch.ones((B, 12), dtype=torch.bool, device=dev), node_mask[:, 1:]], dim=1)

        st_bias, d_nbr = self.build_st_bias(node_xyz, node_cid, node_lag)
        for blk in self.blocks:
            x = blk(x, st_bias, full_mask)
        x = self.out_norm(x)

        h_t = x[:, 0]
        h_time_recent = x[:, 10:13].mean(dim=1)  # last 3 months (ym0-2..ym0)
        h_time_early = x[:, 1:10].mean(dim=1)    # earlier 9 months (ym0-11..ym0-3)

        h_n = x[:, 13:]
        nm = node_mask[:, 1:]
        m_near = (nm & (d_nbr < 150.0)).unsqueeze(-1).float()
        m_far = (nm & (d_nbr >= 150.0)).unsqueeze(-1).float()
        p_near = (h_n * m_near).sum(dim=1) / m_near.sum(dim=1).clamp(min=1.0)
        p_far = (h_n * m_far).sum(dim=1) / m_far.sum(dim=1).clamp(min=1.0)

        out = skip_out + self.head(torch.cat([h_t, h_time_recent, h_time_early, p_near, p_far, c], dim=-1))
        return out[:, 0], torch.sigmoid(out[:, 1])


def fit_norm(idx, data, time_x):
    mask = data["node_mask"][idx]
    raw_nx = np.nan_to_num(data["node_x"][idx].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    vn = raw_nx[mask]
    n_mu = vn.mean(axis=0).astype(np.float32)
    n_sd = np.maximum(vn.std(axis=0), 1e-3).astype(np.float32)

    raw_tx = np.nan_to_num(time_x[idx].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    t_mu = raw_tx.reshape(-1, raw_tx.shape[-1]).mean(axis=0).astype(np.float32)
    t_sd = np.maximum(raw_tx.reshape(-1, raw_tx.shape[-1]).std(axis=0), 1e-3).astype(np.float32)

    raw_cx = np.nan_to_num(data["ctx_x"][idx].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    c_mu = raw_cx.mean(axis=0).astype(np.float32)
    c_sd = np.maximum(raw_cx.std(axis=0), 1e-3).astype(np.float32)
    return n_mu, n_sd, t_mu, t_sd, c_mu, c_sd


def prep_split(idx, data, time_x, n_mu, n_sd, t_mu, t_sd, c_mu, c_sd):
    raw_nx = np.nan_to_num(data["node_x"][idx].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    nx = np.clip((raw_nx - n_mu) / n_sd, -8.0, 8.0)
    mask = data["node_mask"][idx]
    nx[~mask] = 0.0

    raw_tx = np.nan_to_num(time_x[idx].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    tx = np.clip((raw_tx - t_mu) / t_sd, -8.0, 8.0)

    raw_cx = np.nan_to_num(data["ctx_x"][idx].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    cx = np.clip((raw_cx - c_mu) / c_sd, -8.0, 8.0)
    return (
        torch.from_numpy(nx),
        torch.from_numpy(tx),
        torch.from_numpy(data["node_xyz"][idx].astype(np.float32)),
        torch.from_numpy(data["node_cid"][idx].astype(np.int64)),
        torch.from_numpy(data["node_lag"][idx].astype(np.float32)),
        torch.from_numpy(mask),
        torch.from_numpy(cx),
        torch.from_numpy(data["y_bin"][idx].astype(np.float32)),
        torch.from_numpy(data["y_p3p"][idx].astype(np.float32)),
        torch.from_numpy(data["is_ipc"][idx].astype(np.float32)),
    )


@torch.no_grad()
def predict_tensors(model, tensors, batch_size, device):
    model.eval()
    N = tensors[0].shape[0]
    probs, p3ps = [], []
    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        nx, tx, nxyz, ncid, nlag, nmask, cx = [t[s:e].to(device) for t in tensors[:7]]
        logit, p3p = model(nx, tx, nxyz, ncid, nlag, nmask, cx)
        probs.append(torch.sigmoid(logit).cpu().numpy())
        p3ps.append(p3p.cpu().numpy())
    return np.concatenate(probs), np.concatenate(p3ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data/v2_space_k24.npz")
    ap.add_argument("--time", type=str, default="data/v2_time12.npz")
    ap.add_argument("--out", type=str, default="data/v2_st_transformer_preds.npz")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--wd", type=float, default=3e-2)
    ap.add_argument("--dropout", type=float, default=0.25)
    ap.add_argument("--ipc-weight", type=float, default=4.0)
    ap.add_argument("--ema-decay", type=float, default=0.992)
    ap.add_argument("--seeds", type=str, default="0,1,2,3,4")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | torch threads: {torch.get_num_threads()}", flush=True)

    raw = np.load(args.data)
    data = {k: raw[k] for k in raw.files}
    if data["ctx_x"].shape[-1] == 20:
        # Drop raw lat/lon columns (11, 12) for translation invariance
        keep = [i for i in range(20) if i not in (11, 12)]
        data["ctx_x"] = data["ctx_x"][:, keep]
    time_x = np.load(args.time)["time_x"]

    tr_idx = np.flatnonzero(~data["is_test"])
    te_idx = np.flatnonzero(data["is_test"])
    norms = fit_norm(tr_idx, data, time_x)
    tr_t = prep_split(tr_idx, data, time_x, *norms)
    te_t = prep_split(te_idx, data, time_x, *norms)

    y_te = data["y_bin"][te_idx].astype(np.int32)
    is_h = data["is_human"][te_idx]
    h_p3p = data["human_p3p"][te_idx][is_h]
    y_h = y_te[is_h]

    N_tr = len(tr_idx)
    steps_per_ep = N_tr // args.batch_size
    total_steps = args.epochs * steps_per_ep
    warmup_steps = max(1, int(0.15 * total_steps))
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    all_probs, all_p3ps = [], []
    for seed in seeds:
        t0 = time.time()
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = SpatioTemporalMapTransformer(
            f_node=data["node_x"].shape[-1],
            f_time=time_x.shape[-1],
            f_ctx=data["ctx_x"].shape[-1],
            dropout=args.dropout,
        ).to(device)
        ema_model = copy.deepcopy(model)
        if seed == seeds[0]:
            print(f"SpatioTemporalMapTransformer params: {sum(p.numel() for p in model.parameters()):,} | train={N_tr:,} | test={len(te_idx):,}", flush=True)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

        def lr_lambda(step):
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

        for ep in range(1, args.epochs + 1):
            model.train()
            perm = torch.randperm(N_tr)
            tot, nb = 0.0, 0
            for s in range(0, N_tr - args.batch_size + 1, args.batch_size):
                b = perm[s:s + args.batch_size]
                nx, tx, nxyz, ncid, nlag, nmask, cx, yb, yp3p, is_ipc = [t[b].to(device) for t in tr_t]
                logit, pred_p3p = model(nx, tx, nxyz, ncid, nlag, nmask, cx)
                w = 1.0 + (args.ipc_weight - 1.0) * is_ipc
                y_sm = yb * 0.99 + 0.005
                bce = (F.binary_cross_entropy_with_logits(logit, y_sm, reduction="none") * w).mean()
                has_p3p = yp3p >= 0.0
                aux = F.smooth_l1_loss(pred_p3p[has_p3p], yp3p[has_p3p]) if has_p3p.any() else 0.0
                loss = bce + 0.5 * aux
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
                sched.step()
                with torch.no_grad():
                    for pe, p in zip(ema_model.parameters(), model.parameters()):
                        pe.mul_(args.ema_decay).add_(p, alpha=1.0 - args.ema_decay)
                tot += float(loss.item())
                nb += 1

            pr, p3 = predict_tensors(ema_model, te_t, args.batch_size * 2, device)
            print(f"  [seed {seed} ep {ep}/{args.epochs} EMA] loss={tot/max(1,nb):.4f} ({time.time()-t0:.1f}s) -> ", end="", flush=True)
            score_probs("ST-MapTransformer", y_te, pr)

        all_probs.append(pr)
        all_p3ps.append(p3)
        score_probs(f"Seed {seed} EMA HUMAN n={len(y_h)}", y_h, pr[is_h])
        np.savez_compressed(
            args.out,
            probs=np.mean(all_probs, axis=0),
            p3p=np.mean(all_p3ps, axis=0),
            y_te=y_te,
            is_human=is_h,
            human_p3p=h_p3p,
        )

    ens_pr = np.mean(all_probs, axis=0)
    ens_p3 = np.mean(all_p3ps, axis=0)
    print(f"\n=== SPATIO-TEMPORAL MAP TRANSFORMER (FULL n={len(y_te):,}) ===", flush=True)
    score_probs("ST-MapTransformer (5-seed EMA)", y_te, ens_pr)
    print(f"\n=== SPATIO-TEMPORAL MAP TRANSFORMER (HUMAN n={len(y_h)}) ===", flush=True)
    score_probs("Human IPC Proj Ph3+ %", y_h, h_p3p)
    score_probs("ST-MapTransformer (5-seed EMA)", y_h, ens_pr[is_h])

    np.savez_compressed(args.out, probs=ens_pr, p3p=ens_p3, y_te=y_te, is_human=is_h, human_p3p=h_p3p)
    print(f"\nSaved predictions -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
