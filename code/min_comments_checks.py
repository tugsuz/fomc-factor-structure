"""Computations behind the answers to Prof. Ahn's comments of 30 Oct 2026.

Panel: 379 Fama-French daily portfolios, excess returns in percent, 1994-01-03 to 2026-08-31.
Day types from day_types.py (260 scheduled FOMC days; no-news pool of 5,813 days). Two versions
of the data: (a) raw returns; (c) each day's cross-section demeaned and divided by its own
standard deviation. Every count double demeans the panel first (x_it - mean_i - mean_t + mean),
as in Ahn and Horenstein (2013). Notation: r is the number of factors; mu_j is the j-th largest
eigenvalue of XX'/(NT); ER(r) = mu_r / mu_{r+1}; r_ER and r_GR are the Ahn-Horenstein estimates
with the mock eigenvalue mu_0 = V(0)/ln(m), so r = 0 is allowed; kmax = 8.

Part 1 (comment 1). Random subsets of the no-news pool with T = 130 ... 4160 days and the full
  pool (T = 5,813): ER(1), mu_1, mu_2 and the count. Shows how the sampling spread depends on T
  and why the FOMC panel (T = 260) must be compared with subsets of the same T.
Part 2 (comment 5). (i) Counts on the pooled panels (pool only, FOMC + pool, all days).
  (ii) FOMC days projected on loadings estimated from the pool days only; the count on the
  residual panel (r = 0 means no FOMC-only direction) and the unexplained share, against
  held-out pool days of the same length. Version (a) also without 27 Jan 2021.
  (iii) The first pool loading vector against the first loading vector estimated on the FOMC days
  alone: cosine, and the subspace overlap for r = 2 and 3 (sum of squared canonical correlations,
  the generalized correlation of Pelger and Xiong 2022), against random 260-day pool subsets.
  (iv) Same loadings, different variances: the variance share of pool factors 1 and 2 on FOMC days
  and on pool days.
  (v) Simulation of Prof. Ahn's model: factor 1 on every day, factor 2 only on 4.3 percent of the
  days (the FOMC share), with the eigenvalue structure calibrated to the pool (ER(1) about 1.65,
  r_ER = 1). The count on the pooled panel, on the FOMC subsample, the residual count after the
  pool loadings, and the cosine between the FOMC first loading vector and the true loadings.
Part 3 (comment 6). What the first direction is: correlation of the first and second pool loading
  vectors (version (c)) with the portfolios' market, SMB and HML betas. Per-day share of the
  cross-sectional variance explained by pool factor 1 on FOMC days and pool days. FOMC days
  compared with pool days matched on the size of the market return (placebo drawn within
  |Mkt-RF| deciles).
Part 4 (comment 7 preview). FOMC days split by the size of the policy surprise: the first principal
  component of the USMPD 30-minute changes in MP1, MP2, ED2, ED3, ED4 (sign set so that it moves
  with the 2-year yield), halves and terciles by |surprise|, with same-T pool placebos; Spearman
  correlations of the per-day factor-1 share with |surprise|, with the Bauer-Swanson MPS where
  available, and with |Mkt-RF|.

Outputs: results/min_comments_2026-10-30/ (csv files per part and summary.txt).
Usage: python min_comments_checks.py [--draws 100] [--sims 50]
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import paths
from day_types import day_types
from factor_count import ahn_horenstein
from load_data import portfolio_panel

OUT = os.path.join(paths.RESULTS, "min_comments_2026-10-30")
KMAX = 8
SEED = 20261030
OUTLIER = pd.Timestamp("2021-01-27")


def day_scale(X):
    Xc = X - X.mean(axis=1, keepdims=True)
    return Xc / Xc.std(axis=1, ddof=1, keepdims=True)


def day_demean(X):
    return X - X.mean(axis=1, keepdims=True)


VERSIONS = {"a": lambda Z: Z, "c": day_scale}
# the same transformations with the cross-sectional mean removed (what double demeaning does to a day)
PREP = {"a": day_demean, "c": day_scale}


def stats(X):
    o = ahn_horenstein(X, kmax=KMAX)
    mu = o["eigenvalues"]
    return {"r_ER": o["k_er"], "r_GR": o["k_gr"], "ER1": float(o["er"][1]), "ER2": float(o["er"][2]), "ER3": float(o["er"][3]),
            "mu1": float(mu[0]), "mu2": float(mu[1]), "mu3": float(mu[2]), "mu_bulk": float(np.median(mu[8:min(len(mu), 60)])),
            "share1": float(mu[0] / mu.sum()), "er_seq": o["er"]}


def loadings(Z, r):
    """Top-r right singular vectors (N x r, orthonormal) of the series-demeaned panel Z."""
    Zc = Z - Z.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Zc, full_matrices=False)
    return Vt[:r].T


def residual_after(Y, L):
    """Residuals of each day's cross-section after projecting on the columns of L (with a constant)."""
    A = np.column_stack([np.ones(L.shape[0]), L])
    P = A @ np.linalg.pinv(A)
    return Y - Y @ P.T


def overlap(LA, LB):
    """Sum of squared canonical correlations between the column spaces of LA and LB (orthonormal columns)."""
    s = np.linalg.svd(LA.T @ LB, compute_uv=False)
    return float((s ** 2).sum())


def q(a, p):
    return float(np.percentile(a, p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--sims", type=int, default=50)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    X, ff = portfolio_panel(paths.FRENCH, start="1994-01-01")
    X = X.loc[:, X.notna().all()]
    dates = X.index
    Xv = X.values
    N = Xv.shape[1]
    dt = day_types(dates)
    f_idx = np.flatnonzero(dt.fomc.values)
    p_idx = np.flatnonzero(dt.pool.values)
    Tf = len(f_idx)
    lines = [f"Panel {Xv.shape}, FOMC days {Tf}, pool days {len(p_idx)}; kmax = {KMAX}; draws {args.draws}; seed {SEED}", ""]

    def draw_pool(T):
        return np.sort(rng.choice(p_idx, size=T, replace=False))

    # ------------------------------------------------------------ Part 1: T dependence
    lines.append("PART 1 (comment 1). Random subsets of the no-news pool, by T; last row of each block = all pool days; FOMC row for comparison")
    rows = []
    for v in VERSIONS:
        for T in (130, 260, 520, 1040, 2080, 4160, len(p_idx)):
            nd = 1 if T == len(p_idx) else args.draws
            recs = []
            for b in range(nd):
                idx = p_idx if T == len(p_idx) else draw_pool(T)
                recs.append(stats(VERSIONS[v](Xv[idx])))
            d = pd.DataFrame([{k: s[k] for k in s if k != "er_seq"} for s in recs])
            rows.append({"version": v, "T": T, "draws": nd, "ER1_median": d.ER1.median(), "ER1_p5": d.ER1.quantile(0.05), "ER1_p95": d.ER1.quantile(0.95),
                         "r_ER_median": d.r_ER.median(), "r_ER_dist": " ".join(f"{int(k)}:{x:.2f}" for k, x in d.r_ER.value_counts(normalize=True).sort_index().items()),
                         "mu1_median": d.mu1.median(), "mu1_p5": d.mu1.quantile(0.05), "mu1_p95": d.mu1.quantile(0.95),
                         "mu2_median": d.mu2.median(), "mu2_p5": d.mu2.quantile(0.05), "mu2_p95": d.mu2.quantile(0.95),
                         "mu_bulk_median": d.mu_bulk.median(), "share1_median": d.share1.median()})
        sF = stats(VERSIONS[v](Xv[f_idx]))
        rows.append({"version": v, "T": Tf, "draws": 0, "ER1_median": sF["ER1"], "ER1_p5": np.nan, "ER1_p95": np.nan, "r_ER_median": sF["r_ER"], "r_ER_dist": "FOMC panel",
                     "mu1_median": sF["mu1"], "mu1_p5": np.nan, "mu1_p95": np.nan, "mu2_median": sF["mu2"], "mu2_p5": np.nan, "mu2_p95": np.nan,
                     "mu_bulk_median": sF["mu_bulk"], "share1_median": sF["share1"]})
    p1 = pd.DataFrame(rows)
    p1.to_csv(os.path.join(OUT, "part1_T.csv"), index=False)
    for v in VERSIONS:
        lines.append(f"  version ({v})")
        lines.append(f"    {'T':>5s} {'draws':>5s} {'ER1 med':>8s} {'p5':>6s} {'p95':>6s} {'r_ER':>5s}  {'mu1 med':>8s} {'p5':>7s} {'p95':>7s}  {'mu2 med':>8s} {'p5':>7s} {'p95':>7s}  {'bulk':>7s}   r_ER distribution")
        for _, r in p1[p1.version == v].iterrows():
            lines.append(f"    {int(r['T']):5d} {int(r.draws):5d} {r.ER1_median:8.3f} {r.ER1_p5:6.3f} {r.ER1_p95:6.3f} {r.r_ER_median:5.0f}  {r.mu1_median:8.4f} {r.mu1_p5:7.4f} {r.mu1_p95:7.4f}  "
                         f"{r.mu2_median:8.4f} {r.mu2_p5:7.4f} {r.mu2_p95:7.4f}  {r.mu_bulk_median:7.4f}   {r.r_ER_dist}")
    lines.append("")

    # ------------------------------------------------------------ Part 2: pooled panels and the FOMC-only-factor question
    lines.append("PART 2 (comment 5). Pooled panels and the question of a factor that is active only on FOMC days")
    pooled_idx = np.sort(np.concatenate([f_idx, p_idx]))
    rows = []
    for v in VERSIONS:
        for name, idx in (("pool days only", p_idx), ("FOMC + pool days", pooled_idx), ("all 8220 days", np.arange(len(dates))), ("FOMC days only", f_idx)):
            s = stats(VERSIONS[v](Xv[idx]))
            rows.append({"version": v, "panel": name, "T": len(idx), "r_ER": s["r_ER"], "r_GR": s["r_GR"], "ER1": s["ER1"], "ER2": s["ER2"], "ER3": s["ER3"],
                         "mu1": s["mu1"], "mu2": s["mu2"], "share1": s["share1"], "er_seq": " ".join(f"{x:.2f}" for x in s["er_seq"])})
    p2a = pd.DataFrame(rows)
    p2a.to_csv(os.path.join(OUT, "part2_pooled_counts.csv"), index=False)
    lines.append("  (i) counts on the pooled panels")
    for _, r in p2a.iterrows():
        lines.append(f"    ({r.version}) {r.panel:18s} T = {int(r['T']):5d}: r_ER = {int(r.r_ER)}, r_GR = {int(r.r_GR)}, ER(1) = {r.ER1:.3f}, ER(2) = {r.ER2:.3f}, mu1 = {r.mu1:.4f}, mu2 = {r.mu2:.4f}; ER(0..8) = {r.er_seq}")

    lines.append("  (ii) FOMC days projected on loadings estimated from the pool days only; count on the residual panel (r = 0 means no FOMC-only direction)")
    rows = []
    f_noout = f_idx[dates[f_idx] != OUTLIER]
    cases = (("a", f_idx), ("a without 2021-01-27", f_noout), ("c", f_idx))
    for label, fi in cases:
        v = label[0]
        Zp = PREP[v](Xv[p_idx])
        m = Zp.mean(axis=0)
        Zf = PREP[v](Xv[fi]) - m
        for r in (1, 2, 3, 5, 8):
            L = loadings(Zp, r)
            Ef = residual_after(Zf, L)
            sF = stats(Ef)
            unexpl_f = float((Ef ** 2).sum() / (Zf ** 2).sum())
            held = []
            for b in range(20):
                hid = draw_pool(len(fi))
                est = np.setdiff1d(p_idx, hid)
                Ze = PREP[v](Xv[est])
                Le = loadings(Ze, r)
                Zh = PREP[v](Xv[hid]) - Ze.mean(axis=0)
                Eh = residual_after(Zh, Le)
                sh_ = stats(Eh)
                held.append({"r_ER": sh_["r_ER"], "ER1": sh_["ER1"], "unexpl": float((Eh ** 2).sum() / (Zh ** 2).sum())})
            held = pd.DataFrame(held)
            rows.append({"version": label, "r_pool_loadings": r, "fomc_resid_r_ER": sF["r_ER"], "fomc_resid_ER1": sF["ER1"], "fomc_unexplained_share": unexpl_f,
                         "heldout_resid_r_ER_mean": held.r_ER.mean(), "heldout_resid_ER1_mean": held.ER1.mean(), "heldout_unexplained_share": held.unexpl.mean()})
            lines.append(f"    ({label}) r = {r}: FOMC residual count {sF['r_ER']} (ER(1) on residuals {sF['ER1']:.2f}), unexplained share {unexpl_f:.3f}; "
                         f"held-out pool days: residual count mean {held.r_ER.mean():.2f} (ER(1) {held.ER1.mean():.2f}), unexplained share {held.unexpl.mean():.3f}")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "part2_projection.csv"), index=False)

    lines.append("  (iii) are the loadings the same? cosine between the first loading vector on FOMC days and on pool days; subspace overlap for r = 2, 3 (max = r)")
    rows = []
    for v in VERSIONS:
        Zp = PREP[v](Xv[p_idx])
        Lp = loadings(Zp, 3)
        Lf = loadings(PREP[v](Xv[f_idx]), 3)
        cos1 = abs(float(Lf[:, 0] @ Lp[:, 0]))
        cos2 = abs(float(Lf[:, 1] @ Lp[:, 1]))
        ov2, ov3 = overlap(Lf[:, :2], Lp[:, :2]), overlap(Lf, Lp)
        pl = []
        for b in range(args.draws):
            Lr = loadings(PREP[v](Xv[draw_pool(Tf)]), 3)
            pl.append({"cos1": abs(float(Lr[:, 0] @ Lp[:, 0])), "cos2": abs(float(Lr[:, 1] @ Lp[:, 1])), "ov2": overlap(Lr[:, :2], Lp[:, :2]), "ov3": overlap(Lr, Lp)})
        pl = pd.DataFrame(pl)
        rows.append({"version": v, "cos1_fomc": cos1, "cos1_placebo_median": pl.cos1.median(), "cos1_placebo_p5": pl.cos1.quantile(0.05),
                     "cos2_fomc": cos2, "cos2_placebo_median": pl.cos2.median(), "cos2_placebo_p5": pl.cos2.quantile(0.05),
                     "overlap2_fomc": ov2, "overlap2_placebo_median": pl.ov2.median(), "overlap2_placebo_p5": pl.ov2.quantile(0.05),
                     "overlap3_fomc": ov3, "overlap3_placebo_median": pl.ov3.median(), "overlap3_placebo_p5": pl.ov3.quantile(0.05)})
        lines.append(f"    ({v}) first loading vector: cosine FOMC vs pool {cos1:.3f}; random 260-day pool subsets: median {pl.cos1.median():.3f}, 5th pct {pl.cos1.quantile(0.05):.3f}. "
                     f"second: {cos2:.3f} vs median {pl.cos2.median():.3f}, 5th {pl.cos2.quantile(0.05):.3f}. overlap r=2: {ov2:.2f} vs median {pl.ov2.median():.2f} (5th {pl.ov2.quantile(0.05):.2f}); "
                     f"r=3: {ov3:.2f} vs median {pl.ov3.median():.2f} (5th {pl.ov3.quantile(0.05):.2f})")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "part2_loadings_same.csv"), index=False)

    lines.append("  (iv) same loadings, different variances: share of the cross-sectional variance explained by pool factors 1, 2, 3 (loadings from pool days)")
    rows = []
    share_c = {}
    for v in VERSIONS:
        Zp = PREP[v](Xv[p_idx])
        m = Zp.mean(axis=0)
        L3 = loadings(Zp, 3)
        for name, idx in (("FOMC", f_idx), ("pool", p_idx)):
            Z = PREP[v](Xv[idx]) - m
            tot = (Z ** 2).sum(axis=1)
            f = Z @ L3
            sh = (f ** 2) / tot[:, None]
            if v == "c":
                share_c[name] = sh[:, 0]
            rows.append({"version": v, "days": name, "T": len(idx), "mean_share_f1": sh[:, 0].mean(), "median_share_f1": np.median(sh[:, 0]), "mean_share_f2": sh[:, 1].mean(),
                         "mean_share_f3": sh[:, 2].mean(), "var_f1": f[:, 0].var(), "var_f2": f[:, 1].var(), "var_f3": f[:, 2].var(), "mean_total": tot.mean()})
            lines.append(f"    ({v}) {name:5s} T = {len(idx):4d}: mean share factor 1 {sh[:, 0].mean():.3f} (median {np.median(sh[:, 0]):.3f}), factor 2 {sh[:, 1].mean():.3f}, factor 3 {sh[:, 2].mean():.3f}; "
                         f"var(f1) = {f[:, 0].var():.3f}, var(f2) = {f[:, 1].var():.3f}, var(f3) = {f[:, 2].var():.3f}, mean total {tot.mean():.1f}")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "part2_variance_share.csv"), index=False)

    lines.append("  (v) simulation: factor 1 every day, factor 2 only on 4.3 percent of the days; pooled T = 6073, N = 379; eigenvalues calibrated to the pool (ER(1) about 1.65, r = 1)")
    base_var = np.array([1.0, 0.6, 0.42, 0.36, 0.25] + [0.2] * 25)
    rows = []
    Tp = len(p_idx)
    for strength in (0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0):
        recs = []
        for b in range(args.sims):
            Tt = Tp + Tf
            F = rng.standard_normal((Tt, len(base_var))) * np.sqrt(base_var)
            L = rng.standard_normal((N, len(base_var)))
            E = rng.standard_normal((Tt, N))
            is_f = np.zeros(Tt, bool)
            is_f[rng.choice(Tt, size=Tf, replace=False)] = True
            L2 = rng.standard_normal(N)
            F2 = np.where(is_f, rng.standard_normal(Tt) * np.sqrt(strength), 0.0)
            Xs = F @ L.T + np.outer(F2, L2) + E
            s_all, s_f, s_p = stats(Xs), stats(Xs[is_f]), stats(Xs[~is_f])
            Lp = loadings(day_demean(Xs[~is_f]), 1)
            Ef = residual_after(day_demean(Xs[is_f]) - day_demean(Xs[~is_f]).mean(axis=0), Lp)
            Lf = loadings(day_demean(Xs[is_f]), 1)
            l1 = L[:, 0] - L[:, 0].mean()
            l2 = L2 - L2.mean()
            recs.append({"pooled_r": s_all["r_ER"], "fomc_r": s_f["r_ER"], "pool_r": s_p["r_ER"], "resid_r": stats(Ef)["r_ER"], "pooled_ER1": s_all["ER1"], "fomc_ER1": s_f["ER1"], "pool_ER1": s_p["ER1"],
                         "cos_f1_true1": abs(float(Lf[:, 0] @ l1 / np.linalg.norm(l1))), "cos_f1_true2": abs(float(Lf[:, 0] @ l2 / np.linalg.norm(l2)))})
        d = pd.DataFrame(recs)
        dist = lambda col: " ".join(f"{int(k)}:{x:.2f}" for k, x in d[col].value_counts(normalize=True).sort_index().items())
        rows.append({"strength": strength, "pooled_r_dist": dist("pooled_r"), "fomc_r_dist": dist("fomc_r"), "pool_r_dist": dist("pool_r"), "resid_r_ge1_share": (d.resid_r >= 1).mean(),
                     "pooled_ER1": d.pooled_ER1.mean(), "fomc_ER1": d.fomc_ER1.mean(), "pool_ER1": d.pool_ER1.mean(), "cos_fomc_first_with_true_factor1": d.cos_f1_true1.mean(), "cos_fomc_first_with_fomc_only_factor": d.cos_f1_true2.mean()})
        lines.append(f"    FOMC-only factor variance {strength:4.1f} (factor 1 variance 1): pooled count {dist('pooled_r')}; FOMC subsample count {dist('fomc_r')}; pool subsample count {dist('pool_r')}; "
                     f"residual count >= 1 in {(d.resid_r >= 1).mean():.2f}; ER(1) pooled {d.pooled_ER1.mean():.2f}, FOMC {d.fomc_ER1.mean():.2f}, pool {d.pool_ER1.mean():.2f}; "
                     f"cosine of the FOMC first loading vector with factor 1 {d.cos_f1_true1.mean():.2f}, with the FOMC-only factor {d.cos_f1_true2.mean():.2f}")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "part2_simulation_fomc_only_factor.csv"), index=False)
    lines.append("")

    # ------------------------------------------------------------ Part 3: what the first direction is (comment 6)
    lines.append("PART 3 (comment 6). What the first direction is, and FOMC days against pool days with the same size of market move")
    Fm = ff.loc[dates, ["Mkt-RF", "SMB", "HML"]].values
    A = np.column_stack([np.ones(len(p_idx)), Fm[p_idx]])
    betas = np.linalg.lstsq(A, Xv[p_idx], rcond=None)[0][1:].T            # N x 3
    rows = []
    for v in VERSIONS:
        Lp = loadings(PREP[v](Xv[p_idx]), 3)
        for j in range(3):
            l = Lp[:, j]
            c = [float(np.corrcoef(l, betas[:, k])[0, 1]) for k in range(3)]
            B = np.column_stack([np.ones(N), betas])
            r2 = 1 - ((l - B @ np.linalg.lstsq(B, l, rcond=None)[0]) ** 2).sum() / ((l - l.mean()) ** 2).sum()
            rows.append({"version": v, "pool_factor": j + 1, "corr_beta_mkt": c[0], "corr_beta_smb": c[1], "corr_beta_hml": c[2], "R2_on_three_betas": r2})
            lines.append(f"  ({v}) pool loading vector {j + 1}: corr with market beta {c[0]:+.3f}, SMB beta {c[1]:+.3f}, HML beta {c[2]:+.3f}; R2 on the three betas {r2:.3f}")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "part3_loading_identity.csv"), index=False)
    mkt = Fm[:, 0]
    am = np.abs(mkt)
    lines.append(f"  |Mkt-RF| in percent: FOMC days mean {am[f_idx].mean():.3f} median {np.median(am[f_idx]):.3f}; pool days mean {am[p_idx].mean():.3f} median {np.median(am[p_idx]):.3f}")
    shF, shP = share_c["FOMC"], share_c["pool"]
    rho_f = spearmanr(shF, am[f_idx]).correlation
    rho_p = spearmanr(shP, am[p_idx]).correlation
    lines.append(f"  per-day share of pool factor 1 (version (c)) against |Mkt-RF|: Spearman {rho_f:.3f} on FOMC days, {rho_p:.3f} on pool days")
    qs = [10, 25, 50, 75, 90]
    lines.append(f"  per-day share, FOMC days: mean {shF.mean():.3f}, percentiles 10/25/50/75/90: " + " ".join(f"{q(shF, p):.3f}" for p in qs))
    lines.append(f"  per-day share, pool days: mean {shP.mean():.3f}, percentiles 10/25/50/75/90: " + " ".join(f"{q(shP, p):.3f}" for p in qs))
    top = np.argsort(-shF)[:10]
    lines.append("  ten FOMC days with the largest share: " + ", ".join(f"{dates[f_idx[i]].date()} ({shF[i]:.2f}, Mkt-RF {mkt[f_idx[i]]:+.1f})" for i in top))
    # matched placebo on |Mkt-RF| deciles
    dec_edges = np.percentile(am[p_idx], np.arange(10, 100, 10))
    dec_pool = np.digitize(am[p_idx], dec_edges)
    dec_f = np.digitize(am[f_idx], dec_edges)
    lines.append("  FOMC days by |Mkt-RF| decile of the pool (share of FOMC days in deciles 1..10): " + " ".join(f"{(dec_f == k).mean():.2f}" for k in range(10)))
    rows = []
    for v in VERSIONS:
        sF = stats(VERSIONS[v](Xv[f_idx]))
        pl_match, pl_plain = [], []
        for b in range(args.draws):
            idx = np.concatenate([rng.choice(p_idx[dec_pool == k], size=int((dec_f == k).sum()), replace=False) for k in range(10) if (dec_f == k).sum() > 0])
            pl_match.append(stats(VERSIONS[v](Xv[np.sort(idx)]))["ER1"])
            pl_plain.append(stats(VERSIONS[v](Xv[draw_pool(Tf)]))["ER1"])
        pl_match, pl_plain = np.array(pl_match), np.array(pl_plain)
        rows.append({"version": v, "fomc_ER1": sF["ER1"], "matched_median": np.median(pl_match), "matched_p95": q(pl_match, 95), "P_matched": float((pl_match >= sF["ER1"]).mean()),
                     "plain_median": np.median(pl_plain), "plain_p95": q(pl_plain, 95), "P_plain": float((pl_plain >= sF["ER1"]).mean())})
        lines.append(f"  ({v}) FOMC ER(1) = {sF['ER1']:.3f}; pool placebos matched on |Mkt-RF| deciles: median {np.median(pl_match):.3f}, 95th {q(pl_match, 95):.3f}, P = {(pl_match >= sF['ER1']).mean():.2f}; "
                     f"plain placebos: median {np.median(pl_plain):.3f}, 95th {q(pl_plain, 95):.3f}, P = {(pl_plain >= sF['ER1']).mean():.2f}")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "part3_matched_placebo.csv"), index=False)
    lines.append("")

    # ------------------------------------------------------------ Part 4: surprise split (comment 7)
    lines.append("PART 4 (comment 7 preview). FOMC days split by the size of the policy surprise")
    u = pd.read_excel(os.path.join(paths.FED, "USMPD.xlsx"), sheet_name="Statements")
    u["Date"] = pd.to_datetime(u["Date"]).dt.normalize()
    u = u[u["Unscheduled"] == 0].set_index("Date")
    cols = ["MP1", "MP2", "ED2", "ED3", "ED4"]
    Zs = u[cols].dropna()
    Zs = (Zs - Zs.mean()) / Zs.std()
    w = np.linalg.svd(Zs.values, full_matrices=False)[2][0]
    pc = Zs.values @ w
    if np.corrcoef(pc, u.loc[Zs.index, "UST2Y"].fillna(0))[0, 1] < 0:
        pc = -pc
    surprise = pd.Series(pc, index=Zs.index, name="surprise_pc1")
    fomc_dates = dates[f_idx]
    sp = surprise.reindex(fomc_dates)
    bs = pd.read_excel(os.path.join(paths.FED, "monetary-policy-surprises-data.xlsx"), sheet_name="FOMC (update 2023)")
    bs["Date"] = pd.to_datetime(bs["Date"]).dt.normalize()
    bs = bs[bs["Unscheduled"] == 0].set_index("Date")
    bs = bs[~bs.index.duplicated(keep="first")]
    mps = bs["MPS"].reindex(fomc_dates)
    ok = sp.notna().values
    okm = mps.notna().values
    both = ok & okm
    lines.append(f"  USMPD surprise (first PC of MP1, MP2, ED2, ED3, ED4) available for {ok.sum()} of {Tf} FOMC days; Bauer-Swanson MPS for {okm.sum()} days; corr(PC1, MPS) = {np.corrcoef(sp.values[both], mps.values[both])[0, 1]:.3f}")
    rho1 = spearmanr(shF[ok], sp.abs().values[ok]).correlation
    rho2 = spearmanr(shF[okm], mps.abs().values[okm]).correlation
    rho3 = spearmanr(am[f_idx][ok], sp.abs().values[ok]).correlation
    lines.append(f"  Spearman correlations on FOMC days: per-day factor-1 share vs |surprise PC1| {rho1:.3f}; vs |MPS| {rho2:.3f}; |Mkt-RF| vs |surprise PC1| {rho3:.3f}")
    rows = []
    absS = sp.abs().values
    groups = {"large |surprise| (top half)": f_idx[ok & (absS > np.nanmedian(absS))], "small |surprise| (bottom half)": f_idx[ok & (absS <= np.nanmedian(absS))]}
    t1, t2 = np.nanpercentile(absS, [33.3, 66.7])
    groups.update({"tercile 3 (largest)": f_idx[ok & (absS > t2)], "tercile 2": f_idx[ok & (absS > t1) & (absS <= t2)], "tercile 1 (smallest)": f_idx[ok & (absS <= t1)]})
    am_f = am[f_idx]
    groups.update({"large |Mkt-RF| (top half)": f_idx[am_f > np.median(am_f)], "small |Mkt-RF| (bottom half)": f_idx[am_f <= np.median(am_f)]})
    for v in VERSIONS:
        for name, idx in groups.items():
            s = stats(VERSIONS[v](Xv[idx]))
            pl = np.array([stats(VERSIONS[v](Xv[draw_pool(len(idx))]))["ER1"] for b in range(args.draws)])
            rows.append({"version": v, "group": name, "T": len(idx), "r_ER": s["r_ER"], "ER1": s["ER1"], "placebo_median": np.median(pl), "placebo_p95": q(pl, 95), "P": float((pl >= s["ER1"]).mean())})
            lines.append(f"    ({v}) {name:30s} T = {len(idx):3d}: r_ER = {s['r_ER']}, ER(1) = {s['ER1']:.3f}; same-T pool placebos: median {np.median(pl):.3f}, 95th {q(pl, 95):.3f}, P = {(pl >= s['ER1']).mean():.2f}")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "part4_surprise_split.csv"), index=False)
    pd.DataFrame({"date": fomc_dates, "surprise_pc1": sp.values, "bs_mps": mps.values, "mkt_rf": mkt[f_idx], "share_factor1_c": shF}).to_csv(os.path.join(OUT, "fomc_day_variables.csv"), index=False)
    text = "\n".join(lines)
    open(os.path.join(OUT, "summary.txt"), "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
