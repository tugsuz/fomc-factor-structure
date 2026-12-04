"""More audit stages for the TAQ factor counts (10 Nov 2026). Called from taq_audit_counts.py:
  --stage days      single-day influence, leave one day out, split-sample loadings
  --stage variants  stocks only, ETFs only, betas from control days, kmax, other estimators,
                    random halves of the columns, sub-periods
  --stage windows   the other windows and the minutes days, with permutation P-values
  --stage usmpd     the extra factor against the USMPD surprises
"""
import os

import numpy as np
import pandas as pd

import paths
import taq_audit_tools as A
from factor_count_v2 import ahn_horenstein, bai_ng, double_demean, onatski_ed

SEED = 20261110


def write(name, lines):
    os.makedirs(A.RES, exist_ok=True)
    open(os.path.join(A.RES, name), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def ready(X, v, spy, g=None):
    """The panel exactly as it enters the eigenvalue step."""
    Z, dd = A.prep(X, v, spy, g)
    return double_demean(Z) if dd else Z


def first_pc(Z):
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    return U[:, 0] * S[0], Vt[0]


def short(o):
    return f"r_ER {o['r_ER']} r_GR {o['r_GR']} ER(1) {o['ER1']:.2f} ER(2) {o['ER2']:.2f} shares {o['s1']:.3f} {o['s2']:.3f} switch {o['switch']:.2f}"


def perm_p(D, w, v, B, rng, cols=None, g_from_spy=False):
    """Matched-block permutation P-values for ER(1) and the first share, version v."""
    X, spy, st = D["wide"][w], D["spy"], D["st"]
    bl = A.blocks(D, w)

    def f(days):
        M = X.loc[days].values
        if cols is None:
            return A.fit(M, v, spy)
        return A.fit(M[:, cols], v, None, g=M[:, spy])
    o = f(st)
    ref = pd.DataFrame([f([b[rng.integers(len(b))] for b in bl]) for _ in range(B)])
    return o, {k: A.pvalue(ref[k], o[k]) for k in ["ER1", "s1"]}, ref


def days(D, tag, w="w30"):
    rng = np.random.default_rng(SEED)
    X, spy, st = D["wide"][w], D["spy"], D["st"]
    T = len(st)
    ctrl = A.full_days(D, "control", w)
    out = [f"Single-day influence. Sample from {D['start']}, window {w}, T = {T}, N = {len(D['ids'])}.", ""]
    for v in ["d2", "e"]:
        Z = ready(X.loc[st].values, v, spy)
        score, load = first_pc(Z)
        ds = score ** 2 / (score ** 2).sum()                 # share of each day in the first component
        dv = (Z ** 2).sum(1) / (Z ** 2).sum()                # share of each day in the total variance
        o = A.fit(X.loc[st].values, v, spy)
        out.append(f"Version {v}: {short(o)}")
        srt = np.argsort(-ds)
        out.append(f"  Days with the largest share of the first component: top 1 {ds[srt[0]]:.1%}, top 5 {ds[srt[:5]].sum():.1%}, "
                   f"top 10 {ds[srt[:10]].sum():.1%}, top 20 {ds[srt[:20]].sum():.1%}.")
        z = -np.sort(-rng.standard_normal((5000, T)) ** 2, axis=1)
        z = z / z.sum(1, keepdims=True)
        out.append(f"  For a normal factor over {T} days (5,000 simulations) the expected values are {z[:, 0].mean():.1%}, "
                   f"{z[:, :5].sum(1).mean():.1%}, {z[:, :10].sum(1).mean():.1%} and {z[:, :20].sum(1).mean():.1%}.")
        out.append("  " + ", ".join(f"{st[i]} ({ds[i]:.1%}; weight in total variance {dv[i]:.1%})" for i in srt[:10]))
        out.append(f"  Largest day weight in the total variance: {dv.max():.1%} ({st[int(dv.argmax())]}); a day's equal weight is {1 / T:.1%}.")
        # leave one day out
        loo = pd.DataFrame([A.fit(X.loc[[d for d in st if d != x]].values, v, spy) for x in st], index=st)
        out.append(f"  Leave one day out ({T} panels): r_ER counts {loo['r_ER'].value_counts().sort_index().to_dict()}; "
                   f"ER(1) from {loo['ER1'].min():.2f} to {loo['ER1'].max():.2f}; first share from {loo['s1'].min():.3f} to {loo['s1'].max():.3f}.")
        ch = loo[loo["r_ER"] != o["r_ER"]]
        if len(ch):
            out.append("  Days whose removal changes the count: " + ", ".join(f"{d} (r = {r})" for d, r in ch["r_ER"].items()))
        # drop the k days with the largest scores
        for k in [1, 3, 5, 10, 20, 40]:
            keep = sorted(st[i] for i in srt[k:])
            ok = A.fit(X.loc[keep].values, v, spy)
            cref = pd.DataFrame([A.fit(X.loc[sorted(rng.choice(ctrl, size=len(keep), replace=False))].values, v, spy) for _ in range(100)])
            out.append(f"  Without the {k:2d} largest days (T = {len(keep)}): {short(ok)} | control sets of the same T: "
                       f"ER(1) median {cref['ER1'].median():.2f}, 95th {cref['ER1'].quantile(.95):.2f}; share median {cref['s1'].median():.3f}, "
                       f"95th {cref['s1'].quantile(.95):.3f}; r_ER = 0 in {(cref['r_ER'] == 0).mean():.0%}")
        # split sample: loadings from one half of the days, variance explained in the other half
        def split(days_list):
            idx = rng.permutation(len(days_list))
            h = len(idx) // 2
            ZA = ready(X.loc[sorted(days_list[i] for i in idx[:h])].values, v, spy)
            ZB = ready(X.loc[sorted(days_list[i] for i in idx[h:])].values, v, spy)
            vA, vB = first_pc(ZA)[1], first_pc(ZB)[1]
            return ((ZB @ vA) ** 2).sum() / (ZB ** 2).sum(), ((ZB @ vB) ** 2).sum() / (ZB ** 2).sum(), abs(vA @ vB)
        fo = np.array([split(st) for _ in range(300)])
        co = np.array([split(list(rng.choice(ctrl, size=T, replace=False))) for _ in range(300)])
        out.append("  Split sample (300 random halves). The first loading vector is estimated on one half of the days.")
        out.append(f"    Share of the other half's variance that it explains: statement days median {np.median(fo[:, 0]):.3f} "
                   f"(5th to 95th pct {np.percentile(fo[:, 0], 5):.3f} to {np.percentile(fo[:, 0], 95):.3f}); "
                   f"control days median {np.median(co[:, 0]):.3f} ({np.percentile(co[:, 0], 5):.3f} to {np.percentile(co[:, 0], 95):.3f}).")
        out.append(f"    The other half's own first share: statement {np.median(fo[:, 1]):.3f}; control {np.median(co[:, 1]):.3f}.")
        out.append(f"    Cosine between the two halves' first loading vectors: statement median {np.median(fo[:, 2]):.2f} "
                   f"({np.percentile(fo[:, 2], 5):.2f} to {np.percentile(fo[:, 2], 95):.2f}); control median {np.median(co[:, 2]):.2f} "
                   f"({np.percentile(co[:, 2], 5):.2f} to {np.percentile(co[:, 2], 95):.2f}).")
        # what the first component is
        ids = [i for k, i in enumerate(D["ids"]) if k != spy]
        L = pd.Series(load, index=ids)
        e = L[[i for i in ids if i.startswith("E_")]].sort_values()
        sgn = 1 if e.get("E_XLF", 1) > 0 else -1
        e = (e * sgn).sort_values()
        out.append("    ETF loadings (sign set so that XLF is positive), lowest: " + ", ".join(f"{i[2:]} {x:+.3f}" for i, x in e.head(8).items()))
        out.append("    ETF loadings, highest: " + ", ".join(f"{i[2:]} {x:+.3f}" for i, x in e.tail(8).items()))
        st_share = (L[[i for i in ids if i.startswith("P")]] ** 2).sum()
        out.append(f"    Share of the squared loadings on the stocks: {st_share:.2f} (stocks are {np.mean([i.startswith('P') for i in ids]):.2f} of the columns).")
        pd.DataFrame({"date": st, "score": score * sgn, "share_pc1": ds, "weight_total": dv}).to_csv(
            os.path.join(A.RES, f"pc1_scores_{v}_{tag}.csv"), index=False)
        L.mul(sgn).rename("loading").to_csv(os.path.join(A.RES, f"pc1_loadings_{v}_{tag}.csv"))
        out.append("")
    write(f"days_{tag}.txt", out)


def variants(D, tag, w="w30"):
    rng = np.random.default_rng(SEED + 1)
    X, spy, st = D["wide"][w], D["spy"], D["st"]
    T = len(st)
    ctrl = A.full_days(D, "control", w)
    ids = D["ids"]
    stock = np.where(D["is_stock"])[0]
    etf = np.array([k for k, i in enumerate(ids) if i.startswith("E_") and k != spy])
    eq_names = {"E_" + s for s in "SPY QQQ DIA IWM IWB IWD IWF IWN IWO MDY IJR VTI RSP".split()}
    no_eq = np.array([k for k, i in enumerate(ids) if i not in eq_names])
    out = [f"Variants. Sample from {D['start']}, window {w}, T = {T}, N = {len(ids)}. Control days: {len(ctrl)}.",
           "P: matched-block permutation, 300 draws, for ER(1) and the first share. Control: median over 200 random control sets.", ""]

    def ctrl_med(cols, v):
        r = pd.DataFrame([A.fit(X.loc[s].values[:, cols], v, None, g=X.loc[s].values[:, spy])
                          for s in (sorted(rng.choice(ctrl, size=T, replace=False)) for _ in range(200))])
        return f"control: r_ER = 0 in {(r['r_ER'] == 0).mean():.0%}, ER(1) {r['ER1'].median():.2f}, share {r['s1'].median():.3f}"

    out.append("1. Parts of the panel. The market (SPY) is regressed out of every series; SPY comes from the full panel.")
    for name, cols in [("stocks only", stock), ("ETFs only, without SPY", etf), ("stocks and ETFs without the equity index ETFs", no_eq)]:
        for v in ["d2", "e"]:
            o, P, _ = perm_p(D, w, v, 300, rng, cols=cols)
            out.append(f"  {name} (N = {len(cols)}), version {v}: {short(o)}  P: ER1 {P['ER1']:.3f}, share {P['s1']:.3f} | {ctrl_med(cols, v)}")
    out.append("")

    out.append("2. Betas from the control days, applied to the statement days (the market is taken out with betas that never saw an FOMC window).")
    C = X.loc[ctrl].values
    Ac = np.column_stack([np.ones(len(C)), C[:, spy]])
    coef = np.linalg.lstsq(Ac, C, rcond=None)[0]
    S = X.loc[st].values
    R = np.delete(S - np.column_stack([np.ones(T), S[:, spy]]) @ coef, spy, axis=1)
    own = np.linalg.lstsq(np.column_stack([np.ones(T), S[:, spy]]), S, rcond=None)[0][1]
    out.append(f"  Correlation across securities between the betas of statement days and of control days: {np.corrcoef(own, coef[1])[0, 1]:.3f}. "
               f"Mean absolute difference: {np.abs(own - coef[1]).mean():.3f}.")
    for name, Z in [("then double demeaning", R), ("then day scaling and double demeaning", A.day_scale(R))]:
        o = ahn_horenstein(Z, kmax=A.KMAX, demean=True)
        out.append(f"  {name}: r_ER {o['r_er']} r_GR {o['r_gr']} ER(1) {o['er'][1]:.2f} ER(2) {o['er'][2]:.2f} shares {o['shares'][0]:.3f} {o['shares'][1]:.3f} switch {o['switch']:.2f}")
    out.append("")

    out.append("3. kmax and other estimators on the statement panel (control: share of 200 control sets with each count).")
    cs = [sorted(rng.choice(ctrl, size=T, replace=False)) for _ in range(200)]
    for v in ["a", "b", "d2", "e"]:
        Z, dd = A.prep(S, v, spy)
        line = [f"  version {v}:"]
        for km in [4, 8, 12, 16, "kmax2"]:
            o = ahn_horenstein(Z, kmax=km, demean=dd)
            line.append(f"kmax {km} ({o['kmax']}): ER {o['r_er']} GR {o['r_gr']};")
        ic, bic = bai_ng(Z, kmax=8, demean=dd)
        line.append(f"Bai-Ng IC_p2 {ic}, BIC3 {bic}; Onatski ED {onatski_ed(Z, rmax=8, demean=dd)}")
        out.append(" ".join(line))
        rows = []
        for s in cs:
            Zc, ddc = A.prep(X.loc[s].values, v, spy)
            o8, o2 = ahn_horenstein(Zc, kmax=8, demean=ddc), ahn_horenstein(Zc, kmax="kmax2", demean=ddc)
            ic, bic = bai_ng(Zc, kmax=8, demean=ddc)
            rows.append({"ER k8": o8["r_er"], "GR k8": o8["r_gr"], "ER kmax2": o2["r_er"], "GR kmax2": o2["r_gr"], "ICp2": ic, "BIC3": bic,
                         "ED": onatski_ed(Zc, rmax=8, demean=ddc)})
        r = pd.DataFrame(rows)
        out.append("     control: " + "; ".join(f"{c} {r[c].value_counts(normalize=True).sort_index().round(2).to_dict()}" for c in r.columns))
    out.append("")

    out.append("4. Random halves of the columns (200 draws; SPY is always used for the regression).")
    others = np.array([k for k in range(len(ids)) if k != spy])
    for v in ["d2", "e"]:
        rs, rc = [], []
        for _ in range(200):
            cols = rng.choice(others, size=len(others) // 2, replace=False)
            rs.append(A.fit(S[:, cols], v, None, g=S[:, spy])["r_ER"])
            M = X.loc[sorted(rng.choice(ctrl, size=T, replace=False))].values
            rc.append(A.fit(M[:, cols], v, None, g=M[:, spy])["r_ER"])
        out.append(f"  version {v}: statement r_ER {pd.Series(rs).value_counts(normalize=True).sort_index().round(2).to_dict()}; "
                   f"control r_ER {pd.Series(rc).value_counts(normalize=True).sort_index().round(2).to_dict()}")
    out.append("")
    write(f"variants_{tag}.txt", out)


def subperiods(D, tag, w="w30"):
    rng = np.random.default_rng(SEED + 2)
    out = ["Sub-period panels. Each panel is balanced inside its own period, so N is larger than in the full panel.",
           "P: matched-block permutation, 500 draws. Control: 200 random control sets.", ""]
    for start, end in [("2005-01-01", "2012-12-31"), ("2013-01-01", "2025-12-31"), ("2005-01-01", "2008-12-31"),
                       ("2009-01-01", "2015-12-31"), ("2016-01-01", "2025-12-31"), ("2010-01-01", "2025-12-31")]:
        Ds = A.load(None, start, end)
        X, spy, st = Ds["wide"][w], Ds["spy"], Ds["st"]
        ctrl = A.full_days(Ds, "control", w)
        out.append(f"{start[:4]} to {end[:4]}: T = {len(st)}, N = {len(Ds['ids'])} ({int(Ds['is_stock'].sum())} stocks, "
                   f"{int((~Ds['is_stock']).sum())} ETFs), control days {len(ctrl)}")
        for v in ["d2", "e"]:
            o, P, _ = perm_p(Ds, w, v, 500, rng)
            r = pd.DataFrame([A.fit(X.loc[sorted(rng.choice(ctrl, size=min(len(st), len(ctrl)), replace=False))].values, v, spy) for _ in range(200)])
            out.append(f"  version {v}: {short(o)}  P: ER1 {P['ER1']:.3f}, share {P['s1']:.3f} | control: r_ER = 0 in {(r['r_ER'] == 0).mean():.0%}, "
                       f"ER(1) {r['ER1'].median():.2f}, share {r['s1'].median():.3f}")
        out.append("")
    write("subperiods.txt", out)


def windows(D, tag):
    rng = np.random.default_rng(SEED + 3)
    spy, st = D["spy"], D["st"]
    out = [f"Other windows. Sample from {D['start']}, T = {len(st)}, N = {len(D['ids'])}.",
           "P: matched-block permutation, 500 draws. For the minutes days: 500 random sets from minutes and control days together.", ""]
    for w in ["w15", "w30", "w60", "close", "pre30"]:
        for v in ["d2", "e"]:
            o, P, ref = perm_p(D, w, v, 500, rng)
            out.append(f"  statement {w:5s} version {v}: {short(o)}  P: ER1 {P['ER1']:.3f}, share {P['s1']:.3f} | "
                       f"permuted sets: r_ER {ref['r_ER'].value_counts(normalize=True).sort_index().round(2).to_dict()}, "
                       f"share median {ref['s1'].median():.3f}")
    out.append("")
    w = "w30"
    X = D["wide"][w]
    mins, ctrl = A.full_days(D, "minutes", w), A.full_days(D, "control", w)
    for v in ["d2", "e"]:
        o = A.fit(X.loc[mins].values, v, spy)
        ref = pd.DataFrame([A.fit(X.loc[sorted(rng.choice(mins + ctrl, size=len(mins), replace=False))].values, v, spy) for _ in range(500)])
        Z = ready(X.loc[mins].values, v, spy)
        sc = first_pc(Z)[0] ** 2
        top = np.argsort(-sc)[:3]
        out.append(f"  minutes w30 version {v} (T = {len(mins)}): {short(o)}  P: ER1 {A.pvalue(ref['ER1'], o['ER1']):.3f}, share {A.pvalue(ref['s1'], o['s1']):.3f} | "
                   f"largest days of the first component: " + ", ".join(f"{mins[i]} ({sc[i] / sc.sum():.0%})" for i in top))
    out.append("")
    write(f"windows_{tag}.txt", out)


def usmpd(D, tag, w="w30"):
    """What the extra factor is: which days carry it, and how it relates to the USMPD surprises."""
    rng = np.random.default_rng(SEED + 4)
    X, spy, st = D["wide"][w], D["spy"], D["st"]
    T = len(st)
    ctrl = A.full_days(D, "control", w)
    u = pd.read_excel(os.path.join(paths.FED, "USMPD.xlsx"), "Statements")
    u["date"] = u["Date"].dt.strftime("%Y-%m-%d")
    u = u.set_index("date").reindex(st)
    pc = pd.read_excel(os.path.join(paths.FED, "USMPD.xlsx"), "Press Conferences")
    pcd = set(pc["Date"].dt.strftime("%Y-%m-%d"))
    out = [f"The extra factor and the USMPD surprises. Sample from {D['start']}, window {w}, T = {T}, N = {len(D['ids'])}.", ""]

    # 1. sanity of the window match: our ETF returns against the USMPD changes of the same window
    S = X.loc[st]
    out.append("1. Window match. Correlation over the statement days of our 30-minute returns with the USMPD changes:")
    pairs = [("E_SPY", "SP500"), ("E_TLT", "UST30Y"), ("E_TLT", "UST10Y"), ("E_IEF", "UST10Y"), ("E_SHY", "UST2Y"), ("E_TIP", "TIPS10Y"), ("E_GLD", "DXY")]
    out.append("   " + ", ".join(f"{a[2:]} with {b}: {np.corrcoef(S[a], u[b])[0, 1]:+.2f}" for a, b in pairs if a in S and u[b].notna().all()))
    out.append("")

    cols = ["MP1", "ED4", "UST2Y", "UST10Y"]
    res = {}
    for v in ["d2", "e"]:
        Z = ready(S.values, v, spy)
        score, load = first_pc(Z)
        ids = [i for k, i in enumerate(D["ids"]) if k != spy]
        sgn = 1 if load[ids.index("E_XLF")] > 0 else -1
        score, load = score * sgn, load * sgn
        # leave one day out: share of the day's cross-section explained by loadings from the other days
        pi = np.zeros(T)
        for t in range(T):
            keep = np.arange(T) != t
            vt = first_pc(Z[keep])[1]
            pi[t] = (Z[t] @ vt) ** 2 / (Z[t] ** 2).sum()
        res[v] = (score, pi, load, Z)
        Y = u[cols].values
        Ys = (Y - Y.mean(0)) / Y.std(0)
        Xr = np.column_stack([np.ones(T), Ys])
        b = np.linalg.lstsq(Xr, score, rcond=None)[0]
        r2 = 1 - ((score - Xr @ b) ** 2).sum() / ((score - score.mean()) ** 2).sum()
        cor = {c: np.corrcoef(score, u[c])[0, 1] for c in cols + ["UST30Y", "SP500", "DXY"]}
        slope = np.corrcoef(score, u["UST10Y"] - u["UST2Y"])[0, 1]
        out.append(f"2. Version {v}: score of the first component (sign: banks up).")
        out.append("   Correlations: " + ", ".join(f"{k} {x:+.2f}" for k, x in cor.items()) + f", UST10Y minus UST2Y {slope:+.2f}")
        out.append(f"   R squared of the score on MP1, ED4, UST2Y, UST10Y: {r2:.2f}")
        # rank correlation is less driven by a few days
        rk = {c: np.corrcoef(pd.Series(score).rank(), u[c].rank())[0, 1] for c in cols}
        out.append("   Rank correlations: " + ", ".join(f"{k} {x:+.2f}" for k, x in rk.items()))
        # which days carry it
        sep = u["SEP"].values == 1
        yr = np.array([int(d[:4]) for d in st])
        pcf = np.array([d in pcd for d in st])
        out.append(f"   Share of a day's cross-section explained by the common loadings (loadings from the other days), mean by group:")
        for name, m in [("all", np.ones(T, bool)), ("before 2013", yr <= 2012), ("2013 to 2025", yr >= 2013),
                        ("2013 on, with SEP", (yr >= 2013) & sep), ("2013 on, no SEP", (yr >= 2013) & ~sep),
                        ("with press conference", pcf), ("no press conference", ~pcf)]:
            out.append(f"     {name:24s} days {int(m.sum()):3d}  mean {pi[m].mean():.3f}  median {np.median(pi[m]):.3f}")
        a_ = np.abs(u["UST2Y"].values)
        out.append(f"   Correlation of that share with |UST2Y| {np.corrcoef(pi, a_)[0, 1]:+.2f}, with |MP1| {np.corrcoef(pi, np.abs(u['MP1'].values))[0, 1]:+.2f}, "
                   f"with |ED4| {np.corrcoef(pi, np.abs(u['ED4'].values))[0, 1]:+.2f}, with |SP500| {np.corrcoef(pi, np.abs(u['SP500'].values))[0, 1]:+.2f}")
        # the same loadings on control days
        ZC = ready(X.loc[ctrl].values, v, spy)
        vC = first_pc(ZC)[1]
        shC = ((ZC @ load) ** 2).sum() / (ZC ** 2).sum()
        ownC = ((ZC @ vC) ** 2).sum() / (ZC ** 2).sum()
        rnd = np.median([((ZC @ (lambda q: q / np.linalg.norm(q))(rng.standard_normal(len(load)))) ** 2).sum() / (ZC ** 2).sum() for _ in range(200)])
        shF = ((Z @ vC) ** 2).sum() / (Z ** 2).sum()
        out.append(f"   Control days ({len(ctrl)}): the statement loading vector explains {shC:.3f} of their variance; their own first component {ownC:.3f}; "
                   f"a random direction {rnd:.4f}. Cosine between the statement and the control first loading vectors: {abs(load @ vC):.2f}. "
                   f"The control loading vector explains {shF:.3f} of the statement panel.")
        pd.DataFrame({"date": st, "score": score, "day_share": pi, "SEP": u["SEP"].values, "press_conf": pcf.astype(int),
                      **{c: u[c].values for c in cols + ["SP500"]}}).to_csv(os.path.join(A.RES, f"factor_days_{v}_{tag}.csv"), index=False)
        out.append("")

    # 3. canonical correlations, version a principal components against four surprises, with permutation P
    Za = S.values - S.values.mean(0, keepdims=True)
    U, Sv, Vt = np.linalg.svd(Za, full_matrices=False)
    P3 = U[:, :3] * Sv[:3]

    def cancor(a, b):
        qa, _ = np.linalg.qr(a - a.mean(0))
        qb, _ = np.linalg.qr(b - b.mean(0))
        return np.linalg.svd(qa.T @ qb, compute_uv=False)
    Y = u[cols].values
    cc = cancor(P3, Y)
    perm = np.array([cancor(P3, Y[rng.permutation(T)]) for _ in range(2000)])
    out.append("3. Canonical correlations of PC1 to PC3 (version a) with MP1, ED4, UST2Y, UST10Y: " + ", ".join(f"{x:.2f}" for x in cc))
    out.append("   If the two sets were unrelated (2,000 random reorderings of the days): median " + ", ".join(f"{x:.2f}" for x in np.median(perm, 0))
               + "; 95th pct " + ", ".join(f"{x:.2f}" for x in np.percentile(perm, 95, 0)))
    out.append("   P for each: " + ", ".join(f"{(1 + (perm[:, k] >= cc[k]).sum()) / 2001:.3f}" for k in range(3))
               + " (the second and third are tested against the same joint null, so they are a first check only)")
    # Bartlett's sequential chi-square (normality assumed)
    p, q = 3, 4
    for k in range(3):
        stat = -(T - 1 - (p + q + 1) / 2) * np.log(1 - cc[k:] ** 2).sum()
        out.append(f"   Bartlett test that canonical correlations {k + 1} to 3 are zero: chi-square {stat:.1f} with {(p - k) * (q - k)} degrees of freedom")
    out.append("")

    # 4. the USMPD panel itself: how many dimensions do the rate changes have?
    rate = ["MP1", "MP2", "FF1", "FF2", "FF3", "FF4", "FF5", "FF6", "ED1", "ED2", "ED3", "ED4", "ED5", "ED6", "ED7", "ED8",
            "OIS1Y", "OIS2Y", "UST3M", "UST6M", "UST2Y", "UST5Y", "UST10Y", "UST30Y"]
    allst = pd.read_excel(os.path.join(paths.FED, "USMPD.xlsx"), "Statements")
    allst = allst[allst["Unscheduled"] == 0]
    out.append("4. Counts on the USMPD statement panel (each series scaled to unit standard deviation, double demeaning, kmax 8):")
    for name, dd in [("our 167 days", u.reset_index()), ("all scheduled statements in USMPD", allst)]:
        for label, cc_ in [("24 rate series", rate), ("rates, stocks and dollar (29 series)", rate + ["SP500", "SPFUT", "DXY", "EURUSD", "USDJPY"])]:
            M = dd[cc_].dropna()
            Zs = ((M - M.mean()) / M.std()).values
            o = ahn_horenstein(Zs, kmax=8, demean=True)
            o1 = ahn_horenstein(Zs, kmax=8, demean=False)
            out.append(f"   {name}, {label}: T = {len(M)}; double demeaned r_ER {o['r_er']} r_GR {o['r_gr']} (shares {o['shares'][0]:.2f} {o['shares'][1]:.2f} {o['shares'][2]:.2f}); "
                       f"series demeaned only r_ER {o1['r_er']} r_GR {o1['r_gr']} (shares {o1['shares'][0]:.2f} {o1['shares'][1]:.2f} {o1['shares'][2]:.2f}); "
                       f"ED {onatski_ed(Zs, rmax=8, demean=False)}")
    out.append("")
    write(f"usmpd_{tag}.txt", out)


def mainp(D, tag, w="w30", B=5000):
    """A long matched-block permutation run for the main version (e) and for d2."""
    rng = np.random.default_rng(SEED + 5)
    out = [f"Main test. Sample from {D['start']}, window {w}, T = {len(D['st'])}, N = {len(D['ids'])}. Matched-block permutation, {B} draws.", ""]
    for v in ["e", "d2"]:
        o, P, ref = perm_p(D, w, v, B, rng)
        out.append(f"Version {v}: {short(o)}")
        for k in ["ER1", "s1"]:
            q = np.percentile(ref[k], [50, 95, 99, 99.9])
            out.append(f"   {k}: statement {o[k]:.3f}; permuted median {q[0]:.3f}, 95th {q[1]:.3f}, 99th {q[2]:.3f}, 99.9th {q[3]:.3f}, largest {ref[k].max():.3f}; "
                       f"draws at or above the statement value: {int((ref[k] >= o[k]).sum())} of {B}; P = {P[k]:.4f}")
        out.append(f"   r_ER in the permuted panels: {ref['r_ER'].value_counts(normalize=True).sort_index().round(3).to_dict()}")
        out.append("")
    write(f"main_test_{tag}.txt", out)


def sep(D, tag, w="w30"):
    """Which statement days carry the factor: meetings with a Summary of Economic Projections (SEP,
    the dot plot) released in the window, against the other meetings, the minutes days and the
    control days. From March 2013 the SEP comes out at 14:00 with the statement."""
    rng = np.random.default_rng(SEED + 6)
    u = pd.read_excel(os.path.join(paths.FED, "USMPD.xlsx"), "Statements")
    u["date"] = u["Date"].dt.strftime("%Y-%m-%d")
    u = u.set_index("date")
    out = ["SEP meetings against other statement days (window w30). Version e is the main version; d2 is shown next to it.",
           "P: matched-block permutation inside the group (each statement day against its own control days), 1,000 draws.", ""]
    for start in [D["start"], "2013-01-01"]:
        Ds = D if start == D["start"] else A.load(None, start)
        X, spy, st = Ds["wide"][w], Ds["spy"], Ds["st"]
        ctrl, mins = A.full_days(Ds, "control", w), A.full_days(Ds, "minutes", w)
        bl = {b[0]: b for b in A.blocks(Ds, w)}
        sepd = [d for d in st if u.loc[d, "SEP"] == 1 and d >= "2013-03-01"]
        groups = {"statement with SEP in the window (March 2013 on)": sepd,
                  "statement, 2013 on, no SEP": [d for d in st if d >= "2013-01-01" and d not in sepd],
                  "statement, before 2013": [d for d in st if d < "2013-01-01"],
                  "all statement days without SEP in the window": [d for d in st if d not in sepd]}
        out.append(f"Sample from {start}: N = {len(Ds['ids'])}, statement days {len(st)}, control days {len(ctrl)}, minutes days {len(mins)}")
        vS = {v: first_pc(ready(X.loc[st].values, v, spy))[1] for v in ["e", "d2"]}
        for name, days in groups.items():
            if len(days) < 25:
                continue
            for v in ["e", "d2"]:
                o = A.fit(X.loc[days].values, v, spy)
                ref = pd.DataFrame([A.fit(X.loc[[bl[d][rng.integers(len(bl[d]))] for d in days]].values, v, spy) for _ in range(1000)])
                cr = pd.DataFrame([A.fit(X.loc[sorted(rng.choice(ctrl, size=len(days), replace=False))].values, v, spy) for _ in range(200)])
                out.append(f"  {name} (T = {len(days)}), version {v}: {short(o)} | P: ER1 {A.pvalue(ref['ER1'], o['ER1']):.3f}, share {A.pvalue(ref['s1'], o['s1']):.3f} "
                           f"| control sets of the same T: r_ER = 0 in {(cr['r_ER'] == 0).mean():.0%}, share median {cr['s1'].median():.3f}")
        out.append("  Share of the variance along the first loading vector of the statement days (version e):")
        for name, days in {"control days": ctrl, "minutes days": mins, **groups}.items():
            if len(days) < 25:
                continue
            Z = ready(X.loc[days].values, "e", spy)
            if name.startswith("statement") or name.startswith("all statement"):
                rest = [d for d in st if d not in days]
                v = first_pc(ready(X.loc[rest].values, "e", spy))[1]
                how = "loadings from the other statement days"
            else:
                v, how = vS["e"], "loadings from all statement days"
            own = first_pc(Z)[1]
            out.append(f"    {name:52s} T {len(days):3d}: {((Z @ v) ** 2).sum() / (Z ** 2).sum():.3f} ({how}); own first share "
                       f"{((Z @ own) ** 2).sum() / (Z ** 2).sum():.3f}; cosine {abs(own @ v):.2f}")
        out.append("")
    write(f"sep_{tag}.txt", out)


def shift(D, tag, w="w30"):
    """The number of directions whose variance is higher in the statement window than at the same
    clock time on control days. This is the idea behind identification through heteroskedasticity
    (Rigobon and Sack 2004; Nakamura and Steinsson 2018 use the same kind of control windows): if the
    loadings are the same on both kinds of days and only the variances of some factors rise in the
    window, the covariance of the statement days minus the covariance of the control days has a
    rank equal to the number of news dimensions.

    Steps. The raw panels (market in), each series demeaned inside its set. K principal directions
    of the pooled panel. The K x K covariance of the scores on statement days (S_F) and on control
    days (S_C). The eigenvalues of S_C^{-1} S_F are variance ratios: 1 means no change. They are
    tested one after the other by the matched-block permutation: for the j-th, the j - 1 directions
    found before are projected out first, and the largest remaining ratio is compared with its
    permutation distribution.
    """
    rng = np.random.default_rng(SEED + 7)
    X, st = D["wide"][w], D["st"]
    bl = A.blocks(D, w)
    ctrl_of = {b[0]: b[1:] for b in bl}
    out = [f"Variance shift between statement and control windows. Sample from {D['start']}, window {w}, T = {len(st)}, N = {len(D['ids'])}.",
           "Eigenvalues of S_C^{-1} S_F in the space of the first K pooled principal directions (variance ratios).",
           "P: matched-block permutation, 1,000 draws, sequential (earlier directions projected out).", ""]

    def ratios(F, C, K):
        F = F - F.mean(0)
        C = C - C.mean(0)
        P = np.vstack([F, C])
        V = np.linalg.svd(P, full_matrices=False)[2][:K].T
        f, c = F @ V, C @ V
        SF, SC = f.T @ f / len(f), c.T @ c / len(c)
        Lc = np.linalg.cholesky(SC)
        M_ = np.linalg.solve(Lc, np.linalg.solve(Lc, SF).T).T
        ev, vec = np.linalg.eigh((M_ + M_.T) / 2)
        order = np.argsort(-ev)
        dirs = V @ np.linalg.solve(Lc.T, vec[:, order])           # directions in the space of the securities
        return ev[order], dirs

    def draw():
        fs, cs = [], []
        for b in bl:
            k = rng.integers(len(b))
            fs.append(b[k])
            cs.extend(x for i, x in enumerate(b) if i != k)
        return fs, cs
    ctrl_all = [c for b in bl for c in b[1:]]
    Fm, Cm = X.loc[st].values, X.loc[ctrl_all].values
    ids = D["ids"]
    for K in [10, 20]:
        ev, dirs = ratios(Fm, Cm, K)
        out.append(f"K = {K}: variance ratios " + ", ".join(f"{x:.2f}" for x in ev[:6]) + f" ... smallest {ev[-1]:.2f}")
        perms = [draw() for _ in range(1000)]
        proj = np.eye(len(ids))
        for j in range(4):
            evj, dj = ratios(Fm @ proj, Cm @ proj, K - j)
            ref = np.array([ratios(X.loc[f].values @ proj, X.loc[c].values @ proj, K - j)[0][0] for f, c in perms])
            p = (1 + (ref >= evj[0]).sum()) / (1 + len(ref))
            d = dj[:, 0] / np.linalg.norm(dj[:, 0])
            L = pd.Series(d, index=ids)
            e = L[[i for i in ids if i.startswith("E_")]]
            e = e * (1 if e.abs().idxmax() and e[e.abs().idxmax()] > 0 else -1)
            top = e.sort_values()
            out.append(f"   direction {j + 1}: ratio {evj[0]:.2f}; permutation median {np.median(ref):.2f}, 95th {np.percentile(ref, 95):.2f}; P = {p:.3f}; "
                       f"ETF weights, lowest: " + ", ".join(f"{i[2:]} {x:+.2f}" for i, x in top.head(4).items())
                       + "; highest: " + ", ".join(f"{i[2:]} {x:+.2f}" for i, x in top.tail(4).items()))
            proj = proj - np.outer(d, d) @ proj if j == 0 else proj @ (np.eye(len(ids)) - np.outer(d, d))
        out.append("")
    write(f"shift_{tag}.txt", out)


def missing(D, tag, w="w30"):
    """Is the extra factor spanned by observed rate moves? (the question of Ahn, Dieckmann and Perez
    2018: do given observed variables capture all the common variation?)

    Part 1. Statement days only. Each series is regressed on SPY and on the USMPD changes of the same
    window (MP1, ED4, UST2Y, UST10Y, and then also UST30Y, the dollar index and the S&P 500 future).
    The count is done on the residuals (day scaled, double demeaning).
    Part 2. Statement and control days. The observed variables are returns in our own panel: SPY and
    the Treasury ETFs (SHY, IEF, TLT), then also gold. The count is done on the stocks only, with
    the matched-block permutation.
    """
    rng = np.random.default_rng(SEED + 8)
    X, spy, st = D["wide"][w], D["spy"], D["st"]
    ids = D["ids"]
    stock = np.where(D["is_stock"])[0]
    u = pd.read_excel(os.path.join(paths.FED, "USMPD.xlsx"), "Statements")
    u["date"] = u["Date"].dt.strftime("%Y-%m-%d")
    u = u.set_index("date").reindex(st)
    out = [f"Is the extra factor spanned by observed rate moves? Sample from {D['start']}, window {w}, T = {len(st)}, N = {len(ids)}.", ""]

    def count(M, G, cols):
        Aa = np.column_stack([np.ones(len(G)), G])
        R = M[:, cols] - Aa @ np.linalg.lstsq(Aa, M[:, cols], rcond=None)[0]
        o = ahn_horenstein(A.day_scale(R), kmax=A.KMAX, demean=True)
        return {"r_ER": o["r_er"], "r_GR": o["r_gr"], "ER1": o["er"][1], "ER2": o["er"][2], "s1": o["shares"][0], "s2": o["shares"][1], "switch": o["switch"]}

    S = X.loc[st].values
    others = np.array([k for k in range(len(ids)) if k != spy])
    out.append("1. Statement days. Regressors: SPY plus USMPD changes. Count on the residuals of all securities but SPY, and of the stocks only.")
    for name, cols_u in [("SPY only", []), ("SPY, MP1, ED4, UST2Y, UST10Y", ["MP1", "ED4", "UST2Y", "UST10Y"]),
                         ("SPY, MP1, ED4, UST2Y, UST10Y, UST30Y, DXY, SPFUT", ["MP1", "ED4", "UST2Y", "UST10Y", "UST30Y", "DXY", "SPFUT"])]:
        G = np.column_stack([S[:, spy]] + [u[c].values for c in cols_u])
        for label, cols in [("all", others), ("stocks", stock)]:
            out.append(f"   {name:50s} {label:6s}: {short(count(S, G, cols))}")
    out.append("")
    out.append("2. Statement and control days. Regressors from our own panel. Count on the stocks only. P: matched-block permutation, 500 draws.")
    bl = A.blocks(D, w)
    ctrl = A.full_days(D, "control", w)
    for name, etfs in [("SPY", ["E_SPY"]), ("SPY, SHY, IEF, TLT", ["E_SPY", "E_SHY", "E_IEF", "E_TLT"]),
                       ("SPY, SHY, IEF, TLT, TIP, GLD", ["E_SPY", "E_SHY", "E_IEF", "E_TLT", "E_TIP", "E_GLD"]),
                       ("SPY, SHY, IEF, TLT, TIP, GLD, XLF, XLU", ["E_SPY", "E_SHY", "E_IEF", "E_TLT", "E_TIP", "E_GLD", "E_XLF", "E_XLU"])]:
        gi = [ids.index(e) for e in etfs]

        def f(days):
            M = X.loc[days].values
            return count(M, M[:, gi], stock)
        o = f(st)
        ref = pd.DataFrame([f([b[rng.integers(len(b))] for b in bl]) for _ in range(500)])
        cr = pd.DataFrame([f(sorted(rng.choice(ctrl, size=len(st), replace=False))) for _ in range(200)])
        out.append(f"   {name:40s}: {short(o)} | P: ER1 {A.pvalue(ref['ER1'], o['ER1']):.3f}, share {A.pvalue(ref['s1'], o['s1']):.3f} "
                   f"| control: r_ER = 0 in {(cr['r_ER'] == 0).mean():.0%}, share median {cr['s1'].median():.3f}")
    out.append("")
    write(f"missing_factor_{tag}.txt", out)
