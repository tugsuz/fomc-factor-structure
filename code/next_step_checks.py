"""First computations for the two candidate next steps of the interest rate part (22 Nov 2026).

Part 1, identification. The target and the path factor of Gurkaynak, Sack and Swanson (2005) are built from the
  five contracts MP1, MP2, ED2, ED3, ED4 of USMPD: the first two principal components, rotated so that the path
  factor does not move MP1. Question in the spirit of Ahn, Dieckmann and Perez (2018): do target and path span
  everything that futures and Treasury yields share, or is a factor missing?
  Test: both markets are regressed on target and path. If the residuals of the two markets are still correlated,
  a shared factor is missing. P for the first residual canonical correlation: the events of one market are
  shuffled against the other, 999 times. Also Bartlett's test for the number of nonzero canonical correlations,
  and the count of Ahn and Perez (2010) on the residuals.
Part 2, a first stage for "priced". How many of the rate directions move the cross-section of daily stock
  portfolio returns on statement days? The rank of the beta matrix must be full before a risk premium can be
  estimated (Ahn, Horenstein and Wang 2018). Panel: the 379 daily portfolios, double demeaned, first 8 components.

Notation: r is a number of factors. k is not used. Events are scaled as in review_checks.py.
Part 3. Is the extra factor of statement days the target factor? Statements without the target against minutes.
Part 4. Checks raised by the independent reviewers: no event scaling, and MP1 taken out.
Part 5. A simulation of the count with scaled and with unscaled events.
Part 6. One series left out, and statements against minutes without event scaling.
Also: daily_er1_p2000.txt, the P value of ER(1) on FOMC days with 2,000 random sets.

Usage, from inside code/:  python3 next_step_checks.py          (all parts, a few minutes)
                                      python3 next_step_checks.py 6 daily  (only the parts named)
Output: results/next_step_2026-11-22/next_step_checks.txt
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import chi2

import ap_tools_v2 as ap
import paths
from review_checks import FUT6, UST6, scaled, shares, std, usmpd

OUT = os.path.join(paths.RESULTS, "next_step_2026-11-22")
GSS5 = ["MP1", "MP2", "ED2", "ED3", "ED4"]
ALL = GSS5 + [c for c in FUT6 + UST6 if c not in GSS5]


def sstd(X):
    """Standardize the columns. A column that never moves stays at zero."""
    sd = X.std(0, ddof=1)
    return (X - X.mean(0)) / np.where(sd > 1e-10, sd, 1.0)


def sscaled(X):
    Z = sstd(X)
    return Z / np.sqrt((Z ** 2).mean(1, keepdims=True))


def prepare(u, a, b):
    """Scaled events of one sheet and period. MP1 is left out when it is missing or never moves (minutes, zero bound)."""
    d = u[(u.Date >= a + "-01-01") & (u.Date <= b + "-12-31")]
    cols = ALL if d["MP1"].notna().sum() > 0.8 * len(d) and d["MP1"].std() > 1e-8 else [c for c in ALL if c != "MP1"]
    d = d[["Date"] + cols].dropna()
    d = d[(d[cols].abs().sum(1) > 0).values]
    return d, pd.DataFrame(sscaled(d[cols].values), columns=cols)


def gss(W):
    """Returns the matrix of the factors (target and path, or the path alone) and their names."""
    cols = [c for c in GSS5 if c in W]
    X5 = sstd(W[cols].values)
    U = np.linalg.svd(X5, full_matrices=False)[0]
    if "MP1" not in cols:                        # no target news in this sample: one factor, the path
        path = U[:, 0] * np.sqrt(len(X5))
        return (path * np.sign(np.corrcoef(path, X5[:, -1])[0, 1]))[:, None], ["path"]
    F = U[:, :2] * np.sqrt(len(X5))
    lam = X5[:, 0] @ F / len(X5)                 # loadings of MP1 on the two components
    u1 = lam / np.linalg.norm(lam)
    u2 = np.array([-u1[1], u1[0]])
    target, path = F @ u1, F @ u2
    target *= np.sign(np.corrcoef(target, X5[:, 0])[0, 1])
    path *= np.sign(np.corrcoef(path, X5[:, -1])[0, 1])
    return np.column_stack([target, path]), ["target", "path"]


def resid(Y, Z):
    Z1 = np.column_stack([np.ones(len(Z)), Z])
    return Y - Z1 @ np.linalg.lstsq(Z1, Y, rcond=None)[0]


def r2(y, Z):
    return 1 - resid(y, Z).var() / y.var()


def bartlett(cc, T, p, q, lost=0):
    """P values of H0: at most j nonzero canonical correlations, j = 0, 1, 2. lost = regressors taken out before."""
    out = []
    for j in range(3):
        stat = -(T - 1 - lost - (p + q + 1) / 2) * np.log(1 - cc[j:] ** 2).sum()
        out.append(chi2.sf(stat, (p - j) * (q - j)))
    return out


def perm_cc1(A, B, rng, n=999):
    obs = ap.cca(A, B)[0]
    d = np.array([ap.cca(A, B[rng.permutation(len(B))])[0] for _ in range(n)])
    return (1 + (d >= obs - 1e-12).sum()) / (1 + n)


def part1(lines, rng):
    lines += ["PART 1. Target and path (Gurkaynak, Sack and Swanson 2005) and the question of a missing factor.",
              "Futures: " + " ".join(FUT6) + ". Treasury yields: " + " ".join(UST6) + ". Each event is scaled.",
              "cc = canonical correlations between the two markets. 'left' = after target and path are taken out of every series.", ""]
    bs = pd.read_excel(os.path.join(paths.FED, "monetary-policy-surprises-data.xlsx"), "FOMC (update 2023)")
    bs["Date"] = pd.to_datetime(bs["Date"])
    for sheet in ["Statements", "Minutes", "Press Conferences"]:
        u = usmpd(sheet)
        for a, b in [("1994", "2026"), ("1994", "2008"), ("2009", "2015"), ("2016", "2026")]:
            if sheet != "Statements" and a != "1994":
                continue
            d, W = prepare(u, a, b)
            if len(d) < 50:
                continue
            T = len(W)
            Z, names = gss(W)
            fut = [c for c in FUT6 if c in W]
            A, B = W[fut].values, W[UST6].values
            cc = ap.cca(A, B)
            ccx = np.linalg.svd(np.linalg.qr(A - A.mean(0))[0].T @ np.linalg.qr(B - B.mean(0))[0])
            va, vb = np.linalg.qr(A - A.mean(0))[0] @ ccx[0], np.linalg.qr(B - B.mean(0))[0] @ ccx[2].T
            rA, rB = resid(A, Z), resid(B, Z)
            cl = ap.cca(rA, rB)
            res = ap.count_r(rA, rB, 300, 0, np.random.default_rng(1))
            lines.append(f"{sheet} {a} to {b}: T {T}; factors taken out: {' and '.join(names)}")
            lines.append(f"   cc before: {' '.join(f'{x:.3f}' for x in cc[:4])}")
            lines.append("   share of each canonical variate (futures side) explained by target and path: "
                         + " ".join(f"{r2(va[:, j], Z):.2f}" for j in range(3)))
            lines.append(f"   cc left:   {' '.join(f'{x:.3f}' for x in cl[:4])}   P of the first by shuffling: {perm_cc1(rA, rB, rng):.3f}"
                         f"   Bartlett P for at most 0, 1, 2 left: {' '.join(f'{x:.3f}' for x in bartlett(cl, T, len(fut), 6, len(names)))}")
            lines.append(f"   count on the residuals (Ahn and Perez): BIC2 {{{shares(res['bic2'])}}}   sequential {{{shares(res['seq'])}}}   BIC3 {{{shares(res['bic3'])}}}")
            q = np.linalg.qr(rB - rB.mean(0))[0]
            v = q @ np.linalg.svd(np.linalg.qr(rA - rA.mean(0))[0].T @ q)[2][0]          # first left-over variate, Treasury side
            v *= np.sign(np.corrcoef(v, W["UST10Y"].values)[0, 1])
            lines.append("   the first left-over direction, correlation with each series: "
                         + " ".join(f"{c} {np.corrcoef(v, W[c].values)[0, 1]:+.2f}" for c in fut + UST6))
            if sheet == "Statements" and a == "1994":
                m = d[["Date"]].assign(target=Z[:, 0], path=Z[:, 1]).merge(bs[["Date", "MPS", "MPS_ORTH"]], on="Date").dropna()
                lines.append(f"   Bauer and Swanson MPS ({len(m)} common events): correlation with target {np.corrcoef(m.target, m.MPS)[0, 1]:+.2f}, "
                             f"with path {np.corrcoef(m.path, m.MPS)[0, 1]:+.2f}; R2 of MPS on both {r2(m.MPS.values, m[['target', 'path']].values):.2f}")
        lines.append("")


def part2(lines, rng):
    from load_data import portfolio_panel
    X, _ = portfolio_panel(paths.FRENCH, start="1994-01-01")
    X = X.loc[:, X.notna().all()]
    u = usmpd("Statements")
    u = u[u.Date.isin(X.index)]
    lines += ["PART 2. Do the rate directions move the cross-section of daily stock portfolios on statement days?",
              f"Panel: {X.shape[1]} daily portfolios. Rate directions: target, path, and 'long' = the part of the 10-year yield change",
              "that target and path do not explain. The cross-section: double demeaned returns, first 8 principal components.",
              "cc = canonical correlations between the 8 components and the 3 rate directions. P of the first by shuffling the events.", ""]
    for a, b in [("1994", "2026"), ("1994", "2008"), ("2009", "2019"), ("2013", "2019"), ("2020", "2026")]:
        d, W = prepare(u, a, b)
        T = len(d)
        G, names = gss(W)
        long = resid(W["UST10Y"].values, G)
        Z = sstd(np.column_stack([G, long]))
        names = names + ["long"]
        Y = X.loc[d.Date].values
        mkt = Y.mean(1)
        Yd = Y - Y.mean(1, keepdims=True)
        Yd = Yd / Yd.std(1, ddof=1, keepdims=True)
        Yd = Yd - Yd.mean(0)
        S = np.linalg.svd(Yd, full_matrices=False)[0][:, :8] * np.sqrt(T)
        cc = ap.cca(S, Z)
        res = ap.count_r(S, Z, 300, 0, np.random.default_rng(1))
        lines.append(f"{a} to {b}: T {T}; rate directions: {', '.join(names)}")
        lines.append(f"   market (mean of the portfolios): R2 on the three directions {r2(mkt, Z):.3f}; correlations "
                     + " ".join(f"{n} {np.corrcoef(mkt, Z[:, j])[0, 1]:+.2f}" for j, n in enumerate(names)))
        lines.append(f"   cross-section: cc {' '.join(f'{x:.3f}' for x in cc)}   P of the first: {perm_cc1(S, Z, rng):.3f}"
                     f"   Bartlett P for at most 0, 1, 2: {' '.join(f'{x:.3f}' for x in bartlett(np.append(cc, [0.0] * (3 - len(cc))), T, 8, Z.shape[1]))}")
        lines.append(f"   rank of the beta matrix (Ahn and Perez count, criteria reach 2): BIC2 {{{shares(res['bic2'])}}}   sequential {{{shares(res['seq'])}}}   BIC3 {{{shares(res['bic3'])}}}")
        lines.append("   R2 of each rate direction on the 8 components: " + " ".join(f"{n} {r2(Z[:, j], S):.2f}" for j, n in enumerate(names)))
    lines.append("")


def part3(lines, rng, n=999):
    """Is the extra factor of statement days the target factor? MP1 does not move on minutes days, so minutes have no target."""
    lines += ["PART 3. Statements without the target factor, against minutes.",
              "Statements: the target factor is taken out of every series, then each event is scaled again. Minutes: as they are (no target).",
              "The same six futures (MP2 FF4 ED2 ED4 ED6 ED8) and six Treasury yields in both.",
              f"P: the events of the two types are mixed, {n} draws, one-sided (statements larger).", ""]
    us, Ws = prepare(usmpd("Statements"), "1994", "2026")
    um, Wm = prepare(usmpd("Minutes"), "1994", "2026")
    G, names = gss(Ws)
    cols = FUT6 + UST6

    def scale_again(X):
        X = sstd(X)
        return X / np.sqrt((X ** 2).mean(1, keepdims=True))
    S_all = scale_again(Ws[cols].values)
    S_not = scale_again(resid(Ws[cols].values, G[:, :1]))          # without the target
    S_nop = scale_again(resid(Ws[cols].values, G[:, 1:]))          # without the path, as a comparison
    M = scale_again(Wm[cols].values)
    orders = [np.random.default_rng(100 + i).permutation(6) for i in range(30)]

    def bic2(V):
        est = []
        for o in orders:
            y = V[:, :6][:, o]
            J = {l: ap.gmm_j(y[:, :6 - l], y[:, 6 - l:] if l else None, V[:, 6:], 0, False)[0] for l in range(6)}
            est.append(ap.select(J, 6, 6, len(V))["bic2"])
        return np.mean(est)

    for name, A in [("statements, all factors in", S_all), ("statements without the target", S_not), ("statements without the path", S_nop)]:
        ca, cm = ap.cca(A[:, :6], A[:, 6:]), ap.cca(M[:, :6], M[:, 6:])
        ra, rm = bic2(A), bic2(M)
        pool, g = np.vstack([A, M]), []
        for _ in range(n):
            i = rng.permutation(len(pool))
            a, b = pool[i[:len(A)]], pool[i[len(A):]]
            g.append(np.append(ap.cca(a[:, :6], a[:, 6:])[:3] - ap.cca(b[:, :6], b[:, 6:])[:3], 0.0))
        g = np.array(g)
        pv = (1 + (g[:, :3] >= (ca[:3] - cm[:3]) - 1e-12).sum(0)) / (1 + n)
        lines.append(f"{name} (T {len(A)}) against minutes (T {len(M)}):")
        lines.append(f"   canonical correlations 1 to 3: {ca[0]:.3f} {ca[1]:.3f} {ca[2]:.3f} against {cm[0]:.3f} {cm[1]:.3f} {cm[2]:.3f}   P {pv[0]:.3f} {pv[1]:.3f} {pv[2]:.3f}")
        lines.append(f"   mean count by BIC2 over 30 orders: {ra:.2f} against {rm:.2f}")
    lines.append("")


def part4(lines):
    """Checks raised by the independent reviewers on 23 Nov 2026."""
    lines += ["PART 4. Checks raised by the reviewers. Count of Ahn and Perez, six futures on six Treasury yields, 300 orders.",
              "a: each event scaled (the version of 19 Nov). b: events not scaled, columns standardized only.",
              "c: MP1 (the surprise in the current policy rate) is taken out of every series by regression, then each event is scaled.", ""]
    for sheet in ["Statements", "Minutes", "Press Conferences"]:
        u = usmpd(sheet)
        cols = FUT6 + UST6
        d = u[cols + ["MP1"]].astype(float)
        mp1_moves = d["MP1"].notna().mean() > 0.8 and d["MP1"].std() > 1e-8
        d = d.dropna(subset=cols + (["MP1"] if mp1_moves else []))
        X = d[cols].values
        versions = [("a", sscaled(X)), ("b", sstd(X))]
        if mp1_moves:
            versions.append(("c", sscaled(resid(sstd(X), sstd(d[["MP1"]].values)))))
            share = np.mean([r2(sstd(X)[:, j], d[["MP1"]].values) for j in range(12)])
            lines.append(f"{sheet}: T {len(d)}. MP1 moves: standard deviation {d['MP1'].std():.4f} percentage points; it explains {share:.2f} of the 12 series on average.")
        else:
            lines.append(f"{sheet}: T {len(d)}. MP1 does not move (missing or always zero), so there is no version c.")
        for name, V in versions:
            res = ap.count_r(V[:, :6], V[:, 6:], 300, 0, np.random.default_rng(1))
            cc = ap.cca(V[:, :6], V[:, 6:])
            lines.append(f"   {name}: BIC2 {{{shares(res['bic2'])}}}   sequential {{{shares(res['seq'])}}}   BIC1 {{{shares(res['bic1'])}}}   BIC3 {{{shares(res['bic3'])}}}"
                         f"   cc {' '.join(f'{x:.2f}' for x in cc[:4])}")
    lines.append("")


def part5(lines):
    """Scaled against unscaled events in a simulation with event sizes drawn from the data (the design of review_checks.py, part J)."""
    from review_checks import two_market_errors, mode
    rng = np.random.default_rng(2026112305)
    X = usmpd("Statements")[FUT6 + UST6].astype(float).dropna().values
    size = np.sqrt((sstd(X) ** 2).mean(1))
    C = np.cov(sscaled(X).T)
    val, vec = np.linalg.eigh(C)
    val, vec = val[::-1], vec[:, ::-1]
    A = np.linalg.cholesky(two_market_errors("neighbours", 6))
    lines += ["PART 5. Simulation: does it matter for the count if the events are scaled? The model of review_checks.py, part J:",
              "r0 shared factors, errors correlated between neighbours inside a market, event sizes drawn from the statement data.",
              "100 panels in each cell, the most frequent estimate over 30 orders. Columns: mean estimate (share of panels with r0).", ""]
    for r0 in [2, 3]:
        Lam = vec[:, :r0] * np.sqrt(val[:r0])
        psi = np.clip(np.diag(C - Lam @ Lam.T), 1e-4, None)
        for T in [199, 243]:
            est = {(v, c): [] for v in "ab" for c in ["bic2", "seq", "bic3"]}
            for _ in range(100):
                e = (rng.standard_normal((T, 12)) @ A.T) * np.sqrt(psi)
                x = rng.choice(size, T)[:, None] * (rng.standard_normal((T, r0)) @ Lam.T + e)
                for v, W in [("a", sscaled(x)), ("b", sstd(x))]:
                    res = ap.count_r(W[:, :6], W[:, 6:], 30, 0, rng)
                    for c in ["bic2", "seq", "bic3"]:
                        est[(v, c)].append(mode(res[c]))
            for v, name in [("a", "events scaled    "), ("b", "events not scaled")]:
                lines.append(f"   r0 {r0}  T {T}  {name}:  " + "   ".join(
                    f"{c} {np.mean(est[(v, c)]):.2f} ({np.mean(np.array(est[(v, c)]) == r0):.2f})" for c in ["bic2", "seq", "bic3"]))
    lines.append("")


def part6(lines, rng):
    """More checks raised by the reviewers: one series left out, and the comparison without event scaling."""
    lines += ["PART 6. The two-market count with one series left out (events scaled again), and statements against minutes without scaling.",
              "Each cell: the most frequent estimate over 200 orders (its share).", ""]

    def top(v):
        vals, cnt = np.unique(v[~np.isnan(v)], return_counts=True)
        i = np.argmax(cnt)
        return f"{int(vals[i])} ({cnt[i] / cnt.sum():.2f})"
    raw = {}
    for sheet in ["Statements", "Minutes"]:
        X = usmpd(sheet)[FUT6 + UST6].astype(float).dropna()
        raw[sheet] = X
        lines.append(f"{sheet}: T {len(X)}.   left out | BIC2 | sequential | BIC3 | canonical correlations 1 to 3")
        for drop in [None] + FUT6 + UST6:
            fut, ust = [c for c in FUT6 if c != drop], [c for c in UST6 if c != drop]
            W = sscaled(X[fut + ust].values)
            res = ap.count_r(W[:, :len(fut)], W[:, len(fut):], 200, 0, np.random.default_rng(1))
            cc = ap.cca(W[:, :len(fut)], W[:, len(fut):])
            lines.append(f"   {str(drop or 'nothing'):8s} | {top(res['bic2']):8s} | {top(res['seq']):8s} | {top(res['bic3']):8s} | {cc[0]:.2f} {cc[1]:.2f} {cc[2]:.2f}")
    lines.append("")
    S, M = sstd(raw["Statements"].values), sstd(raw["Minutes"].values)
    cs, cm = ap.cca(S[:, :6], S[:, 6:]), ap.cca(M[:, :6], M[:, 6:])
    pool, g = np.vstack([S, M]), []
    for _ in range(999):
        i = rng.permutation(len(pool))
        a, b = pool[i[:len(S)]], pool[i[len(S):]]
        g.append(ap.cca(a[:, :6], a[:, 6:])[:3] - ap.cca(b[:, :6], b[:, 6:])[:3])
    pv = (1 + (np.array(g) >= (cs[:3] - cm[:3]) - 1e-12).sum(0)) / 1000
    lines.append("Without event scaling (columns standardized inside the event type), 999 draws, one-sided:")
    lines.append(f"   canonical correlations 1 to 3: statements {cs[0]:.3f} {cs[1]:.3f} {cs[2]:.3f}   minutes {cm[0]:.3f} {cm[1]:.3f} {cm[2]:.3f}   P {pv[0]:.3f} {pv[1]:.3f} {pv[2]:.3f}")
    size = lambda X: np.median(np.sqrt((X.values ** 2).mean(1)))
    lines.append(f"   median size of an event (root mean square of the 12 changes, in basis points): statements {100 * size(raw['Statements']):.2f}, minutes {100 * size(raw['Minutes']):.2f}")
    lines.append("")


def daily_p(n=2000):
    """The P value of ER(1) on FOMC days with more random sets (the reviewers found 200 sets too few)."""
    from day_types import day_types
    from factor_count import ahn_horenstein
    from load_data import portfolio_panel
    rng = np.random.default_rng(2026112306)
    X, _ = portfolio_panel(paths.FRENCH, start="1994-01-01")
    X = X.loc[:, X.notna().all()]
    dt = day_types(X.index)
    V = X.values
    sc = lambda Z: (Z - Z.mean(1, keepdims=True)) / Z.std(1, ddof=1, keepdims=True)
    pool = np.where(dt.pool.values)[0] if "pool" in dt else None
    fomc = np.where(dt.fomc.values)[0]
    f = ahn_horenstein(sc(V[fomc]), kmax=8)
    er, cnt = [], []
    for _ in range(n):
        o = ahn_horenstein(sc(V[np.sort(rng.choice(pool, len(fomc), replace=False))]), kmax=8)
        er.append(o["er"][1])
        cnt.append(o["k_er"])
    er, cnt = np.array(er), np.array(cnt)
    k = int((er >= f["er"][1]).sum())
    text = ("Daily portfolios, each day scaled and double demeaned. Made by code/next_step_checks.py (23 Nov 2026).\n"
            f"FOMC days: {len(fomc)}. No-news days: {len(pool)}. Random sets of {len(fomc)} no-news days: {n}.\n"
            f"ER(1) on FOMC days: {f['er'][1]:.3f}. Random sets: median {np.median(er):.3f}, 5th percentile {np.percentile(er, 5):.3f}, 95th percentile {np.percentile(er, 95):.3f}.\n"
            f"Random sets at or above the FOMC value: {k} of {n}. P = (1 + {k}) / (1 + {n}) = {(1 + k) / (1 + n):.4f}.\n"
            f"Count in the random sets (kmax and k_er are names inside factor_count.py): r = 0 in {np.mean(cnt == 0):.3f}, r = 1 in {np.mean(cnt == 1):.3f}, r of 2 or more in {np.mean(cnt >= 2):.3f}.\n")
    with open(os.path.join(OUT, "daily_er1_p2000.txt"), "w") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    import sys
    want = sys.argv[1:] or ["1", "2", "3", "4", "5", "6", "daily"]
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(20261122)
    parts = {"1": lambda L: part1(L, rng), "2": lambda L: part2(L, rng), "3": lambda L: part3(L, rng),
             "4": part4, "5": part5, "6": lambda L: part6(L, rng)}
    for name in want:
        if name == "daily":
            daily_p()
            continue
        lines = []
        parts[name](lines)
        with open(os.path.join(OUT, f"next_step_part{name}.txt"), "w") as fh:
            fh.write("\n".join(lines) + "\n")
        print("\n".join(lines))
    done = [os.path.join(OUT, f"next_step_part{n}.txt") for n in "123456"]
    if all(os.path.exists(f) for f in done):
        with open(os.path.join(OUT, "next_step_checks.txt"), "w") as fh:
            fh.write("First computations for the next step, 22 and 23 Nov 2026. Script: code/next_step_checks.py.\n"
                     "Notation: r = number of factors. k is not used.\n\n" + "\n".join(open(f).read() for f in done))
