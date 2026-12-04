"""Checks for the term paper, asked for after the office hours of 25 November 2026.

Run from inside code/:

    python3 paper_checks.py a          daily table: three versions, FOMC / no-news / all days, with and without 27 Jan 2021
    python3 paper_checks.py aref       2,000 random sets of no-news days for each version (T = 260), and 2,000 with T = 259
    python3 paper_checks.py b          the eigenvalues of the FOMC days and the day of 27 January 2021
    python3 paper_checks.py ccache Y0 Y1   individual stocks: read the CRSP files of the years Y0 to Y1 into a cache
    python3 paper_checks.py c          individual stocks: the same counts as in part a
    python3 paper_checks.py d          monthly data: what the two factors are
    python3 paper_checks.py m          daily data: what the cross-sectional demeaning removes (the market)
    python3 paper_checks.py f          the rank test of Cragg and Donald (1997) on the two-market rate data
    python3 paper_checks.py f2         the same test as the rates literature uses it, on one panel (N = 5, 8, 6, 10, 12)
    python3 paper_checks.py f3 KIND    artificial data (KIND = independent, neighbours, own or cross): Cragg and Donald against Ahn and Perez
    python3 paper_checks.py f4         P values of the Cragg and Donald statistics against the artificial panels of f3
    python3 paper_checks.py g          rates: ER and GR on the small panel, the one-panel GMM count without event scaling,
                                       and the two-market count when futures are added
    python3 paper_checks.py s          daily portfolios: the FOMC days split by the size of the policy surprise, three versions

Output: results/paper_checks_2026-11-25/. No earlier file is changed. The tools of the earlier steps are reused:
factor_count.py (ER and GR of Ahn and Horenstein 2013), day_types.py, load_data.py, monthly_counts.py,
result1_stocks.py (the stock screens), review_checks.py and ap_tools_v2.py (the rate data and the GMM count).

Notation: r is the number of factors. mu_j is the j-th largest eigenvalue of X X' / (N T), where X is the T x N panel
after double demeaning. ER(j) = mu_j / mu_{j+1}. k is never a number of factors.

The three versions of the daily panel:
  (i)   raw returns, double demeaned only;
  (ii)  each series divided by its own standard deviation (computed on the days of the panel), then double demeaned;
  (iii) each day's cross-section demeaned and divided by its own standard deviation, then double demeaned (the main version).
"""
import os
import sys

import numpy as np
import pandas as pd

import paths
from day_types import day_types
from factor_count import ahn_horenstein, double_demean
from load_data import portfolio_panel

OUT = os.path.join(paths.RESULTS, "paper_checks_2026-11-25")
SCRATCH = os.path.join(paths.ROOT, "_scratch", "paper_v1")
KMAX = 8
OUTLIER = pd.Timestamp("2021-01-27")
VERSIONS = [("i", "raw"), ("ii", "series standardized"), ("iii", "each day scaled")]
SEED_REF = 2026112306      # the seed of next_step_checks.daily_p, so that version (iii) gives the same 2,000 sets


def transform(Z, v):
    """Z is the T x N panel of the chosen days. Double demeaning is done later, inside the count."""
    if v == "i":
        return Z
    if v == "ii":
        return Z / Z.std(axis=0, ddof=1, keepdims=True)
    if v == "iii":
        Zc = Z - Z.mean(axis=1, keepdims=True)
        return Zc / Zc.std(axis=1, ddof=1, keepdims=True)
    raise ValueError(v)


def count(Z):
    o = ahn_horenstein(Z, kmax=KMAX)          # double demeans, mock eigenvalue for r = 0, k = 0, ..., KMAX
    mu = o["eigenvalues"]
    return {"r_ER": o["k_er"], "r_GR": o["k_gr"], "mu": mu, "er0": o["er"], "gr0": o["gr"],
            "er": mu[:-1] / mu[1:], "N": o["N"], "T": o["T"]}


DROPPED = []


def panel379():
    """The daily panel of the paper: the series of load_data.portfolio_panel without missing values."""
    X, ff = portfolio_panel(paths.FRENCH, start="1994-01-01")
    full = X.notna().all()
    DROPPED[:] = [c for c in X.columns if not full[c]]
    X = X.loc[:, full]
    return X, ff, day_types(X.index)


def fmt(a, n, d=4):
    return " ".join(f"{x:.{d}f}" for x in a[:n])


def write(name, lines):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("-> " + path)


# ------------------------------------------------------------------------------------------------------------------ A
def day_sets(dt):
    dates = dt.index
    f = dt.fomc.values
    p = dt.pool.values
    out = dates != OUTLIER
    allrows = np.ones(len(dates), bool)
    return [("FOMC days", f), ("FOMC days without 27 Jan 2021", f & out), ("no-news days", p),
            ("all days", allrows), ("all days without 27 Jan 2021", allrows & out),
            ("all days that are not FOMC days", ~f)]


def part_a():
    X, ff, dt = panel379()
    V = X.values
    head = ["Check A. Daily counts in three versions (25 Nov 2026). Script: code/paper_checks.py a.",
            f"Data: {V.shape[1]} portfolios of Kenneth French's data library, value-weighted daily returns in percent, in excess of the",
            "daily Treasury bill rate. They are the 100 size and book-to-market, 100 size and profitability, 100 size and investment,",
            "25 size and momentum, 10 momentum and 49 industry portfolios (384 series); 5 series with a missing value are left out.",
            "These are portfolios, not individual stocks.",
            f"Sample: {X.index[0].date()} to {X.index[-1].date()}, {len(X)} trading days. Scheduled FOMC days: {int(dt.fomc.sum())}.",
            f"No-news days: {int(dt.pool.sum())} (no FOMC day, no day before one, no other Fed event, no employment, CPI, PPI, GDP or personal income release).",
            "Every panel is double demeaned before the eigenvalues are computed. r_ER and r_GR: Ahn and Horenstein (2013), kmax = 8, r = 0 allowed.",
            "mu_j: j-th largest eigenvalue of X X'/(N T). ER(j) = mu_j / mu_{j+1}.",
            "Versions: (i) raw; (ii) each series divided by its standard deviation over the days of the panel; (iii) each day's cross-section scaled.", ""]
    head.insert(5, "Series left out because of missing values: " + ", ".join(DROPPED) + ".")
    rows, lines = [], list(head)
    for v, vname in VERSIONS:
        lines.append(f"Version ({v}): {vname}")
        lines.append(f"   {'day set':34s} {'T':>5s}  r_ER r_GR  ER(1)  ER(2)  ER(3)  ER(4)  ER(5)   mu1     mu2     mu3     mu4     mu5     mu6")
        for name, mask in day_sets(dt):
            c = count(transform(V[mask], v))
            lines.append(f"   {name:34s} {c['T']:5d}  {c['r_ER']:4d} {c['r_GR']:4d}  " + fmt(c["er"], 5, 3).replace(" ", "  ") + "  " + fmt(c["mu"], 6))
            row = {"version": v, "day_set": name, "T": c["T"], "N": c["N"], "r_ER": c["r_ER"], "r_GR": c["r_GR"]}
            row.update({f"ER{j+1}": c["er"][j] for j in range(7)})
            row.update({f"mu{j+1}": c["mu"][j] for j in range(8)})
            row.update({f"GR{j}": c["gr0"][j] for j in range(len(c["gr0"]))})
            row["ER0_mock"] = c["er0"][0]
            rows.append(row)
        lines.append("")
    lines += ["The no-news days do not contain 27 January 2021 (it is an FOMC day), so they have one row.",
              "Cross-sectional standard deviation of the 379 raw returns on 27 January 2021: "
              f"{V[X.index == OUTLIER].std(ddof=1):.2f} percent. Median over the FOMC days: "
              f"{np.median(V[dt.fomc.values].std(axis=1, ddof=1)):.2f}. Median over all days: {np.median(V.std(axis=1, ddof=1)):.2f}."]
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "daily_table.csv"), index=False)
    write("daily_table.txt", lines)


def part_aref(n=2000):
    """Random sets of no-news days with the same T as the FOMC panel. The same sets are used for the three versions."""
    X, ff, dt = panel379()
    V = X.values
    pool = np.where(dt.pool.values)[0]
    f_all = np.where(dt.fomc.values)[0]
    f_out = np.where(dt.fomc.values & (X.index != OUTLIER))[0]
    lines = ["Check A, reference sets. Script: code/paper_checks.py aref.",
             f"{n} random sets of no-news days, drawn without replacement from the {len(pool)} no-news days, for T = 260 and T = 259.",
             "The seed for T = 260 is the one of next_step_checks.daily_p, so version (iii) repeats results/next_step_2026-11-22/daily_er1_p2000.txt.",
             "P = (1 + number of random sets with ER(1) at least as large as on the FOMC days) / (1 + number of sets). One-sided.",
             "pct(mu_j): share of the random sets in which mu_j is below the FOMC value, in percent.", ""]
    store = []
    for label, fidx, seed in [("FOMC days", f_all, SEED_REF), ("FOMC days without 27 Jan 2021", f_out, SEED_REF + 1)]:
        T = len(fidx)
        rng = np.random.default_rng(seed)
        draws = [np.sort(rng.choice(pool, T, replace=False)) for _ in range(n)]
        lines.append(f"{label}, T = {T}")
        for v, vname in VERSIONS:
            c = count(transform(V[fidx], v))
            er1, rer, rgr, mus = [], [], [], []
            for d in draws:
                o = count(transform(V[d], v))
                er1.append(o["er"][0]); rer.append(o["r_ER"]); rgr.append(o["r_GR"]); mus.append(o["mu"][:12])
            er1, rer, rgr, mus = np.array(er1), np.array(rer), np.array(rgr), np.array(mus)
            k = int((er1 >= c["er"][0]).sum())
            dist = " ".join(f"{j}:{np.mean(rer == j):.3f}" for j in range(0, KMAX + 1) if np.any(rer == j))
            distg = " ".join(f"{j}:{np.mean(rgr == j):.3f}" for j in range(0, KMAX + 1) if np.any(rgr == j))
            lines.append(f"   ({v}) {vname}: FOMC r_ER {c['r_ER']} r_GR {c['r_GR']} ER(1) {c['er'][0]:.3f} | random sets: ER(1) median {np.median(er1):.3f}, "
                         f"5th {np.percentile(er1, 5):.3f}, 95th {np.percentile(er1, 95):.3f}; at or above the FOMC value {k} of {n}; P = {(1 + k) / (1 + n):.4f}")
            lines.append(f"        r_ER in the random sets  {dist}")
            lines.append(f"        r_GR in the random sets  {distg}")
            lines.append("        " + "; ".join(f"mu{j+1} {c['mu'][j]:.4f} (random 5/50/95: {np.percentile(mus[:, j], 5):.4f} {np.median(mus[:, j]):.4f} "
                                              f"{np.percentile(mus[:, j], 95):.4f}; pct {100 * np.mean(mus[:, j] < c['mu'][j]):.1f})" for j in range(4)))
            for b in range(n):
                row = {"T": T, "version": v, "draw": b, "r_ER": rer[b], "r_GR": rgr[b], "ER1": er1[b]}
                row.update({f"mu{j+1}": mus[b, j] for j in range(12)})
                store.append(row)
        lines.append("")
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(store).to_csv(os.path.join(OUT, "daily_random_sets.csv.gz"), index=False, float_format="%.6f")
    write("daily_random_sets.txt", lines)


# ------------------------------------------------------------------------------------------------------------------ B
def eig_T(Z):
    """Eigenvalues (largest first) and eigenvectors over the days of X X'/(N T), X = Z after double demeaning."""
    Xd = double_demean(Z)
    T, N = Xd.shape
    w, U = np.linalg.eigh(Xd @ Xd.T / (N * T))
    idx = np.argsort(w)[::-1]
    return np.clip(w[idx], 0, None), U[:, idx], Xd


def part_b():
    X, ff, dt = panel379()
    V = X.values
    names = np.array(X.columns)
    fmask = dt.fomc.values
    F = V[fmask]
    fdates = X.index[fmask]
    pos = int(np.where(fdates == OUTLIER)[0][0])
    keep = np.arange(len(F)) != pos
    lines = ["Check B. The eigenvalues of the FOMC days and the day of 27 January 2021. Script: code/paper_checks.py b.",
             "379 portfolios, 260 scheduled FOMC days. X is the panel after double demeaning. mu_j: j-th largest eigenvalue of X X'/(N T).",
             "ER(j) = mu_j / mu_{j+1}. Versions: (i) raw, (iii) each day scaled.", ""]
    lines.append("1. The eigenvalues and the ratios")
    rows = []
    for v in ["i", "iii"]:
        for label, Z in [("with the day", F), ("without the day", F[keep])]:
            c = count(transform(Z, v))
            lines.append(f"   ({v}) {label:16s} T {c['T']}: r_ER {c['r_ER']} r_GR {c['r_GR']}")
            lines.append("        mu1..mu8     " + fmt(c["mu"], 8))
            lines.append("        ER(1)..ER(7) " + fmt(c["er"], 7, 3))
            lines.append("        GR(1)..GR(7) " + fmt(c["gr0"][1:], 7, 3) + f"   (mock ER(0) {c['er0'][0]:.3f}, GR(0) {c['gr0'][0]:.3f})")
            row = {"version": v, "set": label, "T": c["T"], "r_ER": c["r_ER"], "r_GR": c["r_GR"]}
            row.update({f"mu{j+1}": c["mu"][j] for j in range(12)})
            rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "fomc_eigenvalues.csv"), index=False)
    lines.append("")

    lines.append("2. How much of each eigenvector sits on 27 January 2021")
    lines.append("   u_j is the eigenvector of X X'/(N T) for mu_j. It has one entry for each day, and its squared entries add up to 1.")
    lines.append("   With 260 days of equal weight, the squared entry of one day would be 1/260 = 0.004.")
    for v in ["i", "iii"]:
        w, U, Xd = eig_T(transform(F, v))
        T, N = Xd.shape
        share_trace = (Xd[pos] @ Xd[pos]) / (N * T) / w.sum()
        lines.append(f"   ({v}) the day's own row: ||x_t||^2/(N T) = {(Xd[pos] @ Xd[pos]) / (N * T):.4f}; this is {100 * share_trace:.1f} percent of the sum of all eigenvalues ({w.sum():.4f})")
        lines.append("        squared entry of the day in u_1..u_8: " + fmt(U[pos, :8] ** 2, 8, 3))
        lines.append("        part of mu_j that the day carries, mu_j * u_j(day)^2: " + fmt(w[:8] * U[pos, :8] ** 2, 8))
    lines.append("")

    lines.append("3. Raw version: the weight of the day is turned up from 0 to 1 (the day's returns are multiplied by c before double demeaning)")
    lines.append("   c      r_ER r_GR   mu1     mu2     mu3     mu4     mu5     mu6    | ER(1)  ER(2)  ER(3)  ER(4)  ER(5) | largest squared entry of the day, in u_j")
    for cc in [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25, 1.5, 2.0]:
        Z = F.copy()
        Z[pos] = cc * Z[pos]
        c = count(Z)
        w, U, Xd = eig_T(Z)
        j = int(np.argmax(U[pos, :10] ** 2))
        lines.append(f"   {cc:4.2f}   {c['r_ER']:4d} {c['r_GR']:4d}   " + fmt(c["mu"], 6) + "  | " + fmt(c["er"], 5, 3).replace(" ", "  ") + f" | {U[pos, j] ** 2:.3f} in u_{j+1}")
    lines.append("   c = 0 is not the same as leaving the day out: the row is zero, but T is still 260.")
    lines.append("")

    lines.append("4. Raw version: which eigenvalue is new. Eigenvalues without the day, and with the day")
    w1, U1, Xd1 = eig_T(F)
    w0, U0, Xd0 = eig_T(F[keep])
    lines.append("   without the day (T 259), mu1..mu8: " + fmt(w0, 8))
    lines.append("   with the day    (T 260), mu1..mu8: " + fmt(w1, 8))
    # loadings (over the portfolios) of the components, with and without the day
    L1 = Xd1.T @ U1[:, :8]
    L1 /= np.linalg.norm(L1, axis=0, keepdims=True)
    L0 = Xd0.T @ U0[:, :8]
    L0 /= np.linalg.norm(L0, axis=0, keepdims=True)
    xday = Xd1[pos] / np.linalg.norm(Xd1[pos])
    lines.append("   cosine between the day's cross-section (double demeaned) and the loading vectors:")
    lines.append("        loadings estimated without the day, components 1..8: " + fmt(L0.T @ xday, 8, 3))
    lines.append("        loadings estimated with the day,    components 1..8: " + fmt(L1.T @ xday, 8, 3))
    lines.append("   absolute cosine between the loading vectors with the day (rows 1..6) and without the day (columns 1..6):")
    C = np.abs(L1[:, :6].T @ L0[:, :6])
    for i in range(6):
        lines.append(f"        with-day {i+1}: " + fmt(C[i], 6, 2))
    lines.append("")

    lines.append("5. Which portfolios moved on 27 January 2021 (raw excess return in percent; the mean over the 379 portfolios is "
                 f"{F[pos].mean():+.2f}, the standard deviation {F[pos].std(ddof=1):.2f})")
    order = np.argsort(F[pos])
    lines.append("   highest: " + "; ".join(f"{names[i]} {F[pos, i]:+.1f}" for i in order[::-1][:12]))
    lines.append("   lowest:  " + "; ".join(f"{names[i]} {F[pos, i]:+.1f}" for i in order[:12]))
    fam = pd.Series([n.split(":")[0] for n in names])
    lines.append("   by family, mean and standard deviation of the day's returns: " +
                 "; ".join(f"{g} {F[pos][fam.values == g].mean():+.2f} ({F[pos][fam.values == g].std(ddof=1):.2f}, n {int((fam.values == g).sum())})" for g in fam.unique()))
    jday = int(np.argmax(U1[pos, :10] ** 2))
    lv = L1[:, jday] * np.sign(L1[:, jday] @ xday)
    o2 = np.argsort(lv)
    lines.append(f"   the component with the largest share on the day is number {jday + 1}. Its largest loadings:")
    lines.append("   positive: " + "; ".join(f"{names[i]} {lv[i]:+.3f}" for i in o2[::-1][:10]))
    lines.append("   negative: " + "; ".join(f"{names[i]} {lv[i]:+.3f}" for i in o2[:10]))
    # how concentrated is the day's cross-section: share of its sum of squares in the 10 and 20 most extreme portfolios
    sq = np.sort(Xd1[pos] ** 2)[::-1]
    lines.append(f"   share of the day's sum of squares (double demeaned) in its 10 most extreme portfolios: {sq[:10].sum() / sq.sum():.2f}; in 20: {sq[:20].sum() / sq.sum():.2f}; in 50: {sq[:50].sum() / sq.sum():.2f}")
    lines.append("")

    lines.append("6. The same for the three versions on the FOMC days: the weight of the day")
    for v, vname in VERSIONS:
        Z = transform(F, v)
        Xd = double_demean(Z)
        rowss = (Xd ** 2).sum(axis=1)
        lines.append(f"   ({v}) {vname}: the day's share of the total sum of squares {rowss[pos] / rowss.sum():.3f}; "
                     f"ratio to the median day {rowss[pos] / np.median(rowss):.1f}; largest other day {fdates[np.argsort(rowss)[::-1][1] if np.argmax(rowss) == pos else np.argmax(rowss)].date()} "
                     f"with share {np.sort(rowss)[::-1][1 if np.argmax(rowss) == pos else 0] / rowss.sum():.3f}")
    write("gamestop_day.txt", lines)


# ------------------------------------------------------------------------------------------------------------------ C
N_KEEP = 4500          # as in result1_stocks.py for a largest panel of 2,000: 2 x 2000 + 500 candidates


def part_ccache(y0, y1):
    """Reads the CRSP daily files of the years y0 to y1 once and stores a wide table (days x stocks) for each year in
    _scratch/paper_v1/. The candidates are the stocks that pass the screens of result1_stocks.py in January 1994."""
    import json
    import result1_stocks as rs
    data_dir = os.path.join(paths.ROOT, "data_wrds")
    os.makedirs(SCRATCH, exist_ok=True)
    cand_path = os.path.join(SCRATCH, "crsp_candidates.json")
    files = rs.crsp_files(data_dir, pd.Timestamp("1994-01-01"), pd.Timestamp("2025-12-31"))
    if os.path.exists(cand_path):
        ranked = json.load(open(cand_path))
    else:
        ranked, first = rs.candidates(files[0], pd.Timestamp("1994-01-01"), N_KEEP)
        json.dump([int(x) for x in ranked], open(cand_path, "w"))
    keep = set(ranked)
    for f in files:
        year = int(os.path.basename(f)[11:15])
        out = os.path.join(SCRATCH, f"crsp_wide_{year}.pkl")
        if not (int(y0) <= year <= int(y1)) or os.path.exists(out):
            continue
        df = rs.read_file(f, keep)
        wide = df.pivot(index="date", columns="permno", values="ret").astype("float32")
        wide.to_pickle(out)
        print(year, wide.shape, flush=True)


def stock_panel():
    """The stock panels of result1_stocks.py for the whole sample 1994 to 2025: the largest stocks of January 1994 (price above
    5 dollars) that have a return on every scheduled FOMC day and on at least 95 percent of the no-news days."""
    import glob
    import json
    from load_data import french_daily
    ranked = json.load(open(os.path.join(SCRATCH, "crsp_candidates.json")))
    parts = [pd.read_pickle(f) for f in sorted(glob.glob(os.path.join(SCRATCH, "crsp_wide_*.pkl")))]
    wide = pd.concat(parts, axis=0)
    ff = french_daily(os.path.join(paths.FRENCH, "F-F_Research_Data_Factors_daily_CSV.zip"))
    dates = wide.index[wide.index.isin(ff.index)]
    wide = wide.reindex(dates)
    dt = day_types(dates)
    has_fomc = wide.loc[dt.fomc.values].notna().all(axis=0)
    cover = wide.loc[dt.pool.values].notna().mean(axis=0) >= 0.95
    keep = [p for p in ranked if p in wide.columns and has_fomc[p] and cover[p]]
    W = wide[keep]
    n_missing = int(W.isna().sum().sum())
    X = W.fillna(0.0).astype(float).sub(ff.loc[dates, "RF"], axis=0)
    return X, dt, n_missing


def part_c():
    X, dt, n_missing = stock_panel()
    lines = ["Check C. Individual stocks, daily returns. Script: code/paper_checks.py c (after ccache).",
             "Data: CRSP daily stock file, pulled on 28 October 2026 with code/crsp_pull.py (common shares), in data_wrds/.",
             f"Sample: {X.index[0].date()} to {X.index[-1].date()}, {len(X)} trading days. The pull has no data for 2026.",
             f"Scheduled FOMC days: {int(dt.fomc.sum())}. No-news days: {int(dt.pool.sum())}.",
             "Panel, as in code/result1_stocks.py: stocks with a price above 5 dollars in January 1994, ranked by market value in that month;",
             "a stock stays if it has a return on every scheduled FOMC day and on at least 95 percent of the no-news days.",
             f"{X.shape[1]} stocks pass. Missing returns on other days are set to zero ({n_missing} values, "
             f"{100 * n_missing / X.size:.2f} percent of the panel). Returns are in percent, in excess of the Treasury bill rate.",
             "So the panel holds only firms that lived through all 32 years. It is a panel of large and old firms.",
             "Counts as in check A: double demeaning, r_ER and r_GR of Ahn and Horenstein (2013), kmax = 8, r = 0 allowed.", ""]
    rows = []
    for n in [500, X.shape[1]]:
        V = X.values[:, :n]
        lines.append(f"N = {n} (the {n} largest of January 1994 that pass)")
        for v, vname in VERSIONS:
            lines.append(f"  Version ({v}): {vname}")
            lines.append(f"   {'day set':34s} {'T':>5s}  r_ER r_GR  ER(0)  ER(1)  ER(2)  ER(3)  ER(4)   mu1     mu2     mu3     mu4     mu5     mu6   share of mu1")
            for name, mask in day_sets(dt):
                c = count(transform(V[mask], v))
                lines.append(f"   {name:34s} {c['T']:5d}  {c['r_ER']:4d} {c['r_GR']:4d}  {c['er0'][0]:.3f}  " + fmt(c["er"], 4, 3).replace(" ", "  ") + "  " + fmt(c["mu"], 6)
                             + f"   {c['mu'][0] / c['mu'].sum():.3f}")
                row = {"N": n, "version": v, "day_set": name, "T": c["T"], "r_ER": c["r_ER"], "r_GR": c["r_GR"], "ER0_mock": c["er0"][0]}
                row.update({f"ER{j+1}": c["er"][j] for j in range(7)})
                row.update({f"mu{j+1}": c["mu"][j] for j in range(8)})
                rows.append(row)
        # where the raw sum of squares sits: days and stocks
        F = V[dt.fomc.values]
        fd = X.index[dt.fomc.values]
        Xd = double_demean(F)
        rs_ = (Xd ** 2).sum(axis=1)
        o = np.argsort(rs_)[::-1][:3]
        lines.append("  Raw FOMC panel, the three days with the largest share of the sum of squares: " +
                     "; ".join(f"{fd[i].date()} {rs_[i] / rs_.sum():.3f}" for i in o))
        i0 = o[0]
        js = np.argsort(np.abs(Xd[i0]))[::-1][:5]
        lines.append(f"  On {fd[i0].date()} the five largest double demeaned returns: " + "; ".join(f"permno {X.columns[j]} {F[i0, j]:+.1f} percent" for j in js)
                     + f". Their share of that day's sum of squares: {(Xd[i0, js] ** 2).sum() / (Xd[i0] ** 2).sum():.2f}")
        lines.append("")
    lines += ["ER(0) uses the mock eigenvalue of Ahn and Horenstein (2013): mu_0 = sum of all eigenvalues / ln(min(N, T)). The estimate is r = 0 when ER(0) is the largest ratio.",
              "share of mu1: the first eigenvalue divided by the sum of all eigenvalues."]
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "stocks_table.csv"), index=False)
    write("stocks_table.txt", lines)


# ------------------------------------------------------------------------------------------------------------------ D
def ols_r2(y, X):
    """R squared of a regression of y on X with a constant."""
    A = np.column_stack([np.ones(len(X)), X])
    e = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    return 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))


def cancorr(A, B):
    """Canonical correlations between the columns of A and of B (both T x something), largest first."""
    A = A - A.mean(0)
    B = B - B.mean(0)
    qa, _ = np.linalg.qr(A)
    qb, _ = np.linalg.qr(B)
    return np.clip(np.linalg.svd(qa.T @ qb, compute_uv=False), 0, 1)


def pcs(Xd, r):
    """First r principal components of the panel Xd (T x N): factors (T x r, unit variance), loadings (N x r), eigenvalues."""
    T, N = Xd.shape
    w, U = np.linalg.eigh(Xd @ Xd.T / (N * T))
    idx = np.argsort(w)[::-1]
    w, U = w[idx], U[:, idx]
    F = np.sqrt(T) * U[:, :r]
    L = Xd.T @ F / T
    return F, L, np.clip(w, 0, None)


def part_d():
    import monthly_counts as mc
    dly, mly, fd, fm, src = mc.load_all()
    lines = ["Check D. Monthly data: what the two factors are. Script: code/paper_checks.py d.",
             "Data: Kenneth French's monthly files (value-weighted returns, percent), July 1963 to the last month in the files.",
             "Returns are in excess of the one-month Treasury bill rate. Factors: Mkt-RF, SMB, HML (three-factor file), RMW, CMA (five-factor file).",
             "Double demeaning: x_it minus the mean of series i, minus the mean of month t, plus the grand mean.",
             "PC1, PC2: the first two principal components (estimated factors) of the double demeaned panel.", ""]
    rows = []
    for tag, label in [("BM25", "25 size and book-to-market portfolios"), ("BM100", "100 size and book-to-market portfolios")]:
        R = mly[tag].loc["1963-07":]
        R = R.loc[:, R.notna().all()]
        F5 = fm.loc[R.index, ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]]
        ok = F5.notna().all(axis=1).values
        R, F5 = R[ok], F5[ok]
        X = R.sub(fm.loc[R.index, "RF"], axis=0).values
        T, N = X.shape
        mkt, smb, hml = F5["Mkt-RF"].values, F5["SMB"].values, F5["HML"].values
        lines.append(f"{label}: N = {N}, T = {T} months, {R.index[0].strftime('%Y-%m')} to {R.index[-1].strftime('%Y-%m')}")
        # counts
        Xt = X - X.mean(0)
        c_t = ahn_horenstein(Xt, kmax=KMAX, demean=False)
        c_d = ahn_horenstein(X, kmax=KMAX, demean=True)
        mu_t, mu_d = c_t["eigenvalues"], c_d["eigenvalues"]
        lines.append(f"   series demeaned over time only: r_ER {c_t['k_er']}, r_GR {c_t['k_gr']}; eigenvalue shares 1..4: " + fmt(mu_t / mu_t.sum(), 4, 3)
                     + "; ER(1)..ER(4): " + fmt(mu_t[:-1] / mu_t[1:], 4, 2))
        lines.append(f"   double demeaned:                r_ER {c_d['k_er']}, r_GR {c_d['k_gr']}; eigenvalue shares 1..4: " + fmt(mu_d / mu_d.sum(), 4, 3)
                     + "; ER(1)..ER(4): " + fmt(mu_d[:-1] / mu_d[1:], 4, 2))
        # what the two factors of the double demeaned panel are
        Fd, Ld, _ = pcs(double_demean(X), 3)
        f2 = Fd[:, :2]
        lines.append("   The two estimated factors of the double demeaned panel, each regressed on observed factors (R squared):")
        for j in range(2):
            lines.append(f"      PC{j+1}: on SMB {ols_r2(f2[:, j], smb[:, None]):.3f}; on HML {ols_r2(f2[:, j], hml[:, None]):.3f}; on SMB and HML {ols_r2(f2[:, j], np.column_stack([smb, hml])):.3f}; "
                         f"on Mkt-RF alone {ols_r2(f2[:, j], mkt[:, None]):.3f}; on Mkt-RF, SMB, HML {ols_r2(f2[:, j], F5[['Mkt-RF', 'SMB', 'HML']].values):.3f}; "
                         f"on all five {ols_r2(f2[:, j], F5.values):.3f}")
            rows.append({"panel": tag, "pc": j + 1, "R2_SMB": ols_r2(f2[:, j], smb[:, None]), "R2_HML": ols_r2(f2[:, j], hml[:, None]),
                         "R2_SMB_HML": ols_r2(f2[:, j], np.column_stack([smb, hml])), "R2_MKT": ols_r2(f2[:, j], mkt[:, None]),
                         "R2_FF3": ols_r2(f2[:, j], F5[['Mkt-RF', 'SMB', 'HML']].values), "R2_FF5": ols_r2(f2[:, j], F5.values)})
        cc = cancorr(f2, np.column_stack([smb, hml]))
        lines.append(f"   canonical correlations between (PC1, PC2) and (SMB, HML): {cc[0]:.3f} {cc[1]:.3f}")
        lines.append(f"   the other way round: R squared of SMB on (PC1, PC2) {ols_r2(smb, f2):.3f}; of HML on (PC1, PC2) {ols_r2(hml, f2):.3f}; of Mkt-RF on (PC1, PC2) {ols_r2(mkt, f2):.3f}")
        lines.append(f"   third component of the double demeaned panel: on SMB and HML {ols_r2(Fd[:, 2], np.column_stack([smb, hml])):.3f}; on all five {ols_r2(Fd[:, 2], F5.values):.3f}")
        # the market and double demeaning
        Ft, Lt, _ = pcs(Xt, 3)
        lines.append("   Series demeaned over time only (the market stays in):")
        lines.append(f"      PC1 on Mkt-RF: R squared {ols_r2(Ft[:, 0], mkt[:, None]):.3f}; PC2 on SMB and HML {ols_r2(Ft[:, 1], np.column_stack([smb, hml])):.3f}; "
                     f"PC3 on SMB and HML {ols_r2(Ft[:, 2], np.column_stack([smb, hml])):.3f}")
        lines.append("      canonical correlations between (PC1, PC2, PC3) and (Mkt-RF, SMB, HML): " + fmt(cancorr(Ft, F5[['Mkt-RF', 'SMB', 'HML']].values), 3, 3))
        beta = np.array([np.polyfit(mkt, X[:, i], 1)[0] for i in range(N)])
        lines.append(f"   Market betas of the {N} portfolios: mean {beta.mean():.2f}, standard deviation {beta.std(ddof=1):.2f}, smallest {beta.min():.2f}, largest {beta.max():.2f}.")
        lines.append(f"      Double demeaning takes the cross-sectional mean out of every month. A factor with loadings b_i is left with b_i minus the mean loading.")
        lines.append(f"      Share of the market factor that is left: sum of (b_i - mean b)^2 / sum of b_i^2 = {((beta - beta.mean()) ** 2).sum() / (beta ** 2).sum():.3f}.")
        xbar = X.mean(axis=1)
        lines.append(f"      The cross-sectional mean of a month and Mkt-RF: correlation {np.corrcoef(xbar, mkt)[0, 1]:.3f}. Share of the total variation (after time demeaning) that the "
                     f"cross-sectional means carry: {N * ((xbar - xbar.mean()) ** 2).sum() / (Xt ** 2).sum():.3f}.")
        # loadings on the grid: size and book-to-market
        if tag == "BM25":
            size = np.repeat(np.arange(1, 6), 5)
            bm = np.tile(np.arange(1, 6), 5)
            for j in range(2):
                lines.append(f"   loadings of PC{j+1} on the 5 x 5 grid: correlation with the size quintile {np.corrcoef(Ld[:, j], size)[0, 1]:+.2f}, with the book-to-market quintile {np.corrcoef(Ld[:, j], bm)[0, 1]:+.2f}")
            lines.append("      loadings of PC1, rows = size quintile (small to big), columns = book-to-market quintile (low to high):")
            for a in range(5):
                lines.append("         " + " ".join(f"{x:+.2f}" for x in Ld[a * 5:(a + 1) * 5, 0]))
            lines.append("      loadings of PC2:")
            for a in range(5):
                lines.append("         " + " ".join(f"{x:+.2f}" for x in Ld[a * 5:(a + 1) * 5, 1]))
            lines.append("      column order of the file: " + ", ".join(R.columns[:6]) + ", ...")
        lines.append("")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "monthly_factors.csv"), index=False)
    write("monthly_factors.txt", lines)


# ------------------------------------------------------------------------------------------------------------------ M
def part_m():
    """What double demeaning removes in the daily data: the counts with the series demeaned over time only."""
    X, ff, dt = panel379()
    lines = ["Check A and C, addition. What the cross-sectional demeaning removes. Script: code/paper_checks.py m.",
             "Raw daily excess returns. 'time only': each series demeaned over time, the cross-sectional mean of each day stays in.",
             "'double': double demeaned (version (i) of check A). corr: correlation between the first principal component and Mkt-RF.", ""]
    panels = [("379 portfolios", X.values, dt, ff.loc[X.index, "Mkt-RF"].values)]
    try:
        S, dts, _ = stock_panel()
        from load_data import french_daily
        f3 = french_daily(os.path.join(paths.FRENCH, "F-F_Research_Data_Factors_daily_CSV.zip"))
        m = f3.loc[S.index, "Mkt-RF"].values
        panels += [("500 stocks", S.values[:, :500], dts, m), (f"{S.shape[1]} stocks", S.values, dts, m)]
    except Exception as e:                                   # the stock cache is not there
        lines.append(f"(stock panels skipped: {e})")
    for name, V, d, mkt in panels:
        lines.append(name)
        for sname, mask in [("FOMC days", d.fomc.values), ("no-news days", d.pool.values), ("all days", np.ones(len(d), bool))]:
            Z = V[mask]
            Zt = Z - Z.mean(0)
            a = ahn_horenstein(Zt, kmax=KMAX, demean=False)
            b = ahn_horenstein(Z, kmax=KMAX, demean=True)
            Ft, _, wt = pcs(Zt, 1)
            mu_a, mu_b = a["eigenvalues"], b["eigenvalues"]
            xbar = Z.mean(axis=1)
            lines.append(f"   {sname:13s} T {len(Z):5d} | time only: r_ER {a['k_er']} r_GR {a['k_gr']} ER(1) {mu_a[0] / mu_a[1]:.2f} share of mu1 {mu_a[0] / mu_a.sum():.3f} "
                         f"corr {abs(np.corrcoef(Ft[:, 0], mkt[mask])[0, 1]):.3f} | double: r_ER {b['k_er']} r_GR {b['k_gr']} ER(1) {mu_b[0] / mu_b[1]:.2f} share of mu1 {mu_b[0] / mu_b.sum():.3f} "
                         f"| the daily cross-sectional means carry {len(Z[0]) * ((xbar - xbar.mean()) ** 2).sum() / (Zt ** 2).sum():.3f} of the variation")
        lines.append("")
    write("daily_market_and_double_demeaning.txt", lines)


# ------------------------------------------------------------------------------------------------------------------ F
def cd_rank(Y, Z, r0, n_start=8, rng=None):
    """Rank test of Cragg and Donald (1997) for the cross-covariance matrix A = E(y z') of two groups of series.
    H0: rank(A) = r0. Statistic: the smallest value of T vec(A_hat - A)' V_hat^{-1} vec(A_hat - A) over all matrices A of rank r0,
    where V_hat is the sample covariance matrix of vec(y_t z_t') (no assumption on the shape of the fourth moments).
    Under H0 it is chi-squared with (p - r0)(q - r0) degrees of freedom. A = B C' with B (p x r0) and C (q x r0); the minimum
    is found by alternating generalized least squares for B and C, from several starting points.
    Returns the statistic, the degrees of freedom and the P value."""
    from scipy.stats import chi2
    rng = rng or np.random.default_rng(0)
    Y = Y - Y.mean(0)
    Z = Z - Z.mean(0)
    T, p = Y.shape
    q = Z.shape[1]
    w = (Z[:, :, None] * Y[:, None, :]).reshape(T, q * p)          # vec(y z') with columns stacked: z (x) y
    a = w.mean(0)
    Vinv = np.linalg.inv(np.cov(w.T, bias=True))
    df = (p - r0) * (q - r0)
    if r0 == 0:
        st = float(T * a @ Vinv @ a)
        return st, df, float(chi2.sf(st, df))
    A = a.reshape(q, p).T                                          # p x q
    U, sv, Vt = np.linalg.svd(A)
    starts = [(U[:, :r0] * sv[:r0], Vt[:r0].T)] + [(rng.standard_normal((p, r0)), rng.standard_normal((q, r0))) for _ in range(n_start)]
    Ip, Iq = np.eye(p), np.eye(q)
    best = np.inf
    for B, C in starts:
        old = np.inf
        for it in range(2000):
            M = np.kron(C, Ip)                                     # vec(B C') = (C (x) I_p) vec(B)
            b = np.linalg.lstsq(M.T @ Vinv @ M, M.T @ Vinv @ a, rcond=None)[0]
            B = b.reshape(r0, p).T
            M2 = np.kron(Iq, B)                                    # vec(B C') = (I_q (x) B) vec(C')
            c = np.linalg.lstsq(M2.T @ Vinv @ M2, M2.T @ Vinv @ a, rcond=None)[0]
            C = c.reshape(q, r0)
            e = a - (B @ C.T).T.reshape(-1)
            val = float(T * e @ Vinv @ e)
            if old - val < 1e-10 * max(1.0, val):
                break
            old = val
        best = min(best, val)
    return best, df, float(chi2.sf(best, df))


def cd_sequence(Y, Z, rng=None, n_start=8, both=False):
    """The test for r0 = 0, 1, ..., min(p, q) - 1. Returns a list of (r0, statistic, df, P).
    With both=True the minimum is also searched with the two groups exchanged (the statistic is the same in theory, so
    the smaller of the two values is the better minimum)."""
    from scipy.stats import chi2
    out = []
    for r0 in range(min(Y.shape[1], Z.shape[1])):
        st, df, pv = cd_rank(Y, Z, r0, n_start=n_start, rng=rng)
        if both and r0:
            st2 = cd_rank(Z, Y, r0, n_start=n_start, rng=rng)[0]
            if st2 < st:
                st, pv = st2, float(chi2.sf(st2, df))
        out.append((r0, st, df, pv))
    return out


def pick(seq, T):
    """Estimates of the rank from the sequence of tests: the first r0 that is not rejected at 5 percent, at the level of
    Ahn and Perez (2010), 0.05 sqrt(500/T), and the two criteria statistic/f(T) - df with f = ln T and f = log10 T."""
    level = 0.05 * np.sqrt(500.0 / T)
    s05 = next((r for r, st, df, pv in seq if pv >= 0.05), seq[-1][0] + 1)
    sap = next((r for r, st, df, pv in seq if pv >= level), seq[-1][0] + 1)
    b1 = min(seq, key=lambda x: x[1] / np.log(T) - x[2])[0]
    b2 = min(seq, key=lambda x: x[1] / np.log10(T) - x[2])[0]
    return {"seq 5%": s05, "seq AP level": sap, "BIC1 form": b1, "BIC2 form": b2}


def anderson(Y, Z):
    """Likelihood ratio test of Anderson (1951) from the canonical correlations, with the Bartlett factor. It assumes
    homoskedastic normal errors. Returns the canonical correlations and a list of (r0, statistic, df, P)."""
    from scipy.stats import chi2
    T, p = Y.shape
    q = Z.shape[1]
    rho = cancorr(Y, Z)
    out = []
    for r0 in range(min(p, q)):
        st = -(T - 1 - (p + q + 1) / 2) * np.log(1 - rho[r0:] ** 2).sum()
        df = (p - r0) * (q - r0)
        out.append((r0, float(st), df, float(chi2.sf(st, df))))
    return rho, out


def cd_factor(X, k0, n_start=12, rng=None):
    """The test of the rates literature (Gurkaynak, Sack and Swanson 2005, appendix, eq. A3; Swanson 2021): Cragg and Donald
    (1997) applied to one panel. H0: Cov(x) = L L' + D with L (n x k0) and D diagonal, that is k0 factors and noise that is
    uncorrelated across series. W = T [s - sigma(theta)]' G^{-1} [s - sigma(theta)], minimized over L and D, where s = vech of
    the sample covariance matrix and G is the sample covariance matrix of vech(x_t x_t') (fourth moments, no normality).
    Degrees of freedom: n(n+1)/2 - (n k0 + n) + k0(k0-1)/2. Returns statistic, df, P (nan when df is not positive)."""
    from scipy.optimize import least_squares
    from scipy.stats import chi2
    rng = rng or np.random.default_rng(0)
    T, n = X.shape
    Xc = X - X.mean(0)
    i0, i1 = np.tril_indices(n)
    w = Xc[:, i0] * Xc[:, i1]
    s = w.mean(0)
    G = np.cov(w.T, bias=True)
    Lc = np.linalg.cholesky(np.linalg.inv(G))
    df = n * (n + 1) // 2 - (n * k0 + n) + k0 * (k0 - 1) // 2
    if df <= 0:
        return np.nan, df, np.nan
    S = Xc.T @ Xc / T
    val, vec = np.linalg.eigh(S)
    val, vec = val[::-1], vec[:, ::-1]

    def resid(th):
        L = th[:n * k0].reshape(n, k0)
        Sig = L @ L.T + np.diag(th[n * k0:])
        return Lc.T @ (s - Sig[i0, i1])

    lo = np.concatenate([np.full(n * k0, -np.inf), np.zeros(n)])
    hi = np.full(n * k0 + n, np.inf)
    best = np.inf
    for j in range(n_start):
        if k0:
            L0 = vec[:, :k0] * np.sqrt(np.clip(val[:k0] - val[k0:].mean(), 1e-8, None))
            if j:
                L0 = L0 + 0.3 * np.sqrt(np.diag(S))[:, None] * rng.standard_normal((n, k0)) / np.sqrt(k0)
        else:
            L0 = np.zeros((n, 0))
        psi0 = np.clip(np.diag(S - L0 @ L0.T), 0.05 * np.diag(S), None) * (1 if j == 0 else rng.uniform(0.5, 1.5, n))
        o = least_squares(resid, np.concatenate([L0.ravel(), psi0]), bounds=(lo, hi), xtol=1e-12, ftol=1e-12, gtol=1e-10, max_nfev=4000)
        best = min(best, float(T * (o.fun ** 2).sum()))
    return best, df, float(chi2.sf(best, df))


def part_f():
    import review_checks as rc
    import ap_tools_v2 as ap
    rng = np.random.default_rng(2026112501)
    lines = ["Check F. The rank test of Cragg and Donald (1997) on the rate data. Script: code/paper_checks.py f.",
             "Data: USMPD, 30-minute changes around scheduled events. Futures: MP2, FF4, ED2, ED4, ED6, ED8. Treasury yields: 3 and 6 months,",
             "2, 5, 10 and 30 years. 'scaled': each series standardized, then each event divided by the root mean square of its 12 values",
             "(the scaling of the paper). 'not scaled': each series standardized only.", "",
             "1. Two markets: the rank of the cross-covariance matrix of the six futures and the six yields",
             "   H0: rank = r0. Statistic: minimum of T vec(A_hat - A)' V_hat^{-1} vec(A_hat - A) over matrices A of rank r0; chi-squared with (6 - r0)^2",
             "   degrees of freedom. V_hat is the sample covariance matrix of the 36 products y_it z_jt.",
             "   Estimates: 'seq 5%' = first r0 not rejected at 5 percent; 'seq AP level' = the same at 0.05 sqrt(500/T), the level of Ahn and Perez (2010);",
             "   'BIC1 form' and 'BIC2 form' = the r0 that minimizes statistic/ln(T) - df and statistic/log10(T) - df.",
             "   Anderson: the likelihood ratio test from the canonical correlations (homoskedastic normal errors).", ""]
    rows = []
    for sheet in ["Statements", "Minutes"]:
        d = rc.usmpd(sheet)[rc.FUT6 + rc.UST6].astype(float).dropna().values
        for sname, W in [("scaled", rc.scaled(d)), ("not scaled", rc.std(d))]:
            Y, Z = W[:, :6], W[:, 6:]
            T = len(W)
            seq = cd_sequence(Y, Z, rng, n_start=60, both=True)
            rho, an = anderson(Y, Z)
            lines.append(f"   {sheet}, {sname}, T = {T}. Canonical correlations: " + fmt(rho, 6, 3))
            lines.append("      r0:                 " + "".join(f"{r:>10d}" for r, *_ in seq))
            lines.append("      Cragg and Donald:   " + "".join(f"{st:10.1f}" for _, st, _, _ in seq))
            lines.append("      degrees of freedom: " + "".join(f"{df:10d}" for _, _, df, _ in seq))
            lines.append("      P:                  " + "".join(f"{pv:10.4f}" for _, _, _, pv in seq))
            lines.append("      Anderson LR:        " + "".join(f"{st:10.1f}" for _, st, _, _ in an))
            lines.append("      P:                  " + "".join(f"{pv:10.4f}" for _, _, _, pv in an))
            est = pick(seq, T)
            est_an = pick(an, T)
            lines.append("      rank by Cragg and Donald: " + ", ".join(f"{k} {v}" for k, v in est.items())
                         + " | by Anderson: " + ", ".join(f"{k} {v}" for k, v in est_an.items()))
            # a second search from other starting points, as a check that the minimum is found
            seq_t = cd_sequence(Z, Y, np.random.default_rng(7), n_start=60, both=True)
            lines.append("      second search of the minimum (other starting points): " + " ".join(f"{st:.1f}" for _, st, _, _ in seq_t))
            res = ap.count_r(Y, Z, 300, 0, np.random.default_rng(1))
            lines.append("      Ahn and Perez count on the same data (most frequent of 300 orders): " + ", ".join(f"{c} {int(rc.mode(res[c]))}" for c in rc.CRIT))
            for (r, st, df, pv), (_, st2, _, pv2) in zip(seq, an):
                rows.append({"event": sheet, "scaling": sname, "T": T, "r0": r, "CD": st, "df": df, "P_CD": pv, "Anderson": st2, "P_Anderson": pv2})
            lines.append("")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "cragg_donald_two_markets.csv"), index=False)
    write("cragg_donald_two_markets.txt", lines)


def part_f2():
    """The test as the rates literature uses it: one panel, k0 factors plus noise that is uncorrelated across series."""
    import review_checks as rc
    rng = np.random.default_rng(2026112502)
    u = rc.usmpd("Statements")
    um = rc.usmpd("Minutes")
    GSS5 = ["MP1", "MP2", "ED2", "ED3", "ED4"]
    sets = [("GSS (2005) futures set, N = 5", GSS5), ("Swanson (2021) set, N = 8", rc.S8), ("six futures, N = 6", rc.FUT6), ("six Treasury yields, N = 6", rc.UST6),
            ("ten series, N = 10", rc.C10), ("six futures and six yields, N = 12", rc.FUT6 + rc.UST6)]
    lines = ["Check F, second part. The test of the rates literature on one panel. Script: code/paper_checks.py f2.",
             "Gurkaynak, Sack and Swanson (2005, appendix) and Swanson (2021, Section 2): X = F L + e with k0 factors and noise that is uncorrelated",
             "across series. H0: Cov(x) = L'L + D, D diagonal. W = T [s - sigma]' G^{-1} [s - sigma], minimized over L and D; s = vech of the sample",
             "covariance matrix, G = sample covariance matrix of vech(x_t x_t'). Degrees of freedom n(n+1)/2 - (n k0 + n) + k0(k0-1)/2.",
             "The largest k0 with positive degrees of freedom is the largest number of factors that the test can check.",
             "Published results. GSS (2005), Table 2, N = 5, 138 announcements: W = 36.61 (10 df), 17.19 (5), 1.06 (1) for k0 = 0, 1, 2; two factors.",
             "Swanson (2021), Table 2, N = 8, 241 announcements, 1991 to 2019: W = 92.8 (28 df), 56.8 (20), 28.5 (13), 11.7 (7); three factors.",
             "Here: USMPD, scheduled statements, series standardized ('not scaled') or also each event scaled ('scaled').",
             "rank: the first k0 that is not rejected at 5 percent ('> cap' when every k0 that can be tested is rejected).", ""]
    rows = []
    for name, cols in sets:
        for label, frame in [("statements", u), ("statements to June 2019", u[pd.to_datetime(u["Date"]) <= "2019-06-30"]), ("minutes", um)]:
            if label == "minutes" and "MP1" in cols:
                continue                                     # MP1 does not move on minutes days
            d = frame[cols].astype(float).dropna().values
            if len(d) < 60:
                continue
            for sname, W in [("not scaled", rc.std(d)), ("scaled", rc.scaled(d))]:
                n = len(cols)
                T = len(W)
                out, k0 = [], 0
                while True:
                    st, df, pv = cd_factor(W, k0, rng=rng)
                    if df <= 0:
                        break
                    out.append((k0, st, df, pv))
                    k0 += 1
                rank = next((str(k) for k, st, df, pv in out if pv >= 0.05), f"> {out[-1][0]}")
                lines.append(f"   {name}; {label}, {sname}, T = {T}; the test can check up to k0 = {out[-1][0]}; rank {rank}")
                lines.append("      " + "   ".join(f"k0 {k}: W {st:.1f} (df {df}, P {pv:.4f})" for k, st, df, pv in out))
                for k, st, df, pv in out:
                    rows.append({"set": name, "sample": label, "scaling": sname, "T": T, "N": n, "k0": k, "W": st, "df": df, "P": pv, "cap": out[-1][0], "rank_5pct": rank})
        lines.append("")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "cragg_donald_one_panel.csv"), index=False)
    write("cragg_donald_one_panel.txt", lines)


def part_f3(kind="independent", n_panels=100, with_ap=1, scale=1):
    """Artificial data with a known number of shared directions (the design of review_checks.py, part J): how often the
    sequential Cragg and Donald test and the Ahn and Perez count find the true number, and the distribution of the Cragg
    and Donald statistic at the true number. scale=1: event sizes as in the data, each event scaled (the paper's version).
    scale=2: event sizes as in the data, events not scaled. scale=0: all events of the same size, not scaled."""
    import review_checks as rc
    import ap_tools_v2 as ap
    from scipy.stats import chi2
    n_panels, with_ap, scale = int(n_panels), int(with_ap), int(scale)
    rng = np.random.default_rng(2026112510 + ["independent", "neighbours", "own", "cross"].index(kind) + 100 * abs(1 - scale) + 1000 * (scale == 2))
    d = rc.usmpd("Statements")[rc.FUT6 + rc.UST6].astype(float).dropna().values
    sz = np.sqrt((rc.std(d) ** 2).mean(1))
    C = np.cov(rc.scaled(d).T)
    val, vec = np.linalg.eigh(C)
    val, vec = val[::-1], vec[:, ::-1]
    A = np.linalg.cholesky(rc.two_market_errors(kind, 6))
    what = {1: "sizes as in the data, each event scaled", 2: "sizes as in the data, events not scaled", 0: "all of the same size, not scaled"}[scale]
    lines = [f"Check F, third part. Artificial data, errors: {kind}; events: {what}. "
             f"Script: code/paper_checks.py f3 {kind} {n_panels} {with_ap} {scale}.",
             "The design of review_checks.py, part J: loadings of the r0 shared directions from the first r0 principal components of the scaled",
             "statement panel, errors with the fitted variances, event sizes drawn from the data, each event scaled. " + f"{n_panels} panels in each cell.",
             "Cells: mean estimate (share of panels with the true number). CD: sequential Cragg and Donald test, at 5 percent and at the level",
             "0.05 sqrt(500/T). 'CD size': share of panels in which the test rejects the true r0 at 5 percent (it should be 0.05).",
             "AP: the Ahn and Perez count, most frequent estimate over 30 orders, sequential test and BIC2.",
             "Second line of a cell: the Cragg and Donald statistic at the true r0 in the artificial panels (median, 90th, 95th, 99th percentile, largest),",
             "next to the 95th percentile of the chi-squared distribution that the theory gives.", ""]
    rows = []
    for r0 in [1, 2, 3]:
        Lam = vec[:, :r0] * np.sqrt(val[:r0])
        psi = np.clip(np.diag(C - Lam @ Lam.T), 1e-4, None)
        for T in [199, 243]:
            est = {"cd5": [], "cdap": [], "apseq": [], "apbic2": []}
            rej, stat = [], []
            for b in range(n_panels):
                e = (rng.standard_normal((T, 12)) @ A.T) * np.sqrt(psi)
                x = rng.standard_normal((T, r0)) @ Lam.T + e
                if scale == 1:                       # event sizes as in the data, then each event scaled (the paper's version)
                    W = rc.scaled(rng.choice(sz, T)[:, None] * x)
                elif scale == 2:                     # event sizes as in the data, events not scaled
                    W = rc.std(rng.choice(sz, T)[:, None] * x)
                else:                                # all events of the same size, not scaled
                    W = rc.std(x)
                seq = cd_sequence(W[:, :6], W[:, 6:], rng, n_start=4)
                pk = pick(seq, T)
                est["cd5"].append(pk["seq 5%"]); est["cdap"].append(pk["seq AP level"])
                rej.append(seq[r0][3] < 0.05)
                stat.append(seq[r0][1])
                rows.append({"kind": kind, "scaled": scale, "r0": r0, "T": T, "panel": b, "CD_at_r0": seq[r0][1], "CD_at_r0_minus_1": seq[r0 - 1][1]})
                if with_ap:
                    res = ap.count_r(W[:, :6], W[:, 6:], 30, 0, rng)
                    est["apseq"].append(rc.mode(res["seq"])); est["apbic2"].append(rc.mode(res["bic2"]))
            line = (f"   r0 {r0}  T {T}:  CD 5% {np.mean(est['cd5']):.2f} ({np.mean(np.array(est['cd5']) == r0):.2f})   CD AP level {np.mean(est['cdap']):.2f} "
                    f"({np.mean(np.array(est['cdap']) == r0):.2f})   CD size {np.mean(rej):.2f}")
            if with_ap:
                line += (f"   AP seq {np.mean(est['apseq']):.2f} ({np.mean(np.array(est['apseq']) == r0):.2f})   "
                         f"AP BIC2 {np.mean(est['apbic2']):.2f} ({np.mean(np.array(est['apbic2']) == r0):.2f})")
            lines.append(line)
            st = np.array(stat)
            lines.append(f"        statistic at r0: median {np.median(st):.1f}, 90th {np.percentile(st, 90):.1f}, 95th {np.percentile(st, 95):.1f}, 99th {np.percentile(st, 99):.1f}, "
                         f"largest {st.max():.1f}; chi-squared({(6 - r0) ** 2}) 95th percentile {chi2.ppf(0.95, (6 - r0) ** 2):.1f}")
    tag = kind + {1: "", 2: "_sizes_not_scaled", 0: "_not_scaled"}[scale] + ("_with_ap" if with_ap else "")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"cragg_donald_simulation_{tag}.csv"), index=False, float_format="%.3f")
    write(f"cragg_donald_simulation_{tag}.txt", lines)


def part_f4():
    """P values of the two-market Cragg and Donald statistics against artificial panels with a known rank (from part f3).
    The chi-squared distribution rejects too often at these sample sizes, so the statistic of the data is also compared with
    the statistics of artificial panels in which the null hypothesis is true."""
    two = pd.read_csv(os.path.join(OUT, "cragg_donald_two_markets.csv"))
    lines = ["Check F, fourth part. The Cragg and Donald statistics of the data against artificial panels. Script: code/paper_checks.py f4.",
             "Data statistic: results/paper_checks_2026-11-25/cragg_donald_two_markets.csv, events scaled.",
             "Reference: the statistic at the true rank r0 in the artificial panels of part f3 (300 panels, the same T, events scaled),",
             "files cragg_donald_simulation_independent.csv and cragg_donald_simulation_neighbours.csv.",
             "P = (1 + number of artificial panels with a statistic at least as large as in the data) / (1 + number of panels).",
             "'asymptotic P' is the P value from the chi-squared distribution, for comparison.", ""]
    rows = []
    for event, T in [("Statements", 243), ("Minutes", 199)]:
        for r0 in [1, 2, 3]:
            d = two[(two["event"] == event) & (two["scaling"] == "scaled") & (two["r0"] == r0)].iloc[0]
            cell = []
            for kind in ["independent", "neighbours"]:
                sim = pd.read_csv(os.path.join(OUT, f"cragg_donald_simulation_{kind}.csv"))
                ref = sim[(sim["r0"] == r0) & (sim["T"] == T)]["CD_at_r0"].values
                k = int((ref >= d["CD"]).sum())
                p = (1 + k) / (1 + len(ref))
                cell.append(f"{kind}: {k} of {len(ref)} at or above, P {p:.4f} (95th percentile of the reference {np.percentile(ref, 95):.1f})")
                rows.append({"event": event, "T": T, "r0": r0, "CD": d["CD"], "df": int(d["df"]), "P_asymptotic": d["P_CD"], "errors": kind,
                             "at_or_above": k, "panels": len(ref), "P_calibrated": p})
            lines.append(f"   {event}, H0: rank = {r0}. Statistic {d['CD']:.1f} with {int(d['df'])} degrees of freedom, asymptotic P {d['P_CD']:.4f}.")
            for c in cell:
                lines.append("        " + c)
        lines.append("")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "cragg_donald_calibrated_p.csv"), index=False)
    write("cragg_donald_calibrated_p.txt", lines)


# ------------------------------------------------------------------------------------------------------------------ G
def part_g():
    """Rates. (1) What ER and GR give on the panel of 12 rate series. (2) The GMM count inside one panel against N, with
    and without event scaling. (3) The two-market count when futures are added, with the six Treasury yields as instruments.
    (4) How unequal the sizes of the events are."""
    import review_checks as rc
    import v4_checks as v4c
    import ap_tools_v2 as ap
    lines = ["Check G. Rates: three additions for the paper. Script: code/paper_checks.py g.",
             "Data: USMPD, 30-minute changes around scheduled events. 'scaled': each series standardized, then each event divided by the",
             "root mean square of its values (the scaling of the paper). 'not scaled': each series standardized only.", "",
             "1. ER and GR of Ahn and Horenstein (2013) on the 12 rate series (six futures and six Treasury yields), kmax = 5, r = 0 allowed.",
             "   'time only': each series demeaned over the events. 'double': double demeaned (the mean of each event is also taken out).",
             "   shares: eigenvalue j divided by the sum of all eigenvalues. With N = 12 the rule 0.1 min(N, T) of the paper would give kmax = 1."]
    rows = []
    for sheet in ["Statements", "Minutes"]:
        d = rc.usmpd(sheet)[rc.FUT6 + rc.UST6].astype(float).dropna().values
        for sname, W in [("scaled", rc.scaled(d)), ("not scaled", rc.std(d))]:
            for dname, dem in [("time only", False), ("double", True)]:
                Z = W if dem else W - W.mean(0)
                o = ahn_horenstein(Z, kmax=5, demean=dem)
                mu = o["eigenvalues"]
                lines.append(f"   {sheet:10s} {sname:10s} {dname:9s} T {len(W)}: r_ER {o['k_er']} r_GR {o['k_gr']} | ER(0)..ER(5) " + fmt(o["er"], 6, 2)
                             + " | GR(0)..GR(5) " + fmt(o["gr"], 6, 2) + " | shares 1..5 " + fmt(mu / mu.sum(), 5, 3))
                rows.append({"part": 1, "event": sheet, "scaling": sname, "demeaning": dname, "T": len(W), "r_ER": o["k_er"], "r_GR": o["k_gr"],
                             **{f"ER{j}": o["er"][j] for j in range(6)}, **{f"share{j + 1}": mu[j] / mu.sum() for j in range(5)}})
            # the first principal component with the series means taken out only: are its loadings close to each other?
            Zt = W - W.mean(0)
            b = np.linalg.svd(Zt, full_matrices=False)[2][0]
            b = b * np.sign(b.sum())
            lines.append(f"   {sheet:10s} {sname:10s} loadings of the first principal component (time only), in the order MP2 FF4 ED2 ED4 ED6 ED8 3M 6M 2Y 5Y 10Y 30Y: "
                         + " ".join(f"{v:+.2f}" for v in b) + f"; share left after the mean loading is taken out, sum (b - mean b)^2 / sum b^2 = {((b - b.mean()) ** 2).sum() / (b ** 2).sum():.3f}")
    lines += ["",
              "2. The count of Ahn and Perez (2010) inside one rate panel against N, statements, 500 random splits into two halves.",
              "   The panels and the seeds are those of code/v4_checks.py bound (results/v4_2026-11-23/bound_by_N.txt), so the scaled rows repeat that file.",
              "   Each cell: the most frequent estimate over the splits (its share). The criteria can reach at most N/2 - 1 (the bound)."]
    u = rc.usmpd("Statements")
    for N, cols in v4c.SETS.items():
        X = rc.panel(u, cols)
        for sname, f in [("scaled", rc.scaled), ("not scaled", rc.std)]:
            rng = np.random.default_rng(20261123 + N)
            res, _ = rc.count_perms(f(X), rc.rand_perms(N, 500, rng))
            cell = {c: (int(rc.mode(res[c])), float((res[c] == rc.mode(res[c])).mean()), float(np.nanmean(res[c]))) for c in rc.CRIT}
            lines.append(f"   N {N:2d}  T {len(X)}  bound {N // 2 - 1}  {sname:10s}: " + "   ".join(f"{c} {cell[c][0]} ({cell[c][1]:.2f})" for c in rc.CRIT))
            rows.append({"part": 2, "N": N, "T": len(X), "bound": N // 2 - 1, "scaling": sname, **{f"{c}_mode": cell[c][0] for c in rc.CRIT},
                         **{f"{c}_share": cell[c][1] for c in rc.CRIT}, **{f"{c}_mean": cell[c][2] for c in rc.CRIT}})
    FUT = {4: ["MP2", "ED2", "ED4", "ED8"], 6: rc.FUT6, 8: rc.FUT6 + ["ED1", "ED5"], 10: rc.FUT6 + ["ED1", "ED5", "FF2", "ED7"],
           12: rc.FUT6 + ["ED1", "ED5", "FF2", "ED7", "ED3", "FF6"]}
    lines += ["",
              "3. The two-market count when futures are added. Responses: P futures. Instruments: the six Treasury yields (3 and 6 months, 2, 5, 10,",
              "   30 years). Each event scaled over all P + 6 series. 300 random orders of the futures. The criteria can reach min(P, 6) - 1.",
              "   Each cell: the most frequent estimate (its share). cc: the first four canonical correlations between the two groups.",
              "   Futures sets: 4 = MP2 ED2 ED4 ED8; 6 = MP2 FF4 ED2 ED4 ED6 ED8 (the paper); 8 adds ED1 ED5; 10 adds FF2 ED7; 12 adds ED3 FF6."]
    for sheet in ["Statements", "Minutes"]:
        for P, cols in FUT.items():
            d = rc.usmpd(sheet)[cols + rc.UST6].astype(float).dropna().values
            for sname, f in [("scaled", rc.scaled), ("not scaled", rc.std)]:
                W = f(d)
                Y, Z = W[:, :P], W[:, P:]
                res = ap.count_r(Y, Z, 300, 0, np.random.default_rng(2026112520 + P))
                cell = {c: (int(rc.mode(res[c])), float((res[c] == rc.mode(res[c])).mean())) for c in rc.CRIT}
                rho = cancorr(Y, Z)
                lines.append(f"   {sheet:10s} P {P:2d}  T {len(W)}  cap {min(P, 6) - 1}  {sname:10s}: " + "   ".join(f"{c} {cell[c][0]} ({cell[c][1]:.2f})" for c in rc.CRIT)
                             + " | cc " + fmt(rho, 4, 2))
                rows.append({"part": 3, "event": sheet, "P": P, "T": len(W), "cap": min(P, 6) - 1, "scaling": sname,
                             **{f"{c}_mode": cell[c][0] for c in rc.CRIT}, **{f"{c}_share": cell[c][1] for c in rc.CRIT},
                             **{f"cc{j + 1}": rho[j] for j in range(4)}})
    lines += ["",
              "4. How unequal the events are. The 12 series (six futures, six yields), each standardized. Size of an event: the root mean square",
              "   of its 12 standardized changes. Share: the part of the total sum of squares that the largest events carry."]
    for sheet in ["Statements", "Minutes"]:
        d = rc.usmpd(sheet)[rc.FUT6 + rc.UST6].astype(float).dropna()
        dates = pd.to_datetime(rc.usmpd(sheet).loc[d.index, "Date"]).dt.strftime("%Y-%m-%d").values
        Zs = rc.std(d.values)
        ss = (Zs ** 2).sum(1)
        size = np.sqrt((Zs ** 2).mean(1))
        o = np.argsort(-ss)
        bp = np.sqrt((d.values ** 2).mean(1)) * 100.0
        lines.append(f"   {sheet:10s} T {len(d)}: size median {np.median(size):.2f}, 90th percentile {np.percentile(size, 90):.2f}, largest {size.max():.2f} "
                     f"(ratio of the largest to the median {size.max() / np.median(size):.1f}); share of the sum of squares in the largest event {ss[o[0]] / ss.sum():.3f}, "
                     f"in the 5 largest {ss[o[:5]].sum() / ss.sum():.3f}, in the 10 largest {ss[o[:10]].sum() / ss.sum():.3f}, in the 24 largest {ss[o[:24]].sum() / ss.sum():.3f}")
        lines.append(f"      the five largest events: " + ", ".join(f"{dates[i]} ({ss[i] / ss.sum():.3f})" for i in o[:5])
                     + f"; in basis points (root mean square of the 12 raw changes): median {np.median(bp):.2f}, largest {bp.max():.2f}")
        rows.append({"part": 4, "event": sheet, "T": len(d), "size_median": float(np.median(size)), "size_max": float(size.max()),
                     "share_top1": float(ss[o[0]] / ss.sum()), "share_top5": float(ss[o[:5]].sum() / ss.sum()), "share_top10": float(ss[o[:10]].sum() / ss.sum())})
    lines += ["",
              "5. Do neighbouring series share noise? The 16 series of the largest panel of part 2, ordered by market and maturity, statements,",
              "   each event scaled. 'raw': correlation of two series. 'residual': correlation of their residuals after the first j principal",
              "   components of the 16 series are taken out. Neighbours: two series next to each other in the order, inside the same market",
              "   (policy and fed funds futures, Eurodollar futures, Treasury yields). This is a description, not a test: residuals of",
              "   principal components are correlated by construction, and the mean over all pairs shows how much."]
    cols = sorted(v4c.SETS[16], key=v4c.ORDER.index)
    grp = [0 if c.startswith(("MP", "FF")) else 1 if c.startswith("ED") else 2 for c in cols]
    X16 = rc.scaled(rc.panel(u, cols))
    X16 = X16 - X16.mean(0)
    nb = [(i, i + 1) for i in range(15) if grp[i] == grp[i + 1]]
    other = [(i, j) for i in range(16) for j in range(i + 1, 16) if (i, j) not in nb]
    lines.append("   order: " + " ".join(cols) + f"; T = {len(X16)}; {len(nb)} pairs of neighbours, {len(other)} other pairs")
    U, sv, Vt = np.linalg.svd(X16, full_matrices=False)
    for j in [0, 2, 3, 4, 5]:
        R = X16 - (U[:, :j] * sv[:j]) @ Vt[:j] if j else X16
        C = np.corrcoef(R.T)
        a = np.array([C[i, k] for i, k in nb])
        o = np.array([C[i, k] for i, k in other])
        ed = [(i, k) for i, k in nb if grp[i] == 1]
        lines.append(f"   {'raw' if j == 0 else f'residual, {j} components out':28s}: neighbours mean {a.mean():+.2f} (median {np.median(a):+.2f}, smallest {a.min():+.2f}, largest {a.max():+.2f}); "
                     f"Eurodollar neighbours mean {np.mean([C[i, k] for i, k in ed]):+.2f}; other pairs mean {o.mean():+.2f}, mean absolute value {np.abs(o).mean():.2f}")
        rows.append({"part": 5, "components_out": j, "neighbours_mean": float(a.mean()), "neighbours_median": float(np.median(a)),
                     "eurodollar_neighbours_mean": float(np.mean([C[i, k] for i, k in ed])), "other_mean": float(o.mean()), "other_mean_abs": float(np.abs(o).mean())})
        if j == 3:
            lines.append("        the pairs with 3 components out: " + ", ".join(f"{cols[i]}-{cols[k]} {C[i, k]:+.2f}" for i, k in nb))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "rates_additions.csv"), index=False)
    write("rates_additions.txt", lines)




# ------------------------------------------------------------------------------------------------------------------ S
def part_s(n=2000):
    """The FOMC days split into two halves by the size of the policy surprise, in the three versions of the panel, with all
    ratios ER(1) to ER(5). The surprise is the one of code/surprise_split_eigen.py and min_comments_checks.py, part 4: the first
    principal component of the standardized 30-minute changes of MP1, MP2, ED2, ED3 and ED4 on scheduled statement days (USMPD)."""
    n = int(n)
    X, _, dt = panel379()
    V = X.values
    fi, pi = np.flatnonzero(dt.fomc.values), np.flatnonzero(dt.pool.values)
    u = pd.read_excel(os.path.join(paths.FED, "USMPD.xlsx"), sheet_name="Statements")
    u["Date"] = pd.to_datetime(u["Date"]).dt.normalize()
    u = u[u["Unscheduled"] == 0].set_index("Date")
    Zs = u[["MP1", "MP2", "ED2", "ED3", "ED4"]].dropna()
    Zs = (Zs - Zs.mean()) / Zs.std()
    pc = Zs.values @ np.linalg.svd(Zs.values, full_matrices=False)[2][0]
    absS = np.abs(pd.Series(pc, index=Zs.index).reindex(X.index[fi]).values)
    med = np.nanmedian(absS)
    halves = [("small surprises", fi[absS <= med]), ("large surprises", fi[absS > med])]
    lines = ["Check S. The FOMC days split by the size of the policy surprise. Script: code/paper_checks.py s.",
             "379 portfolios, double demeaned, r_ER and r_GR with kmax = 8 and r = 0 allowed. Surprise: absolute value of the first principal",
             "component of the standardized 30-minute changes of MP1, MP2, ED2, ED3, ED4 on scheduled statement days (USMPD). Halves at the median.",
             f"Reference: {n} random sets of no-news days of the same T. P = (1 + number of sets at least as large) / (1 + {n}), one-sided.",
             "pct: share of the random sets below the value of the half, in percent.", ""]
    rows = []
    for v, vname in VERSIONS:
        lines.append(f"Version ({v}): {vname}")
        for hname, idx in halves:
            c = count(transform(V[idx], v))
            rng = np.random.default_rng(2026112530 + len(hname) + 7 * ["i", "ii", "iii"].index(v))
            ref = [count(transform(V[np.sort(rng.choice(pi, size=len(idx), replace=False))], v)) for _ in range(n)]
            er = np.array([q["er"][:5] for q in ref])
            mu = np.array([q["mu"][:6] for q in ref])
            rr = pd.Series([q["r_ER"] for q in ref]).value_counts().sort_index()
            pE = [(1 + int((er[:, j] >= c["er"][j]).sum())) / (1 + n) for j in range(5)]
            mx = np.array([q["er"][:KMAX].max() for q in ref])
            lines.append(f"   {hname}, T {len(idx)}: r_ER {c['r_ER']} r_GR {c['r_GR']} | ER(1)..ER(5) " + fmt(c["er"], 5, 3) + " | mu1..mu6 " + fmt(c["mu"], 6))
            lines.append("        P of ER(1)..ER(5) against the random sets: " + " ".join(f"{q:.4f}" for q in pE)
                         + f" | random ER(1) median {np.median(er[:, 0]):.3f}, 95th {np.percentile(er[:, 0], 95):.3f}; random ER(4) median {np.median(er[:, 3]):.3f}, 95th {np.percentile(er[:, 3], 95):.3f}")
            lines.append("        pct of mu1..mu4: " + " ".join(f"{100 * np.mean(mu[:, j] <= c['mu'][j]):.1f}" for j in range(4))
                         + " | r_ER in the random sets (number of sets): " + " ".join(f"{k}:{int(x)}" for k, x in rr.items()))
            rows.append({"version": v, "half": hname, "T": len(idx), "r_ER": c["r_ER"], "r_GR": c["r_GR"], **{f"ER{j + 1}": c["er"][j] for j in range(5)},
                         **{f"mu{j + 1}": c["mu"][j] for j in range(6)}, **{f"P_ER{j + 1}": pE[j] for j in range(5)},
                         "sets_with_same_r_ER": int(rr.get(c["r_ER"], 0)), "sets": n})
        lines.append("")
    # What is the fourth component of the large-surprise half (version iii)? Compare with the no-news days.
    cols = list(X.columns)
    sgn = np.sign(np.corrcoef(pc, u.loc[Zs.index, "UST2Y"].astype(float))[0, 1])
    sur = pd.Series(pc * sgn, index=Zs.index).reindex(X.index).values           # signed, moves with the two-year yield
    y2 = u["UST2Y"].astype(float).reindex(X.index).values
    Zp = double_demean(transform(V[pi], "iii"))
    Lp = np.linalg.svd(Zp, full_matrices=False)[2][:5]                           # first five loading vectors of the no-news days
    lines += ["Version (iii): what the components of each half are. cos: cosine between the loading vector of component j of the half and",
              "the loading vector of component j of the no-news days; span: length of its projection on the first five no-news loading vectors.",
              "corr: correlation of the component's score with the signed surprise (sign: moves with the two-year yield) and with the",
              "30-minute change of the two-year yield (USMPD)."]
    for hname, idx in halves:
        Zh = double_demean(transform(V[idx], "iii"))
        Uh, sh, Vh = np.linalg.svd(Zh, full_matrices=False)
        for j in range(5):
            sc = Uh[:, j] * sh[j]
            o = np.argsort(-np.abs(Vh[j]))[:6]
            lines.append(f"   {hname}, component {j + 1}: cos {abs(Vh[j] @ Lp[j]):.2f}, span {np.linalg.norm(Lp @ Vh[j]):.2f}; corr with the surprise {np.corrcoef(sc, sur[idx])[0, 1]:+.2f}, "
                         f"with the two-year yield {np.corrcoef(sc, y2[idx])[0, 1]:+.2f}; largest loadings: " + ", ".join(f"{cols[i]} {Vh[j][i]:+.2f}" for i in o))
    for j in range(5):
        o = np.argsort(-np.abs(Lp[j]))[:6]
        lines.append(f"   no-news days, component {j + 1}: largest loadings: " + ", ".join(f"{cols[i]} {Lp[j][i]:+.2f}" for i in o))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "surprise_split.csv"), index=False)
    write("surprise_split.txt", lines)



if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)
    os.makedirs(OUT, exist_ok=True)
    parts = {"a": part_a, "aref": part_aref, "b": part_b, "ccache": part_ccache, "c": part_c, "d": part_d, "m": part_m,
             "f": part_f, "f2": part_f2, "f3": part_f3, "f4": part_f4, "g": part_g, "s": part_s}
    parts[args[0]](*args[1:])
