"""Checks for the update of 23 Nov 2026 (proposal_v4). Nothing here changes an earlier results folder.

Parts (run from inside code/):
  python3 v4_checks.py examples   the two example days (18 Sep 2013, 18 Sep 2007): USMPD changes and TAQ ETF returns
  python3 v4_checks.py bound      the count of Ahn and Perez (2010) inside one rate panel, for N = 6 to 16
  python3 v4_checks.py boundsim   the simulation behind the figure of the bound (true number 2, two kinds of errors)
  python3 v4_checks.py power      Entity Neutering: power of the paired comparison, and the chance level of the date check

Output: results/v4_2026-11-23/example_days.txt and .csv, bound_by_N.txt and .csv, bound_sim.txt and .csv, neutering_power.txt.
Notation: r is the number of factors. L is the number used in a test. k is not used.
"""
import os
import sys

import numpy as np
import pandas as pd

import paths
import review_checks as rc

OUT = os.path.join(paths.RESULTS, "v4_2026-11-23")
TAQ = os.path.join(paths.ROOT, "data_wrds", "taq")
DAYS = {"2013-09-18": ("2013-01-01", "2019-12-31"), "2007-09-18": ("2005-01-01", "2008-12-31")}
RATES = ["MP1", "ED4", "ED8", "UST2Y", "UST5Y", "UST10Y", "UST30Y"]
ETFS = ["SPY", "KRE", "XLU", "VNQ", "IEF", "TLT"]


def save(name, lines):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


# ---------------------------------------------------------------- examples
def part_examples():
    u = pd.read_excel(os.path.join(paths.FED, "USMPD.xlsx"), "Statements")
    u["Date"] = pd.to_datetime(u["Date"]).dt.strftime("%Y-%m-%d")
    w = pd.read_csv(os.path.join(TAQ, "windows_all.csv.gz"), usecols=["date", "set", "id", "w30", "kind"], low_memory=False)
    e = w[w["kind"] == "etf"].copy()
    e["id"] = e["id"].str[2:]
    P = e.pivot_table(index=["date", "set"], columns="id", values="w30").reset_index()
    ctrl = P[P["set"] == "control"].set_index("date").drop(columns="set")
    stmt = P[P["set"] == "statement"].set_index("date").drop(columns="set")
    tg = pd.read_csv(os.path.join(TAQ, "targets.csv"))
    lines = ["The two example days of the update of 23 Nov 2026. Script: code/v4_checks.py examples.",
             "Rates: data_public/fed/USMPD.xlsx, sheet Statements, change in the 30-minute window (10 minutes before to 20 after), in basis points.",
             "ETFs: data_wrds/taq/windows_all.csv.gz, column w30 (the same window), log return in percent. Control days: the same clock",
             "time one week before and one week after (targets.csv, column pair). sd: standard deviation of w30 over the control days of the period.", ""]
    rows = []
    for d, (lo, hi) in DAYS.items():
        r = u[u["Date"] == d].iloc[0]
        lines.append(f"{d}  release {str(r['date_time'])[11:16]}  SEP {int(r['SEP'])}  unscheduled {int(r['Unscheduled'])}")
        lines.append("   rates (bp):  " + "   ".join(f"{c} {100 * float(r[c]):+.2f}" for c in RATES)
                     + f"   | also MP2 {100 * float(r['MP2']):+.2f}, ED2 {100 * float(r['ED2']):+.2f}, SP500 {float(r['SP500']):+.2f} percent")
        rows += [{"day": d, "kind": "rate", "name": c, "value": 100 * float(r[c])} for c in RATES]
        twelve = sorted(((abs(100 * float(r[c])), c) for c in rc.FUT6 + rc.UST6), reverse=True)
        lines.append("   the 12 series of the two-market count (FUT6 and UST6), largest absolute changes: "
                     + ", ".join(f"{c} {100 * float(r[c]):+.2f}" for _, c in twelve[:5]))
        pair = sorted(tg[(tg["set"] == "control") & (tg["pair"] == d)]["date"])
        cp = ctrl[(ctrl.index >= lo) & (ctrl.index <= hi)]
        lines.append(f"   control days: {pair[0]} and {pair[1]}. sd over the control days of {lo[:4]} to {hi[:4]}.")
        lines.append("   ETF     event   before    after   sd     n   event/sd   event minus SPY")
        for s in ETFS:
            ev, b, a = stmt.loc[d, s], ctrl.loc[pair[0], s], ctrl.loc[pair[1], s]
            sd, n = cp[s].std(), int(cp[s].notna().sum())
            lines.append(f"   {s:5s} {ev:+7.2f}  {b:+7.2f}  {a:+7.2f}  {sd:5.2f} {n:4d}   {ev / sd:7.1f}   {ev - stmt.loc[d, 'SPY']:+7.2f}")
            rows.append({"day": d, "kind": "etf", "name": s, "value": ev, "ctrl_before": b, "ctrl_after": a, "sd_ctrl": sd, "n_ctrl": n})
        top = stmt.loc[d].dropna().sort_values()
        lines.append("   largest ETF moves: " + ", ".join(f"{k} {v:+.2f}" for k, v in list(top.iloc[::-1].head(6).items()))
                     + " | lowest: " + ", ".join(f"{k} {v:+.2f}" for k, v in list(top.head(4).items())))
        lines.append("")
    lines.append("Is the XLU price stale on the 2007 control days (w30 is exactly 0.00 on both)? Minute bars, 14:05 to 14:35:")
    for d in ["20070911", "20070925", "20070918"]:
        b = pd.read_csv(os.path.join(TAQ, "bars", f"bars_{d}.csv.gz"))
        x = b[(b["sym_root"] == "XLU") & (b["sym_suffix"].isna())].set_index("mod")
        lines.append(f"   {d}: {int(x.loc[845:874, 'n'].sum())} trades; last price before 14:05 {x.loc[:844, 'p_last'].iloc[-1]:.2f}, before 14:35 "
                     f"{x.loc[:874, 'p_last'].iloc[-1]:.2f}; lowest and highest minute price in the window {x.loc[845:874, 'p_last'].min():.2f}, {x.loc[845:874, 'p_last'].max():.2f}")
    lines.append("   So the price is not stale. It moved inside the window and ended where it started, to the cent.")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "example_days.csv"), index=False)
    save("example_days.txt", lines)


# ---------------------------------------------------------------- bound
SETS = {6: ["MP1", "MP2", "ED2", "ED4", "UST2Y", "UST10Y"], 8: rc.S8, 10: rc.C10, 12: rc.R12,
        14: rc.R12 + ["ED1", "ED5"], 16: rc.R12 + ["ED1", "ED5", "FF2", "ED7"]}


def part_bound():
    u = rc.usmpd("Statements")
    lines = ["The count of Ahn and Perez (2010) inside one rate panel, against N. Script: code/v4_checks.py bound.",
             "USMPD, scheduled statements, each event scaled. 500 random splits into two groups of N/2 series.",
             "The criteria can reach at most N/2 - 1. Each cell: the most frequent estimate over the splits (its share); mean.",
             "N = 8, 10, 12 are the panels S8, C10, R12 of results/review_2026-11-19/review_checks_B.txt (other random splits here).", ""]
    rows = []
    for N, cols in SETS.items():
        X = rc.panel(u, cols)
        rng = np.random.default_rng(20261123 + N)
        res, _ = rc.count_perms(rc.scaled(X), rc.rand_perms(N, 500, rng))
        cell = {}
        for c in rc.CRIT:
            v = res[c]
            cell[c] = (int(rc.mode(v)), float((v == rc.mode(v)).mean()), float(np.nanmean(v)))
        lines.append(f"N {N:2d}  T {len(X)}  bound {N // 2 - 1}:  " + "   ".join(f"{c} {cell[c][0]} ({cell[c][1]:.2f}); {cell[c][2]:.2f}" for c in rc.CRIT)
                     + f"   | {' '.join(cols)}")
        rows.append({"N": N, "T": len(X), "bound": N // 2 - 1, **{f"{c}_mode": cell[c][0] for c in rc.CRIT},
                     **{f"{c}_share": cell[c][1] for c in rc.CRIT}, **{f"{c}_mean": cell[c][2] for c in rc.CRIT}})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "bound_by_N.csv"), index=False)
    save("bound_by_N.txt", lines)


# ---------------------------------------------------------------- boundsim
ORDER = ["MP1", "MP2", "FF2", "FF4", "ED1", "ED2", "ED3", "ED4", "ED5", "ED6", "ED7", "ED8",
         "UST2Y", "UST5Y", "UST10Y", "UST30Y"]


def part_boundsim(n_panel=100):
    """The simulation of review_checks.py part A (true number 2, T = 260), for every N of part_bound."""
    u = rc.usmpd("Statements")
    lines = ["Simulation for the figure of the bound. Script: code/v4_checks.py boundsim. The model of review_checks.py, part A:",
             "fitted to the scaled statement panel with the N series, loadings from its first 2 principal components (true number 2),",
             "error variances as fitted, event sizes drawn from the data, each event scaled, T = 260.",
             "independent: errors uncorrelated across series. neighbours: correlation 0.6 between neighbours, 0.6^d at distance d,",
             "with the series ordered by market and maturity. Each panel: the most frequent estimate over 30 random splits.",
             f"{n_panel} panels in each cell. Cells: mean estimate (share of panels with the estimate 2).", ""]
    rows = []
    for N, cols in SETS.items():
        cols = sorted(cols, key=ORDER.index)
        X = rc.panel(u, cols)
        s = np.sqrt((rc.std(X) ** 2).mean(1))
        C = np.cov(rc.scaled(X).T)
        val, vec = np.linalg.eigh(C)
        val, vec = val[::-1], vec[:, ::-1]
        Lam = vec[:, :2] * np.sqrt(val[:2])
        psi = np.clip(np.diag(C - Lam @ Lam.T), 1e-4, None)
        for errors in ["independent", "neighbours"]:
            rng = np.random.default_rng(2026112310 + N + (1000 if errors == "neighbours" else 0))
            R = 0.6 ** np.abs(np.subtract.outer(np.arange(N), np.arange(N)))
            A = np.linalg.cholesky(R if errors == "neighbours" else np.eye(N))
            est = {c: [] for c in rc.CRIT}
            for _ in range(n_panel):
                e = (rng.standard_normal((260, N)) @ A.T) * np.sqrt(psi)
                x = rng.choice(s, 260)[:, None] * (rng.standard_normal((260, 2)) @ Lam.T + e)
                res = rc.ap.count_m(rc.scaled(x), 30, 0, rng)
                for c in rc.CRIT:
                    est[c].append(rc.mode(res[c]))
            lines.append(f"N {N:2d}  bound {N // 2 - 1}  errors {errors:11s}:  " +
                         "   ".join(f"{c} {np.mean(est[c]):.2f} ({np.mean(np.array(est[c]) == 2):.2f})" for c in rc.CRIT))
            rows.append({"N": N, "errors": errors, **{f"{c}_mean": float(np.mean(est[c])) for c in rc.CRIT},
                         **{f"{c}_right": float(np.mean(np.array(est[c]) == 2)) for c in rc.CRIT}})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "bound_sim.csv"), index=False)
    save("bound_sim.txt", lines)


# ---------------------------------------------------------------- power
def williams(r12, r13, r23, n):
    """Test of corr(y, a) = corr(y, b) when a and b are correlated (Williams 1959, as in Steiger 1980). Returns t (n - 3 df)."""
    det = 1 - r12 ** 2 - r13 ** 2 - r23 ** 2 + 2 * r12 * r13 * r23
    rbar = (r12 + r13) / 2
    return (r12 - r13) * np.sqrt((n - 1) * (1 + r23) / (2 * det * (n - 1) / (n - 3) + rbar ** 2 * (1 - r23) ** 3))


def part_power(n_sim=4000):
    from scipy import stats
    rng = np.random.default_rng(2026112301)
    lines = ["Entity Neutering: power of the paired comparison. Script: code/v4_checks.py power. A simulation, no data and no model.",
             "y = a rate move. a = the rating from the version with memory (raw text, or neutered text plus the date).",
             "b = the rating from the neutered text. corr(y, b) = 0.30. corr(a, b) is high because both rate the same statement.",
             "Test: corr(y, a) > corr(y, b), one-sided, 5 percent, the t test of Williams for two correlations that share y.",
             f"{n_sim} simulated samples in each cell. Cells: share of samples in which the test rejects.", ""]
    for rab in [0.8, 0.6]:
        lines.append(f"corr(a, b) = {rab}")
        lines.append("   n     corr(y, a) = 0.30 (size)   0.35     0.40     0.45     0.50")
        for n in [236, 122, 19]:
            out = []
            for rya in [0.30, 0.35, 0.40, 0.45, 0.50]:
                C = np.array([[1, rya, 0.30], [rya, 1, rab], [0.30, rab, 1]])
                Lc = np.linalg.cholesky(C)
                rej = 0
                for _ in range(n_sim):
                    Z = rng.standard_normal((n, 3)) @ Lc.T
                    R = np.corrcoef(Z.T)
                    t = williams(R[0, 1], R[0, 2], R[1, 2], n)
                    rej += t > stats.t.ppf(0.95, n - 3)
                out.append(rej / n_sim)
            lines.append(f"   {n:3d}   " + "   ".join(f"{x:6.2f}" for x in out))
        lines.append("")
    lines += ["n = 236: all statements with text. n = 19: the statements after 30 May 2024 (a knowledge cutoff of that date).",
              "n = 122: one half of the sample, for example one period.", ""]
    # the date check: how often is a guess right by chance?
    f = os.path.join(paths.ROOT, "data_public", "fomc_statements", "urls.csv")
    if os.path.exists(f):
        d = pd.to_datetime(pd.read_csv(f)["date"]).sort_values().reset_index(drop=True)
        yr = d.dt.year
        per_year = yr.map(yr.value_counts())
        gap = d.diff().dt.days.dropna()
        within = np.array([((d - x).abs().dt.days <= 21).sum() for x in d])
        lines += [f"The date check. Statements with a link: {len(d)}, {d.iloc[0].date()} to {d.iloc[-1].date()}.",
                  f"   days between two statements: median {gap.median():.0f}, 5th percentile {gap.quantile(0.05):.0f}",
                  f"   statements within 21 days of a statement (itself included): mean {within.mean():.2f}",
                  f"   a guess drawn at random from all statement dates is within 21 days with probability {np.mean(within / len(d)):.4f}",
                  f"   a guess drawn at random from the statements of the true year: {np.mean(1 / per_year):.3f} (mean of 1 / statements in that year)",
                  f"   statements after 2024-05-30: {(d > '2024-05-30').sum()}; after 2025-06-30: {(d > '2025-06-30').sum()}"]
    save("neutering_power.txt", lines)


if __name__ == "__main__":
    {"examples": part_examples, "bound": part_bound, "boundsim": part_boundsim, "power": part_power}[sys.argv[1]]()
