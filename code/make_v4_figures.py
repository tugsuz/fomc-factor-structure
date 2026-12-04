"""Figures for the update to Prof. Ahn, version of 23 Nov 2026 (proposal_v4).

Every number in the figures is read from a results file or computed from the data here. Nothing is typed in by hand.
The script writes only into proposal_v4/figures/. It does not change proposal_v3/ or any results folder.

Figure 1 (fig1_daily): daily portfolios, Ahn and Horenstein (2013). The same content as in proposal_v3.
  (a) ER(1) over random sets of T no-news days. Source: results/min_comments_2026-10-30/part1_T.csv (version c).
  (b) Eigenvalues on FOMC days against the 200 saved random sets of 260 no-news days
      (data_public/placebo_draws.csv, family pool_T260), computed here.
Figure 2 (fig2_windows): stocks and ETFs in the 30-minute window. Mean share of a statement day's cross-section along
  the common first direction, by year, with the count of ER and GR by period.
  Source: results/taq_audit_2026-11-10/time_profile.txt, parts 1 and 2.
Figure 3 (fig3_example_days): the two example days, 18 Sep 2013 and 18 Sep 2007.
  (a) Changes of rates in the 30-minute window (USMPD). (b) ETF returns in the same window and on the control days (TAQ).
  Source: results/v4_2026-11-23/example_days.csv, made by v4_checks.py examples.
Figure 4 (fig4_rates_count): the GMM count of Ahn and Perez (2010).
  (a) Inside one rate panel: the estimate by BIC2 against N, with the bound N/2 - 1, and a simulation with 2 factors.
      Source: results/v4_2026-11-23/bound_by_N.csv and bound_sim.csv, made by v4_checks.py bound and boundsim.
  (b) Canonical correlations between six futures and six Treasury yields, statements and minutes.
      Source: results/review_2026-11-19/review_checks_K.txt, parts 1 and 3.

Fonts: TeX Gyre Termes, the same Times face as the text of the update (tgtermes in LaTeX).
Notation: r is the number of factors. k is not used.
Usage, from inside code/:  python3 make_v4_figures.py        (all four)
                                      python3 make_v4_figures.py 3 4    (only the named ones)
"""
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import paths

OUT = os.path.join(paths.ROOT, "proposal_v4", "figures")
REV = os.path.join(paths.RESULTS, "review_2026-11-19")
V4 = os.path.join(paths.RESULTS, "v4_2026-11-23")
BLUE, GRAY, BAND, INK, INK2, RED = "#1f5fa8", "#8a8985", "#e6e5e1", "#0b0b0b", "#52514e", "#b3452c"
have = {f.name for f in fm.fontManager.ttflist}
SERIF = [f for f in ["TeX Gyre Termes", "Nimbus Roman", "Times New Roman", "STIXGeneral", "DejaVu Serif"] if f in have]
SMALL = 9
plt.rcParams.update({
    "font.family": "serif", "font.serif": SERIF, "mathtext.fontset": "stix", "font.size": 10, "axes.titlesize": 10.5,
    "axes.labelsize": 10, "xtick.labelsize": SMALL, "ytick.labelsize": SMALL, "legend.fontsize": SMALL,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "legend.frameon": False, "savefig.dpi": 300, "hatch.linewidth": 0.5,
})
LEG = dict(handlelength=1.7, borderaxespad=0.2, labelspacing=0.35)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", name)


def day_scale(Z):
    Zc = Z - Z.mean(axis=1, keepdims=True)
    return Zc / Zc.std(axis=1, ddof=1, keepdims=True)


def figure_1():
    from day_types import day_types, pool_id
    from factor_count import ahn_horenstein
    from load_data import portfolio_panel

    p1 = pd.read_csv(os.path.join(paths.RESULTS, "min_comments_2026-10-30", "part1_T.csv"))
    c = p1[(p1.version == "c") & (p1.draws > 1)].sort_values("T")
    full = p1[(p1.version == "c") & (p1.draws == 1)].iloc[0]
    fomc = p1[(p1.version == "c") & (p1.draws == 0)].iloc[0]
    X, _ = portfolio_panel(paths.FRENCH, start="1994-01-01")
    X = X.loc[:, X.notna().all()]
    dt = day_types(X.index)
    meta = json.load(open(os.path.join(paths.DATA, "placebo_draws_meta.json")))
    assert meta["pool_id"] == pool_id(dt), "the saved draws were made for another pool"
    draws = pd.read_csv(os.path.join(paths.DATA, "placebo_draws.csv"), parse_dates=["date"])
    draws = draws[draws.family == "pool_T260"]
    Xv, RMAX = X.values, 8      # the largest number of factors that is tried (kmax is a name inside factor_count.py)
    mu_f = ahn_horenstein(day_scale(Xv[dt.fomc.values]), kmax=RMAX)["eigenvalues"][:RMAX]
    mus = np.array([ahn_horenstein(day_scale(Xv[np.sort(X.index.get_indexer(g.date))]), kmax=RMAX)["eigenvalues"][:RMAX]
                    for _, g in draws.groupby("draw")])

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.15))
    ax = axes[0]
    ax.fill_between(c["T"], c.ER1_p5, c.ER1_p95, color=BAND, lw=0, label="5th to 95th percentile")
    ax.plot(c["T"], c.ER1_median, color=GRAY, lw=1.2, marker="o", ms=3, label="median of random sets")
    ax.plot([full["T"]], [full.ER1_median], marker="s", ms=5, color=INK, ls="none")
    ax.plot([fomc["T"]], [fomc.ER1_median], marker="o", ms=6, color=BLUE, ls="none")
    ax.annotate("260 FOMC days", (fomc["T"], fomc.ER1_median), xytext=(8, -3), textcoords="offset points", fontsize=SMALL, color=BLUE)
    ax.annotate("all 5,813\nno-news days", (full["T"], full.ER1_median), xytext=(-4, 8), textcoords="offset points", fontsize=SMALL, ha="right")
    ax.set_xscale("log")
    ax.set_xticks([130, 260, 1040, 5813])
    ax.set_xticklabels(["130", "260", "1,040", "5,813"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("$T$, number of days in the panel")
    ax.set_ylabel("ER(1)")
    ax.set_ylim(1.2, 2.45)
    ax.set_title("(a) ER(1) and the length of the panel", loc="left")
    ax = axes[1]
    j = np.arange(1, RMAX + 1)
    ax.fill_between(j, np.percentile(mus, 5, axis=0), np.percentile(mus, 95, axis=0), color=BAND, lw=0, label="5th to 95th percentile")
    ax.plot(j, np.median(mus, axis=0), color=GRAY, lw=1.2, marker="o", ms=3, label="median of random sets")
    ax.plot(j, mu_f, color=BLUE, lw=1.4, marker="o", ms=4, label="FOMC days")
    ax.set_xlabel("$j$")
    ax.set_ylabel(r"eigenvalue $\mu_j$")
    ax.set_xticks(j)
    ax.legend(loc="upper right", **LEG)
    ax.set_title("(b) Eigenvalues, $T = 260$", loc="left")
    fig.tight_layout(w_pad=1.8)
    save(fig, "fig1_daily")
    pd.DataFrame({"j": j, "fomc": mu_f, "random_p5": np.percentile(mus, 5, axis=0), "random_median": np.median(mus, axis=0),
                  "random_p95": np.percentile(mus, 95, axis=0)}).to_csv(os.path.join(OUT, "fig1b_data.csv"), index=False)


def figure_2():
    txt = open(os.path.join(paths.RESULTS, "taq_audit_2026-11-10", "time_profile.txt")).read()
    part1, part2 = txt.split("By period")[0], txt.split("2. Counts in panels")[1].split("3. Loadings")[0]
    rows = re.findall(r"^\s+(20\d\d): ([\d.]+) \|", part1, flags=re.M)
    years = np.array([int(a) for a, _ in rows])
    share = np.array([float(b) for _, b in rows])
    ctrl = float(re.search(r"control days have a mean of about ([\d.]+)", part1).group(1))
    counts = {}
    for a, b in [(2005, 2012), (2013, 2019), (2020, 2025)]:
        m = re.search(rf"{a} to {b}: N = \d+, control days \d+\n\s+all statement days \(T = \d+\): r_ER (\d) r_GR (\d)", part2)
        counts[(a, b)] = (int(m.group(1)), int(m.group(2)))
    fig, ax = plt.subplots(figsize=(6.5, 1.65))
    ax.axvspan(2012.5, 2019.5, color=BAND, lw=0)
    ax.bar(years, share, width=0.66, color=BLUE, label="statement days, mean of the year")
    ax.axhline(ctrl, color=RED, lw=1.0, ls="--", label=f"control days, about {ctrl:.2f}")
    for (a, b), (r_er, r_gr) in counts.items():
        assert r_er == r_gr
        ax.text((a + b) / 2, 0.585, f"ER and GR: $r = {r_er}$", ha="center", va="top", fontsize=SMALL, color=INK2)
    ax.set_xticks(np.arange(2005, 2026, 2))
    ax.set_xlim(2004.3, 2025.7)
    ax.set_ylim(0, 0.6)
    ax.set_ylabel("share along one direction")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], loc="upper left", bbox_to_anchor=(0.0, 0.86), **LEG)
    fig.tight_layout()
    save(fig, "fig2_windows")
    pd.DataFrame({"year": years, "share_statement_days": share, "control_level": ctrl}).to_csv(os.path.join(OUT, "fig2_data.csv"), index=False)


def figure_3():
    d = pd.read_csv(os.path.join(V4, "example_days.csv"))
    days = [("2013-09-18", "18 Sep 2013 (no taper)", BLUE, "o", "-"), ("2007-09-18", "18 Sep 2007 (cut of 50 bp)", RED, "s", "--")]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.35), gridspec_kw={"width_ratios": [1, 1.3]})
    ax = axes[0]
    names = ["MP1", "ED4", "ED8", "UST2Y", "UST5Y", "UST10Y", "UST30Y"]
    xs = np.array([0, 1, 2, 3.5, 4.5, 5.5, 6.5])
    ax.axhline(0, color=INK2, lw=0.6)
    for day, lab, col, mk, ls in days:
        v = d[(d.day == day) & (d.kind == "rate")].set_index("name")["value"].reindex(names).values
        ax.plot(xs[:3], v[:3], color=col, lw=1.3, ls=ls, marker=mk, ms=4.5, label=lab)
        ax.plot(xs[3:], v[3:], color=col, lw=1.3, ls=ls, marker=mk, ms=4.5)
    ax.set_xticks(xs)
    ax.set_xticklabels(["MP1", "ED4", "ED8", "2y", "5y", "10y", "30y"])
    ax.text(1, -0.155, "futures", ha="center", va="top", transform=ax.get_xaxis_transform(), fontsize=SMALL, color=INK2)
    ax.text(5, -0.155, "Treasury yields", ha="center", va="top", transform=ax.get_xaxis_transform(), fontsize=SMALL, color=INK2)
    ax.set_ylim(-25, 9)
    ax.set_ylabel("change, basis points")
    ax.legend(loc="lower right", **LEG)
    ax.set_title("(a) Rates in the 30-minute window", loc="left")
    ax = axes[1]
    etfs = ["SPY", "KRE", "XLU", "VNQ", "IEF", "TLT"]
    x = np.arange(len(etfs))
    ax.axhline(0, color=INK2, lw=0.6)
    for i, (day, lab, col, mk, ls) in enumerate(days):
        e = d[(d.day == day) & (d.kind == "etf")].set_index("name").reindex(etfs)
        off = -0.2 if i == 0 else 0.2
        ax.bar(x + off, e["value"], width=0.36, color=col if i == 0 else "white", edgecolor=col, lw=0.8,
               hatch=None if i == 0 else "////", label=lab.split(" (")[0])
        for c2, dx in [("ctrl_before", -0.07), ("ctrl_after", 0.07)]:
            ax.plot(x + off + dx, e[c2], ls="none", marker="o", ms=3.2, mfc="white", mec=INK, mew=0.7,
                    label="control days" if (i == 0 and c2 == "ctrl_before") else None, zorder=3)
    ax.set_xticks(x)
    names = {"SPY": "market", "KRE": "banks", "XLU": "utilities", "VNQ": "real estate", "IEF": "7-10y", "TLT": "20y+"}
    ax.set_xticklabels([f"{e}\n{names[e]}" for e in etfs], fontsize=SMALL - 1, linespacing=1.15)
    ax.set_ylim(-1.0, 3.2)
    ax.set_ylabel("return, percent")
    h, l = ax.get_legend_handles_labels()
    o = [l.index("18 Sep 2013"), l.index("18 Sep 2007"), l.index("control days")]
    ax.legend([h[i] for i in o], [l[i] for i in o], loc="upper right", **LEG)
    ax.set_title("(b) ETFs in the same window", loc="left")
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig3_example_days")
    d.to_csv(os.path.join(OUT, "fig3_data.csv"), index=False)


def figure_4():
    b = pd.read_csv(os.path.join(V4, "bound_by_N.csv"))
    s = pd.read_csv(os.path.join(V4, "bound_sim.csv"))
    ktxt = open(os.path.join(REV, "review_checks_K.txt")).read()
    cc = {}
    for name in ["Statements", "Minutes"]:
        m = re.search(rf"^\s+{name}\s+T\s+(\d+):\s+([\d. ]+)$", ktxt, flags=re.M)
        cc[name] = (int(m.group(1)), np.array([float(v) for v in m.group(2).split()]))
    pv = {int(a): float(p) for a, p in re.findall(r"canonical correlation (\d): statements .*? P ([\d.]+)", ktxt)}

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.35))
    ax = axes[0]
    N = b["N"].values
    ax.plot(N, N / 2 - 1, color=GRAY, lw=1.2, label="bound, $N/2 - 1$", zorder=1)
    si, sn = s[s.errors == "independent"], s[s.errors == "neighbours"]
    ax.plot(sn["N"], sn["bic2_mean"], ls="none", marker="^", ms=7.5, mfc="none", mec=RED, mew=1.0,
            label="simulation, correlated", zorder=2)
    ax.plot(si["N"], si["bic2_mean"], ls="none", marker="s", ms=5, mfc="none", mec=INK2, mew=0.9,
            label="simulation, independent", zorder=2)
    ax.plot(N, b["bic2_mode"], ls="none", marker="o", ms=4.2, color=BLUE, label="data, BIC2", zorder=3)
    ax.set_xticks(N)
    ax.set_xlim(5.2, 16.8)
    ax.set_ylim(0, 10.4)
    ax.set_yticks(range(0, 9, 2))
    ax.set_xlabel("$N$, number of rate series in the panel")
    ax.set_ylabel("estimated number of factors")
    h, l = ax.get_legend_handles_labels()
    order = [3, 0, 1, 2]
    ax.legend([h[i] for i in order], [l[i] for i in order], loc="upper left", **LEG)
    ax.set_title("(a) Inside one panel", loc="left")
    ax = axes[1]
    x = np.arange(1, 7)
    for name, col, mk, ls in [("Statements", BLUE, "o", "-"), ("Minutes", RED, "s", "--")]:
        T, v = cc[name]
        ax.plot(x, v, color=col, lw=1.3, ls=ls, marker=mk, ms=4.5, label=f"{name.lower()} ($T = {T}$)")
    for i in (2, 3):
        hi, lo = cc["Statements"][1][i - 1], cc["Minutes"][1][i - 1]
        ax.plot([i, i], [lo, hi], color=GRAY, lw=0.8, ls=":", zorder=1)
        ax.annotate(f"$P = {pv[i]:.3f}$", (i, lo), xytext=(-5, -4), textcoords="offset points", ha="right", va="top", fontsize=SMALL, color=INK2)
    ax.set_xticks(x)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("canonical correlation, largest first")
    ax.set_ylabel("correlation")
    ax.legend(loc="upper right", **LEG)
    ax.set_title("(b) Two markets", loc="left")
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig4_rates_count")
    b.merge(s.pivot(index="N", columns="errors", values="bic2_mean").add_prefix("sim_bic2_").reset_index(), on="N").to_csv(
        os.path.join(OUT, "fig4a_data.csv"), index=False)
    pd.DataFrame({n.lower(): v for n, (_, v) in cc.items()}, index=x).assign(P=[pv.get(i, np.nan) for i in x]).to_csv(os.path.join(OUT, "fig4b_data.csv"))


if __name__ == "__main__":
    which = sys.argv[1:] or ["2", "3", "4", "1"]
    for w in which:
        {"1": figure_1, "2": figure_2, "3": figure_3, "4": figure_4}[w]()
