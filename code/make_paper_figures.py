"""Figures of the term paper (paper_v1). Run from inside code/:

    python3 make_paper_figures.py          all figures
    python3 make_paper_figures.py 1 3      only the named ones

Every number in the figures is read from a results file. Nothing is typed in by hand. The script writes only into
paper_v1/figures/.

Figure 1 (fig1_eigenvalues): the eigenvalues of the 260 FOMC days, with and without 27 January 2021, next to random sets
  of no-news days of the same length. (a) raw returns, (b) each day scaled. Log scale.
  Source: results/paper_checks_2026-11-25/fomc_eigenvalues.csv and daily_random_sets.csv.gz (paper_checks.py b and aref).
Figure 2 (fig2_windows): stocks and ETFs in the 30-minute window, share along the common first direction by year.
  Source: results/taq_audit_2026-11-10/time_profile.txt. The drawing code is figure_2 of make_v4_figures.py.
Figure 3 (fig3_example_days): the two example days. Source: results/v4_2026-11-23/example_days.csv (figure_3 of make_v4_figures.py).
Figure 4 (fig4_one_panel): the count inside one panel of rate series against N. (a) The GMM count of Ahn and Perez (2010)
  by BIC2, with and without event scaling, the largest value it can reach, and a simulation with two factors. (b) The
  rank test of Cragg and Donald (1997) in the form of the rates literature, on four panels.
  Source: results/paper_checks_2026-11-25/rates_additions.csv (part 2; the scaled values repeat results/v4_2026-11-23/bound_by_N.csv),
  results/v4_2026-11-23/bound_sim.csv, results/paper_checks_2026-11-25/cragg_donald_one_panel.csv.
Figure 5 (fig5_two_markets): canonical correlations between six futures and six Treasury yields, statements and minutes,
  (a) each event scaled, (b) not scaled, with the P values of the gap.
  Source: results/review_2026-11-19/review_checks_K.txt (scaled), results/paper_checks_2026-11-25/cragg_donald_two_markets.txt
  (the six correlations without scaling) and results/next_step_2026-11-22/next_step_part6.txt (their P values).

Fonts: TeX Gyre Termes, the Times face of the text. Notation: r is the number of factors; mu_j the j-th eigenvalue.
"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import paths
import make_v4_figures as v4          # style (fonts, colours) and the three figures that are reused

OUT = os.path.join(paths.ROOT, "paper_v1", "figures")
PC = os.path.join(paths.RESULTS, "paper_checks_2026-11-25")
BLUE, GRAY, BAND, INK, INK2, RED = v4.BLUE, v4.GRAY, v4.BAND, v4.INK, v4.INK2, v4.RED
LEG = v4.LEG


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", name)


def figure_1():
    ev = pd.read_csv(os.path.join(PC, "fomc_eigenvalues.csv"))
    ref = pd.read_csv(os.path.join(PC, "daily_random_sets.csv.gz"))
    J = 12
    cols = [f"mu{j}" for j in range(1, J + 1)]
    x = np.arange(1, J + 1)
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.75), sharey=True)
    out = []
    for ax, v, title in zip(axes, ["i", "iii"], ["(a) Raw returns", "(b) Each day scaled"]):
        r = ref[(ref["version"] == v) & (ref["T"] == 260)][cols].values
        lo, med, hi = np.percentile(r, 5, axis=0), np.median(r, axis=0), np.percentile(r, 95, axis=0)
        ax.fill_between(x, lo, hi, color=BAND, lw=0, label="random sets of 260 days without\nnews, 5th to 95th percentile")
        ax.plot(x, med, color=GRAY, lw=0.8)
        w = ev[(ev["version"] == v) & (ev["set"] == "with the day")][cols].values[0]
        wo = ev[(ev["version"] == v) & (ev["set"] == "without the day")][cols].values[0]
        ax.plot(x, w, color=INK, lw=1.1, marker="o", ms=3.6, label="260 FOMC days")
        ax.plot(x, wo, color=BLUE, lw=1.0, ls=(0, (4, 2)), marker="o", ms=3.6, mfc="white", mew=0.9, label="without 27 January 2021")
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xlabel("eigenvalue, largest first")
        ax.set_title(title, loc="left")
        if v == "i":
            ax.annotate("the eigenvalue that\n27 January 2021 adds", xy=(2, w[1]), xytext=(4.3, 0.105), fontsize=v4.SMALL, color=INK,
                        arrowprops=dict(arrowstyle="-", lw=0.6, color=INK2, shrinkA=1, shrinkB=3), va="center")
        for j in range(J):
            out.append({"version": v, "j": j + 1, "fomc": w[j], "fomc_without_day": wo[j], "random_p5": lo[j], "random_median": med[j], "random_p95": hi[j]})
    axes[0].set_ylabel(r"eigenvalue of $XX'/(NT)$, log scale")
    axes[0].set_yticks([0.01, 0.02, 0.05, 0.1])
    axes[0].set_yticklabels(["0.01", "0.02", "0.05", "0.10"])
    axes[0].minorticks_off()
    axes[1].legend(loc="upper right", **LEG)
    fig.tight_layout(w_pad=1.6)
    pd.DataFrame(out).to_csv(os.path.join(OUT, "fig1_data.csv"), index=False, float_format="%.5f")
    save(fig, "fig1_eigenvalues")


def reuse(func):
    """Draws a figure of make_v4_figures.py into paper_v1/figures/ (same file name as in proposal_v4)."""
    keep = v4.OUT
    v4.OUT = OUT
    try:
        func()
    finally:
        v4.OUT = keep


def figure_2():
    reuse(v4.figure_2)          # writes fig2_windows


def figure_3():
    reuse(v4.figure_3)          # writes fig3_example_days


def figure_4():
    add = pd.read_csv(os.path.join(PC, "rates_additions.csv"))
    b = add[add["part"] == 2]
    sc, ns = b[b["scaling"] == "scaled"].sort_values("N"), b[b["scaling"] == "not scaled"].sort_values("N")
    s = pd.read_csv(os.path.join(v4.V4, "bound_sim.csv"))
    old = pd.read_csv(os.path.join(v4.V4, "bound_by_N.csv")).sort_values("N")
    assert (old["bic2_mode"].values == sc["bic2_mode"].values).all(), "the scaled count differs from results/v4_2026-11-23/bound_by_N.csv"
    cd = pd.read_csv(os.path.join(PC, "cragg_donald_one_panel.csv"))
    cd = cd[(cd["sample"] == "statements") & cd["N"].isin([5, 8, 10, 12])]      # N = 6 (futures only, yields only) is left out

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6))
    ax = axes[0]
    N = sc["N"].values
    ax.plot(N, N / 2 - 1, color=GRAY, lw=1.2, label="largest value, $N/2 - 1$", zorder=1)
    si, sn = s[s.errors == "independent"], s[s.errors == "neighbours"]
    ax.plot(sn["N"], sn["bic2_mean"], ls="none", marker="^", ms=7.5, mfc="none", mec=RED, mew=1.0, label="simulation, correlated noise", zorder=2)
    ax.plot(si["N"], si["bic2_mean"], ls="none", marker="s", ms=5, mfc="none", mec=INK2, mew=0.9, label="simulation, independent noise", zorder=2)
    ax.plot(N - 0.2, sc["bic2_mode"], ls="none", marker="o", ms=4.4, color=BLUE, label="data, each event scaled", zorder=4)
    ax.plot(N + 0.2, ns["bic2_mode"], ls="none", marker="D", ms=4.6, mfc="white", mec=BLUE, mew=1.0, label="data, not scaled", zorder=3)
    ax.set_xticks(N)
    ax.set_xlim(5.2, 16.8)
    ax.set_ylim(-0.4, 12.6)
    ax.set_yticks(range(0, 9, 2))
    ax.set_xlabel("$N$, number of rate series in the panel")
    ax.set_ylabel("estimated number of factors")
    h, l = ax.get_legend_handles_labels()
    order = [3, 4, 0, 1, 2]
    ax.legend([h[i] for i in order], [l[i] for i in order], loc="upper left", **LEG)
    ax.set_title("(a) GMM count by BIC2", loc="left")

    ax = axes[1]
    rows = []
    for (n, scaling), g in cd.groupby(["N", "scaling"]):
        cap = int(g["cap"].iloc[0])
        rk = str(g["rank_5pct"].iloc[0])
        rows.append({"N": n, "scaling": scaling, "cap": cap, "all_rejected": rk.startswith(">"), "rank": cap if rk.startswith(">") else int(rk)})
    t = pd.DataFrame(rows)
    caps = t.drop_duplicates("N").sort_values("N")
    ax.plot(caps["N"], caps["cap"], color=GRAY, lw=1.2, label="largest number the test can check", zorder=1)
    for scaling, kw, lab, dx in [("scaled", dict(marker="o", ms=4.4, color=BLUE), "data, each event scaled", -0.13),
                                 ("not scaled", dict(marker="D", ms=4.6, mfc="white", mec=BLUE, mew=1.0), "data, not scaled", 0.13)]:
        g = t[t["scaling"] == scaling].sort_values("N")
        ax.plot(g["N"] + dx, g["rank"], ls="none", label=lab, zorder=3, **kw)
        for _, q in g[g["all_rejected"]].iterrows():
            ax.annotate("", xy=(q["N"] + dx, q["rank"] + 0.95), xytext=(q["N"] + dx, q["rank"] + 0.2),
                        arrowprops=dict(arrowstyle="-|>", lw=0.8, color=BLUE, shrinkA=0, shrinkB=0, mutation_scale=7))
    ax.set_xticks([5, 8, 10, 12])
    ax.set_xlim(4.2, 12.8)
    ax.set_ylim(-0.4, 12.6)
    ax.set_yticks(range(0, 9, 2))
    ax.set_xlabel("$N$, number of rate series in the panel")
    h, l = ax.get_legend_handles_labels()
    order = [1, 2, 0]
    ax.legend([h[i] for i in order], [l[i] for i in order], loc="upper left", **LEG)
    ax.set_title("(b) Rank test of the rates literature", loc="left")
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig4_one_panel")
    a_out = sc[["N", "T", "bound", "bic2_mode", "bic2_share"]].rename(columns={"bic2_mode": "bic2_scaled", "bic2_share": "bic2_scaled_share"}).merge(
        ns[["N", "bic2_mode", "bic2_share"]].rename(columns={"bic2_mode": "bic2_not_scaled", "bic2_share": "bic2_not_scaled_share"}), on="N").merge(
        s.pivot(index="N", columns="errors", values="bic2_mean").add_prefix("sim_bic2_").reset_index(), on="N")
    a_out.to_csv(os.path.join(OUT, "fig4a_data.csv"), index=False)
    t.to_csv(os.path.join(OUT, "fig4b_data.csv"), index=False)


def figure_5():
    ktxt = open(os.path.join(v4.REV, "review_checks_K.txt")).read()
    ftxt = open(os.path.join(PC, "cragg_donald_two_markets.txt")).read()
    ptxt = open(os.path.join(paths.RESULTS, "next_step_2026-11-22", "next_step_part6.txt")).read()
    cc = {"scaled": {}, "not scaled": {}}
    for name in ["Statements", "Minutes"]:
        m = re.search(rf"^\s+{name}\s+T\s+(\d+):\s+([\d. ]+)$", ktxt, flags=re.M)
        cc["scaled"][name] = (int(m.group(1)), np.array([float(v) for v in m.group(2).split()]))
        m = re.search(rf"{name}, not scaled, T = (\d+)\. Canonical correlations: ([\d. ]+)$", ftxt, flags=re.M)
        cc["not scaled"][name] = (int(m.group(1)), np.array([float(v) for v in m.group(2).split()]))
    pv = {"scaled": {int(a): float(p) for a, p in re.findall(r"canonical correlation (\d): statements .*? P ([\d.]+)", ktxt)}}
    m = re.search(r"canonical correlations 1 to 3: statements ([\d. ]+?)\s+minutes ([\d. ]+?)\s+P ([\d. ]+)$", ptxt, flags=re.M)
    assert np.allclose([float(v) for v in m.group(1).split()], cc["not scaled"]["Statements"][1][:3], atol=6e-4)
    assert np.allclose([float(v) for v in m.group(2).split()], cc["not scaled"]["Minutes"][1][:3], atol=6e-4)
    pv["not scaled"] = {i + 1: float(v) for i, v in enumerate(m.group(3).split())}

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6), sharey=True)
    x = np.arange(1, 7)
    out = []
    for ax, key, title in zip(axes, ["scaled", "not scaled"], ["(a) Each event scaled", "(b) Not scaled"]):
        for name, col, mk, ls in [("Statements", BLUE, "o", "-"), ("Minutes", RED, "s", "--")]:
            T, v = cc[key][name]
            ax.plot(x, v, color=col, lw=1.3, ls=ls, marker=mk, ms=4.5, label=f"{name.lower()} ($T = {T}$)")
        for i in (1, 2, 3):
            hi, lo = cc[key]["Statements"][1][i - 1], cc[key]["Minutes"][1][i - 1]
            ax.plot([i, i], [lo, hi], color=GRAY, lw=0.8, ls=":", zorder=1)
            ax.text(i, 0.03, f"{pv[key][i]:.3f}", ha="center", va="bottom", fontsize=v4.SMALL, color=INK2)
        ax.text(0.68, 0.115, "$p$ of the gap:", ha="left", va="bottom", fontsize=v4.SMALL, color=INK2)
        ax.set_xticks(x)
        ax.set_xlim(0.55, 6.45)
        ax.set_ylim(0, 1.0)
        ax.set_xlabel("canonical correlation, largest first")
        ax.set_title(title, loc="left")
        for i in x:
            out.append({"version": key, "j": i, "statements": cc[key]["Statements"][1][i - 1], "minutes": cc[key]["Minutes"][1][i - 1], "P_gap": pv[key].get(i, np.nan)})
    axes[0].set_ylabel("correlation")
    axes[1].legend(loc="upper right", **LEG)
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig5_two_markets")
    pd.DataFrame(out).to_csv(os.path.join(OUT, "fig5_data.csv"), index=False)


if __name__ == "__main__":
    want = sys.argv[1:] or ["1", "2", "3", "4", "5"]
    for k in want:
        {"1": figure_1, "2": figure_2, "3": figure_3, "4": figure_4, "5": figure_5}[k]()
