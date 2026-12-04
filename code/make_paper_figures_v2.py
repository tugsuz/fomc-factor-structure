"""Figures 1 and 2 of the term paper, version 2 (paper_v2, 30 Nov 2026). Run from inside code/:

    python3 make_paper_figures_v2.py

The data and the drawing code are those of make_paper_figures.py (paper_v1). Two things change, after the written comments of
Prof. Ahn of 27 Nov 2026 on the update of 25 Nov:
  Figure 1: the eigenvalues are multiplied by 100, as in Table 3 of the paper.
  Figure 2: the y axis has a full label in place of "share along one direction".
  Figure 4: the title of panel (a) says "GMM estimate" in place of "GMM count". The drawing code is figure_4 of make_paper_figures.py.
The script writes only into paper_v2/figures/. Figures 3 and 5 of paper_v2 are copies of the files in paper_v1/figures/.
Every number is read from a results file. Nothing is typed in by hand.

Figure 1 source: results/paper_checks_2026-11-25/fomc_eigenvalues.csv and daily_random_sets.csv.gz.
Figure 2 source: results/taq_audit_2026-11-10/time_profile.txt. The share of a day is (z'v)^2 / (z'z), where z is the cross-section
  of the day and v is the unit loading vector estimated without the day (computed in part 1 of taq_time_profile.py).
"""
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.axes
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import paths
import make_v4_figures as v4          # style (fonts, colours)
import make_paper_figures as p1       # only its constants are used; nothing in paper_v1/ is written

OUT = os.path.join(paths.ROOT, "paper_v2", "figures")
PC = p1.PC
BLUE, GRAY, BAND, INK, INK2, RED = v4.BLUE, v4.GRAY, v4.BAND, v4.INK, v4.INK2, v4.RED
LEG, SMALL = v4.LEG, v4.SMALL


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
        r = 100 * ref[(ref["version"] == v) & (ref["T"] == 260)][cols].values
        lo, med, hi = np.percentile(r, 5, axis=0), np.median(r, axis=0), np.percentile(r, 95, axis=0)
        ax.fill_between(x, lo, hi, color=BAND, lw=0, label="random sets of 260 days without\nnews, 5th to 95th percentile")
        ax.plot(x, med, color=GRAY, lw=0.8)
        w = 100 * ev[(ev["version"] == v) & (ev["set"] == "with the day")][cols].values[0]
        wo = 100 * ev[(ev["version"] == v) & (ev["set"] == "without the day")][cols].values[0]
        ax.plot(x, w, color=INK, lw=1.1, marker="o", ms=3.6, label="260 FOMC days")
        ax.plot(x, wo, color=BLUE, lw=1.0, ls=(0, (4, 2)), marker="o", ms=3.6, mfc="white", mew=0.9, label="without 27 January 2021")
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xlabel("eigenvalue, largest first")
        ax.set_title(title, loc="left")
        if v == "i":
            ax.annotate("the eigenvalue that\n27 January 2021 adds", xy=(2, w[1]), xytext=(4.3, 10.5), fontsize=SMALL, color=INK,
                        arrowprops=dict(arrowstyle="-", lw=0.6, color=INK2, shrinkA=1, shrinkB=3), va="center")
        for j in range(J):
            out.append({"version": v, "j": j + 1, "fomc_x100": w[j], "fomc_without_day_x100": wo[j], "random_p5_x100": lo[j],
                        "random_median_x100": med[j], "random_p95_x100": hi[j]})
    axes[0].set_ylabel(r"100 $\times$ eigenvalue, log scale")
    axes[0].set_yticks([1, 2, 5, 10])
    axes[0].set_yticklabels(["1", "2", "5", "10"])
    axes[0].minorticks_off()
    axes[1].legend(loc="upper right", **LEG)
    fig.tight_layout(w_pad=1.6)
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(out).to_csv(os.path.join(OUT, "fig1_data.csv"), index=False, float_format="%.3f")
    save(fig, "fig1_eigenvalues")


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
    fig, ax = plt.subplots(figsize=(6.5, 1.75))
    ax.axvspan(2012.5, 2019.5, color=BAND, lw=0)
    ax.bar(years, share, width=0.66, color=BLUE, label="statement days, mean of the year")
    ax.axhline(ctrl, color=RED, lw=1.0, ls="--", label=f"control days, about {ctrl:.2f}")
    for (a, b), (r_er, r_gr) in counts.items():
        assert r_er == r_gr
        ax.text((a + b) / 2, 0.585, f"ER and GR: $r = {r_er}$", ha="center", va="top", fontsize=SMALL, color=INK2)
    ax.set_xticks(np.arange(2005, 2026, 2))
    ax.set_xlim(2004.3, 2025.7)
    ax.set_ylim(0, 0.6)
    ax.set_ylabel("share explained by the\nfirst loading vector")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], loc="upper left", bbox_to_anchor=(0.0, 0.86), **LEG)
    fig.tight_layout()
    save(fig, "fig2_windows")
    pd.DataFrame({"year": years, "share_statement_days": share, "control_level": ctrl}).to_csv(os.path.join(OUT, "fig2_data.csv"), index=False)


def figure_4():
    """Figure 4 of paper_v1, drawn again by its own code. Only the title of panel (a) changes: "GMM estimate" in place of "GMM count"."""
    keep_out, keep_title = p1.OUT, matplotlib.axes.Axes.set_title

    def set_title(self, label, *args, **kwargs):
        return keep_title(self, label.replace("GMM count", "GMM estimate"), *args, **kwargs)

    p1.OUT = OUT
    matplotlib.axes.Axes.set_title = set_title
    try:
        p1.figure_4()
    finally:
        p1.OUT = keep_out
        matplotlib.axes.Axes.set_title = keep_title


if __name__ == "__main__":
    figure_1()
    figure_2()
    figure_4()
