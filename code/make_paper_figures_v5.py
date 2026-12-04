"""Figure 2 of the term paper, version 5 (paper_v5, 30 Nov 2026). Run from inside code/:

    python3 make_paper_figures_v5.py

Version 5 of the paper runs no Cragg and Donald test. So Figure 2 has one panel: the GMM estimate by BIC2 inside one panel of N rate series.
It is panel (a) of fig4_one_panel of paper_v1 to paper_v4, drawn from the same results files with the same markers
(figure_4 of make_paper_figures.py), without panel (b). The legend stands to the right of the plot.
The script writes only into paper_v5/figures/. Figure 1 of paper_v5 is a copy of the file in paper_v4/figures/.
Every number is read from a results file. Nothing is typed in by hand.

Source: results/paper_checks_2026-11-25/rates_additions.csv (part 2), results/v4_2026-11-23/bound_sim.csv and bound_by_N.csv.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import paths
import make_v4_figures as v4          # style (fonts, colours)
import make_paper_figures as p1       # only its constants are used; nothing in paper_v1/ is written

OUT = os.path.join(paths.ROOT, "paper_v5", "figures")
PC = p1.PC
BLUE, GRAY, INK2, RED = v4.BLUE, v4.GRAY, v4.INK2, v4.RED
LEG = v4.LEG


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", name)


def figure_2():
    add = pd.read_csv(os.path.join(PC, "rates_additions.csv"))
    b = add[add["part"] == 2]
    sc, ns = b[b["scaling"] == "scaled"].sort_values("N"), b[b["scaling"] == "not scaled"].sort_values("N")
    s = pd.read_csv(os.path.join(v4.V4, "bound_sim.csv"))
    old = pd.read_csv(os.path.join(v4.V4, "bound_by_N.csv")).sort_values("N")
    assert (old["bic2_mode"].values == sc["bic2_mode"].values).all(), "the scaled estimate differs from results/v4_2026-11-23/bound_by_N.csv"

    fig, ax = plt.subplots(figsize=(6.0, 2.35))          # the paper includes it at 0.92 of the text width, so the fonts keep their size
    N = sc["N"].values
    ax.plot(N, N / 2 - 1, color=GRAY, lw=1.2, label="largest value, $N/2 - 1$", zorder=1)
    si, sn = s[s.errors == "independent"], s[s.errors == "neighbours"]
    ax.plot(sn["N"], sn["bic2_mean"], ls="none", marker="^", ms=7.5, mfc="none", mec=RED, mew=1.0, label="simulation, correlated noise", zorder=2)
    ax.plot(si["N"], si["bic2_mean"], ls="none", marker="s", ms=5, mfc="none", mec=INK2, mew=0.9, label="simulation, independent noise", zorder=2)
    ax.plot(N - 0.2, sc["bic2_mode"], ls="none", marker="o", ms=4.4, color=BLUE, label="data, each event scaled", zorder=4)
    ax.plot(N + 0.2, ns["bic2_mode"], ls="none", marker="D", ms=4.6, mfc="white", mec=BLUE, mew=1.0, label="data, not scaled", zorder=3)
    ax.set_xticks(N)
    ax.set_xlim(5.2, 16.8)
    ax.set_ylim(-0.5, 7.6)
    ax.set_yticks(range(0, 8))
    ax.set_xlabel("$N$, number of rate series in the panel")
    ax.set_ylabel("estimated number of factors")
    h, l = ax.get_legend_handles_labels()
    order = [3, 4, 0, 1, 2]
    fig.tight_layout()
    fig.subplots_adjust(right=0.65)
    ax.legend([h[i] for i in order], [l[i] for i in order], loc="center left", bbox_to_anchor=(1.03, 0.5), **LEG)
    save(fig, "fig2_one_panel")
    out = sc[["N", "T", "bound", "bic2_mode", "bic2_share"]].rename(columns={"bic2_mode": "bic2_scaled", "bic2_share": "bic2_scaled_share"}).merge(
        ns[["N", "bic2_mode", "bic2_share"]].rename(columns={"bic2_mode": "bic2_not_scaled", "bic2_share": "bic2_not_scaled_share"}), on="N").merge(
        s.pivot(index="N", columns="errors", values="bic2_mean").add_prefix("sim_bic2_").reset_index(), on="N")
    out.to_csv(os.path.join(OUT, "fig2_data.csv"), index=False)


if __name__ == "__main__":
    figure_2()
