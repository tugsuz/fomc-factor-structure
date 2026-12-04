"""Moving figures (GIF) for the README and the project page.

Run from inside code/:   python3 make_moving_figures.py

Reads the three files in figures/moving/ (written by rolling_window_eigenvalues.py and daily_animation_data.py) and writes
    figures/moving/window_factor.gif   the 30 minutes around the statement, rolling windows of 24 statement days
    figures/moving/one_day.gif         the weight of 27 January 2021 turned up from 0 to 2
Every number in the figures is read from those files.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter

import paths

DIR = os.path.join(paths.ROOT, "figures", "moving")
BLUE, ORANGE, INK, INK2, GRID, BAND = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7", "#d9d9d9"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10.5, "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlelocation": "left"})


def window_factor():
    d = pd.read_csv(os.path.join(DIR, "rolling_window_eigenvalues.csv"))
    ends = sorted(d["last_day"].unique())
    first = d[d["j"] == 1].set_index("last_day")
    x_time = pd.to_datetime(ends)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 4.0), gridspec_kw={"width_ratios": [1, 1.25]})
    fig.subplots_adjust(left=0.07, right=0.985, top=0.80, bottom=0.14, wspace=0.22)
    head = fig.text(0.07, 0.93, "", fontsize=12.5, color=INK, weight="bold")
    fig.text(0.07, 0.875, "Stock returns in the 30 minutes around an FOMC statement, market taken out. 201 stocks and ETFs.", fontsize=9, color=INK2)

    j = np.arange(1, 9)
    a.set_title("Share of each eigenvalue in this window")
    a.set_xlim(0.6, 8.4); a.set_ylim(0, 0.46); a.set_xticks(j)
    a.set_xlabel("eigenvalue, largest first"); a.yaxis.grid(True, color=GRID); a.set_axisbelow(True)
    a.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")
    band_a = [a.fill_between(j, j * 0, j * 0, color=BAND, lw=0)]
    med_a, = a.plot([], [], color="#8c8c8c", lw=1.5)
    st_a, = a.plot([], [], color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1.2)
    a.plot([], [], color=BLUE, lw=2, marker="o", ms=6, label="statement days")
    a.plot([], [], color="#8c8c8c", lw=1.5, label="control days, median")
    a.fill_between([], [], [], color=BAND, lw=0, label="control days, 5th to 95th percentile")
    a.legend(frameon=False, fontsize=8.5, loc="upper right")

    b.set_title("Share of the first eigenvalue, by window")
    b.set_xlim(x_time[0] - pd.Timedelta(days=150), x_time[-1] + pd.Timedelta(days=150)); b.set_ylim(0, 0.46)
    b.set_xlabel("last statement day of the window"); b.yaxis.grid(True, color=GRID); b.set_axisbelow(True)
    b.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")
    b.fill_between(x_time, first.loc[ends, "control_p5"], first.loc[ends, "control_p95"], color=BAND, lw=0)
    b.plot(x_time, first.loc[ends, "control_median"], color="#8c8c8c", lw=1.5)
    line_b, = b.plot([], [], color=BLUE, lw=2)
    dot_b, = b.plot([], [], color=BLUE, marker="o", ms=7, mec="white", mew=1.2, ls="")
    lab_b = b.text(0, 0, "", color=INK, fontsize=9, weight="bold", va="bottom", ha="center")
    b.text(x_time[-1], first.loc[ends[-1], "control_median"] - 0.035, "control days", color=INK2, fontsize=8.5, ha="right")

    frames = list(range(0, len(ends), 2)) + [len(ends) - 1] * 14      # every second window keeps the file small

    def draw(i):
        w = d[d["last_day"] == ends[i]].sort_values("j")
        head.set_text(f"24 statement days, {w['first_day'].iloc[0][:4]} to {ends[i][:4]}: "
                      + ("one common factor" if w["r_ER_statement"].iloc[0] >= 1 else "no common factor") + " beyond the market")
        band_a[0].remove()
        band_a[0] = a.fill_between(j, w["control_p5"], w["control_p95"], color=BAND, lw=0, zorder=1)
        med_a.set_data(j, w["control_median"]); st_a.set_data(j, w["share_statement"])
        y = first.loc[ends[:i + 1], "share_statement"].values
        line_b.set_data(x_time[:i + 1], y); dot_b.set_data([x_time[i]], [y[-1]])
        lab_b.set_position((x_time[i], y[-1] + 0.02)); lab_b.set_text(f"{100 * y[-1]:.0f}%")
        return []

    FuncAnimation(fig, draw, frames=frames, blit=False).save(os.path.join(DIR, "window_factor.gif"), writer=PillowWriter(fps=7), dpi=100)
    plt.close(fig)


def one_day():
    d = pd.read_csv(os.path.join(DIR, "one_day_weight.csv"))
    mu = d[[f"mu{k}_x100" for k in range(1, 13)]].values
    j = np.arange(1, 13)
    fig, a = plt.subplots(figsize=(9.2, 4.0))
    fig.subplots_adjust(left=0.07, right=0.60, top=0.80, bottom=0.14)
    head = fig.text(0.07, 0.93, "", fontsize=12.5, color=INK, weight="bold")
    fig.text(0.07, 0.875, "379 daily portfolios on the 260 FOMC days, raw returns. One day, 27 January 2021, is given more and more weight.", fontsize=9, color=INK2)
    a.set_title("Eigenvalues, log scale")
    a.set_yscale("log"); a.set_ylim(0.9, 36); a.set_xlim(0.5, 12.5); a.set_xticks(j)
    a.set_yticks([1, 2, 5, 10, 20]); a.set_yticklabels(["1", "2", "5", "10", "20"]); a.minorticks_off()
    a.set_xlabel("eigenvalue, largest first"); a.set_ylabel("100 × eigenvalue"); a.yaxis.grid(True, color=GRID); a.set_axisbelow(True)
    a.plot(j, mu[0], color="#b0b0b0", lw=1.5, ls=(0, (4, 3)), label="without the day")
    cur, = a.plot([], [], color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1.2, label="FOMC days")
    day, = a.plot([], [], color=ORANGE, marker="o", ms=10, mec="white", mew=1.5, ls="", label="eigenvalue that the day adds", zorder=5)
    gap, = a.plot([], [], color=INK, lw=3, solid_capstyle="butt", zorder=4)
    gap_lab = a.text(0, 0, "", fontsize=8.5, color=INK, va="center")
    a.legend(frameon=False, fontsize=8.5, loc="upper right")
    big = fig.text(0.80, 0.56, "", fontsize=64, color=INK, weight="bold", ha="center", va="center")
    fig.text(0.80, 0.36, "estimated number of factors\n(eigenvalue ratio)", fontsize=10, color=INK2, ha="center", va="center")
    wtxt = fig.text(0.80, 0.78, "", fontsize=11, color=INK, ha="center")
    note = fig.text(0.80, 0.18, "", fontsize=9, color=INK2, ha="center", va="center")
    notes = {1: "the first step is the steepest", 4: "the day splits the first step in two,\nso the fourth step wins", 2: "the day's eigenvalue is now\nclose to the first", 0: ""}

    idx = list(range(len(d)))
    hold = int(np.where(np.isclose(d["c"], 1.0))[0][0])
    frames = idx[:hold] + [hold] * 30 + idx[hold:] + [idx[-1]] * 20

    def draw(i):
        r, c = int(d["r_ER"].iloc[i]), d["c"].iloc[i]
        head.set_text("One day can move the estimated number of factors from 1 to 4")
        cur.set_data(j, mu[i])
        p = int(d["place_of_the_day"].iloc[i])
        day.set_data([p], [mu[i, p - 1]]) if c >= 0.4 else day.set_data([], [])
        if r >= 1:
            gap.set_data([r + 0.5, r + 0.5], [mu[i, r], mu[i, r - 1]])
            gap_lab.set_position((r + 0.65, np.sqrt(mu[i, r] * mu[i, r - 1]))); gap_lab.set_text("steepest step")
        big.set_text(str(r)); wtxt.set_text(f"weight of the day: {c:.2f}" + ("  (as in the data)" if abs(c - 1) < 1e-9 else ""))
        note.set_text(notes.get(r, ""))
        return []

    FuncAnimation(fig, draw, frames=frames, blit=False).save(os.path.join(DIR, "one_day.gif"), writer=PillowWriter(fps=14), dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    window_factor()
    one_day()
    print("wrote figures/moving/window_factor.gif and one_day.gif")
