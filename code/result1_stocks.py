"""Result 1: Table 1 on individual stocks (the headline panel), from the CRSP pull of crsp_pull.py.

Panels. Ten-year blocks 1994-2003, 2004-2013, 2014-2026 (the last ends with the data) and the
full-sample panel, each with N = 500, 1000, 2000 stocks (fewer if the screens leave fewer).
Screens at the start of each block: common shares (the pull's filters), price above 5 dollars
and a positive market capitalization on the stock's first day within the first month of the
block; ranking by that market capitalization (only the 2 x max N + 500 largest are read further);
the stock must have a return on every scheduled FOMC day of the block and on at least 95 percent
of the block's no-news days (missing returns on other days are set to zero and counted). Returns are in excess of the
daily T-bill rate from the French factor file.

Statistics, for versions (a) raw double-demeaned and (c) day-scaled: Ahn-Horenstein ER and GR
counts (kmax = 8, k = 0 allowed), the kmax2 rule, ER(1) to ER(3), the first eigenvalue share;
placebo draws of the block's FOMC length from the block's no-news pool (200 draws, seed
20261028, saved in the results folder and reused); leave-one-day-out counts; the ER sequences
with placebo bands (figure).

Usage: python result1_stocks.py [--data data_wrds] [--blocks 1994-2003,2004-2013,2014-2026,1994-2026]
                                [--n 500,1000,2000] [--out results/result1_stocks_<date>]
       python result1_stocks.py --data data_wrds_synthetic      (end-to-end test on synthetic_crsp.py)
"""
import argparse
import datetime as dt
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import paths
from day_types import day_types, summary
from factor_count import ahn_horenstein, default_kmax, eigenvalues, double_demean
from load_data import french_daily

KMAX = 8
B = 200
SEED = 20261028
BLUE, GRAY, BAND, INK, INK2 = "#2a78d6", "#8a8985", "#e4e3df", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.titlesize": 9.5, "axes.edgecolor": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "legend.frameon": False, "savefig.dpi": 300})


def day_scale(X):
    Xc = X - X.mean(axis=1, keepdims=True)
    return Xc / Xc.std(axis=1, ddof=1, keepdims=True)


VERSIONS = {"a": lambda Z: Z, "c": day_scale}


def crsp_files(data_dir, start, end):
    files = sorted(glob.glob(os.path.join(data_dir, "crsp_daily_*.csv.gz")))
    use = [f for f in files if start.year <= int(os.path.basename(f)[11:15]) <= end.year]
    if not use:
        raise SystemExit(f"no crsp_daily_<year>.csv.gz files in {data_dir} for {start.year}-{end.year}")
    return use


def read_file(path, permnos=None):
    df = pd.read_csv(path, parse_dates=["date"], usecols=["permno", "date", "ret", "prc", "cap"],
                     dtype={"permno": "int32", "ret": "float32", "prc": "float32", "cap": "float32"})
    return df if permnos is None else df[df.permno.isin(permnos)]


def candidates(first_file, start, n_keep, price_min=5.0):
    """Stocks that pass the price and market-cap screens in the first month of the block, ranked by
    market capitalization; only the n_keep largest are read for the rest of the block."""
    df = read_file(first_file)
    first = df.date[df.date >= start].min()
    fm = df[(df.date >= first) & (df.date < first + pd.Timedelta(days=31))].sort_values("date").groupby("permno").first()
    ok = fm[(fm.prc > price_min) & (fm.cap > 0)].sort_values("cap", ascending=False)
    return ok.index[:n_keep].tolist(), first


def load_block(data_dir, start, end, n_keep):
    files = crsp_files(data_dir, start, end)
    ranked, first = candidates(files[0], start, n_keep)
    parts = [read_file(f, set(ranked)) for f in files]
    df = pd.concat(parts, ignore_index=True)
    df = df[(df.date >= start) & (df.date <= end)]
    return df, ranked


def build_panel(df, ranked, dates, fomc, pool, n_max, pool_cover=0.95):
    """Wide T x N excess-return matrix for the n_max largest ranked stocks that have a return on every
    FOMC day of the block and on at least pool_cover of its no-news days."""
    wide = df.pivot(index="date", columns="permno", values="ret").reindex(dates)
    has_fomc = wide.loc[fomc].notna().all(axis=0)
    cover = wide.loc[pool].notna().mean(axis=0) >= pool_cover
    keep = [p for p in ranked if p in wide.columns and has_fomc[p] and cover[p]][:n_max]
    W = wide[keep]
    n_missing = int(W.isna().sum().sum())
    return W.fillna(0.0).astype(float), n_missing


def stats(X):
    o = ahn_horenstein(X, kmax=KMAX)
    mu = o["eigenvalues"]
    m = min(X.shape)
    return {"k_er": o["k_er"], "k_gr": o["k_gr"], "kmax2": default_kmax(mu, m), "ER1": float(o["er"][1]), "ER2": float(o["er"][2]),
            "ER3": float(o["er"][3]), "share1": float(mu[0] / mu.sum()), "er_seq": o["er"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(paths.ROOT, "data_wrds"))
    ap.add_argument("--blocks", default="1994-2003,2004-2013,2014-2026,1994-2026")
    ap.add_argument("--n", default="500,1000,2000")
    ap.add_argument("--out", default=os.path.join(paths.RESULTS, f"result1_stocks_{dt.date.today().isoformat()}"))
    ap.add_argument("--loo", action="store_true", help="leave-one-day-out on every panel (slow for N = 2000)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    data_dir = args.data if os.path.isabs(args.data) else os.path.join(paths.ROOT, args.data)
    ff = french_daily(os.path.join(paths.FRENCH, "F-F_Research_Data_Factors_daily_CSV.zip"))
    ns = [int(x) for x in args.n.split(",")]
    rows, seq_store = [], {}
    lines = [f"RESULT 1 on stocks, data {data_dir}, {dt.datetime.now().isoformat(timespec='minutes')}", ""]
    for block in args.blocks.split(","):
        y0, y1 = [int(x) for x in block.split("-")]
        start, end = pd.Timestamp(f"{y0}-01-01"), pd.Timestamp(f"{y1}-12-31")
        df, ranked = load_block(data_dir, start, end, n_keep=2 * max(ns) + 500)
        dates = pd.DatetimeIndex(sorted(df.date.unique()))
        dates = dates[dates.isin(ff.index)]
        dtypes = day_types(dates)
        fomc = dates[dtypes.fomc.values]
        pool = dates[dtypes.pool.values]
        lines.append(f"block {block}: {len(dates)} trading days, {len(fomc)} FOMC days, {len(pool)} pool days")
        lines.append("  " + summary(dtypes).replace("\n", "\n  "))
        rng = np.random.default_rng(SEED)
        draws_path = os.path.join(args.out, f"placebo_draws_{block}.csv")
        if os.path.exists(draws_path):
            draws = pd.read_csv(draws_path, parse_dates=["date"])
        else:
            dr = []
            for b in range(B):
                pick = np.sort(rng.choice(len(pool), size=len(fomc), replace=False))
                dr += [(b, d) for d in pool[pick]]
            draws = pd.DataFrame(dr, columns=["draw", "date"])
            draws.to_csv(draws_path, index=False)
        for n_max in ns:
            W, n_missing = build_panel(df, ranked, dates, fomc, pool, n_max)
            if W.shape[1] < 50:
                lines.append(f"  N = {n_max}: only {W.shape[1]} stocks pass the screens, skipped")
                continue
            Xall = W.sub(ff.loc[dates, "RF"], axis=0).values
            is_f = dates.isin(fomc)
            XF = Xall[is_f]
            pos = {d: i for i, d in enumerate(dates)}
            for v in VERSIONS:
                s = stats(VERSIONS[v](XF))
                pl = []
                seqs = []
                for b, g in draws.groupby("draw"):
                    idx = np.array([pos[d] for d in g.date])
                    sp = stats(VERSIONS[v](Xall[idx]))
                    pl.append({"k_er": sp["k_er"], "k_gr": sp["k_gr"], "ER1": sp["ER1"]})
                    seqs.append(sp["er_seq"])
                pl = pd.DataFrame(pl)
                seq_store[(block, n_max, v)] = (s["er_seq"], np.array(seqs))
                row = {"block": block, "N_target": n_max, "N": XF.shape[1], "T_fomc": XF.shape[0], "T_pool": int(is_f.size - is_f.sum()),
                       "missing_filled": n_missing, "version": v, "k_er": s["k_er"], "k_gr": s["k_gr"], "kmax2": s["kmax2"],
                       "ER1": s["ER1"], "ER2": s["ER2"], "ER3": s["ER3"], "share1": s["share1"],
                       "placebo_median_k_er": float(pl.k_er.median()), "P_k_er": float((pl.k_er >= s["k_er"]).mean()),
                       "placebo_median_k_gr": float(pl.k_gr.median()), "P_k_gr": float((pl.k_gr >= s["k_gr"]).mean()),
                       "placebo_ER1_median": float(pl.ER1.median()), "placebo_ER1_p95": float(pl.ER1.quantile(0.95)),
                       "P_ER1": float((pl.ER1 >= s["ER1"]).mean()),
                       "placebo_k_er_dist": " ".join(f"{int(k)}:{x:.2f}" for k, x in pl.k_er.value_counts(normalize=True).sort_index().items())}
                if args.loo:
                    loo_k, loo_e = [], []
                    for j in range(XF.shape[0]):
                        sj = stats(VERSIONS[v](np.delete(XF, j, axis=0)))
                        loo_k.append(sj["k_er"])
                        loo_e.append(sj["ER1"])
                    loo_k = pd.Series(loo_k)
                    row["loo_k_er_dist"] = " ".join(f"{int(k)}:{x}" for k, x in loo_k.value_counts().sort_index().items())
                    row["loo_ER1_min"] = float(min(loo_e))
                    row["loo_ER1_max"] = float(max(loo_e))
                rows.append(row)
                lines.append(f"  N = {XF.shape[1]:4d} ({n_max}), version ({v}): k_ER {s['k_er']}, k_GR {s['k_gr']}, kmax2 {s['kmax2']}, ER(1) {s['ER1']:.3f}, ER(2) {s['ER2']:.3f}, share1 {s['share1']:.3f} | "
                             f"placebo k_ER median {pl.k_er.median():.0f}, P(k_ER) {row['P_k_er']:.2f}, P(k_GR) {row['P_k_gr']:.2f}, ER(1) median {pl.ER1.median():.3f}, 95th {pl.ER1.quantile(0.95):.3f}, P(ER1) {row['P_ER1']:.2f}"
                             + (f" | LOO k_ER {row['loo_k_er_dist']}, ER(1) {row['loo_ER1_min']:.3f} to {row['loo_ER1_max']:.3f}" if args.loo else ""))
        lines.append("")
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(args.out, "table1_stocks.csv"), index=False)
    open(os.path.join(args.out, "table1_stocks.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    # figure: ER sequences for the largest N of each block, both versions
    blocks = args.blocks.split(",")
    fig, axes = plt.subplots(2, len(blocks), figsize=(1.9 * len(blocks) + 1.2, 4.8), sharey=True, squeeze=False)
    ks = np.arange(0, KMAX + 1)
    for j, block in enumerate(blocks):
        for i, v in enumerate(VERSIONS):
            ax = axes[i, j]
            keys = [k for k in seq_store if k[0] == block and k[2] == v]
            if not keys:
                ax.axis("off")
                continue
            key = max(keys, key=lambda k: k[1])
            er, seqs = seq_store[key]
            lo, med, hi = np.percentile(seqs, [5, 50, 95], axis=0)
            ax.fill_between(ks, lo, hi, color=BAND, lw=0)
            ax.plot(ks, med, color=GRAY, lw=1.2, ls="--")
            ax.plot(ks, er, color=BLUE, lw=1.6, marker="o", ms=3)
            ax.set_title(f"({v}) {block}, N = {key[1]}, k = {int(ks[np.argmax(er)])}", loc="left", color=INK, fontsize=8)
            ax.set_xticks(ks)
            ax.grid(axis="y", color="#ecebe7", lw=0.5)
            if i == 1:
                ax.set_xlabel("k")
    axes[0, 0].set_ylabel("ER(k)")
    axes[1, 0].set_ylabel("ER(k)")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out, f"fig_er_sequences_stocks.{ext}"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
