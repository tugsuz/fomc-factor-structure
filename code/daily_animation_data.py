"""Numbers for two moving figures of the daily portfolio panel (3 Dec 2026).

Run from inside code/:   python3 daily_animation_data.py

Panel: the 379 daily portfolios of the term paper, 260 scheduled FOMC days. Public data only (Kenneth French data library).

Part 1, the weight of one day. The returns of 27 January 2021 are multiplied by c, for c from 0 to 2 in steps of 0.02, before double
  demeaning (raw returns, as in part 3 of paper_checks.py b). For each c: the first twelve eigenvalues of X X'/(N T), the ER and GR
  estimates, and the place of the eigenvalue whose eigenvector has its largest squared entry on that day.
Part 2, rolling windows. A window holds 80 FOMC days in a row, about ten years, and moves by four days. Each day is scaled
  (version iii). For each window: the first eight eigenvalues on the FOMC days, and the median and the 5th and 95th percentile
  over 200 random sets of 80 days without news from the same span of dates.

Output: figures/moving/one_day_weight.csv and daily_rolling_eigenvalues.csv
"""
import os

import numpy as np
import pandas as pd

import paths
import paper_checks as P

OUT = os.path.join(paths.ROOT, "figures", "moving")
W, STEP, DRAWS, SEED = 80, 4, 200, 20261203


def main():
    os.makedirs(OUT, exist_ok=True)
    X, ff, dt = P.panel379()
    V, dates = X.values, X.index
    f, pool = dt.fomc.values, dt.pool.values
    F, fdates = V[f], dates[f]
    pos = int(np.where(fdates == P.OUTLIER)[0][0])

    rows = []
    for c in np.round(np.arange(0, 2.0001, 0.02), 2):
        Z = F.copy()
        Z[pos] = c * Z[pos]
        o = P.count(Z)
        w, U, Xd = P.eig_T(Z)
        row = {"c": c, "r_ER": o["r_ER"], "r_GR": o["r_GR"], "place_of_the_day": int(np.argmax(U[pos, :12] ** 2)) + 1}
        row.update({f"mu{j + 1}_x100": 100 * o["mu"][j] for j in range(12)})
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "one_day_weight.csv"), index=False, float_format="%.4f")

    rng = np.random.default_rng(SEED)
    rows = []
    fidx, pidx = np.flatnonzero(f), np.flatnonzero(pool)
    for end in range(W, len(fidx) + 1, STEP):
        win = fidx[end - W:end]
        mu = P.count(P.transform(V[win], "iii"))
        cand = pidx[(pidx >= win[0]) & (pidx <= win[-1])]
        ref = np.array([P.count(P.transform(V[np.sort(rng.choice(cand, W, replace=False))], "iii"))["mu"][:8] for _ in range(DRAWS)])
        for j in range(8):
            rows.append({"first_day": dates[win[0]].strftime("%Y-%m-%d"), "last_day": dates[win[-1]].strftime("%Y-%m-%d"), "j": j + 1,
                         "fomc_x100": 100 * mu["mu"][j], "r_ER_fomc": mu["r_ER"], "random_median_x100": 100 * np.median(ref[:, j]),
                         "random_p5_x100": 100 * np.percentile(ref[:, j], 5), "random_p95_x100": 100 * np.percentile(ref[:, j], 95)})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "daily_rolling_eigenvalues.csv"), index=False, float_format="%.4f")
    print("done", len(fidx), "FOMC days")


if __name__ == "__main__":
    main()
