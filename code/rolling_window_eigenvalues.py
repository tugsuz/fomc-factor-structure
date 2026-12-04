"""Eigenvalues of the 30-minute panel in rolling windows of statement days (3 Dec 2026).

Run from inside code/:   python3 rolling_window_eigenvalues.py

The panel is the one of the term paper: the series with a return on every scheduled statement day from 2005 on, window w30
(10 minutes before the statement to 20 minutes after it), version e of taq_audit_tools.py (each series regressed on SPY, SPY
dropped, each day's cross-section scaled, double demeaning). A window holds W = 24 statement days in a row, about three years.
For each window the script writes the shares of the first eight eigenvalues of X X'/(N T) on the statement days. For the control
days it draws 200 sets, one control day at random from the block of each statement day of the window, and writes the median and
the 5th and 95th percentile of each share. Only these summary numbers are written. No return of a single security leaves the data folder.

Output: figures/moving/rolling_window_eigenvalues.csv
"""
import os

import numpy as np
import pandas as pd

import paths
import taq_audit_tools as A
from factor_count_v2 import ahn_horenstein

W, DRAWS, J, SEED = 24, 200, 8, 20261203
OUT = os.path.join(paths.ROOT, "figures", "moving")


def shares(X, spy):
    Z, dd = A.prep(X, "e", spy)
    o = ahn_horenstein(Z, kmax=A.KMAX, demean=dd)
    return o["shares"][:J], o["r_er"]


def main():
    rng = np.random.default_rng(SEED)
    D = A.load(start="2005-01-01")
    X = D["wide"]["w30"]
    blocks = A.blocks(D, "w30")
    rows = []
    for end in range(W, len(blocks) + 1):
        win = blocks[end - W:end]
        st = [b[0] for b in win]
        s, r = shares(X.loc[st].values, D["spy"])
        with_ctrl = [b[1:] for b in win if len(b) > 1]
        ref = np.array([shares(X.loc[sorted(c[rng.integers(len(c))] for c in with_ctrl)].values, D["spy"])[0] for _ in range(DRAWS)])
        zero = np.mean([shares(X.loc[sorted(c[rng.integers(len(c))] for c in with_ctrl)].values, D["spy"])[1] == 0 for _ in range(50)])
        for j in range(J):
            rows.append({"first_day": st[0], "last_day": st[-1], "j": j + 1, "share_statement": s[j], "r_ER_statement": r,
                         "control_median": np.median(ref[:, j]), "control_p5": np.percentile(ref[:, j], 5),
                         "control_p95": np.percentile(ref[:, j], 95), "control_days_per_set": len(with_ctrl),
                         "control_share_r_ER_zero": zero})
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "rolling_window_eigenvalues.csv"), index=False, float_format="%.5f")
    print("windows:", len(blocks) - W + 1, "N:", X.shape[1] - 1)


if __name__ == "__main__":
    main()
