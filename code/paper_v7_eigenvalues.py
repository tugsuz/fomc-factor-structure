"""Eigenvalues of the 30-minute panels for Table 3 of the term paper, version 7 (30 Nov 2026).

Run from inside code/, in this order (each step takes less than three minutes):

    python3 paper_v7_eigenvalues.py a        panel A of Table 3: the panel from 2005, versions d2, ds and e
    python3 paper_v7_eigenvalues.py b        panel B of Table 3: panels balanced inside each period, version e
    python3 paper_v7_eigenvalues.py write    joins the two parts and writes the results files

Why this script exists. Table 3 of the paper gives, for the 30-minute panels, r_ER, r_GR, ER(1) and the share of the first eigenvalue on
the statement days, and for random sets of control days the share of sets with r_ER = 0 and the median share of the first eigenvalue.
These numbers come from two earlier runs, which did not save the eigenvalues themselves:

    panel A   taq_audit_counts.py --stage inference --start 2005-01-01 --draws 1000
              output: results/taq_audit_2026-11-10/inference_2005_w30.csv and .txt
    panel B   taq_time_profile.py, part 2
              output: results/taq_audit_2026-11-10/time_profile.txt

What it does. It repeats the two runs with the same functions (taq_audit_tools.prep, factor_count_v2.ahn_horenstein), the same seeds and the
same order of the random draws. It then checks that every number of the earlier output comes out again: for panel A all columns of the
rows "control" and "matched" of inference_2005_w30.csv, for panel B every line of part 2 of time_profile.txt, character by character.
The script stops with an error if one of these checks fails. Only then it reports the new numbers: the first four eigenvalues
mu_1, ..., mu_4 of X X'/(N T) (equation (3) of the paper; X is the panel as it enters the estimator, after the regression on SPY, the
scaling and the double demeaning), for the statement days and, for the random sets of control days, the median of each eigenvalue over the sets.

No earlier file is changed. Output:
    _scratch/paper_v7/window_eigenvalues_part_a.csv, _part_b.csv      (steps a and b)
    results/paper_v7_2026-11-30/window_eigenvalues.csv and .txt       (step write)

Returns are log returns in percent (taq_windows.py), so the eigenvalues are in percent squared for the version that is not scaled.
The paper shows them times 100, as in its Table 1.
"""
import os
import sys

import numpy as np
import pandas as pd

import paths
import taq_audit_tools as A
import taq_audit_counts as C          # SEED of the inference stage
import taq_time_profile as TP         # SEED, PERIODS and load_from of the period panels
from factor_count_v2 import ahn_horenstein
from taq_audit_more import short

SCRATCH = os.path.join(paths.ROOT, "_scratch", "paper_v7")
OUT = os.path.join(paths.RESULTS, "paper_v7_2026-11-30")
NMU = 4
ROWS_A = [("d2", "(i) Not scaled"), ("ds", "(ii) Each series standardized"), ("e", "(iii) Each day scaled")]
ROWS_B = [("2005-01-01", "2012-12-31"), ("2013-01-01", "2019-12-31"), ("2020-01-01", "2025-12-31")]


def fit_mu(X, v, spy):
    """taq_audit_tools.fit with the same call of ahn_horenstein, plus the first eigenvalues, their sum, N and T."""
    Z, dd = A.prep(X, v, spy)
    o = ahn_horenstein(Z, kmax=A.KMAX, demean=dd)
    er, sh, mu = o["er"], o["shares"], o["eigenvalues"]
    out = {"r_ER": o["r_er"], "r_GR": o["r_gr"], "ER1": er[1], "ER2": er[2], "ER3": er[3],
           "s1": sh[0], "s2": sh[1], "s3": sh[2], "switch": o["switch"], "V0": mu.sum(), "N": o["N"], "T": o["T"]}
    out.update({f"mu{j + 1}": mu[j] for j in range(NMU)})
    return out


def same_as_fit(X, v, spy, o):
    """The statement fit of this script against taq_audit_tools.fit, key by key."""
    old = A.fit(X, v, spy)
    for k, val in old.items():
        assert o[k] == val, (v, k, o[k], val)


def close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def part_a():
    D = A.load(None, "2005-01-01")
    w, B = "w30", 1000
    rng = np.random.default_rng(C.SEED + 1)
    X, spy, st = D["wide"][w], D["spy"], D["st"]
    T = len(st)
    ctrl = A.full_days(D, "control", w)
    bl = A.blocks(D, w)
    # the three lines of taq_audit_counts.inference, in the same order, so that the random draws are the same
    sets = {"control": [sorted(rng.choice(ctrl, size=T, replace=False)) for _ in range(B)],
            "pooled": [sorted(rng.choice(st + ctrl, size=T, replace=False)) for _ in range(B)],
            "matched": [[b[rng.integers(len(b))] for b in bl] for _ in range(B)]}
    old = pd.read_csv(os.path.join(A.RES, "inference_2005_w30.csv"))
    rows, checked = [], 0
    for v, label in ROWS_A:
        o = fit_mu(X.loc[st].values, v, spy)
        same_as_fit(X.loc[st].values, v, spy, o)
        rec = {"panel": "A", "row": label, "version": v, "sample": "2005 to 2025", "T": o["T"], "N": o["N"], "control_sets": B,
               "r_ER": o["r_ER"], "r_GR": o["r_GR"], "ER1": o["ER1"], "share_mu1": o["s1"], "V0": o["V0"]}
        rec.update({f"statement_mu{j}": o[f"mu{j}"] for j in range(1, NMU + 1)})
        for name in ["control", "matched"]:
            ref = pd.DataFrame([fit_mu(X.loc[s].values, v, spy) for s in sets[name]])
            line = old[(old["version"] == v) & (old["reference"] == name)].iloc[0]
            new = {**{f"stat_{k}": o[k] for k in ["r_ER", "r_GR", "ER1", "ER2", "ER3", "s1", "s2", "s3", "switch"]},
                   **{f"P_{k}": A.pvalue(ref[k], o[k]) for k in ["ER1", "ER2", "s1", "s2"]},
                   **{f"med_{k}": np.percentile(ref[k], 50) for k in ["ER1", "ER2", "s1", "s2"]},
                   **{f"p95_{k}": np.percentile(ref[k], 95) for k in ["ER1", "ER2", "s1", "s2"]},
                   "share_r0": (ref["r_ER"] == 0).mean(), "share_r1": (ref["r_ER"] == 1).mean(), "share_r2plus": (ref["r_ER"] >= 2).mean()}
            for k, val in new.items():
                if not close(val, line[k]):
                    sys.exit(f"FAIL panel A, version {v}, reference {name}, column {k}: now {val!r}, earlier {line[k]!r}")
                checked += 1
            if name == "control":
                rec.update({"control_share_r0": new["share_r0"], "control_median_share_mu1": new["med_s1"]})
                rec.update({f"control_median_mu{j}": ref[f"mu{j}"].median() for j in range(1, NMU + 1)})
                rec["control_median_V0"] = ref["V0"].median()
            else:
                rec.update({"P_ER1_matched": new["P_ER1"], "P_share_matched": new["P_s1"]})
        rows.append(rec)
        print(f"panel A, version {v}: {short(o)}")
    os.makedirs(SCRATCH, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(SCRATCH, "window_eigenvalues_part_a.csv"), index=False)
    print(f"panel A: {checked} numbers of inference_2005_w30.csv came out again (rows control and matched of versions d2, ds and e)")


def part_b():
    rng = np.random.default_rng(TP.SEED)
    u = pd.read_excel(os.path.join(paths.FED, "USMPD.xlsx"), "Statements")
    u["date"] = u["Date"].dt.strftime("%Y-%m-%d")
    u = u.set_index("date")
    d = pd.read_csv(os.path.join(A.TAQ, "windows_all.csv.gz"), usecols=["date", "set", "unscheduled", "id"] + A.WINDOWS)
    targets = pd.read_csv(os.path.join(A.TAQ, "targets.csv"), dtype=str)
    # part 2 of taq_time_profile.main, line by line, so that the random draws are the same
    out = ["2. Counts in panels balanced inside each period. P: matched-block permutation inside the group, 500 draws. Control: 200 control sets of the same T."]
    rows = []
    for start, end in TP.PERIODS:
        D = TP.load_from(d, targets, start, end)
        X, spy, st = D["wide"]["w30"], D["spy"], D["st"]
        ctrl = A.full_days(D, "control", "w30")
        bl = {b[0]: b for b in A.blocks(D, "w30")}
        sepd = [x for x in st if u.loc[x, "SEP"] == 1 and x >= "2013-03-01"]
        out.append(f"   {start[:4]} to {end[:4]}: N = {len(D['ids'])}, control days {len(ctrl)}")
        for name, days in [("all statement days", st), ("SEP in the window", sepd), ("other statement days", [x for x in st if x not in sepd])]:
            if len(days) < 12 or (name != "all statement days" and len(days) == len(st)):
                continue
            o = fit_mu(X.loc[days].values, "e", spy)
            same_as_fit(X.loc[days].values, "e", spy, o)
            ref = pd.DataFrame([fit_mu(X.loc[[bl[x][rng.integers(len(bl[x]))] for x in days]].values, "e", spy) for _ in range(500)])
            cr = pd.DataFrame([fit_mu(X.loc[sorted(rng.choice(ctrl, size=len(days), replace=False))].values, "e", spy) for _ in range(200)])
            out.append(f"      {name} (T = {len(days)}): {short(o)} | P: ER1 {A.pvalue(ref['ER1'], o['ER1']):.3f}, share {A.pvalue(ref['s1'], o['s1']):.3f} "
                       f"| control: r_ER = 0 in {(cr['r_ER'] == 0).mean():.0%}, share median {cr['s1'].median():.3f}, 95th {cr['s1'].quantile(0.95):.3f}")
            if name == "all statement days" and (start, end) in ROWS_B:
                rec = {"panel": "B", "row": f"{start[:4]} to {end[:4]}", "version": "e", "sample": f"{start[:4]} to {end[:4]}", "T": o["T"], "N": o["N"],
                       "control_sets": 200, "r_ER": o["r_ER"], "r_GR": o["r_GR"], "ER1": o["ER1"], "share_mu1": o["s1"], "V0": o["V0"]}
                rec.update({f"statement_mu{j}": o[f"mu{j}"] for j in range(1, NMU + 1)})
                rec.update({"control_share_r0": (cr["r_ER"] == 0).mean(), "control_median_share_mu1": cr["s1"].median()})
                rec.update({f"control_median_mu{j}": cr[f"mu{j}"].median() for j in range(1, NMU + 1)})
                rec["control_median_V0"] = cr["V0"].median()
                rec.update({"P_ER1_matched": A.pvalue(ref["ER1"], o["ER1"]), "P_share_matched": A.pvalue(ref["s1"], o["s1"])})
                rows.append(rec)
    txt = open(os.path.join(A.RES, "time_profile.txt")).read().split("\n")
    i = txt.index(out[0])
    earlier = txt[i:i + len(out)]
    for a, b in zip(out, earlier):
        if a != b:
            sys.exit("FAIL panel B: a line of part 2 of time_profile.txt did not come out again\n  now:     " + a + "\n  earlier: " + b)
    assert txt[i + len(out)] == "", "part 2 of time_profile.txt has more lines than this run"
    os.makedirs(SCRATCH, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(SCRATCH, "window_eigenvalues_part_b.csv"), index=False)
    print("\n".join(out))
    print(f"panel B: all {len(out)} lines of part 2 of time_profile.txt came out again, character by character")


def write():
    a = pd.read_csv(os.path.join(SCRATCH, "window_eigenvalues_part_a.csv"))
    b = pd.read_csv(os.path.join(SCRATCH, "window_eigenvalues_part_b.csv"))
    t = pd.concat([a, b], ignore_index=True)
    os.makedirs(OUT, exist_ok=True)
    t.to_csv(os.path.join(OUT, "window_eigenvalues.csv"), index=False)
    L = ["Eigenvalues of the 30-minute panels (Table 3 of the term paper, version 7). Script: code/paper_v7_eigenvalues.py (steps a, b, write).",
         "Data: data_wrds/taq/windows_all.csv.gz, window w30 (10 minutes before the statement to 20 minutes after it), log returns in percent.",
         "Panels and versions as in taq_audit_tools.py: each series is regressed on SPY and SPY is dropped; then",
         "   d2 = double demeaning; ds = each residual series scaled to unit standard deviation, then double demeaning;",
         "   e = each day's cross-section of residuals scaled to unit standard deviation, then double demeaning.",
         "mu_j is the j-th largest eigenvalue of X X'/(N T), equation (3) of the paper. N is the number of series after SPY is dropped.",
         "Statement days: the eigenvalues of the panel of the T scheduled statement days.",
         "Control days: the median of each eigenvalue over random sets of T control days. These are the same sets as in the earlier runs:",
         "   panel A: the 1,000 control sets of taq_audit_counts.py --stage inference (seed 20261110), results/taq_audit_2026-11-10/inference_2005_w30.csv;",
         "   panel B: the 200 control sets of taq_time_profile.py, part 2 (seed 20261120), results/taq_audit_2026-11-10/time_profile.txt.",
         "Before the eigenvalues were written, this script checked that the earlier numbers come out again:",
         "   panel A: every column of the rows control and matched of inference_2005_w30.csv for versions d2, ds and e (to 9 digits);",
         "   panel B: every line of part 2 of time_profile.txt, character by character.",
         "The table shows the eigenvalues times 100. The csv file has them without the factor 100, with full precision.",
         "sum = sum of all eigenvalues (so mu_1 / sum is the share of the first eigenvalue).", ""]
    head = (f"   {'row':30s} {'T':>4s} {'N':>4s} | " + " ".join(f"{'mu' + str(j):>7s}" for j in range(1, NMU + 1)) + f" {'sum':>7s} | "
            + " ".join(f"{'mu' + str(j):>7s}" for j in range(1, NMU + 1)) + f" {'sum':>7s} {'sets':>5s} | share of mu1")
    over = (f"   {'':30s} {'':4s} {'':4s} | {'statement days, times 100':<39s} | {'control days, median over the sets, times 100':<45s} | statement, control median")
    for panel, title in [("A", "Panel A. All statement days, 2005 to 2025 (the panel from 2005)"), ("B", "Panel B. By period, each day scaled (version e), panels balanced inside each period")]:
        L += [title, over, head]
        for _, r in t[t["panel"] == panel].iterrows():
            s = " ".join(f"{100 * r[f'statement_mu{j}']:7.2f}" for j in range(1, NMU + 1))
            c = " ".join(f"{100 * r[f'control_median_mu{j}']:7.2f}" for j in range(1, NMU + 1))
            L.append(f"   {r['row']:30s} {int(r['T']):4d} {int(r['N']):4d} | {s} {100 * r['V0']:7.2f} | {c} {100 * r['control_median_V0']:7.2f} {int(r['control_sets']):5d} | "
                     f"{r['share_mu1']:.3f}, {r['control_median_share_mu1']:.3f}")
        L.append("")
    L.append("Check of the definition: for every row, statement mu1 divided by the sum equals the share of the first eigenvalue of the earlier output.")
    for _, r in t.iterrows():
        assert close(r["statement_mu1"] / r["V0"], r["share_mu1"])
    open(os.path.join(OUT, "window_eigenvalues.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"a": part_a, "b": part_b, "write": write}[sys.argv[1]]()
