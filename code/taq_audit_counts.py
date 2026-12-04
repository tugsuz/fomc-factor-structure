"""Audit of the TAQ factor counts, stage by stage (10 Nov 2026).

  python3 taq_audit_counts.py --stage reproduce     the numbers of taq_counts.py again, and the new versions
  python3 taq_audit_counts.py --stage inference     three reference distributions for the main statistics
  python3 taq_audit_counts.py --stage days          single-day influence and split-sample loadings
  python3 taq_audit_counts.py --stage variants      other ways to take the market out, other panels, kmax, mock
Add --start 2008-01-01 for the panel with more ETFs. Output: results/taq_audit_2026-11-10/.
Each stage runs in less than three minutes.
"""
import argparse
import os

import numpy as np
import pandas as pd

import taq_audit_tools as A
from factor_count_v2 import ahn_horenstein, bai_ng, onatski_ed

SEED = 20261109
STATS = ["r_ER", "ER1", "ER2", "s1", "s2"]


def write(name, lines):
    os.makedirs(A.RES, exist_ok=True)
    open(os.path.join(A.RES, name), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def row(o):
    return (f"r_ER {o['r_ER']} r_GR {o['r_GR']}  ER(1) {o['ER1']:.2f} ER(2) {o['ER2']:.2f} ER(3) {o['ER3']:.2f}  "
            f"shares {o['s1']:.3f} {o['s2']:.3f} {o['s3']:.3f}  switch {o['switch']:.2f}")


def reproduce(D, tag):
    """Same seed and draw order as taq_counts.py, so versions a to d must match its output."""
    rng = np.random.default_rng(SEED)
    T, spy = len(D["st"]), D["spy"]
    out = [f"Sample from {D['start']}: T = {T} scheduled statement days, N = {len(D['ids'])} "
           f"({int(D['is_stock'].sum())} stocks, {int((~D['is_stock']).sum())} ETFs).",
           "Control sets: 200 random sets of T control days, seed 20261109, drawn as in taq_counts.py.",
           "switch is the multiple of the mock eigenvalue at which the count moves between 0 and the best r >= 1.", ""]
    draws = {}
    for w in ["w30", "w15", "w60", "close", "pre30"]:          # the order of taq_counts.py
        p = A.full_days(D, "control", w)
        draws[w] = [sorted(rng.choice(p, size=T, replace=False)) for _ in range(200)]
    for w in ["w30", "w15", "pre30"]:
        X = D["wide"][w]
        out.append(f"Window {w}")
        for v in A.VERSIONS:
            ref = pd.DataFrame([A.fit(X.loc[dd].values, v, spy) for dd in draws[w]])
            o = A.fit(X.loc[D["st"]].values, v, spy)
            dist = ref["r_ER"].value_counts(normalize=True).sort_index().round(2).to_dict()
            out.append(f"  {v:3s} control median  r_ER {ref['r_ER'].median():.0f} {dist}  ER(1) {ref['ER1'].median():.2f} "
                       f"ER(2) {ref['ER2'].median():.2f}  shares {ref['s1'].median():.3f} {ref['s2'].median():.3f}  "
                       f"switch {ref['switch'].median():.2f}")
            P = {k: (ref[k] >= o[k]).mean() for k in ["ER1", "ER2", "s1", "s2"]}
            out.append(f"  {v:3s} statement       {row(o)}  P: ER1 {P['ER1']:.2f} ER2 {P['ER2']:.2f} s1 {P['s1']:.2f} s2 {P['s2']:.2f}")
        out.append("")
    write(f"reproduce_{tag}.txt", out)


def inference(D, tag, B=1000, w="w30"):
    """Three references for the statement panel.
    control  random sets of T control days (the reference used on 9 November)
    pooled   random sets of T days from statement and control days together (a permutation test)
    matched  in every block (a statement day and its one or two control days) one day is picked
             at random (a permutation test that keeps the calendar mix of the statement panel)
    """
    rng = np.random.default_rng(SEED + 1)
    X, spy, st = D["wide"][w], D["spy"], D["st"]
    T = len(st)
    ctrl = A.full_days(D, "control", w)
    bl = A.blocks(D, w)
    sizes = pd.Series([len(b) for b in bl]).value_counts().sort_index().to_dict()
    out = [f"Sample from {D['start']}, window {w}: T = {T}, N = {len(D['ids'])}. Control days complete in the window: {len(ctrl)}.",
           f"Matched blocks by size (statement day plus its control days): {sizes}.",
           f"{B} draws per reference. P = (1 + number of draws at or above the statement value) / (1 + {B}).",
           "For r_ER the columns show the share of draws with each count.", ""]
    sets = {"control": [sorted(rng.choice(ctrl, size=T, replace=False)) for _ in range(B)],
            "pooled": [sorted(rng.choice(st + ctrl, size=T, replace=False)) for _ in range(B)],
            "matched": [[b[rng.integers(len(b))] for b in bl] for _ in range(B)]}
    share_fomc = {k: np.mean([np.mean([d in set(st) for d in s]) for s in v[:200]]) for k, v in sets.items()}
    out.append("Share of true statement days in a drawn set: " + ", ".join(f"{k} {v:.2f}" for k, v in share_fomc.items()))
    out.append("")
    rows = []
    for v in ["a", "b", "c", "d", "d2", "e", "f", "ds"]:
        o = A.fit(X.loc[st].values, v, spy)
        out.append(f"Version {v}: statement  {row(o)}")
        for name, ss in sets.items():
            ref = pd.DataFrame([A.fit(X.loc[s].values, v, spy) for s in ss])
            dist = ref["r_ER"].value_counts(normalize=True).sort_index().round(2).to_dict()
            P = {k: A.pvalue(ref[k], o[k]) for k in ["ER1", "ER2", "s1", "s2"]}
            q = {k: np.percentile(ref[k], [50, 95]) for k in ["ER1", "ER2", "s1", "s2"]}
            out.append(f"   {name:8s} r_ER {dist}")
            out.append("            " + "  ".join(f"{k}: median {q[k][0]:.3f}, 95th {q[k][1]:.3f}, P {P[k]:.3f}" for k in P))
            rows.append({"start": D["start"], "window": w, "version": v, "reference": name, **{f"stat_{k}": o[k] for k in o},
                         **{f"P_{k}": P[k] for k in P}, **{f"med_{k}": q[k][0] for k in q}, **{f"p95_{k}": q[k][1] for k in q},
                         "share_r0": (ref["r_ER"] == 0).mean(), "share_r1": (ref["r_ER"] == 1).mean(),
                         "share_r2plus": (ref["r_ER"] >= 2).mean()})
        out.append("")
    pd.DataFrame(rows).to_csv(os.path.join(A.RES, f"inference_{tag}_{w}.csv"), index=False)
    write(f"inference_{tag}_{w}.txt", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--start", default="2005-01-01")
    ap.add_argument("--window", default="w30")
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--windows-file", default=None)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    D = A.load(a.windows_file, a.start)
    tag = a.tag or a.start[:4]
    if a.stage == "reproduce":
        reproduce(D, tag)
    elif a.stage == "inference":
        inference(D, tag, a.draws, a.window)
    else:
        import taq_audit_more as M
        getattr(M, a.stage)(D, tag)


if __name__ == "__main__":
    main()
