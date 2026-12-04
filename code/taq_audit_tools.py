"""Shared helpers for the audit of the TAQ FOMC-window work (10 Nov 2026).

The panel rule is the one of taq_counts.py: rows are the scheduled statement days, columns are
the securities with a return in every window on all of those days. The helpers below build the
panels once as wide matrices (days by securities), so that many day sets can be drawn fast.

Versions of a panel X (T days by N securities), all counted with factor_count_v2.ahn_horenstein:
  a    each series demeaned over days; the market stays in (as in taq_counts.py)
  b    double demeaning, the paper's recommendation (p. 1209)
  c    each day's cross-section demeaned and scaled to unit standard deviation, then series demeaned
  d    residuals of a regression of each series on SPY, SPY dropped; no cross-section demeaning
       (exactly what taq_counts.py did)
  d2   as d, then double demeaning (what the paper asks for)
  e    as d, then each day's cross-section of residuals scaled to unit standard deviation,
       then double demeaning. This takes out differences in volatility across days.
  f    residuals of a regression of each series on the cross-section mean of the day
       (footnote 3 of the paper: the time effect used as an estimated factor), double demeaning
  as   each series demeaned and scaled to unit standard deviation over days; the market stays in
  ds   as d, then each residual series scaled to unit standard deviation, then double demeaning
  es   as ds, then each day's cross-section scaled to unit standard deviation, then double demeaning
       (every series and every day has the same weight)
"""
import os

import numpy as np
import pandas as pd

import paths
from factor_count_v2 import ahn_horenstein

TAQ = os.path.join(paths.ROOT, "data_wrds", "taq")
RES = os.path.join(paths.RESULTS, "taq_audit_2026-11-10")
WINDOWS = ["w15", "w30", "w60", "pre30", "close"]
VERSIONS = ["a", "b", "c", "d", "d2", "e", "f", "as", "ds", "es"]
KMAX = 8


def load(windows_file=None, start="2005-01-01", end="2099-12-31"):
    """Returns a dict with the wide panels and the day lists for a sample from start to end."""
    f = windows_file or os.path.join(TAQ, "windows_all.csv.gz")
    d = pd.read_csv(f)
    d = d[(d["date"] >= start) & (d["date"] <= end)]
    st = sorted(d[(d["set"] == "statement") & (d["unscheduled"] == 0)]["date"].unique())
    s = d[d["date"].isin(st)].dropna(subset=WINDOWS)
    cnt = s.groupby("id")["date"].nunique()
    ids = sorted(cnt[cnt == len(st)].index)
    d = d[d["id"].isin(ids)]
    wide = {w: d.pivot(index="date", columns="id", values=w).reindex(columns=ids) for w in WINDOWS}
    sets = d.drop_duplicates("date").set_index("date")["set"]
    targets = pd.read_csv(os.path.join(TAQ, "targets.csv"), dtype=str)
    pair = targets[targets["set"] == "control"].set_index("date")["pair"]
    return {"wide": wide, "ids": ids, "st": st, "sets": sets, "pair": pair, "start": start,
            "spy": ids.index("E_SPY"), "is_stock": np.array([i.startswith("P") for i in ids])}


def full_days(D, setname, w):
    """Days of a set on which every security of the panel has a return in window w."""
    x = D["wide"][w]
    ok = x.notna().all(axis=1)
    return sorted(i for i in x.index[ok] if D["sets"][i] == setname)


def blocks(D, w):
    """Matched blocks: each scheduled statement day with its control days (one week before and
    after) that are complete in window w. Returns a list of lists, the statement day first."""
    ctrl = set(full_days(D, "control", w))
    by = {s: [s] for s in D["st"]}
    for c, s in D["pair"].items():
        if c in ctrl and s in by:
            by[s].append(c)
    return [by[s] for s in D["st"]]


def market_out(X, g):
    A = np.column_stack([np.ones(len(g)), g])
    return X - A @ np.linalg.lstsq(A, X, rcond=None)[0]


def day_scale(Z):
    Z = Z - Z.mean(1, keepdims=True)
    return Z / Z.std(1, ddof=1, keepdims=True)


def prep(X, v, spy, g=None):
    """The panel in version v and the demean flag for ahn_horenstein.
    spy is the column of SPY in X. If g is given, it is the market series and no column is dropped
    (used when X holds only a part of the panel, for example the stocks)."""
    X = np.asarray(X, float)
    if v == "a":
        return X - X.mean(0, keepdims=True), False
    if v == "b":
        return X, True
    if v == "c":
        Z = day_scale(X)
        return Z - Z.mean(0, keepdims=True), False
    if v == "f":
        return market_out(X, X.mean(1)), True
    if v == "as":
        Z = X - X.mean(0, keepdims=True)
        return Z / Z.std(0, ddof=1, keepdims=True), False
    R = market_out(X, g) if g is not None else np.delete(market_out(X, X[:, spy]), spy, axis=1)
    if v == "d":
        return R, False
    if v == "d2":
        return R, True
    if v == "e":
        return day_scale(R), True
    if v == "ds":
        return R / R.std(0, ddof=1, keepdims=True), True
    if v == "es":
        return day_scale(R / R.std(0, ddof=1, keepdims=True)), True
    raise ValueError(v)


def fit(X, v, spy, kmax=KMAX, g=None):
    Z, dd = prep(X, v, spy, g)
    o = ahn_horenstein(Z, kmax=kmax, demean=dd)
    er, sh = o["er"], o["shares"]
    return {"r_ER": o["r_er"], "r_GR": o["r_gr"], "ER1": er[1], "ER2": er[2], "ER3": er[3],
            "s1": sh[0], "s2": sh[1], "s3": sh[2], "switch": o["switch"]}


def pvalue(ref, obs):
    """Share of reference values at or above the observed one, with the observed one counted."""
    ref = np.asarray(ref, float)
    return (1 + np.sum(ref >= obs)) / (1 + len(ref))
