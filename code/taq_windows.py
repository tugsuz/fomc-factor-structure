"""Window returns around FOMC events from the TAQ minute bars (9 Nov 2026).

Input:  data_wrds/taq/bars/bars_<yyyymmdd>.csv.gz (taq_fomc_pull.py), targets.csv, universe.csv.gz,
        crsp_tickers.csv.gz
Output: data_wrds/taq/windows/win_<yyyymmdd>.csv.gz, one per day, and data_wrds/taq/windows_all.csv.gz

Steps for each day:
1. Match TAQ symbols to the day's 500 CRSP stocks. For a permno with ticker T and share class C,
   the first of these that traded is used: (T, C), (T, no suffix), and for five-letter Nasdaq
   tickers (first four letters, fifth letter), for example GOOGL is GOOG + L.
   ETFs keep their symbol (no suffix).
2. The price at clock time t is the last trade before t. Per minute we use the last trade price,
   or the median price of that minute when the two differ by more than 1 percent (a bad print).
   A price older than 10 minutes counts as missing.
3. Log returns in percent over these windows, with e the event time (in minutes):
     w15    e-5  to e+10
     w30    e-10 to e+20      (the standard window: Gurkaynak, Sack and Swanson 2005; USMPD)
     w60    e-15 to e+45
     pre30  e-50 to e-20      (same day, before the event: a same-day placebo)
     close  e-10 to 16:00     (covers the press conference)
   Control days use the clock time of the FOMC day they are paired with.

Run on the project files:  python3 taq_windows.py   (it stops after about 150 seconds and
continues where it stopped on the next run; then  python3 taq_windows.py --combine)
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

import paths
from taq_fomc_pull import ETFS

TAQ = os.path.join(paths.ROOT, "data_wrds", "taq")
WIN = os.path.join(TAQ, "windows")
WINDOWS = {"w15": (-5, 10), "w30": (-10, 20), "w60": (-15, 45), "pre30": (-50, -20), "close": (-10, None)}
ETF_CLASS = {s: k for k, v in ETFS.items() for s in v.split()}
STALE = 10
CLOSE = 960


def hm(x):
    h, m = x.split(":")
    return int(h) * 60 + int(m)


def match(day, universe, tick, present):
    u = universe[universe["date"] == day][["permno", "rank"]]
    t = tick[tick["permno"].isin(u["permno"]) & (tick["secinfostartdt"].str[:10] <= day)
             & (tick["secinfoenddt"].str[:10] >= day)].drop_duplicates("permno", keep="last")
    out = {}
    for p, T, C in zip(t["permno"], t["ticker"], t["shareclass"]):
        if not isinstance(T, str):
            continue
        T = T.strip().upper()
        C = C.strip().upper() if isinstance(C, str) else ""
        cands = ([(T, C)] if C else []) + [(T, "")] + ([(T[:4], T[4])] if len(T) == 5 else [])
        for c in cands:
            if c in present:
                out[c] = int(p)
                break
    # a TAQ symbol claimed by two permnos is dropped
    s = pd.Series(out)
    return {k: v for k, v in out.items() if (s == v).sum() == 1}, u.set_index("permno")["rank"]


def one_day(r, universe, tick):
    day = r["date"]
    b = pd.read_csv(os.path.join(TAQ, "bars", f"bars_{day.replace('-', '')}.csv.gz"),
                    dtype={"sym_root": str, "sym_suffix": str}, keep_default_na=False)
    present = set(zip(b["sym_root"], b["sym_suffix"]))
    m, ranks = match(day, universe, tick, present)
    ids = {k: f"P{v}" for k, v in m.items()}
    ids.update({(s, ""): f"E_{s}" for s in ETF_CLASS if (s, "") in present})
    b["id"] = [ids.get(k) for k in zip(b["sym_root"], b["sym_suffix"])]
    b = b[b["id"].notna()]
    bad = (np.log(b["p_last"] / b["p_med"]).abs() > 0.01)
    b["p"] = np.where(bad, b["p_med"], b["p_last"])
    start = hm(r["start"])
    P = b.pivot_table(index="mod", columns="id", values="p", aggfunc="last")
    P = P.reindex(range(start, CLOSE)).ffill(limit=STALE)
    e = hm(r["event_time"])

    def price(t):
        t = min(t, CLOSE)
        return P.loc[t - 1] if start <= t - 1 < CLOSE else pd.Series(np.nan, index=P.columns)

    out = pd.DataFrame(index=P.columns)
    for w, (a, z) in WINDOWS.items():
        p0, p1 = price(e + a), price(CLOSE if z is None else e + z)
        out[w] = 100 * np.log(p1 / p0)
    out.index.name = "id"
    out = out.reset_index()
    out["kind"] = np.where(out["id"].str.startswith("P"), "stock", "etf")
    out["permno"] = pd.to_numeric(out["id"].str[1:].where(out["kind"] == "stock"), errors="coerce")
    out["rank"] = out["permno"].map(ranks)
    out["etf_class"] = out["id"].str[2:].map(ETF_CLASS).where(out["kind"] == "etf")
    out["n_stocks_matched"] = len(m)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--combine", action="store_true")
    ap.add_argument("--budget", type=float, default=150)
    a = ap.parse_args()
    t = pd.read_csv(os.path.join(TAQ, "targets.csv"), dtype=str)
    t = t[t["date"] >= "2005-01-01"]
    have = set(os.listdir(os.path.join(TAQ, "bars")))
    t = t[t["date"].map(lambda d: f"bars_{d.replace('-', '')}.csv.gz" in have)]
    os.makedirs(WIN, exist_ok=True)
    if a.combine:
        parts = []
        for r in t.to_dict("records"):
            f = os.path.join(WIN, f"win_{r['date'].replace('-', '')}.csv.gz")
            d = pd.read_csv(f)
            d.insert(0, "date", r["date"])
            d.insert(1, "set", r["set"])
            d.insert(2, "event_time", r["event_time"])
            d.insert(3, "unscheduled", int(r["unscheduled"]))
            d.insert(4, "press_conf", int(r["press_conf"]))
            parts.append(d)
        d = pd.concat(parts)
        d.to_csv(os.path.join(TAQ, "windows_all.csv.gz"), index=False, compression="gzip")
        print(len(d), "rows,", d["date"].nunique(), "days")
        print(d.groupby("set")["date"].nunique().to_dict())
        print(d.groupby("date")["n_stocks_matched"].first().describe().round(1).to_dict())
        return
    universe = pd.read_csv(os.path.join(TAQ, "universe.csv.gz"), dtype={"date": str})
    tick = pd.read_csv(os.path.join(TAQ, "crsp_tickers.csv.gz"), dtype={"secinfostartdt": str, "secinfoenddt": str})
    t0, n = time.time(), 0
    todo = [r for r in t.to_dict("records")
            if not os.path.exists(os.path.join(WIN, f"win_{r['date'].replace('-', '')}.csv.gz"))]
    for r in todo:
        if time.time() - t0 > a.budget:
            break
        out = one_day(r, universe, tick)
        f = os.path.join(WIN, f"win_{r['date'].replace('-', '')}.csv.gz")
        out.to_csv(f + ".part", index=False, compression="gzip")
        os.replace(f + ".part", f)
        n += 1
    print(f"{n} days done in {time.time() - t0:.0f} s; {len(todo) - n} left")


if __name__ == "__main__":
    sys.exit(main())
