"""Audit of the TAQ data steps (10 Nov 2026). Reads the minute bars again, day by day.

Checks, all written to results/taq_audit_2026-11-10/:
  prices   For every matched stock and day: the last TAQ trade price before 16:00 against the CRSP
           closing price of the same permno and day. A wrong symbol match shows up as a large gap.
  rules    How often the price rules of taq_windows.py bind at the minutes that the windows use:
           the 1 percent bad-print rule (median instead of last price) and the 10-minute stale rule.
  timing   The minute of the SPY volume burst against the USMPD time stamp (statement days), and the
           same on control days. This checks the event times and the time zone.

Run:  python3 taq_audit_data.py           (stops after about 140 seconds; run again to continue)
      python3 taq_audit_data.py --report   (when all days are done)
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

import paths
import taq_windows as W

TAQ = os.path.join(paths.ROOT, "data_wrds", "taq")
RES = os.path.join(paths.RESULTS, "taq_audit_2026-11-10")
STATE = os.path.join(paths.ROOT, "_scratch", "taq_audit_data_state.pkl")
OFFS = {"w15": (-5, 10), "w30": (-10, 20), "w60": (-15, 45), "pre30": (-50, -20)}


def one_day(r, universe, tick, crsp):
    day = r["date"]
    b = pd.read_csv(os.path.join(TAQ, "bars", f"bars_{day.replace('-', '')}.csv.gz"),
                    dtype={"sym_root": str, "sym_suffix": str}, keep_default_na=False)
    present = set(zip(b["sym_root"], b["sym_suffix"]))
    m, _ = W.match(day, universe, tick, present)
    ids = {k: f"P{v}" for k, v in m.items()}
    ids.update({(s, ""): f"E_{s}" for s in W.ETF_CLASS if (s, "") in present})
    b["id"] = [ids.get(k) for k in zip(b["sym_root"], b["sym_suffix"])]
    b = b[b["id"].notna()].copy()
    b["bad"] = (np.log(b["p_last"] / b["p_med"]).abs() > 0.01)
    start, e = W.hm(r["start"]), W.hm(r["event_time"])
    PL = b.pivot_table(index="mod", columns="id", values="p_last", aggfunc="last").reindex(range(start, W.CLOSE))
    BAD = b.pivot_table(index="mod", columns="id", values="bad", aggfunc="max").reindex(range(start, W.CLOSE))
    out = {"date": day, "set": r["set"], "n_ids": PL.shape[1], "bad_minutes": int(b["bad"].sum()), "minutes": len(b)}
    # price rules at the window end points (the price at clock time t is the bar of minute t - 1)
    age = PL.notna().astype(int)
    last_seen = pd.DataFrame(np.where(PL.notna(), np.arange(len(PL))[:, None], np.nan), index=PL.index, columns=PL.columns).ffill()
    stock = np.array([c.startswith("P") for c in PL.columns])
    for w, (a, z) in OFFS.items():
        for t in (e + a, e + z):
            i = t - 1
            if not (start <= i < W.CLOSE):
                continue
            k = i - start
            ag = k - last_seen.iloc[k].values                      # minutes since the last trade
            src = last_seen.iloc[k].values
            used_bad = np.array([bool(BAD.iloc[int(s), j]) if s == s else False for j, s in enumerate(src)])
            for name, msk in (("stock", stock), ("etf", ~stock)):
                out[f"{w}_{name}_n"] = out.get(f"{w}_{name}_n", 0) + int(msk.sum())
                out[f"{w}_{name}_fresh"] = out.get(f"{w}_{name}_fresh", 0) + int((ag[msk] == 0).sum())
                out[f"{w}_{name}_stale1to10"] = out.get(f"{w}_{name}_stale1to10", 0) + int(((ag[msk] >= 1) & (ag[msk] <= 10)).sum())
                out[f"{w}_{name}_missing"] = out.get(f"{w}_{name}_missing", 0) + int((~(ag[msk] <= 10)).sum())
                out[f"{w}_{name}_badrule"] = out.get(f"{w}_{name}_badrule", 0) + int((used_bad[msk] & (ag[msk] <= 10)).sum())
    # last trade before 16:00 against the CRSP close
    last = PL.ffill().iloc[-1]
    c = crsp[crsp["date"] == day].set_index("permno")["prc"].abs()
    gaps = []
    for col, p in last.items():
        if col.startswith("P") and p == p:
            q = c.get(int(col[1:]), np.nan)
            if q == q and q > 0:
                gaps.append((col, float(np.log(p / q))))
    out["gaps"] = gaps
    # SPY volume burst
    x = b[b["id"] == "E_SPY"].set_index("mod")["vol"].reindex(range(e - 30, e + 31)).fillna(0)
    base = x.loc[e - 30:e - 6].median()
    out["spy_peak_off"] = int(x.loc[e - 20:e + 20].idxmax() - e)
    out["spy_event_ratio"] = float(x.loc[e:e + 1].max() / base) if base > 0 else np.nan
    return out


def report(state):
    d = pd.DataFrame([{k: v for k, v in s.items() if k != "gaps"} for s in state.values()])
    g = pd.DataFrame([(s["date"], s["set"], i, x) for s in state.values() for i, x in s["gaps"]], columns=["date", "set", "id", "log_gap"])
    lines = [f"Data audit of the TAQ minute bars: {len(d)} days ({d['set'].value_counts().to_dict()}).", ""]
    lines.append("1. Last TAQ trade before 16:00 against the CRSP close, per matched stock and day")
    a = g["log_gap"].abs()
    lines.append(f"   stock-days compared: {len(g)}; median absolute gap {a.median() * 1e4:.1f} basis points; 99th percentile {a.quantile(.99) * 1e4:.0f} basis points")
    for thr in (0.01, 0.02, 0.05, 0.20):
        lines.append(f"   gap above {thr:.0%}: {int((a > thr).sum())} stock-days ({(a > thr).mean():.4%})")
    big = g[a > 0.05].sort_values("log_gap")
    lines.append("   stock-days with a gap above 5 percent: " + (", ".join(f"{r.date} {r.id} {r.log_gap:+.2f}" for r in big.itertuples()) or "none"))
    lines.append("")
    lines.append("2. Price rules at the window end points (share of security-endpoints)")
    for w in OFFS:
        for name in ("stock", "etf"):
            n = d[f"{w}_{name}_n"].sum()
            lines.append(f"   {w:5s} {name:5s}: trade in the same minute {d[f'{w}_{name}_fresh'].sum() / n:.1%}; price 1 to 10 minutes old "
                         f"{d[f'{w}_{name}_stale1to10'].sum() / n:.1%}; missing (older than 10 minutes or no trade) {d[f'{w}_{name}_missing'].sum() / n:.2%}; "
                         f"bad-print rule used {d[f'{w}_{name}_badrule'].sum() / n:.3%}")
    for s in ("statement", "control"):
        x = d[d["set"] == s]
        n = sum(x[f"w30_{k}_n"].sum() for k in ("stock", "etf"))
        lines.append(f"   w30, {s} days: bad-print rule used {sum(x[f'w30_{k}_badrule'].sum() for k in ('stock', 'etf')) / n:.3%}; "
                     f"missing {sum(x[f'w30_{k}_missing'].sum() for k in ('stock', 'etf')) / n:.2%}")
    lines.append(f"   minute bars where last and median price differ by more than 1 percent: {d['bad_minutes'].sum()} of {d['minutes'].sum()} "
                 f"({d['bad_minutes'].sum() / d['minutes'].sum():.4%})")
    lines.append("")
    lines.append("3. SPY volume: the minute of the largest volume within 20 minutes of the time stamp, minus the time stamp")
    for s in ("statement", "control"):
        x = d[d["set"] == s]
        o = x["spy_peak_off"]
        lines.append(f"   {s:9s}: at 0 or +1 minute {((o >= 0) & (o <= 1)).mean():.0%}; from -1 to +5 {((o >= -1) & (o <= 5)).mean():.0%}; "
                     f"later than +10 {(o > 10).mean():.0%}; earlier than -1 {(o < -1).mean():.0%}; "
                     f"volume in the stamped minute over the usual minute, median {x['spy_event_ratio'].median():.1f}")
    os.makedirs(RES, exist_ok=True)
    open(os.path.join(RES, "data_checks.txt"), "w").write("\n".join(lines) + "\n")
    d.to_csv(os.path.join(RES, "data_checks_by_day.csv"), index=False)
    g[g["log_gap"].abs() > 0.01].to_csv(os.path.join(RES, "price_gaps_above_1pct.csv"), index=False)
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--budget", type=float, default=140)
    a = ap.parse_args()
    state = pickle.load(open(STATE, "rb")) if os.path.exists(STATE) else {}
    if a.report:
        return report(state)
    t = pd.read_csv(os.path.join(TAQ, "targets.csv"), dtype=str)
    t = t[t["date"] >= "2005-01-01"]
    have = set(os.listdir(os.path.join(TAQ, "bars")))
    t = t[t["date"].map(lambda d: f"bars_{d.replace('-', '')}.csv.gz" in have)]
    universe = pd.read_csv(os.path.join(TAQ, "universe.csv.gz"), dtype={"date": str})
    tick = pd.read_csv(os.path.join(TAQ, "crsp_tickers.csv.gz"), dtype={"secinfostartdt": str, "secinfoenddt": str})
    todo = [r for r in t.to_dict("records") if r["date"] not in state]
    t0, n, crsp, year = time.time(), 0, None, None
    for r in sorted(todo, key=lambda r: r["date"]):
        if time.time() - t0 > a.budget:
            break
        if r["date"][:4] != year:
            year = r["date"][:4]
            need = set(x["date"] for x in todo if x["date"][:4] == year)
            c = pd.read_csv(os.path.join(paths.ROOT, "data_wrds", f"crsp_daily_{year}.csv.gz"), usecols=["permno", "date", "prc"])
            crsp = c[c["date"].isin(need)]
        state[r["date"]] = one_day(r, universe, tick, crsp)
        n += 1
    pickle.dump(state, open(STATE, "wb"))
    print(f"{n} days done in {time.time() - t0:.0f} s; {len(todo) - n} left")


if __name__ == "__main__":
    sys.exit(main())
