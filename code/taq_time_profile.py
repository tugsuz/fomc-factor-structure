"""When is the extra factor there? The time profile of the FOMC-window factor (10 Nov 2026).

The full-sample result (one factor beyond the market in the statement windows, none on control
days) hides a strong change over time. This script shows it in four ways, all in version e
(SPY regressed out, each day's cross-section scaled, double demeaning), window w30:
1. The mean share of a day's cross-section along the common loading vector, by year. The shares
   come from factor_days_e_2005.csv (stage usmpd): the loading vector is estimated without the day.
2. Counts in panels that are balanced inside each period (so N is larger than in the 2005 panel),
   for all statement days, the days with the projections (SEP) in the window, and the other days.
   P: matched-block permutation inside the group. Control: random control sets of the same T.
3. Are the loadings the same across periods? The first loading vector of the SEP days of 2013 to
   2019 against that of the SEP days of 2020 to 2025 (panel from 2013).
4. The factor score against the yield changes of the window (USMPD), by period.
5. Is the factor spanned by those yield changes? Each series is regressed on SPY and on the
   USMPD changes inside the period, and the count is taken on the residuals.

Run:  python3 taq_time_profile.py     Output: results/taq_audit_2026-11-10/time_profile.txt
"""
import os

import numpy as np
import pandas as pd

import paths
import taq_audit_tools as A
from factor_count_v2 import ahn_horenstein
from taq_audit_more import first_pc, ready, short, write

SEED = 20261120
PERIODS = [("2005-01-01", "2012-12-31"), ("2013-01-01", "2019-12-31"), ("2013-01-01", "2015-12-31"), ("2016-01-01", "2019-12-31"),
           ("2020-01-01", "2025-12-31"), ("2022-01-01", "2025-12-31")]


def load_from(d, targets, start, end):
    """As taq_audit_tools.load, from a frame that is already in memory."""
    d = d[(d["date"] >= start) & (d["date"] <= end)]
    st = sorted(d[(d["set"] == "statement") & (d["unscheduled"] == 0)]["date"].unique())
    s = d[d["date"].isin(st)].dropna(subset=A.WINDOWS)
    cnt = s.groupby("id")["date"].nunique()
    ids = sorted(cnt[cnt == len(st)].index)
    d = d[d["id"].isin(ids)]
    wide = {"w30": d.pivot(index="date", columns="id", values="w30").reindex(columns=ids)}
    sets = d.drop_duplicates("date").set_index("date")["set"]
    pair = targets[targets["set"] == "control"].set_index("date")["pair"]
    return {"wide": wide, "ids": ids, "st": st, "sets": sets, "pair": pair, "start": start,
            "spy": ids.index("E_SPY"), "is_stock": np.array([i.startswith("P") for i in ids])}


def main():
    rng = np.random.default_rng(SEED)
    u = pd.read_excel(os.path.join(paths.FED, "USMPD.xlsx"), "Statements")
    u["date"] = u["Date"].dt.strftime("%Y-%m-%d")
    u = u.set_index("date")
    out = ["The time profile of the FOMC-window factor. Version e, window w30.", ""]

    # 1. by year
    f = pd.read_csv(os.path.join(A.RES, "factor_days_e_2005.csv"))
    f["year"] = f["date"].str[:4].astype(int)
    f["sepw"] = (f["SEP"] == 1) & (f["date"] >= "2013-03-01")
    out.append("1. Mean share of a day's cross-section along the common loading vector, by year (panel from 2005, loadings without the day).")
    out.append("   For comparison: control days have a mean of about 0.05 with the same kind of loading vector (sep_only.txt).")
    out.append("   year: all statement days | days with SEP in the window | other days | mean absolute change of the 2-year yield, in percentage points")
    for y, g in f.groupby("year"):
        s, n = g.loc[g["sepw"], "day_share"], g.loc[~g["sepw"], "day_share"]
        out.append(f"   {y}: {g['day_share'].mean():.3f} | {s.mean() if len(s) else float('nan'):.3f} | {n.mean():.3f} | {g['UST2Y'].abs().mean():.3f}")
    out.append("")
    out.append("   By period: days, mean share (all, SEP in the window, other days)")
    for a, b in [(2005, 2008), (2009, 2012), (2013, 2015), (2016, 2019), (2020, 2021), (2022, 2025)]:
        g = f[(f["year"] >= a) & (f["year"] <= b)]
        s, n = g.loc[g["sepw"], "day_share"], g.loc[~g["sepw"], "day_share"]
        out.append(f"   {a} to {b}: {len(g)} days, {g['day_share'].mean():.3f}, {s.mean() if len(s) else float('nan'):.3f} ({len(s)} days), {n.mean():.3f} ({len(n)} days)")
    out.append("")

    # 2. period panels
    d = pd.read_csv(os.path.join(A.TAQ, "windows_all.csv.gz"), usecols=["date", "set", "unscheduled", "id"] + A.WINDOWS)
    targets = pd.read_csv(os.path.join(A.TAQ, "targets.csv"), dtype=str)
    out.append("2. Counts in panels balanced inside each period. P: matched-block permutation inside the group, 500 draws. Control: 200 control sets of the same T.")
    for start, end in PERIODS:
        D = load_from(d, targets, start, end)
        X, spy, st = D["wide"]["w30"], D["spy"], D["st"]
        ctrl = A.full_days(D, "control", "w30")
        bl = {b[0]: b for b in A.blocks(D, "w30")}
        sepd = [x for x in st if u.loc[x, "SEP"] == 1 and x >= "2013-03-01"]
        out.append(f"   {start[:4]} to {end[:4]}: N = {len(D['ids'])}, control days {len(ctrl)}")
        for name, days in [("all statement days", st), ("SEP in the window", sepd), ("other statement days", [x for x in st if x not in sepd])]:
            if len(days) < 12 or (name != "all statement days" and len(days) == len(st)):
                continue
            o = A.fit(X.loc[days].values, "e", spy)
            ref = pd.DataFrame([A.fit(X.loc[[bl[x][rng.integers(len(bl[x]))] for x in days]].values, "e", spy) for _ in range(500)])
            cr = pd.DataFrame([A.fit(X.loc[sorted(rng.choice(ctrl, size=len(days), replace=False))].values, "e", spy) for _ in range(200)])
            out.append(f"      {name} (T = {len(days)}): {short(o)} | P: ER1 {A.pvalue(ref['ER1'], o['ER1']):.3f}, share {A.pvalue(ref['s1'], o['s1']):.3f} "
                       f"| control: r_ER = 0 in {(cr['r_ER'] == 0).mean():.0%}, share median {cr['s1'].median():.3f}, 95th {cr['s1'].quantile(0.95):.3f}")
    out.append("")

    # 3. loadings across periods (panel from 2013)
    D = load_from(d, targets, "2013-01-01", "2025-12-31")
    X, spy, st = D["wide"]["w30"], D["spy"], D["st"]
    ids = [i for k, i in enumerate(D["ids"]) if k != spy]
    sepd = [x for x in st if u.loc[x, "SEP"] == 1 and x >= "2013-03-01"]
    g1, g2 = [x for x in sepd if x < "2020-01-01"], [x for x in sepd if x >= "2020-01-01"]
    n1, n2 = [x for x in st if x < "2020-01-01" and x not in sepd], [x for x in st if x >= "2020-01-01" and x not in sepd]
    ctrl = A.full_days(D, "control", "w30")
    vec = {}
    for name, days in [("SEP 2013 to 2019", g1), ("SEP 2020 to 2025", g2), ("no SEP 2013 to 2019", n1), ("no SEP 2020 to 2025", n2), ("control days", ctrl)]:
        Z = ready(X.loc[days].values, "e", spy)
        v = first_pc(Z)[1]
        v = v * (1 if v[ids.index("E_XLF")] > 0 else -1)
        vec[name] = (v, Z)
    out.append(f"3. Loadings across periods (panel from 2013, N = {len(D['ids'])}). Sign: XLF positive.")
    base = vec["SEP 2013 to 2019"][0]
    etf = [k for k, i in enumerate(ids) if i.startswith("E_")]
    for name, (v, Z) in vec.items():
        own = ((Z @ v) ** 2).sum() / (Z ** 2).sum()
        along = ((Z @ base) ** 2).sum() / (Z ** 2).sum()
        srt = sorted(etf, key=lambda k: v[k])
        out.append(f"   {name} ({len(Z)} days): own first share {own:.3f}; share along the loadings of SEP 2013 to 2019: {along:.3f}; cosine with them {abs(v @ base):.2f}; "
                   f"ETFs lowest {', '.join(f'{ids[k][2:]} {v[k]:+.2f}' for k in srt[:5])}; highest {', '.join(f'{ids[k][2:]} {v[k]:+.2f}' for k in srt[-5:])}")
    rnd = np.median([abs(base @ (lambda q: q / np.linalg.norm(q))(rng.standard_normal(len(base)))) for _ in range(2000)])
    out.append(f"   The cosine of two unrelated directions in this panel is about {rnd:.2f}.")
    out.append("")

    # 4. the factor score against yield changes, by period
    out.append("4. The factor score (panel from 2005, sign: banks up) against the USMPD changes in the window, by period.")
    out.append("   correlation with UST2Y, with UST10Y, with ED4; mean absolute change of UST2Y and UST10Y (percentage points); standard deviation of the score")
    for a, b in [(2005, 2012), (2013, 2019), (2020, 2025), (2022, 2025)]:
        g = f[(f["year"] >= a) & (f["year"] <= b)]
        out.append(f"   {a} to {b} ({len(g)} days): {np.corrcoef(g['score'], g['UST2Y'])[0, 1]:+.2f}, {np.corrcoef(g['score'], g['UST10Y'])[0, 1]:+.2f}, "
                   f"{np.corrcoef(g['score'], g['ED4'])[0, 1]:+.2f}; {g['UST2Y'].abs().mean():.3f}, {g['UST10Y'].abs().mean():.3f}; {g['score'].std():.2f}")
        s = g[g["sepw"]]
        if len(s) >= 10:
            out.append(f"      SEP in the window ({len(s)} days): {np.corrcoef(s['score'], s['UST2Y'])[0, 1]:+.2f}, {np.corrcoef(s['score'], s['UST10Y'])[0, 1]:+.2f}, "
                       f"{np.corrcoef(s['score'], s['ED4'])[0, 1]:+.2f}; {s['UST2Y'].abs().mean():.3f}, {s['UST10Y'].abs().mean():.3f}; {s['score'].std():.2f}")
    out.append("   The market in the same windows: correlation of the S&P 500 change with the UST2Y change (USMPD), and, in the period's own panel,")
    out.append("   the first eigenvalue share with the market left in (version a) on statement days and on control days (median of 200 sets).")
    for a, b in [(2005, 2012), (2013, 2019), (2020, 2025), (2022, 2025)]:
        g = f[(f["year"] >= a) & (f["year"] <= b)]
        D = load_from(d, targets, f"{a}-01-01", f"{b}-12-31")
        X, spy, st = D["wide"]["w30"], D["spy"], D["st"]
        ctrl = A.full_days(D, "control", "w30")
        o = A.fit(X.loc[st].values, "a", spy)
        cr = pd.DataFrame([A.fit(X.loc[sorted(rng.choice(ctrl, size=len(st), replace=False))].values, "a", spy) for _ in range(200)])
        beta = np.polyfit(g["UST2Y"], g["SP500"], 1)[0]
        out.append(f"   {a} to {b}: correlation {np.corrcoef(g['SP500'], g['UST2Y'])[0, 1]:+.2f}, slope {beta:+.1f} percent per percentage point; "
                   f"market share on statement days {o['s1']:.3f}, on control days {cr['s1'].median():.3f}; standard deviation of the S&P 500 change {g['SP500'].std():.2f} percent")
    out.append("")

    # 5. is the factor spanned by the yield changes of the window? By period, in the period's own panel.
    out.append("5. Is the factor spanned by the rate changes of the window? Each series is regressed on SPY and on the USMPD changes listed,")
    out.append("   over the statement days of the period. Then day scaling, double demeaning and the count (the count on the residuals).")
    for start, end in [("2013-01-01", "2019-12-31"), ("2020-01-01", "2025-12-31"), ("2005-01-01", "2012-12-31")]:
        D = load_from(d, targets, start, end)
        X, spy, st = D["wide"]["w30"], D["spy"], D["st"]
        M = X.loc[st].values
        ctrl = A.full_days(D, "control", "w30")
        cr = pd.DataFrame([A.fit(X.loc[sorted(rng.choice(ctrl, size=len(st), replace=False))].values, "e", spy) for _ in range(200)])
        Z = ready(M, "e", spy)
        score = first_pc(Z)[0]
        out.append(f"   {start[:4]} to {end[:4]} (T = {len(st)}, N = {len(D['ids'])}); control sets: r_ER = 0 in {(cr['r_ER'] == 0).mean():.0%}, share median {cr['s1'].median():.3f}, 95th {cr['s1'].quantile(0.95):.3f}")
        for cols in [[], ["UST2Y"], ["UST2Y", "UST10Y"], ["MP1", "ED4", "UST2Y", "UST10Y"], ["MP1", "ED4", "UST2Y", "UST10Y", "UST30Y", "DXY"]]:
            E = u.loc[st, cols].values.astype(float) if cols else np.zeros((len(st), 0))
            if not np.isfinite(E).all():
                out.append(f"      SPY + {', '.join(cols)}: a USMPD series has a missing value in this period")
                continue
            G = np.column_stack([np.ones(len(M)), M[:, spy], E])
            R = np.delete(M - G @ np.linalg.lstsq(G, M, rcond=None)[0], spy, axis=1)
            o = ahn_horenstein(A.day_scale(R), kmax=8, demean=True)
            line = f"      SPY{' + ' + ', '.join(cols) if cols else ' only'}: r_ER {o['r_er']} r_GR {o['r_gr']} ER(1) {o['er'][1]:.2f} ER(2) {o['er'][2]:.2f} shares {o['shares'][0]:.3f} {o['shares'][1]:.3f} switch {o['switch']:.2f}"
            if cols:
                Gs = np.column_stack([np.ones(len(M)), E])
                e = score - Gs @ np.linalg.lstsq(Gs, score, rcond=None)[0]
                line += f" | R squared of the factor score (SPY only version) on these changes: {1 - (e ** 2).sum() / ((score - score.mean()) ** 2).sum():.2f}"
            out.append(line)
    write("time_profile.txt", out)


if __name__ == "__main__":
    main()
