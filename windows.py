"""windows.py - Patch effects over 3 / 6 / 12-month windows (not single months).

Each game's history is cut into non-overlapping windows. For each window:
  growth = average log players in the window minus average log players in the window before
  rate   = patches per month inside the window
One-off spikes are screened out: a window whose growth is far outside the game's own other
windows (robust z > 3) is flagged, because a jump that similar months of the same game do not
repeat is probably not the patches. The patch effect is a robust (Huber) regression with game
and calendar-period fixed effects. Accuracy is tested by comparing busy windows (>= 2 patches a
month) with the closest quiet look-alike windows (<= 0.5 a month) of OTHER games in the same
period, using predictions from models trained on other games (5 folds, grouped by game).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import GroupKFold

WINDOWS = (3, 6, 12)
HI_RATE, LO_RATE = 2.0, 0.5
TIERS = (10, 50, 100)
MIN_LEVEL = 50.0
SPIKE_Z = 3.0


def build_windows(p: pd.DataFrame, W: int) -> pd.DataFrame:
    rows, end = [], int(p.mo.max())
    for g, d in p.groupby("g"):
        d = d.set_index("mo")
        lo, hi = int(d.index.min()), int(d.index.max())
        full = d.reindex(range(lo, hi + 1))
        e = end
        while e - 2 * W + 1 >= lo:
            if e <= hi:
                cur, prv = full.loc[e - W + 1:e], full.loc[e - 2 * W + 1:e - W]
                if cur.lc.notna().sum() == W and prv.lc.notna().sum() == W and cur.patch_n.notna().sum() == W:
                    old = full.loc[e - 3 * W + 1:e - 2 * W].lc.mean() if e - 3 * W + 1 >= lo else np.nan
                    a = full.age.loc[e - W + 1]
                    rows.append(dict(
                        g=g, period=e, age=a if pd.notna(a) else np.nan, lvl=prv.lc.mean(),
                        growth=cur.lc.mean() - prv.lc.mean(), rate=cur.patch_n.sum() / W,
                        prev_rate=prv.patch_n.fillna(0).sum() / W, sale=cur.sale.fillna(0).mean(),
                        prev_g=prv.lc.mean() - old, genre=d.genre.iloc[0]))
            e -= W
    w = pd.DataFrame(rows)
    if w.empty:
        return w
    w = w[np.exp(w.lvl) > MIN_LEVEL].reset_index(drop=True)
    mad = w.groupby("g").growth.transform(lambda s: (s - s.median()).abs().median() + 1e-6)
    z = (w.growth - w.groupby("g").growth.transform("median")) / (1.4826 * mad.clip(lower=0.03))
    w["spike"] = z.abs() > SPIKE_Z
    w["x"] = np.log1p(w.rate)
    return w


def _absorb(M, w, iters=25):
    for _ in range(iters):
        for c in ("g", "period"):
            M = M - M.groupby(w[c].to_numpy()).transform("mean")
    return M


def _fit(dd):
    M = _absorb(dd[["growth", "x", "sale"]].copy(), dd)
    return sm.RLM(M.growth.values, M[["x", "sale"]].values, M=sm.robust.norms.HuberT()).fit().params


def _effects(w, W):
    out = []
    for name, dd in (("All windows", w), ("One-off spikes removed", w[~w.spike])):
        dd = dd.dropna(subset=["growth"]).reset_index(drop=True)
        M = _absorb(dd[["growth", "x", "sale"]].copy(), dd)
        A, yv = M[["x", "sale"]].values, M.growth.values
        b = sm.RLM(yv, A, M=sm.robust.norms.HuberT()).fit().params
        pred = np.zeros(len(dd))
        for tr, te in GroupKFold(5).split(dd, groups=dd.g):
            bt = _fit(dd.iloc[tr].reset_index(drop=True))
            pred[te] = dd.iloc[te][["x", "sale"]].values @ bt
        Mo = _absorb(pd.DataFrame({"y": dd.growth.values, "p": pred}), dd)
        r2 = 1 - ((Mo.y - Mo.p) ** 2).sum() / (Mo.y ** 2).sum()
        out.append({"Window (months)": W, "Windows used": name, "Cases": len(dd), "Spiky windows %": 100 * w.spike.mean(),
                    "Lift going from 1 to 3 patches/month %": 100 * (np.exp(b[0] * (np.log1p(3) - np.log1p(1))) - 1),
                    "Lift going from 2 to 4 patches/month %": 100 * (np.exp(b[0] * (np.log1p(4) - np.log1p(2))) - 1),
                    "Held-out R² %": 100 * r2, "_b": float(b[0])})
    return out


def _matched(w, W):
    w = w[~w.spike].dropna(subset=["growth", "prev_g", "age"]).reset_index(drop=True)
    oof = np.zeros(len(w))
    for tr, te in GroupKFold(5).split(w, groups=w.g):
        oof[te] = _fit(w.iloc[tr].reset_index(drop=True))[0]
    ctrl = w[w.rate <= LO_RATE]
    zf = ["lvl", "prev_g", "age"]
    mu, sd = w[zf].mean(), w[zf].std()
    rows = []
    for i in w.index[w.rate >= HI_RATE]:
        r = w.loc[i]
        c = ctrl[ctrl.period.between(r.period - W, r.period + W) & (ctrl.g != r.g)]
        if len(c) < max(TIERS):
            continue
        Z = ((c[zf] - mu) / sd).values
        z = ((r[zf].astype(float) - mu) / sd).values
        dist = np.sqrt(((Z - z) ** 2).sum(1) + (c.genre.values != r.genre) + 0.5 * np.abs(c.prev_rate.values - r.prev_rate))
        o = np.argsort(dist)
        row = dict(g=r.g, k_rate=r.rate)
        for k in TIERS:
            cc = c.iloc[o[:k]]
            row[f"a{k}"] = r.growth - cc.growth.mean()
            row[f"m{k}"] = r.growth - cc.growth.median()
            row[f"p{k}"] = oof[i] * (np.log1p(r.rate) - np.log1p(cc.rate).mean())
        rows.append(row)
    R = pd.DataFrame(rows)
    pct = lambda v: 100 * (np.exp(v) - 1)
    res = []
    for k in TIERS:
        if R.empty:
            continue
        a, m, pr = pct(R[f"a{k}"]), pct(R[f"m{k}"]), pct(R[f"p{k}"])
        err = (pr - a).abs()
        sz = 100 - abs(pr.mean() - a.mean()) / abs(a.mean()) * 100 if abs(a.mean()) >= 1 else np.nan
        res.append({"Window (months)": W, "Compared with the closest": k, "Cases": len(R), "Games": R.g.nunique(),
                    "Predicted lift %": pr.mean(), "Actual lift % (average)": a.mean(), "Actual lift % (typical, median)": m.median(),
                    "Size accuracy %": sz, "Single windows within 10 pts %": 100 * (err <= 10).mean(),
                    "Single windows within 20 pts %": 100 * (err <= 20).mean(),
                    "Actual 10th pct %": a.quantile(.1), "Actual 90th pct %": a.quantile(.9),
                    "Busy windows that beat look-alikes %": 100 * (R[f"a{k}"] > 0).mean()})
    g3 = R.groupby("g")["a100"].agg(lambda s: (s > 0).mean()) if len(R) else pd.Series(dtype=float)
    n3 = R.groupby("g").size() if len(R) else pd.Series(dtype=int)
    cons = (100 * (g3[n3 >= 3] > 0.5).mean(), int((n3 >= 3).sum())) if len(R) else (np.nan, 0)
    return res, cons


def run(p: pd.DataFrame) -> dict:
    eff, mt, cons, coefs = [], [], {}, {}
    for W in WINDOWS:
        w = build_windows(p, W)
        if len(w) < 500:
            continue
        e = _effects(w, W)
        eff += e
        coefs[W] = e[1]["_b"]
        r, c = _matched(w, W)
        mt += r
        cons[W] = c
    E = pd.DataFrame(eff).drop(columns="_b")
    M = pd.DataFrame(mt)
    return {"effects": E, "matched": M, "consistency": cons, "coef": coefs}


def lift_for_rate(res: dict, W: int, rate_from: float, rate_to: float) -> dict:
    """Lift in average players over a W-month window when patching at rate_to instead of rate_from (patches/month).
    Returns the model value (average), the typical (median) value and the 10th-90th percentile range, using the
    matched test's typical/average ratio and spread for that window length."""
    b = res["coef"].get(W)
    M = res["matched"]
    if b is None or M is None or M.empty:
        return {}
    avg = 100 * (np.exp(b * (np.log1p(rate_to) - np.log1p(rate_from))) - 1)
    m = M[(M["Window (months)"] == W) & (M["Compared with the closest"] == 100)]
    if m.empty:
        return {}
    m = m.iloc[0]
    ratio = float(m["Actual lift % (typical, median)"] / m["Actual lift % (average)"]) if m["Actual lift % (average)"] else 0.5
    ref = 100 * (np.exp(b * (np.log1p(3) - np.log1p(0.3))) - 1)   # scale of the matched test (busy vs quiet)
    s = avg / ref if ref else 0.0
    lo, hi = sorted([float(m["Actual 10th pct %"]) * s, float(m["Actual 90th pct %"]) * s])
    return {"average": avg, "typical": avg * ratio, "low": lo, "high": hi}
