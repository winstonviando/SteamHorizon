"""Reliability checks for the patch / sale effect estimates.

Answers: how far can each effect number be trusted?
  1. stability   - re-estimate on random halves of the games
  2. time        - re-estimate before 2022 and from 2022
  3. placebo     - shuffle events across months inside each game (true effect must be ~0)
  4. calibration - do effects learned on other games predict held-out games? (slope 1 = exact)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import GroupKFold

import panel as pnl
import sustain

K = 6
KEYS = [("patch", 0), ("patch", 1), ("patch", 3), ("sale", 0), ("sale", 1)]


def _build(p: pd.DataFrame):
    d = p[(p.age >= 2) & (p.prev_ccu >= 50)].dropna(subset=["y", "patch", "sale"]).copy()
    first = d.g.map(p.groupby("g").mo.min()).to_numpy()
    S = {e: p.set_index(["g", "mo"])[e] for e in ("patch", "sale")}
    cols = []
    for e in ("patch", "sale"):
        for k in range(K + 1):
            c = f"{e}_{k}"
            d[c] = d[e].to_numpy() if k == 0 else np.where(d.mo.to_numpy() - k < first, 0.0, pnl._lag(d, S[e], k))
            cols.append(c)
    d = d.dropna(subset=cols).reset_index(drop=True)
    ab = pd.get_dummies(d.age_bucket, drop_first=True, dtype=float)
    ab.columns = [f"ab{i}" for i in range(ab.shape[1])]
    return pd.concat([d, ab], axis=1), cols, list(ab.columns)


def _fit(d, cols, abc):
    d = d.reset_index(drop=True)
    X = cols + abc
    M = sustain._absorb(d[["y"] + X].copy(), d, 12)
    b = pd.Series(np.linalg.lstsq(M[X].values, M.y.values, rcond=None)[0], index=X)
    out = {}
    for e in ("patch", "sale"):
        cum = np.cumsum(b[[f"{e}_{k}" for k in range(K + 1)]].values)
        for h in (0, 1, 3):
            out[(e, h)] = 100 * (np.exp(cum[h]) - 1)
    return out, b


def run(panel: pd.DataFrame, n_half: int = 10, n_placebo: int = 6, seed: int = 0) -> dict:
    d, cols, abc = _build(panel)
    full, _ = _fit(d, cols, abc)
    rng = np.random.default_rng(seed)
    gs = d.g.unique()
    halves = pd.DataFrame([_fit(d[d.g.isin(set(rng.choice(gs, len(gs) // 2, replace=False)))], cols, abc)[0]
                           for _ in range(n_half)])
    cut = pd.Period("2022-01", "M").ordinal
    early, late = d[d.mo < cut], d[d.mo >= cut]
    t_early, t_late = _fit(early, cols, abc)[0], _fit(late, cols, abc)[0]
    pl = []
    for i in range(n_placebo):
        p2 = panel.copy()
        r = np.random.default_rng(100 + i)
        for c in ("patch", "sale"):
            p2[c] = p2.groupby("g")[c].transform(lambda x: r.permutation(x.values))
        dd, cc, aa = _build(p2)
        pl.append(_fit(dd, cc, aa)[0])
    pl = pd.DataFrame(pl)
    pred = np.zeros(len(d))
    for tr, te in GroupKFold(5).split(d, groups=d.g):
        _, b = _fit(d.iloc[tr], cols, abc)
        pred[te] = d.iloc[te][cols].values @ b[cols].values
    M = sustain._absorb(pd.DataFrame({"y": d.y.values, "pred": pred}), d, 12)
    m = sm.OLS(M.y, M.pred).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.g)[0]})
    ci = m.conf_int().iloc[0]
    rows = []
    for e, h in KEYS:
        rows.append({
            "Event": "Patch" if e == "patch" else "Sale (full month)",
            "When": "Same month" if h == 0 else f"+{h} month" + ("s" if h > 1 else ""),
            "Estimate %": full[(e, h)],
            "Random halves: low %": halves[(e, h)].min(), "Random halves: high %": halves[(e, h)].max(),
            "Before 2022 %": t_early[(e, h)], "2022 and later %": t_late[(e, h)],
            "Placebo (should be 0) %": pl[(e, h)].mean(),
        })
    return {
        "table": pd.DataFrame(rows),
        "slope": float(m.params.iloc[0]), "slope_ci": (float(ci[0]), float(ci[1])),
        "r2": float(m.rsquared), "n_games": int(d.g.nunique()), "n_obs": int(len(d)),
        "n_early": int(early.g.nunique()), "n_late": int(late.g.nunique()),
    }
