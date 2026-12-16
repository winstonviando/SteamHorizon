"""Lift test: how accurate is the predicted effect of an event on players, on games the model never saw?

For an isolated patch/sale we compare
  predicted lift  = model(with the event) - model(same month, no events)
  actual lift     = what really happened - what the no-event model expected
Two ways to get "what would have happened":
  peer      : the no-event expectation of the game's peer group (genre|mode|price x life stage x calendar month)
  own-quiet : same, plus the game's own typical gap in its quiet (no-event) months
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import clusters
import panel as pnl
import sustain
import validate as V

TAG = {"patch": "Patch", "sale": "Sale (>=50% of month)"}


def _prep(panel, raw):
    C = clusters.build(panel, raw)["panel"][["g", "mo", "cluster"]]
    d, cols, abc = V._build(panel)
    d = d.merge(C, on=["g", "mo"], how="left")
    d["stage"] = sustain.stage_index(d.age.to_numpy())
    d["cell"] = d.stage.astype(str) + "|" + d.cluster.astype(str)
    d["cm"] = d.cal_month.astype(str)
    return d.sort_values(["g", "mo"]).reset_index(drop=True), cols


def _design(df, cells, cms, cols, use_ev):
    ns = len(sustain.STAGES)
    X = [(df.stage.values[:, None] == np.arange(ns)[None, :]).astype(float),
         (df.cell.values[:, None] == np.array(cells)[None, :]).astype(float),
         (df.cm.values[:, None] == np.array(cms[1:])[None, :]).astype(float)]
    if use_ev:
        X.append(df[cols].fillna(0).values)
    return np.hstack(X)


def _fit(tr, cells, cms, cols, shrink=30):
    A = _design(tr, cells, cms, cols, True)
    ns = len(sustain.STAGES)
    lam = np.zeros(A.shape[1]); lam[ns:ns + len(cells)] = shrink
    return np.linalg.solve(A.T @ A + np.diag(lam) + 1e-8 * np.eye(A.shape[1]), A.T @ tr.y.values)


def run(panel, raw, seeds=(0, 1, 2, 3, 4)) -> pd.DataFrame:
    d, cols, = _prep(panel, raw)
    cells = sorted(d.cell.unique()); cms = sorted(d.cm.unique())
    evcols = {e: [c for c in cols if c.startswith(e + "_")] for e in ("patch", "sale")}
    allrows = []
    for seed in seeds:
        gid = pd.Series(np.random.default_rng(seed).permutation(d.g.nunique()), index=d.g.unique())
        grp = d.g.map(gid).values
        for tr, te in GroupKFold(5).split(d, groups=grp):
            T, E = d.iloc[tr], d.iloc[te].copy()
            b = _fit(T, cells, cms, cols)
            Z = E.copy(); Z[cols] = 0.0
            E["p_ev"] = _design(E, cells, cms, cols, True) @ b
            E["p_zero"] = _design(Z, cells, cms, cols, True) @ b
            E["seed"] = seed
            allrows.append(E)
    R = pd.concat(allrows).sort_values(["seed", "g", "mo"]).reset_index(drop=True)
    R["lift_pred"] = R.p_ev - R.p_zero
    R["resid0"] = R.y - R.p_zero
    quiet = (R[cols].fillna(0).abs().sum(axis=1) == 0)
    R["q_resid"] = np.where(quiet, R.resid0, np.nan)
    R["own_base"] = R.groupby(["seed", "g"]).q_resid.transform("mean")
    R["own_n"] = R.groupby(["seed", "g"]).q_resid.transform("count")
    key = ["seed", "g"]
    gb = R.groupby(key)
    cons = lambda k: (gb.mo.shift(-k) - R.mo) == k   # month t+k exists next in sequence
    pa = (R.patch_0 > 0).astype(float); sa = (R.sale_0.fillna(0) >= 0.5).astype(float); sany = (R.sale_0.fillna(0) > 0.05).astype(float)
    R["pa"], R["sa"], R["sany"] = pa, sa, sany
    out = []
    for ev, ind, other in (("patch", "pa", "sany"), ("sale", "sa", "pa")):
        for w, lab in ((1, "same month"), (2, "months 0-1 combined")):
            g_ = R.groupby(key)
            ok = (R[ind] > 0)
            for k in (1, 2):                       # nothing else of this type in the 2 months before
                ok &= (g_[ind].shift(k).fillna(0) == 0)
            for k in range(0, w):                  # other event type absent in window
                ok &= (g_[other].shift(-k).fillna(0) == 0)
            for k in range(1, w + 1):              # same type absent right after the window
                ok &= (g_[ind].shift(-k).fillna(0) == 0)
            if w == 2:
                ok &= cons(1)
            ok &= (g_[other].shift(1).fillna(0) == 0)
            rows = R[ok].copy()
            if w == 2:
                nxt = {c: g_[c].shift(-1)[ok.values] for c in ("y", "lift_pred", "resid0")}
                rows["y"] = rows.y.values + nxt["y"].values
                rows["lift_pred"] = rows.lift_pred.values + nxt["lift_pred"].values
                rows["resid0"] = rows.resid0.values + nxt["resid0"].values
                rows["q_adj"] = 2 * rows.own_base
            else:
                rows["q_adj"] = rows.own_base
            rows = rows.dropna(subset=["lift_pred", "resid0"])
            for base, lab2 in (("peer", "peer baseline"), ("own", "game's own quiet months")):
                r = rows if base == "peer" else rows[rows.own_n >= 6]
                act = r.resid0 - (0 if base == "peer" else r.q_adj)
                for seed, s in r.assign(act=act).groupby("seed"):
                    pred = np.exp(s.lift_pred) - 1; a = np.exp(s.act) - 1
                    out.append({"Event": TAG[ev], "Window": lab, "Baseline": lab2, "seed": seed, "n": len(s),
                                "pred": 100 * (np.exp(s.lift_pred.mean()) - 1), "act": 100 * (np.exp(s.act.mean()) - 1),
                                "within10": 100 * ((a - pred).abs() <= .10).mean(),
                                "within20": 100 * ((a - pred).abs() <= .20).mean(),
                                "rose": 100 * (a > 0).mean()})
    return pd.DataFrame(out)


def summarize(res: pd.DataFrame) -> pd.DataFrame:
    s = res.groupby(["Event", "Window", "Baseline"]).agg(
        n=("n", "mean"), pred=("pred", "mean"), act=("act", "mean"), act_lo=("act", "min"), act_hi=("act", "max"),
        within10=("within10", "mean"), within20=("within20", "mean"), rose=("rose", "mean")).reset_index()
    s["gap"] = s.act - s.pred
    return s


# ----------------------------------------------------------------------------------------------
# Matched comparison: actual lift = event game vs REAL similar games in the SAME calendar month
# ----------------------------------------------------------------------------------------------
DETAIL: dict = {}


def _shift(T, col, k):
    """value of `col` for the same game k months later (k<0 = earlier); NaN if that month is missing."""
    s = T.set_index(["g", "mo"])[col]
    idx = pd.MultiIndex.from_arrays([T.g.values, T.mo.values + k])
    return s.reindex(idx).values


def matched(panel, raw, k_ctrl=10, seed=0, min_ctrl=3):
    C = clusters.build(panel, raw)["panel"][["g", "mo", "cluster"]]
    T = panel.merge(C, on=["g", "mo"], how="left").sort_values(["g", "mo"]).reset_index(drop=True)
    T = T[T.age >= 2].reset_index(drop=True)
    T["sale"] = T["sale"].fillna(np.nan)
    for k in (-1, -2, -3, -4):
        T[f"lc_m{-k}"] = _shift(T, "lc", k)
    for k in (-2, -1, 1, 2):
        T[f"patch_{k}"] = _shift(T, "patch", k); T[f"sale_{k}"] = _shift(T, "sale", k)
    for k in (1, 2):
        T[f"y_p{k}"] = _shift(T, "y", k)
    T["g1"] = T.y.shift(1).where(_shift(T, "lc", -1) == T.lc_m1)       # last month's growth (own)
    T["g1"] = T.lc_m1 - T.lc_m2                                         # growth t-2 -> t-1
    T["g3"] = T.lc_m1 - T.lc_m4                                         # growth over the last 3 months
    T["quiet_back"] = (T[["patch_-1", "patch_-2", "sale_-1", "sale_-2"]].fillna(9).abs().sum(axis=1) == 0)
    T["quiet_now"] = (T.patch.fillna(9) == 0) & (T.sale.fillna(9) <= 0.05)
    for w in (1, 2):
        ahead = ["patch_1", "sale_1"] if w == 2 else []
        T[f"quiet_fwd{w}"] = (T[ahead].fillna(9).abs().sum(axis=1) == 0) if ahead else True
    T["prev_lc"] = T.lc_m1
    # level-effect coefficients from a model fitted without the held-out games (5 folds)
    d, cols, abc = V._build(panel)
    gl = d.g.unique(); fold_of = {}
    for f, (tr, te) in enumerate(GroupKFold(5).split(d, groups=d.g)):
        for g_ in d.g.iloc[te].unique(): fold_of[g_] = f
    coef = {}
    for f in range(5):
        trn = d[d.g.map(fold_of) != f]
        _, b = V._fit(trn, cols, abc)
        coef[f] = {e: np.cumsum(b[[f"{e}_{k}" for k in range(V.K + 1)]].values) for e in ("patch", "sale")}
    T["fold"] = T.g.map(fold_of)
    T = T[T.fold.notna() & T.prev_lc.notna() & T.g1.notna() & T.g3.notna()].reset_index(drop=True)
    out, bal = [], []
    pools = {key: grp for key, grp in T.groupby(["mo"])}
    for ev, oth in (("patch", "sale"), ("sale", "patch")):
        for w in (1, 2):
            fut_ok = T[f"quiet_fwd{w}"] if w == 2 else True
            if ev == "patch":
                tr_ok = (T.patch == 1) & (T.sale.fillna(9) <= 0.05) & T.quiet_back & (fut_ok if w == 1 else ((T["patch_1"] == 0) & (T["sale_1"].fillna(9) <= 0.05)))
            else:
                tr_ok = (T.sale >= 0.5) & (T.patch == 0) & T.quiet_back & (fut_ok if w == 1 else ((T["patch_1"] == 0) & (T["sale_1"].fillna(9) <= 0.05)))
            tr_ok &= T.prev_ccu >= 50
            if w == 2:
                tr_ok &= T.y_p1.notna()
            treated = T[tr_ok]
            ctrl_ok = T.quiet_now & T.quiet_back & (T.prev_ccu >= 50)
            if w == 2:
                ctrl_ok &= ((T["patch_1"] == 0) & (T["sale_1"].fillna(9) <= 0.05)) & T.y_p1.notna()
            ctrl = T[ctrl_ok]
            cpool = {k_: g_ for k_, g_ in ctrl.groupby(["mo", "age_bucket"])}
            for variant in ("same month + group + life stage", "+ similar level and recent trend"):
                rows = []
                for r in treated.itertuples():
                    pool = cpool.get((r.mo, r.age_bucket))
                    if pool is None:
                        continue
                    pool = pool[pool.g != r.g]
                    same = pool[pool.cluster == r.cluster]
                    pool = same if len(same) >= min_ctrl else pool[pool.genre == r.genre]
                    if len(pool) < min_ctrl:
                        continue
                    if variant.startswith("+"):
                        dist = np.sqrt(((pool.prev_lc.values - r.prev_lc) / 0.7) ** 2 + ((pool.g3.values - r.g3) / 0.25) ** 2
                                       + ((pool.g1.values - r.g1) / 0.2) ** 2)
                        sel = pool.iloc[np.argsort(dist)[:k_ctrl]]
                        if np.sort(dist)[:k_ctrl].mean() > 3.0:
                            continue
                    else:
                        sel = pool.sample(min(k_ctrl, len(pool)), random_state=seed)
                    ty = r.y + (r.y_p1 if w == 2 else 0)
                    cy = (sel.y + (sel.y_p1 if w == 2 else 0)).mean()
                    frac = r.sale if ev == "sale" else 1.0
                    cc = coef[int(r.fold)][ev]
                    pred = cc[w - 1] * frac
                    rows.append((r.g, ty - cy, pred, r.prev_lc - sel.prev_lc.mean(), r.g3 - sel.g3.mean(), r.g1 - sel.g1.mean(), r.age,
                                 r.cluster, len(sel), getattr(r, "patch_n", np.nan), r.sale))
                if not rows:
                    continue
                a = pd.DataFrame(rows, columns=["g", "act", "pred", "d_level", "d_trend3", "d_trend1", "age", "cluster", "n_ctrl", "patch_n", "sale_frac"])
                DETAIL[(ev, w, variant)] = a
                A = np.exp(a.act) - 1; Pp = np.exp(a.pred) - 1
                gm = a.groupby("g").act.mean()
                # cluster bootstrap over games for the average actual lift
                rng = np.random.default_rng(1); gs = a.g.unique(); bs = []
                for _ in range(200):
                    pick = rng.choice(gs, len(gs)); bs.append(a.groupby("g").act.mean().reindex(pick).mean())
                lo, hi = np.percentile(bs, [2.5, 97.5])
                out.append({"Event": TAG[ev], "Window": "same month" if w == 1 else "months 0-1 combined", "Matching": variant,
                            "cases": len(a), "games": a.g.nunique(), "pred": 100 * (np.exp(a.pred.mean()) - 1),
                            "act": 100 * (np.exp(a.act.mean()) - 1), "act_lo": 100 * (np.exp(lo) - 1), "act_hi": 100 * (np.exp(hi) - 1),
                            "within10": 100 * ((A - Pp).abs() <= .10).mean(), "within20": 100 * ((A - Pp).abs() <= .20).mean(),
                            "rose": 100 * (A > 0).mean(),
                            "bal_trend3": a.d_trend3.mean(), "bal_level": a.d_level.mean()})
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------------------------
# Version 2: multi-patch months only, tiered matching (10 / 100 / 200 closest real games)
# ----------------------------------------------------------------------------------------------
MDETAIL: dict = {}
TIERS = (10, 100, 200)
SPAN = 2  # comparison games may come from up to 2 months either side of the event month


def _build_ev(p, events, K=4):
    d = p[(p.age >= 2) & (p.prev_ccu >= 50)].copy()
    d["pm"] = (d.patch_n >= 2).astype(float); d["ps"] = (d.patch_n == 1).astype(float)
    P = p.copy(); P["pm"] = (P.patch_n >= 2).astype(float); P["ps"] = (P.patch_n == 1).astype(float)
    d = d.dropna(subset=["y", "patch", "sale"])
    first = d.g.map(P.groupby("g").mo.min()).to_numpy()
    S = {e: P.set_index(["g", "mo"])[e] for e in events}
    cols = []
    for e in events:
        for k in range(K + 1):
            c = f"{e}_{k}"
            d[c] = d[e].to_numpy() if k == 0 else np.where(d.mo.to_numpy() - k < first, 0.0, pnl._lag(d, S[e], k))
            cols.append(c)
    d = d.dropna(subset=cols).reset_index(drop=True)
    ab = pd.get_dummies(d.age_bucket, drop_first=True, dtype=float); ab.columns = [f"ab{i}" for i in range(ab.shape[1])]
    return pd.concat([d, ab], axis=1), cols, list(ab.columns)


def _fit_ev(d, cols, abc):
    d = d.reset_index(drop=True); X = cols + abc
    M = sustain._absorb(d[["y"] + X].copy(), d, 12)
    return pd.Series(np.linalg.lstsq(M[X].values, M.y.values, rcond=None)[0], index=X)


def matched_multi(panel, raw, K=4):
    ev = ("ps", "pm", "sale")
    d, cols, abc = _build_ev(panel, ev, K)
    fold_of = {}
    for f, (tr, te) in enumerate(GroupKFold(5).split(d, groups=d.g)):
        for g_ in d.g.iloc[te].unique(): fold_of[g_] = f
    coef = {}
    for f in range(5):
        b = _fit_ev(d[d.g.map(fold_of) != f], cols, abc)
        coef[f] = {e: np.cumsum(b[[f"{e}_{k}" for k in range(K + 1)]].values) for e in ev}
    full = _fit_ev(d, cols, abc)
    fullc = {e: np.cumsum(full[[f"{e}_{k}" for k in range(K + 1)]].values) for e in ev}

    C = clusters.build(panel, raw)["panel"][["g", "mo", "cluster"]]
    T = panel.merge(C, on=["g", "mo"], how="left").sort_values(["g", "mo"]).reset_index(drop=True)
    T = T[T.age >= 2].reset_index(drop=True)
    for k in (-1, -2, -3, -4):
        T[f"lc_m{-k}"] = _shift(T, "lc", k)
    for k in (-2, -1, 1):
        T[f"patch_{k}"] = _shift(T, "patch", k); T[f"sale_{k}"] = _shift(T, "sale", k)
    T["y_p1"] = _shift(T, "y", 1)
    T["g1"] = T.lc_m1 - T.lc_m2; T["g3"] = T.lc_m1 - T.lc_m4; T["prev_lc"] = T.lc_m1
    T["quiet_back"] = (T[["patch_-1", "patch_-2", "sale_-1", "sale_-2"]].fillna(9).abs().sum(axis=1) == 0)
    T["quiet_now"] = (T.patch.fillna(9) == 0) & (T.sale.fillna(9) <= 0.05)
    T["fold"] = T.g.map(fold_of)
    T = T[T.fold.notna() & T.prev_lc.notna() & T.g1.notna() & T.g3.notna() & (T.prev_ccu >= 50)].reset_index(drop=True)
    T["genre_c"] = T.genre.astype(str)
    T["mode_c"] = T.cluster.astype(str).str.split(" \\| ").str[1]
    out, detail = [], {}
    for w in (1, 2):
        nxt_quiet = ((T["patch_1"] == 0) & (T["sale_1"].fillna(9) <= 0.05)) & T.y_p1.notna() if w == 2 else True
        treated = T[(T.patch_n >= 2) & (T.sale.fillna(9) <= 0.05) & T.quiet_back & nxt_quiet]
        ctrl = T[T.quiet_now & T.quiet_back & nxt_quiet]
        by_mo = {m: g_ for m, g_ in ctrl.groupby("mo")}
        res = {k: [] for k in TIERS}
        for r in treated.itertuples():
            near = [by_mo[m] for m in range(r.mo - SPAN, r.mo + SPAN + 1) if m in by_mo]
            if not near: continue
            pool = pd.concat(near)
            pool = pool[pool.g != r.g]
            if len(pool) < 30: continue
            dist = np.sqrt(((pool.prev_lc.values - r.prev_lc) / 0.7) ** 2 + ((pool.g3.values - r.g3) / 0.25) ** 2 +
                           ((pool.g1.values - r.g1) / 0.2) ** 2 + ((np.log1p(pool.age.values) - np.log1p(r.age)) / 0.5) ** 2 +
                           0.5 * np.abs(pool.mo.values - r.mo) + 1.5 * (pool.genre_c.values != r.genre_c) + 1.0 * (pool.mode_c.values != r.mode_c))
            order = np.argsort(dist)
            ty = r.y + (r.y_p1 if w == 2 else 0)
            cy_all = (pool.y + (pool.y_p1 if w == 2 else 0)).values
            for k in TIERS:
                sel = order[:min(k, len(order))]
                res[k].append((r.g, ty - cy_all[sel].mean(), coef[int(r.fold)]["pm"][w - 1], dist[sel].mean(), len(sel), r.age, r.mo))
        for k, rows in res.items():
            if not rows: continue
            a = pd.DataFrame(rows, columns=["g", "act", "pred", "dist", "n_ctrl", "age", "mo"])
            detail[(w, k)] = a
            A = np.exp(a.act) - 1; Pp = np.exp(a.pred) - 1
            rng = np.random.default_rng(1); gs = a.g.unique(); gm = a.groupby("g").act.mean(); bs = [gm.reindex(rng.choice(gs, len(gs))).mean() for _ in range(300)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            out.append({"Window": "same month" if w == 1 else "months 0-1 combined", "Compared with the closest": k,
                        "cases": len(a), "games": a.g.nunique(), "pred": 100 * (np.exp(a.pred.mean()) - 1),
                        "act": 100 * (np.exp(a.act.mean()) - 1), "act_lo": 100 * (np.exp(lo) - 1), "act_hi": 100 * (np.exp(hi) - 1),
                        "within10": 100 * ((A - Pp).abs() <= .10).mean(), "within20": 100 * ((A - Pp).abs() <= .20).mean(),
                        "rose": 100 * (A > 0).mean(), "mean_dist": a.dist.mean()})
    effects = pd.DataFrame([{"Type": lab, "Same month %": 100 * (np.exp(fullc[e][0]) - 1), "+1 month %": 100 * (np.exp(fullc[e][1]) - 1),
                             "+2 months %": 100 * (np.exp(fullc[e][2]) - 1)}
                            for e, lab in (("ps", "Single patch in the month"), ("pm", "2+ patches in the month"))])
    MDETAIL.clear(); MDETAIL.update(detail)
    return pd.DataFrame(out), effects


def run_matched(panel, raw):
    """For the app: (table, single-vs-multi effects)."""
    return matched_multi(panel, raw)


# ----------------------------------------------------------------------------------------------
# Sales: same matched comparison (10 / 100 / 200 closest real games)
# ----------------------------------------------------------------------------------------------
SDETAIL: dict = {}


def matched_sale(panel, raw, K=4):
    ev = ("ps", "pm", "sale")
    d, cols, abc = _build_ev(panel, ev, K)
    fold_of = {}
    for f, (tr, te) in enumerate(GroupKFold(5).split(d, groups=d.g)):
        for g_ in d.g.iloc[te].unique(): fold_of[g_] = f
    coef = {}
    for f in range(5):
        b = _fit_ev(d[d.g.map(fold_of) != f], cols, abc)
        coef[f] = np.cumsum(b[[f"sale_{k}" for k in range(K + 1)]].values)
    C = clusters.build(panel, raw)["panel"][["g", "mo", "cluster"]]
    T = panel.merge(C, on=["g", "mo"], how="left").sort_values(["g", "mo"]).reset_index(drop=True)
    T = T[T.age >= 2].reset_index(drop=True)
    for k in (-1, -2, -3, -4):
        T[f"lc_m{-k}"] = _shift(T, "lc", k)
    for k in (-1, 1):
        T[f"patch_{k}"] = _shift(T, "patch", k); T[f"sale_{k}"] = _shift(T, "sale", k)
    T["y_p1"] = _shift(T, "y", 1)
    T["g1"] = T.lc_m1 - T.lc_m2; T["g3"] = T.lc_m1 - T.lc_m4; T["prev_lc"] = T.lc_m1
    T["fold"] = T.g.map(fold_of)
    T = T[T.fold.notna() & T.prev_lc.notna() & T.g1.notna() & T.g3.notna() & (T.prev_ccu >= 50) & T.sale.notna()].reset_index(drop=True)
    T["genre_c"] = T.genre.astype(str); T["mode_c"] = T.cluster.astype(str).str.split(" \\| ").str[1]
    back_ok = (T["sale_-1"].fillna(9) <= 0.05) & (T["patch_-1"].fillna(9) == 0)
    out = []; SDETAIL.clear()
    for w in (1, 2):
        nxt = ((T["sale_1"].fillna(9) <= 0.05) & (T["patch_1"].fillna(9) == 0) & T.y_p1.notna()) if w == 2 else True
        ctrl = T[(T.sale <= 0.05) & (T.patch == 0) & back_ok & nxt]
        by_mo = {m: g_ for m, g_ in ctrl.groupby("mo")}
        for lab, lo, hi in (("Sale for half the month or more", 0.5, 1.01), ("Shorter sale (under half the month)", 0.05, 0.5)):
            treated = T[(T.sale >= lo) & (T.sale < hi) & (T.patch == 0) & back_ok & nxt]
            res = {k: [] for k in TIERS}
            for r in treated.itertuples():
                near = [by_mo[m] for m in range(r.mo - SPAN, r.mo + SPAN + 1) if m in by_mo]
                if not near: continue
                pool = pd.concat(near); pool = pool[pool.g != r.g]
                if len(pool) < 30: continue
                dist = np.sqrt(((pool.prev_lc.values - r.prev_lc) / 0.7) ** 2 + ((pool.g3.values - r.g3) / 0.25) ** 2 +
                               ((pool.g1.values - r.g1) / 0.2) ** 2 + ((np.log1p(pool.age.values) - np.log1p(r.age)) / 0.5) ** 2 +
                               0.5 * np.abs(pool.mo.values - r.mo) + 1.5 * (pool.genre_c.values != r.genre_c) + 1.0 * (pool.mode_c.values != r.mode_c))
                order = np.argsort(dist)
                ty = r.y + (r.y_p1 if w == 2 else 0)
                cy = (pool.y + (pool.y_p1 if w == 2 else 0)).values
                for k in TIERS:
                    sel = order[:min(k, len(order))]
                    res[k].append((r.g, ty - cy[sel].mean(), coef[int(r.fold)][w - 1] * r.sale, r.sale))
            for k, rows in res.items():
                if not rows: continue
                a = pd.DataFrame(rows, columns=["g", "act", "pred", "frac"])
                SDETAIL[(w, lab, k)] = a
                A = np.exp(a.act) - 1; Pp = np.exp(a.pred) - 1
                rng = np.random.default_rng(1); gs = a.g.unique(); gm = a.groupby("g").act.mean()
                bs = [gm.reindex(rng.choice(gs, len(gs))).mean() for _ in range(300)]
                l_, h_ = np.percentile(bs, [2.5, 97.5])
                out.append({"Sale type": lab, "Window": "same month" if w == 1 else "months 0-1 combined", "Compared with the closest": k,
                            "cases": len(a), "games": a.g.nunique(), "pred": 100 * (np.exp(a.pred.mean()) - 1),
                            "act": 100 * (np.exp(a.act.mean()) - 1), "act_lo": 100 * (np.exp(l_) - 1), "act_hi": 100 * (np.exp(h_) - 1),
                            "within20": 100 * ((A - Pp).abs() <= .20).mean(), "within50": 100 * ((A - Pp).abs() <= .50).mean(),
                            "rose": 100 * (A > 0).mean()})
    return pd.DataFrame(out)


def run_sale(panel, raw):
    """For the app: sale table + accuracy by how much of the month the sale covered."""
    SDETAIL.clear()
    tab = matched_sale(panel, raw)
    a = pd.concat([v.assign(win=w) for (w, lab, k), v in SDETAIL.items() if w == 1 and k == 100]) if SDETAIL else pd.DataFrame()
    bins = pd.DataFrame()
    if len(a):
        a["Sale length"] = pd.cut(a.frac, [0.05, .25, .5, .75, 1.01], labels=["Up to 25% of the month", "25% to 50%", "50% to 75%", "75% to 100%"], right=False)
        bins = a.groupby("Sale length", observed=True).apply(lambda x: pd.Series({
            "Cases": len(x), "Games": x.g.nunique(),
            "Predicted lift %": 100 * (np.exp(x.pred.mean()) - 1), "Actual lift %": 100 * (np.exp(x.act.mean()) - 1),
            "Actual / predicted": (np.exp(x.act.mean()) - 1) / (np.exp(x.pred.mean()) - 1)}), include_groups=False).reset_index()
    return tab, bins


def size_accuracy(pred, act):
    """100 - gap between predicted and actual lift, as a share of the actual lift (floored at 0)."""
    return float(max(0.0, 100 * (1 - abs(pred - act) / abs(act)))) if act else float("nan")


# ----------------------------------------------------------------------------------------------
# Patches in their real context: compared with similar games that patched as OFTEN before
# (frequency, runs and grouping are matched, no quiet period required)
# ----------------------------------------------------------------------------------------------
PDETAIL: dict = {}
FREQ_LABELS = ["rare (0-1 of last 12 months)", "occasional (2-5)", "frequent (6-9)", "constant (10-12)"]


def _freq_effects(panel):
    """Same-month patch lift by patch type x how often the game patched in the last 12 months (all games, game fixed effects)."""
    import statsmodels.api as sm
    d, cols, abc = V._build(panel)
    d = d.reset_index(drop=True)
    P = panel.set_index(["g", "mo"]); first = d.g.map(panel.groupby("g").mo.min()).to_numpy()
    lagm = np.column_stack([np.where(d.mo.to_numpy() - k < first, 0.0, np.nan_to_num(pnl._lag(d, P["patch"], k))) for k in range(1, 13)])
    d["freq12"] = lagm.sum(1); d["multi"] = (d.patch_n >= 2).astype(float); d["pat"] = d.patch_0
    d["fb"] = pd.cut(d.freq12, [-1, 1, 5, 9, 12], labels=FREQ_LABELS)
    others = [c for c in cols if c != "patch_0"]
    cn = []
    for fb in FREQ_LABELS:
        for mu in (0, 1):
            c = f"b_{fb}_{mu}"; d[c] = ((d.pat > 0) & (d.fb == fb) & (d.multi == mu)).astype(float); cn.append(c)
    X = cn + others + abc
    M = sustain._absorb(d[["y"] + X].copy(), d, 12)
    m = sm.OLS(M.y.values, M[X].values).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.g)[0]})
    par = pd.Series(m.params, index=X)
    return {(fb, mu): float(par[f"b_{fb}_{mu}"]) for fb in FREQ_LABELS for mu in (0, 1)}


def matched_profile(panel, raw, K=4, k_ctrl=100):
    ev = ("ps", "pm", "sale")
    d, cols, abc = _build_ev(panel, ev, K)
    fold_of = {}
    for f, (tr, te) in enumerate(GroupKFold(5).split(d, groups=d.g)):
        for g_ in d.g.iloc[te].unique(): fold_of[g_] = f
    coef = {}
    for f in range(5):
        b = _fit_ev(d[d.g.map(fold_of) != f], cols, abc)
        coef[f] = {e: np.cumsum(b[[f"{e}_{k}" for k in range(K + 1)]].values) for e in ("ps", "pm")}
    fe = _freq_effects(panel)
    C = clusters.build(panel, raw)["panel"][["g", "mo", "cluster"]]
    T = panel.merge(C, on=["g", "mo"], how="left").sort_values(["g", "mo"]).reset_index(drop=True)
    first = T.g.map(T.groupby("g").mo.min()).to_numpy()
    for k in range(1, 13):
        T[f"pl{k}"] = np.where(T.mo.to_numpy() - k < first, 0.0, np.nan_to_num(_shift(T, "patch", -k)))
    T["freq12"] = T[[f"pl{k}" for k in range(1, 13)]].sum(1)
    for k in (-1, -2, -3, -4):
        T[f"lc_m{-k}"] = _shift(T, "lc", k)
    T["g1"] = T.lc_m1 - T.lc_m2; T["g3"] = T.lc_m1 - T.lc_m4; T["prev_lc"] = T.lc_m1
    T = T[T.age >= 2].copy(); T["fold"] = T.g.map(fold_of)
    T = T[T.fold.notna() & T.prev_lc.notna() & T.g1.notna() & T.g3.notna() & (T.prev_ccu >= 50) & T.sale.notna()].reset_index(drop=True)
    T["genre_c"] = T.genre.astype(str); T["mode_c"] = T.cluster.astype(str).str.split(" \\| ").str[1]
    ctrl = T[(T.patch == 0) & (T.sale <= 0.05)]
    by_mo = {m: g_ for m, g_ in ctrl.groupby("mo")}
    treated = T[(T.patch == 1) & (T.sale <= 0.05)]
    rows = []
    for r in treated.itertuples():
        near = [by_mo[m] for m in range(r.mo - SPAN, r.mo + SPAN + 1) if m in by_mo]
        if not near: continue
        pool = pd.concat(near); pool = pool[pool.g != r.g]
        if len(pool) < 30: continue
        dist = np.sqrt(((pool.prev_lc.values - r.prev_lc) / 0.7) ** 2 + ((pool.g3.values - r.g3) / 0.25) ** 2 + ((pool.g1.values - r.g1) / 0.2) ** 2 +
                       ((np.log1p(pool.age.values) - np.log1p(r.age)) / 0.5) ** 2 + ((pool.freq12.values - r.freq12) / 2.0) ** 2 +
                       1.0 * (pool.pl1.values != r.pl1) + 0.5 * (pool.pl2.values != r.pl2) +
                       0.5 * np.abs(pool.mo.values - r.mo) + 1.5 * (pool.genre_c.values != r.genre_c) + 1.0 * (pool.mode_c.values != r.mode_c))
        sel = np.argsort(dist)[:k_ctrl]
        multi = r.patch_n >= 2
        fb = FREQ_LABELS[int(np.searchsorted([1, 5, 9, 12], r.freq12))]
        since = next((k for k in range(1, 13) if getattr(r, f"pl{k}") > 0), 13)
        rows.append((r.g, "2+ patches in the month" if multi else "Single patch", fb, r.y - pool.y.values[sel].mean(),
                     coef[int(r.fold)]["pm" if multi else "ps"][0], fe[(fb, 1 if multi else 0)],
                     r.mo, r.patch_n, r.freq12, r.pl1, since, r.age, r.prev_ccu, r.genre_c, r.cluster, int(r.fold)))
    a = pd.DataFrame(rows, columns=["g", "Type", "How often the game patches", "act", "pred_one", "pred_freq",
                                    "mo", "patch_n", "freq12", "prev_patched", "since", "age", "prev_ccu", "genre", "cluster", "fold"])
    PDETAIL.clear(); PDETAIL["a"] = a.copy()

    def summ(x, label_t, label_f):
        A = np.exp(x.act) - 1
        return {"Type": label_t, "How often the game patches": label_f, "Cases": len(x), "Games": x.g.nunique(),
                "Model (one number) %": 100 * (np.exp(x.pred_one.mean()) - 1),
                "Model (by patching frequency) %": 100 * (np.exp(x.pred_freq.mean()) - 1),
                "Actual lift % (similar real games)": 100 * (np.exp(x.act.mean()) - 1),
                "Within 20 pts % (one number)": 100 * ((A - (np.exp(x.pred_one) - 1)).abs() <= .2).mean(),
                "Within 20 pts % (by frequency)": 100 * ((A - (np.exp(x.pred_freq) - 1)).abs() <= .2).mean()}
    out = [summ(a, "All patch months", "all")]
    for t_ in ("2+ patches in the month", "Single patch"):
        out.append(summ(a[a.Type == t_], t_, "all"))
        for fb in FREQ_LABELS:
            s_ = a[(a.Type == t_) & (a["How often the game patches"] == fb)]
            if len(s_) >= 20:
                out.append(summ(s_, t_, fb))
    return pd.DataFrame(out)


def _range_rows(a, group_cols, label_fn, event, pred_col, lo_q=0.10, hi_q=0.90, reps=5):
    """80% range of individual lifts per group, and how often held-out events fell inside it (5-fold by game, repeated)."""
    rows = []
    for key, x in a.groupby(group_cols, observed=True):
        if len(x) < 30 or x.g.nunique() < 15:
            continue
        lift = (np.exp(x.act) - 1) * 100
        gs = x.g.unique(); cov = []
        for rep in range(reps):
            rng = np.random.default_rng(rep); fold = pd.Series(rng.integers(0, 5, len(gs)), index=gs); f = x.g.map(fold).values
            for k in range(5):
                tr, te = lift[f != k], lift[f == k]
                if len(tr) < 20 or len(te) == 0:
                    continue
                lo, hi = tr.quantile(lo_q), tr.quantile(hi_q)
                cov.append(((te >= lo) & (te <= hi)).mean())
        rows.append({"Event": event, "Group": label_fn(key), "Cases": len(x), "Games": x.g.nunique(),
                     "Typical lift % (median)": float(lift.median()), "Average lift %": float(lift.mean()),
                     "80% range: low %": float(lift.quantile(lo_q)), "80% range: high %": float(lift.quantile(hi_q)),
                     "Model's point estimate %": 100 * (np.exp(x[pred_col].mean()) - 1),
                     "Held-out events inside the range %": 100 * float(np.mean(cov)) if cov else float("nan"),
                     "Model estimate inside the range": bool(lift.quantile(lo_q) <= 100 * (np.exp(x[pred_col].mean()) - 1) <= lift.quantile(hi_q))})
    return rows


def range_accuracy(panel, raw):
    """Accuracy expressed as ranges: for each kind of event, the 80% range of real lifts in similar games and how often held-out events landed inside it."""
    matched_profile(panel, raw)
    a = PDETAIL["a"]
    rows = []
    a_all = a.assign(grp="All patch months")
    rows += _range_rows(a_all, "grp", lambda k: "Any patch month", "Patch", "pred_one")
    rows += _range_rows(a, "Type", lambda k: k, "Patch", "pred_one")
    rows += _range_rows(a, ["Type", "How often the game patches"], lambda k: f"{k[0]}, game patches {k[1]}", "Patch", "pred_freq")
    SDETAIL.clear(); run_sale(panel, raw)
    sa = pd.concat([v.assign(length=lab) for (w, lab, k), v in SDETAIL.items() if w == 1 and k == 100])
    sa["pred_one"] = sa["pred"]
    sa["Sale length"] = pd.cut(sa.frac, [0.05, .25, .5, .75, 1.01], labels=["up to 25% of the month", "25% to 50%", "50% to 75%", "75% to 100%"], right=False)
    rows += _range_rows(sa, "Sale length", lambda k: f"Sale covering {k}", "Sale", "pred_one")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# Two kinds of patch: routine vs content-like (latent types, not labelled in the data)
# ----------------------------------------------------------------------------------------------
def mixture_accuracy(panel, raw):
    """Fit a two-type model of patch lifts and test it on held-out games.
    Returns (types, predictability, comparison, oracle_text)."""
    from scipy.stats import norm
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.mixture import GaussianMixture
    matched_profile(panel, raw)
    a = PDETAIL["a"].reset_index(drop=True).copy()
    y = a.act.values
    g2 = GaussianMixture(2, n_init=5, random_state=0).fit(y.reshape(-1, 1))
    hi = int(np.argmax(g2.means_.ravel()))
    a["hi"] = (g2.predict_proba(y.reshape(-1, 1))[:, hi] > 0.5).astype(int)
    A = np.exp(a.act) - 1
    soft = g2.weights_[hi]
    types = []
    for lab, m in (("Routine patch", a.hi == 0), ("Content-like patch (big jump)", a.hi == 1)):
        x = A[m]
        types.append({"Type": lab, "Share of patch months %": 100 * m.mean(), "Cases": int(m.sum()),
                      "Typical lift % (median)": 100 * x.median(), "80% range: low %": 100 * x.quantile(.1), "80% range: high %": 100 * x.quantile(.9),
                      "Within 10 pts of its typical %": 100 * ((x - x.median()).abs() <= .1).mean(),
                      "Within 20 pts of its typical %": 100 * ((x - x.median()).abs() <= .2).mean()})
    types = pd.DataFrame(types)
    # what is known at the time of the patch
    a["multi"] = (a.patch_n >= 2).astype(float); a["pn"] = a.patch_n.clip(upper=6); a["lcc"] = np.log1p(a.prev_ccu)
    a["moy"] = pd.to_datetime(a.mo.map(lambda m: pd.Period(ordinal=int(m), freq="M").to_timestamp())).dt.month
    X = pd.concat([a[["multi", "pn", "freq12", "prev_patched", "since", "age", "lcc", "moy"]], pd.get_dummies(a.genre, dtype=float)], axis=1)
    pr = np.zeros(len(a))
    for tr, te in GroupKFold(5).split(X, groups=a.g):
        clf = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, random_state=0).fit(X.iloc[tr], a.hi.iloc[tr])
        pr[te] = clf.predict_proba(X.iloc[te])[:, 1]
    auc = roc_auc_score(a.hi, pr)
    pred = pd.DataFrame([
        {"What is known when the patch ships": "Everything we have (patch count, how often the game patches, gap since the last patch, age, size, genre, month)", "Predicts the type (AUC; 0.5 = guessing)": auc},
        {"What is known when the patch ships": "Number of patches in the month alone", "Predicts the type (AUC; 0.5 = guessing)": max(roc_auc_score(a.hi, a.pn), 1 - roc_auc_score(a.hi, a.pn))},
        {"What is known when the patch ships": "How often the game patches alone", "Predicts the type (AUC; 0.5 = guessing)": max(roc_auc_score(a.hi, a.freq12), 1 - roc_auc_score(a.hi, a.freq12))},
    ])
    share_multi = 100 * a[a.patch_n >= 2].hi.mean(); share_single = 100 * a[a.patch_n < 2].hi.mean()
    # held-out comparison of predictive distributions
    grid = np.linspace(-2.5, 3.5, 6001)
    qfun = lambda cdf, qs: np.array([np.interp(q, cdf, grid) for q in qs])
    pin = lambda yv, qv, q: np.maximum(q * (yv - qv), (q - 1) * (yv - qv))
    res = {m: {"lo": [], "med": [], "hi": [], "y": [], "ls": []} for m in ("One normal distribution", "Two-type model", "Two-type model + predicted type")}
    for tr, te in GroupKFold(5).split(a, groups=a.g):
        ytr, yte = y[tr], y[te]; n = len(te)
        mu, sd = ytr.mean(), ytr.std()
        for k, v in zip(("lo", "med", "hi"), norm.ppf([.1, .5, .9], mu, sd)):
            res["One normal distribution"][k] += [v] * n
        res["One normal distribution"]["y"] += list(yte); res["One normal distribution"]["ls"] += list(norm.logpdf(yte, mu, sd))
        g = GaussianMixture(2, n_init=3, random_state=0).fit(ytr.reshape(-1, 1))
        w, m_, s_ = g.weights_, g.means_.ravel(), np.sqrt(g.covariances_.ravel())
        cdf = sum(w[j] * norm.cdf(grid, m_[j], s_[j]) for j in range(2))
        for k, v in zip(("lo", "med", "hi"), qfun(cdf, [.1, .5, .9])):
            res["Two-type model"][k] += [v] * n
        res["Two-type model"]["y"] += list(yte); res["Two-type model"]["ls"] += list(np.log(sum(w[j] * norm.pdf(yte, m_[j], s_[j]) for j in range(2))))
        h = int(np.argmax(m_)); lab = (g.predict_proba(ytr.reshape(-1, 1))[:, h] > 0.5).astype(int)
        clf = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, random_state=0).fit(X.iloc[tr], lab)
        ph = np.clip(clf.predict_proba(X.iloc[te])[:, 1], 0.01, 0.99)
        mA, sA, mB, sB = ytr[lab == 0].mean(), ytr[lab == 0].std(), ytr[lab == 1].mean(), ytr[lab == 1].std()
        R = res["Two-type model + predicted type"]
        for p_, yy in zip(ph, yte):
            cdf = (1 - p_) * norm.cdf(grid, mA, sA) + p_ * norm.cdf(grid, mB, sB); qq = qfun(cdf, [.1, .5, .9])
            R["lo"].append(qq[0]); R["med"].append(qq[1]); R["hi"].append(qq[2]); R["y"].append(yy)
            R["ls"].append(np.log((1 - p_) * norm.pdf(yy, mA, sA) + p_ * norm.pdf(yy, mB, sB)))
    rows = []
    for m, r in res.items():
        yv, lo, me, hi_ = (np.array(r[k]) for k in ("y", "lo", "med", "hi"))
        Av, Pm = np.exp(yv) - 1, np.exp(me) - 1
        rows.append({"Model": m, "Held-out events inside the 80% range %": 100 * ((yv >= lo) & (yv <= hi_)).mean(),
                     "Average width of the range (pts)": 100 * np.mean(np.exp(hi_) - np.exp(lo)),
                     "Fit to the real shape (log score, higher = better)": float(np.mean(r["ls"])),
                     "Typical miss of the typical lift (pts)": 100 * np.median(np.abs(Av - Pm)),
                     "Within 10 pts %": 100 * (np.abs(Av - Pm) <= .1).mean(), "Within 20 pts %": 100 * (np.abs(Av - Pm) <= .2).mean()})
    comp = pd.DataFrame(rows)
    pm = np.where(a.hi == 1, A[a.hi == 1].median(), A[a.hi == 0].median())
    oracle = {"within10": 100 * ((A - pm).abs() <= .1).mean(), "within20": 100 * ((A - pm).abs() <= .2).mean(),
              "miss": 100 * np.median(np.abs(A - pm)), "share_multi": share_multi, "share_single": share_single, "auc": auc}
    return types, pred, comp, oracle
