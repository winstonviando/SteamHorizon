"""Does the strength of a patch or sale depend on the game's static traits or on how often it patches?

Two questions, both answered on held-out games:

1. Is there a real difference?  A two-way fixed-effects model (game + calendar month) with the event effect
   interacted with one grouping at a time (genre, play mode, price tier, peer cluster, patching-frequency band).
   A cluster-robust Wald test asks whether the 4-month cumulative effect is the same in every group.

2. Does knowing the group make the estimate more accurate?  Out-of-fold (games held out, same folds as the matched
   tests): for every real patch month the group-specific same-month effect is compared with what similar real games
   actually did (lifttest.matched_profile).  Reported per group as size accuracy, and overall as the weighted
   absolute gap between predicted and actual group-average lift, for (a) one effect for everybody and (b) group effects,
   plain and shrunk toward the overall effect (groups with few events are pulled in).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import GroupKFold

import clusters
import lifttest
import panel as pnl
import sustain

K = 4                      # lags 0..3 are interacted
FREQ_BINS = [-1, 1, 5, 9, 12]
FREQ_LABELS = lifttest.FREQ_LABELS
MIN_EVENTS = 150           # a group needs this many patch months (50 sale months) to get its own effect
SHRINK_N = 300             # shrinkage strength: weight n / (n + SHRINK_N) on the group's own estimate
DIMS = ("genre", "mode", "price_tier", "cluster", "freq_band")
SALE_DIMS = ("genre", "mode", "price_tier")


def _static(panel, raw):
    c = clusters.build(panel, raw)["panel"]
    return c.groupby("g").agg(genre=("genre", "first"), mode=("mode", "first"), price_tier=("price_tier", "first"),
                              cluster=("cluster", "first"))


def _rows(panel, raw):
    """Estimation rows (game-months) with lag columns, group labels and the fold of each game."""
    d, cols, abc = lifttest._build_ev(panel, ("ps", "pm", "sale"), K)
    d = d.reset_index(drop=True)
    for k in range(K):
        d[f"P_{k}"] = d[f"ps_{k}"] + d[f"pm_{k}"]
    st = _static(panel, raw)
    d = d.drop(columns=[c for c in ("genre",) if c in d.columns]).merge(st, left_on="g", right_index=True, how="left")
    d["price_tier"] = d["price_tier"].fillna("Unknown")
    P = panel.set_index(["g", "mo"])["patch"]
    first = d["g"].map(panel.groupby("g")["mo"].min()).to_numpy()
    lagm = np.column_stack([np.where(d["mo"].to_numpy() - k < first, 0.0, np.nan_to_num(pnl._lag(d, P, k))) for k in range(1, 13)])
    d["freq12"] = lagm.sum(1)
    d["freq_band"] = pd.cut(d["freq12"], FREQ_BINS, labels=FREQ_LABELS).astype(str)
    fold_of = {}
    for f, (_, te) in enumerate(GroupKFold(5).split(d, groups=d["g"])):
        for g_ in d["g"].iloc[te].unique():
            fold_of[g_] = f
    d["fold"] = d["g"].map(fold_of)
    return d, abc


def _levels(d, dim, event_col, min_n):
    ev = d[d[event_col] > 0]
    n = ev[dim].value_counts()
    keep = [l for l in n.index if n[l] >= min_n and l not in ("nan", "(other)", "Other")]
    return keep, n


def _design(d, dim, levels, event, abc):
    """Interacted event lags for the listed levels; every other row's event lags go into one pooled 'rest' set."""
    cols = []
    out = d[["y"]].copy()
    for l in levels + ["__rest__"]:
        m = (d[dim] == l).to_numpy() if l != "__rest__" else ~d[dim].isin(levels).to_numpy()
        for k in range(K):
            c = f"{event}_{k}@{l}"
            out[c] = d[f"{event}_{k}"].to_numpy() * m
            cols.append(c)
    other = [e for e in ("P", "sale") if e != event]
    for e in other:
        for k in range(K):
            out[f"{e}_{k}"] = d[f"{e}_{k}"].to_numpy(); cols.append(f"{e}_{k}")
    for c in abc:
        out[c] = d[c].to_numpy(); cols.append(c)
    return out, cols


def _fit(d, dim, levels, event, abc, cluster_se=False):
    X, cols = _design(d, dim, levels, event, abc)
    M = sustain._absorb(X[["y"] + cols].copy(), d, 12)
    Xv = M[cols].to_numpy()
    if cluster_se:
        m = sm.OLS(M["y"].to_numpy(), Xv).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["g"])[0]})
        return m, cols
    beta = np.linalg.lstsq(Xv, M["y"].to_numpy(), rcond=None)[0]
    return pd.Series(beta, index=cols), cols


def _cum(par, event, l):
    return np.cumsum([par[f"{event}_{k}@{l}"] for k in range(K)])


def wald(d, dim, event, abc):
    """Test: is the cumulative (lags 0-3) effect the same in every group?  Returns (levels, table, chi2, df, p)."""
    min_n = MIN_EVENTS if event == "P" else 50
    ecol = "P_0" if event == "P" else "sale_0"
    levels, n = _levels(d, dim, ecol, min_n)
    if len(levels) < 2:
        return levels, None, np.nan, 0, np.nan
    m, cols = _fit(d, dim, levels, event, abc, cluster_se=True)
    par = pd.Series(m.params, index=cols)
    ci = {}
    V = pd.DataFrame(m.cov_params(), index=cols, columns=cols)
    rows = []
    for l in levels:
        idx = [f"{event}_{k}@{l}" for k in range(K)]
        cum = par[idx].sum(); se = float(np.sqrt(np.ones(K) @ V.loc[idx, idx].to_numpy() @ np.ones(K)))
        rows.append({"group": l, "events": int(n[l]), "same_month_%": 100 * (np.exp(par[idx[0]]) - 1),
                     "cumulative_4m_%": 100 * (np.exp(cum) - 1), "ci_low_%": 100 * (np.exp(cum - 1.96 * se) - 1),
                     "ci_high_%": 100 * (np.exp(cum + 1.96 * se) - 1)})
    # contrasts of each group's cumulative effect with the first group's
    R = np.zeros((len(levels) - 1, len(cols)))
    for i, l in enumerate(levels[1:]):
        for k in range(K):
            R[i, cols.index(f"{event}_{k}@{l}")] = 1.0
            R[i, cols.index(f"{event}_{k}@{levels[0]}")] = -1.0
    w = m.wald_test(R, scalar=True)
    return levels, pd.DataFrame(rows), float(w.statistic), len(levels) - 1, float(w.pvalue)


def sale_genre_cum(panel: pd.DataFrame, raw: pd.DataFrame, shrink_n: float = SHRINK_N) -> dict:
    """Cumulative sale effect (log points per fully discounted month, lags 0-3) for each genre with enough sale months,
    pulled toward the all-games effect when a genre has few sale months.  Used by the optimizer (out-of-fold the
    genre-specific sale lift was closer to similar real games than one effect for everybody, see run())."""
    d, abc = _rows(panel, raw)
    base, _ = _fit(d, "g", [], "sale", abc)
    g_all = np.cumsum([base[f"sale_{k}@__rest__"] for k in range(K)])
    levels, n = _levels(d, "genre", "sale_0", 50)
    out = {}
    if len(levels) >= 2:
        par, _ = _fit(d, "genre", levels, "sale", abc)
        for l in levels:
            w = n[l] / (n[l] + shrink_n)
            out[l] = w * _cum(par, "sale", l) + (1 - w) * g_all
    return {"genre": out, "overall": g_all}


def _oof_patch(d, dim, abc, a):
    """Out-of-fold same-month predictions for the real patch months in `a` (matched-test events)."""
    pred = np.full(len(a), np.nan); pred_g = np.full(len(a), np.nan); pred_s = np.full(len(a), np.nan)
    for f in range(5):
        tr = d[d["fold"] != f]
        levels, n = _levels(tr, dim, "P_0", MIN_EVENTS)
        base, _ = _fit(tr, "g", [], "P", abc)       # one effect for everybody (no interaction: all rows are '__rest__')
        b0 = base["P_0@__rest__"]
        mask = (a["fold"] == f).to_numpy()
        pred[mask] = b0
        if len(levels) >= 2:
            par, _ = _fit(tr, dim, levels, "P", abc)
            lab = a.loc[mask, dim].astype(str)
            own = np.array([par[f"P_0@{l}"] if l in levels else b0 for l in lab])
            nn = np.array([n[l] if l in levels else 0 for l in lab], float)
            pred_g[mask] = own
            pred_s[mask] = (nn / (nn + SHRINK_N)) * own + (1 - nn / (nn + SHRINK_N)) * b0
        else:
            pred_g[mask] = b0; pred_s[mask] = b0
    return pred, pred_g, pred_s


def _oof_sale(d, dim, abc, S):
    """Out-of-fold same-month sale predictions (effect per fully discounted month x share of the month on sale)."""
    pred_g = np.full(len(S), np.nan); pred_0 = np.full(len(S), np.nan)
    for f in range(5):
        tr = d[d["fold"] != f]
        base, _ = _fit(tr, "g", [], "sale", abc)
        b0 = base["sale_0@__rest__"]
        levels, n = _levels(tr, dim, "sale_0", 50)
        mask = (S["fold"] == f).to_numpy()
        pred_0[mask] = b0 * S.loc[mask, "frac"].to_numpy()
        if len(levels) >= 2:
            par, _ = _fit(tr, dim, levels, "sale", abc)
            own = np.array([par[f"sale_0@{l}"] if l in levels else b0 for l in S.loc[mask, dim].astype(str)])
            pred_g[mask] = own * S.loc[mask, "frac"].to_numpy()
        else:
            pred_g[mask] = pred_0[mask]
    return pred_0, pred_g


def _size_acc(p, act):
    return float(max(0.0, 100 * (1 - abs(p - act) / abs(act)))) if act else np.nan


def run(panel: pd.DataFrame, raw: pd.DataFrame) -> dict:
    d, abc = _rows(panel, raw)
    lifttest.matched_profile(panel, raw, k_ctrl=100)
    a = lifttest.PDETAIL["a"].copy()
    st = _static(panel, raw)
    a = a.merge(st[["mode", "price_tier"]], left_on=a["g"], right_index=True, how="left").drop(columns=["key_0"], errors="ignore")
    a["price_tier"] = a["price_tier"].fillna("Unknown")
    a["freq_band"] = a["How often the game patches"]
    out = {"tests": [], "groups": {}, "sale_tests": [], "sale_groups": {}, "n_events": len(a), "n_games": int(a["g"].nunique())}
    for dim in DIMS:
        levels, tab, chi2, df_, p = wald(d, dim, "P", abc)
        pred, pred_g, pred_s = _oof_patch(d, dim, abc, a)
        a[f"pred_glob"] = pred; a[f"pred_grp_{dim}"] = pred_g; a[f"pred_shr_{dim}"] = pred_s
        rows = []
        for l, x in a.groupby(dim):
            if len(x) < 30:
                continue
            act = 100 * (np.exp(x["act"].mean()) - 1)
            row = {"group": l, "events": len(x), "games": x["g"].nunique(), "actual_%": act}
            for key, col in (("global", "pred_glob"), ("group", f"pred_grp_{dim}"), ("shrunk", f"pred_shr_{dim}")):
                pv = 100 * (np.exp(x[col].mean()) - 1)
                row[f"{key}_pred_%"] = pv
                row[f"{key}_size_acc"] = _size_acc(pv, act)
            rows.append(row)
        g = pd.DataFrame(rows)
        if len(g):
            w = g["events"] / g["events"].sum()
            mae = {k: float((w * (g[f"{k}_pred_%"] - g["actual_%"]).abs()).sum()) for k in ("global", "group", "shrunk")}
            corr = float(np.corrcoef(g["group_pred_%"], g["actual_%"])[0, 1]) if len(g) > 2 else np.nan
        else:
            mae, corr = {"global": np.nan, "group": np.nan, "shrunk": np.nan}, np.nan
        out["tests"].append({"dimension": dim, "groups_tested": len(levels), "wald_chi2": chi2, "wald_df": df_, "p_value": p,
                             "gap_global_pts": mae["global"], "gap_group_pts": mae["group"], "gap_shrunk_pts": mae["shrunk"],
                             "corr_pred_actual": corr, "groups_scored": len(g)})
        out["groups"][dim] = {"effects": tab, "scored": g}
    out["tests"] = pd.DataFrame(out["tests"])
    # sales: is the effect different by group?  (no out-of-fold scoring: too few matched sale months)
    lifttest.run_sale(panel, raw)
    S = pd.concat([v.assign(kind=lab) for (w, lab, k), v in lifttest.SDETAIL.items() if w == 1 and k == 100], ignore_index=True)
    gf = d.groupby("g")["fold"].first()
    S = S.merge(st[["genre", "mode", "price_tier"]], left_on="g", right_index=True, how="left")
    S["fold"] = S["g"].map(gf); S = S.dropna(subset=["fold"]).reset_index(drop=True); S["fold"] = S["fold"].astype(int)
    S["price_tier"] = S["price_tier"].fillna("Unknown")
    for dim in SALE_DIMS:
        levels, tab, chi2, df_, p = wald(d, dim, "sale", abc)
        p0, pg = _oof_sale(d, dim, abc, S)
        rows = []
        for l, x in S.assign(p0=p0, pg=pg).groupby(dim):
            if len(x) < 20:
                continue
            act = 100 * (np.exp(x["act"].mean()) - 1)
            rows.append({"group": l, "events": len(x), "games": x["g"].nunique(), "actual_%": act,
                         "global_pred_%": 100 * (np.exp(x["p0"].mean()) - 1), "group_pred_%": 100 * (np.exp(x["pg"].mean()) - 1)})
        g = pd.DataFrame(rows)
        if len(g):
            g["global_size_acc"] = [_size_acc(a_, b_) for a_, b_ in zip(g["global_pred_%"], g["actual_%"])]
            g["group_size_acc"] = [_size_acc(a_, b_) for a_, b_ in zip(g["group_pred_%"], g["actual_%"])]
            w = g["events"] / g["events"].sum()
            gg = float((w * (g["global_pred_%"] - g["actual_%"]).abs()).sum()); gr = float((w * (g["group_pred_%"] - g["actual_%"]).abs()).sum())
        else:
            gg = gr = np.nan
        out["sale_tests"].append({"dimension": dim, "groups_tested": len(levels), "wald_chi2": chi2, "wald_df": df_, "p_value": p,
                                  "gap_global_pts": gg, "gap_group_pts": gr})
        out["sale_groups"][dim] = {"effects": tab, "scored": g}
    out["sale_tests"] = pd.DataFrame(out["sale_tests"])
    out["per_event"] = a
    return out


if __name__ == "__main__":
    import sys, warnings
    warnings.filterwarnings("ignore")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    raw = pd.read_csv(sys.argv[1]); p = pnl.build_panel(raw)
    R = run(p, raw)
    print(R["n_events"], R["n_games"]); print(R["tests"].round(3).to_string(index=False))
    for dim in DIMS:
        print("\n==", dim); print(R["groups"][dim]["effects"].round(1).to_string(index=False) if R["groups"][dim]["effects"] is not None else "n/a")
        print(R["groups"][dim]["scored"].round(1).to_string(index=False))
    print("\nSALES"); print(R["sale_tests"].round(3).to_string(index=False))
    for dim in SALE_DIMS:
        print(dim); print(R["sale_groups"][dim]["scored"].round(1).to_string(index=False))
