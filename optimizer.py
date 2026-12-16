"""What-if simulator and constrained schedule optimizer on top of the fitted Sustain planner.

Model recap (see sustain.py).  For one game the expected log-players in month t after "now" is

    L_t = L0_t  +  delta_t

  L0_t     = the "do nothing" path (baseline drift + the fading bumps of events already in the history)
  delta_t  = sum over lags h = 0..3 of  patch_effect[h](actions in month t-h) + sale_effect[h](actions in month t-h)

so delta_t depends only on the actions of months t, t-1, t-2 and t-3 (the lagged carry-over).  That is
what makes an exact-ish search possible: the state is the last three actions plus the running totals that
the constraints talk about.  Players are exp(L_t + median backtest error), so the objective is NOT simply
additive in actions; the search therefore keeps the last three actions in its state instead of being greedy.

Two views of the same plan are always reported:
  * "model"    - the fitted effects as they are
  * "cautious" - the effects scaled by what similar real games actually showed (calibration.py, measured
                 on the loaded dataset): patches x cal_patch, sales >= half a month x cal_sale_long, carry-over x cal_sale_carry

What the data can and cannot say (shown in the app too):
  * A month with 2+ patches is treated as a content-style month, a single patch as a routine fix; a 3rd or 4th
    patch in the same month adds effort but no modelled lift.
  * Price and review levers are NOT in the player model (the data has no clean estimate of them); they only
    move the risk-zone check, which is adapted from the advisor rules in core.py.
  * Cadence (patching "regularly" for a year) is excluded: it reverses sign once growth and distance below peak are controlled.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import sustain
from sustain import BUMP_H, DAYS_PER_MONTH, MAX_H

OBJECTIVES = {
    "player_months": "Maximize cumulative player-months",
    "survival": "Maximize chance of staying above the minimum at the end",
    "per_week": "Maximize extra player-months per dev-week",
}
SALE_DAY_OPTIONS = (7, 14, 21, 30)


# =============================================================================== effects
@dataclass
class Effects:
    """Cumulative log-point effect of one month with k patches / a sale, at lags 0..BUMP_H."""
    patch_single: np.ndarray            # one patch in the month (routine fix)
    patch_multi: np.ndarray             # 2+ patches in the month (update-style)
    sale: np.ndarray                    # a sale covering the whole month
    cal_patch: float = 1.0              # cautious scales (from calibration)
    cal_sale_long: float = 1.0
    cal_sale_carry: float = 1.0
    source: str = "planner (no single/multi split)"
    notes: list = field(default_factory=list)
    sale_genre: dict = field(default_factory=dict)      # genre -> cumulative sale effect at lags 0..3 (log points per full month)

    def patch_vec(self, k: int, view: str) -> np.ndarray:
        if k <= 0:
            return np.zeros(BUMP_H + 1)
        v = self.patch_single if k == 1 else self.patch_multi
        return v * (self.cal_patch if view == "cautious" else 1.0)

    def sale_vec(self, days: float, view: str, genre: str | None = None) -> np.ndarray:
        if days <= 0:
            return np.zeros(BUMP_H + 1)
        f = min(days / DAYS_PER_MONTH, 1.0)
        base = self.sale_genre.get(genre, self.sale) if genre else self.sale
        if view != "cautious":
            return base * f
        g = f * (self.cal_sale_long if f >= 0.5 else 1.0)
        out = base * g
        out[1:] *= self.cal_sale_carry
        return out


def derive_effects(sus, panel: pd.DataFrame | None = None, use_split: bool = True, raw: pd.DataFrame | None = None) -> Effects:
    """Single-patch vs multi-patch effects, rescaled so that their patch-month-weighted mix equals the planner's
    generic patch effect (so the optimizer and Tab 5 agree).  Falls back to the generic effect if the split cannot be fitted."""
    rp = np.asarray(sus.r_patch, float)[: BUMP_H + 1]
    rs = np.asarray(sus.r_sale, float)[: BUMP_H + 1]
    eff = Effects(rp.copy(), rp.copy(), rs.copy(), sus.cal_patch, sus.cal_sale_long, sus.cal_sale_carry)
    if not use_split or panel is None:
        return eff
    if raw is not None:
        try:
            import heterogeneity
            sg = heterogeneity.sale_genre_cum(panel, raw)
            eff.sale_genre = {g: np.asarray(v, float)[: BUMP_H + 1] for g, v in sg["genre"].items()}
            if eff.sale_genre:
                eff.notes.append("Sale effects are genre-specific (out of fold they matched similar real games better than one effect for all genres).")
        except Exception as e:  # pragma: no cover
            eff.notes.append(f"Genre-specific sale effects unavailable ({type(e).__name__}): one sale effect used for all genres.")
    try:
        import lifttest
        d, cols, abc = lifttest._build_ev(panel, ("ps", "pm"), BUMP_H)
        if len(d) < 3000:
            eff.notes.append("Too few game-months to separate single from multi-patch months: one effect used for both.")
            return eff
        b = lifttest._fit_ev(d, cols, abc)
        cps = np.cumsum(b[[f"ps_{k}" for k in range(BUMP_H + 1)]].to_numpy())
        cpm = np.cumsum(b[[f"pm_{k}" for k in range(BUMP_H + 1)]].to_numpy())
        pn = panel["patch_n"].dropna()
        share1 = float((pn == 1).sum() / max((pn >= 1).sum(), 1))
        mix = share1 * cps + (1 - share1) * cpm
        if not (np.all(np.isfinite(mix)) and mix[0] > 1e-4 and rp[0] > 1e-4):
            eff.notes.append("Single/multi-patch fit was unstable: one effect used for both.")
            return eff
        scale = np.where(np.abs(mix) > 1e-6, rp / mix, 1.0)
        ps, pm = np.maximum(cps * scale, 0.0), np.maximum(cpm * scale, 0.0)
        if pm[0] < ps[0]:
            pm = np.maximum(pm, ps)
            eff.notes.append("2+ patch months were not estimated above single-patch months, so they were set equal.")
        eff.patch_single, eff.patch_multi = ps, pm
        eff.source = f"fitted on {len(d):,} game-months ({100 * share1:.0f}% of patch months are single-patch)"
    except Exception as e:  # pragma: no cover
        eff.notes.append(f"Single/multi-patch split unavailable ({type(e).__name__}): one effect used for both.")
    return eff


# =============================================================================== helpers
def _q(sus, H: int):
    qd = sus.q_by.get(False, sus.q)
    return np.array([qd.get(int(min(h, MAX_H)), (0.0, 0.0, 0.0)) for h in range(1, H + 1)])


def _base_ln(sus, state: dict, H: int, view: str) -> np.ndarray:
    z = np.zeros(H)
    if view == "cautious":
        return sus.path(state, z, z, False, sus.cal_patch, True)
    return sus.path(state, z, z, False, 1.0, False)


def schedule_delta(eff: Effects, patches, sale_days, view: str, genre: str | None = None) -> np.ndarray:
    """Log-point effect of a schedule on each month 1..H (includes carry-over into later months)."""
    H = len(patches)
    delta = np.zeros(H)
    for m in range(H):
        pv, sv = eff.patch_vec(int(patches[m]), view), eff.sale_vec(float(sale_days[m]), view, genre)
        for h in range(BUMP_H + 1):
            if m + h < H:
                delta[m + h] += pv[h] + sv[h]
    return delta


def prob_end(sus, L_end: float, H: int, tau: float) -> float:
    e = sus.err_by.get(False, sus.err).get(int(min(H, MAX_H)))
    if e is None or len(e) == 0:
        return float("nan")
    return float((L_end + e >= np.log1p(tau)).mean())


def _probs_vec(sus, L_end: np.ndarray, H: int, tau: float) -> np.ndarray:
    e = np.sort(sus.err_by.get(False, sus.err).get(int(min(H, MAX_H))))
    need = np.log1p(tau) - L_end
    return 1.0 - np.searchsorted(e, need, side="left") / len(e)


def effort_weeks(patches, sale_days, w_patch: float, w_sale: float) -> float:
    return float(w_patch * np.sum(patches) + w_sale * np.sum(np.asarray(sale_days) > 0))


# =============================================================================== risk zones
def risk_zones(drop_pct: float, pos: float, dlc: float, upd: float, price: float, price_med: float, tier: int) -> dict:
    """Quality / Content / Pricing zones, using the same thresholds as the advisor in core.py
    (drop > 60 and reviews < 70; drop 30-60 with no DLC and no updates; drop < 30, low tier and price above the genre median).
    Here 'drop' is the projected fall from now to the end of the horizon, not month 1 -> month 6."""
    return {
        "Quality": bool(drop_pct > 60 and pos < 70),
        "Content": bool(30 <= drop_pct <= 60 and dlc == 0 and upd == 0),
        "Pricing": bool(drop_pct < 30 and tier == 0 and price > price_med),
    }


# =============================================================================== Mode A
def what_if(sus, state: dict, eff: Effects, H: int, patches, sale_days, tau: float,
            profile: dict | None = None, price_cut_pct: float = 0.0, review_gain_pp: float = 0.0) -> dict:
    """Compare a chosen schedule with doing nothing, in both views.

    patches / sale_days: scalars or length-H sequences (patches per month, days on sale per month).
    profile (optional): {pos, dlc, price, price_med, tier, recent_patch_months} for the risk-zone check."""
    patches = np.broadcast_to(np.asarray(patches, float), (H,)).astype(int).copy()
    sale_days = np.broadcast_to(np.asarray(sale_days, float), (H,)).copy()
    q = _q(sus, H)
    out = {"H": H, "patches": patches, "sale_days": sale_days, "views": {}}
    cal = pd.DataFrame({"month": np.arange(1, H + 1), "patches": patches, "sale_days": sale_days})
    for view in ("model", "cautious"):
        L0 = _base_ln(sus, state, H, view)
        d = schedule_delta(eff, patches, sale_days, view, state.get("genre"))
        L1 = L0 + d
        row = {
            "base": np.expm1(L0 + q[:, 1]), "base_low": np.expm1(L0 + q[:, 0]), "base_high": np.expm1(L0 + q[:, 2]),
            "plan": np.expm1(L1 + q[:, 1]), "plan_low": np.expm1(L1 + q[:, 0]), "plan_high": np.expm1(L1 + q[:, 2]),
        }
        row["delta_pm"] = float(np.sum(row["plan"] - row["base"]))
        row["delta_pct"] = float(100 * (np.sum(row["plan"]) / np.sum(row["base"]) - 1)) if np.sum(row["base"]) > 0 else float("nan")
        row["p_base"] = prob_end(sus, float(L0[-1]), H, tau)
        row["p_plan"] = prob_end(sus, float(L1[-1]), H, tau)
        row["effort"] = None
        out["views"][view] = row
        cal[f"{view}: do nothing"] = row["base"]
        cal[f"{view}: plan"] = row["plan"]
        cal[f"{view}: plan low (10%)"] = row["plan_low"]
        cal[f"{view}: plan high (90%)"] = row["plan_high"]
    out["table"] = cal
    # ---- risk zones (central cautious path, since it is the one not leaning on the optimistic end)
    if profile:
        now = float(max(state["ccu"], 1.0))
        res = {}
        for lab, key, price_f, pos_add, upd_plan in (("Do nothing", "base", 1.0, 0.0, 0), ("Plan", "plan", 1 - price_cut_pct / 100.0, review_gain_pp, int(np.sum(patches[:3] > 0)))):
            end = float(out["views"]["cautious"][key][-1])
            drop = 100 * (now - end) / now
            res[lab] = {"drop_pct": drop, **risk_zones(
                drop, min(100.0, float(profile.get("pos", 75.0)) + pos_add), float(profile.get("dlc", 0)),
                float(profile.get("recent_patch_months", 0)) + upd_plan, float(profile.get("price", 0.0)) * price_f,
                float(profile.get("price_med", profile.get("price", 0.0))), int(profile.get("tier", 1)))}
        out["zones"] = res
    return out


# =============================================================================== Mode B
@dataclass
class Constraints:
    horizon: int = 6
    max_patches_month: int = 2
    max_total_patches: int = 6
    patch_cooldown: int = 0           # months that must pass with no patch after a patch month (0 = none), max 3
    max_sale_days_month: int = 14
    max_sale_events: int = 2
    sale_cooldown: int = 1            # months without a sale between two sales (Steam asks ~28 days between discounts), max 3
    discount_penalty: float = 0.0     # player-months charged per sale day (cost of discounting)
    max_dev_weeks: float = float("inf")
    w_patch: float = 2.0              # dev-weeks per patch
    w_sale: float = 1.0               # dev-weeks per sale event
    sale_day_options: tuple = SALE_DAY_OPTIONS


def _actions(c: Constraints):
    ks = list(range(0, min(max(c.max_patches_month, 0), 2) + 1))   # a 3rd/4th patch in one month adds no modelled lift
    ds = [0] + [d for d in c.sale_day_options if d <= c.max_sale_days_month]
    if c.max_sale_days_month > 0 and c.max_sale_days_month not in ds and c.max_sale_days_month <= DAYS_PER_MONTH:
        ds.append(int(c.max_sale_days_month))
    acts = [(k, d) for k in ks for d in sorted(set(ds))]
    acts.sort(key=lambda a: (a != (0, 0), a))                   # null action first
    return acts


def _beam(sus, state, eff: Effects, c: Constraints, objective: str, view: str, tau: float, per_group: int):
    H, acts = c.horizon, _actions(c)
    A = len(acts)
    kp = np.array([a[0] for a in acts]); dd = np.array([a[1] for a in acts], float)
    isP, isS = kp > 0, dd > 0
    C = np.zeros((A, BUMP_H + 1))
    for i, (k, d) in enumerate(acts):
        C[i] = eff.patch_vec(k, view) + eff.sale_vec(d, view, state.get("genre"))
    L0 = _base_ln(sus, state, H, view)
    q50 = _q(sus, H)[:, 1]
    base_pm_t = np.expm1(L0 + q50)                                # do-nothing players in each month
    # state arrays
    s = [np.zeros(1, int)] * 3
    s1, s2, s3 = np.zeros(1, int), np.zeros(1, int), np.zeros(1, int)
    pc, ec, sc = np.zeros(1, int), np.zeros(1, int), np.zeros(1)
    maxP = c.max_total_patches
    maxE = c.max_sale_events
    G = (maxP + 1) * (maxE + 1)
    hist = []
    cpd, csd = min(max(c.patch_cooldown, 0), 3), min(max(c.sale_cooldown, 0), 3)
    for t in range(1, H + 1):
        n = len(sc)
        si = np.repeat(np.arange(n), A)
        a = np.tile(np.arange(A), n)
        npc, nec = pc[si] + kp[a], ec[si] + isS[a].astype(int)
        ok = (npc <= maxP) & (nec <= maxE) & (c.w_patch * npc + c.w_sale * nec <= c.max_dev_weeks + 1e-9)
        prev = [s1[si], s2[si], s3[si]]
        for j in range(1, cpd + 1):
            ok &= ~(isP[a] & isP[prev[j - 1]])
        for j in range(1, csd + 1):
            ok &= ~(isS[a] & isS[prev[j - 1]])
        si, a, npc, nec = si[ok], a[ok], npc[ok], nec[ok]
        p1, p2, p3 = s1[si], s2[si], s3[si]
        delta = C[a, 0] + C[p1, 1] + C[p2, 2] + C[p3, 3]
        if objective == "survival":
            lag = H - t
            inc = C[a, lag] if lag <= BUMP_H else np.zeros(len(a))
            # carry only matters at the last month: but we need the lagged sums, so score is added from per-action lag weights
        else:
            inc = base_pm_t[t - 1] * np.expm1(delta) - c.discount_penalty * dd[a]
        score = sc[si] + inc
        grp = npc * (maxE + 1) + nec
        key = ((a * A + p1) * A + p2) * G + grp
        order = np.lexsort((-score, key))                         # best score first within each key
        key_o = key[order]
        first = np.r_[True, key_o[1:] != key_o[:-1]]
        keep = order[first]
        # per-group top-K
        g_k = grp[keep]
        o2 = np.lexsort((-score[keep], g_k))
        keep = keep[o2]
        g_s = g_k[o2]
        start = np.r_[0, np.flatnonzero(g_s[1:] != g_s[:-1]) + 1]
        rank = np.arange(len(keep)) - np.repeat(start, np.diff(np.r_[start, len(keep)]))
        keep = keep[rank < per_group]
        hist.append((si[keep], a[keep]))
        s3, s2, s1 = p2[keep], p1[keep], a[keep]
        pc, ec, sc = npc[keep], nec[keep], score[keep]
    # ---- reconstruct every surviving final state
    n = len(sc)
    seqs = np.zeros((n, H), int)
    ptr = np.arange(n)
    for t in range(H - 1, -1, -1):
        par, act = hist[t]
        seqs[:, t] = act[ptr]
        ptr = par[ptr]
    return acts, seqs, pc, ec, L0


def _evaluate(sus, state, eff, c, view, tau, patches, sale_days):
    """Numbers for one schedule in one view (used for the report and the brute-force check)."""
    H = len(patches)
    q50 = _q(sus, H)[:, 1]
    L0 = _base_ln(sus, state, H, view)
    L1 = L0 + schedule_delta(eff, patches, sale_days, view, state.get("genre"))
    base, plan = np.expm1(L0 + q50), np.expm1(L1 + q50)
    return {
        "delta_pm": float(np.sum(plan - base)) - c.discount_penalty * float(np.sum(sale_days)),
        "p_end": prob_end(sus, float(L1[-1]), H, tau), "p_base": prob_end(sus, float(L0[-1]), H, tau),
        "effort": effort_weeks(patches, sale_days, c.w_patch, c.w_sale),
    }


def optimize(sus, state: dict, eff: Effects, c: Constraints, objective: str = "player_months",
             view: str = "cautious", tau: float = 100.0, per_group: int = 60) -> dict:
    """Constrained schedule search (beam search over months with an exact lagged state; see module doc).

    Returns {"best": schedule dict, "alternatives": {...}, "frontier": DataFrame, "acts": ...}.
    Each schedule dict holds patches, sale_days, effort, and the numbers in both views."""
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {list(OBJECTIVES)}")
    H = c.horizon
    acts, seqs, pc, ec, L0 = _beam(sus, state, eff, c, objective, view, tau, per_group)
    kp = np.array([a[0] for a in acts]); dd = np.array([a[1] for a in acts], float)
    P, S = kp[seqs], dd[seqs]
    # exact re-evaluation of every surviving schedule (guards against any bookkeeping slip in the beam)
    rows = []
    for i in range(len(seqs)):
        e = _evaluate(sus, state, eff, c, view, tau, P[i], S[i])
        rows.append((int(pc[i]), int(ec[i]), e["effort"], e["delta_pm"], e["p_end"] - e["p_base"], i))
    R = pd.DataFrame(rows, columns=["patches", "events", "effort", "gain_pm", "gain_p", "i"])
    val_col = "gain_p" if objective == "survival" else "gain_pm"
    # best state of each (patches, events) class, ties on lower sale days then lower index
    R["days"] = [float(S[i].sum()) for i in R["i"]]
    R = R.sort_values([val_col, "days"], ascending=[False, True])
    cls = R.drop_duplicates(["patches", "events"]).sort_values(["effort", val_col], ascending=[True, False])
    # Pareto frontier: more effort must buy a strictly better value
    best_so_far, keep = -np.inf, []
    for r in cls.itertuples():
        if getattr(r, val_col) > best_so_far + 1e-12:
            keep.append(r.Index)
            best_so_far = getattr(r, val_col)
    fr = cls.loc[keep].reset_index(drop=True)
    if not len(fr):
        fr = cls.head(1).reset_index(drop=True)

    def pack(row) -> dict:
        i = int(row["i"])
        sch = {"patches": P[i].copy(), "sale_days": S[i].copy(), "effort": float(row["effort"]),
               "total_patches": int(row["patches"]), "sale_events": int(row["events"])}
        sch["views"] = {v: _evaluate(sus, state, eff, c, v, tau, P[i], S[i]) for v in ("model", "cautious")}
        return sch

    top = fr.iloc[-1]
    if objective == "per_week":
        pos = fr[(fr["effort"] > 0) & (fr["gain_pm"] > 0)]
        top = pos.iloc[int(np.argmax((pos["gain_pm"] / pos["effort"]).to_numpy()))] if len(pos) else fr.iloc[0]
    best = pack(top)
    # ---- three alternatives from the frontier (always on the chosen view's value)
    vals = fr[val_col].to_numpy(); eff_ = fr["effort"].to_numpy()
    vmax = vals.max()
    alts = {}
    if vmax > 0:
        ratio = np.where(eff_ > 0, vals / np.where(eff_ > 0, eff_, 1), -np.inf)
        alts["Low effort"] = pack(fr.iloc[int(np.argmax(ratio))])
        alts["Balanced"] = pack(fr.iloc[int(np.argmax(vals >= 0.8 * vmax))])
        alts["Maximum growth"] = pack(fr.iloc[int(np.argmax(vals))])
    else:
        alts["Do nothing"] = pack(fr.iloc[0])
    return {"best": best, "alternatives": alts, "frontier": fr.drop(columns=["i"]), "view": view,
            "objective": objective, "H": H, "n_states": len(seqs)}


def calendar(sus, state, eff, sch: dict, tau: float, c: Constraints | None = None) -> pd.DataFrame:
    """Month-by-month action calendar with expected players in both views."""
    H = len(sch["patches"])
    q = _q(sus, H)
    t = pd.DataFrame({"Month": np.arange(1, H + 1), "Patches": sch["patches"], "Sale days": sch["sale_days"].astype(int)})
    t["Action"] = [
        ", ".join(x for x in (
            ("2+ patches (update-style month)" if k >= 2 else "1 patch (routine fix)") if k > 0 else "",
            f"{int(d)}-day sale" if d > 0 else "") if x) or "Nothing"
        for k, d in zip(sch["patches"], sch["sale_days"])]
    for view in ("model", "cautious"):
        L0 = _base_ln(sus, state, H, view)
        L1 = L0 + schedule_delta(eff, sch["patches"], sch["sale_days"], view, state.get("genre"))
        t[f"Do nothing ({view})"] = np.expm1(L0 + q[:, 1])
        t[f"With plan ({view})"] = np.expm1(L1 + q[:, 1])
        if view == "cautious":
            t["Plan, low (10%)"] = np.expm1(L1 + q[:, 0])
            t["Plan, high (90%)"] = np.expm1(L1 + q[:, 2])
    return t
