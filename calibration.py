"""Dataset-derived calibration of the planner's 'cautious' scales.

The planner's raw event effects (sustain.Sustain.r_patch / r_sale) come from a fixed-effects fit.
When the same effects are checked against matched real games (lifttest) they overshoot by a roughly
stable ratio.  Instead of hard-coding those ratios, they are measured here on the ACTIVE dataset:

  patch   = mean actual matched lift / planner's generic same-month patch effect       (log scale)
  sale    = actual / predicted lift for sales covering >= half the month               (log scale)
  carry   = actual / predicted extra lift in the month after a sale                     (log scale)

Every factor is clipped to a sane range and replaced by the fallback when the sample is too small.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import lifttest

FALLBACK = {"patch": 0.60, "sale_long": 0.77, "sale_carry": 0.25}
BOUNDS = {"patch": (0.20, 1.00), "sale_long": (0.20, 1.20), "sale_carry": (0.00, 1.00)}
MIN_CASES = {"patch": 200, "sale_long": 100, "sale_carry": 100}
MIN_GAMES = 30
K_CTRL = 100


def _clip(name: str, v: float) -> float:
    lo, hi = BOUNDS[name]
    return float(min(max(v, lo), hi))


def _boot_ci(a: np.ndarray, groups: np.ndarray, f, reps: int = 200, seed: int = 0):
    """Game-level bootstrap interval of a ratio statistic f(sample_idx)."""
    rng = np.random.default_rng(seed)
    gs = pd.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in gs}
    out = []
    for _ in range(reps):
        pick = rng.choice(gs, len(gs))
        ii = np.concatenate([idx[g] for g in pick])
        try:
            out.append(f(ii))
        except Exception:
            pass
    out = [o for o in out if np.isfinite(o)]
    return (float(np.percentile(out, 5)), float(np.percentile(out, 95))) if len(out) > 20 else (np.nan, np.nan)


def derive(panel: pd.DataFrame, raw: pd.DataFrame, r_patch0: float) -> dict:
    """Return {"patch","sale_long","sale_carry", "detail": DataFrame, "from_data": bool}.

    r_patch0 is the planner's generic same-month patch effect in log points (Sustain.r_patch[0])."""
    rows = []
    cal = dict(FALLBACK)
    # ------------------------------------------------------------ patches
    try:
        lifttest.matched_profile(panel, raw, k_ctrl=K_CTRL)
        a = lifttest.PDETAIL["a"]
        n, ng = len(a), a["g"].nunique()
        if n >= MIN_CASES["patch"] and ng >= MIN_GAMES and r_patch0 > 1e-6:
            f = lambda ii: a["act"].to_numpy()[ii].mean() / r_patch0
            raw_f = float(f(np.arange(n)))
            lo, hi = _boot_ci(a, a["g"].to_numpy(), f)
            cal["patch"] = _clip("patch", raw_f)
            rows.append(("Patch effect", "actual matched lift / planner same-month effect", n, ng, raw_f, lo, hi, cal["patch"], True))
        else:
            rows.append(("Patch effect", "too few matched cases: fallback", n, ng, np.nan, np.nan, np.nan, cal["patch"], False))
    except Exception as e:  # pragma: no cover
        rows.append(("Patch effect", f"could not run ({type(e).__name__}): fallback", 0, 0, np.nan, np.nan, np.nan, cal["patch"], False))
    # -------------------------------------------------------------- sales
    try:
        lifttest.run_sale(panel, raw)
        D = lifttest.SDETAIL
        key1 = (1, "Sale for half the month or more", K_CTRL)
        key2 = (2, "Sale for half the month or more", K_CTRL)
        a1 = D.get(key1)
        if a1 is not None and len(a1) >= MIN_CASES["sale_long"] and a1["g"].nunique() >= MIN_GAMES and abs(a1["pred"].mean()) > 1e-6:
            f = lambda ii: a1["act"].to_numpy()[ii].mean() / a1["pred"].to_numpy()[ii].mean()
            raw_f = float(f(np.arange(len(a1))))
            lo, hi = _boot_ci(a1, a1["g"].to_numpy(), f)
            cal["sale_long"] = _clip("sale_long", raw_f)
            rows.append(("Long sale (>= half month)", "actual / predicted, same month", len(a1), a1["g"].nunique(), raw_f, lo, hi, cal["sale_long"], True))
        else:
            rows.append(("Long sale (>= half month)", "too few matched cases: fallback", 0 if a1 is None else len(a1),
                         0 if a1 is None else a1["g"].nunique(), np.nan, np.nan, np.nan, cal["sale_long"], False))
        a2 = D.get(key2)
        if a1 is not None and a2 is not None:
            m = a1.groupby("g")[["act", "pred"]].mean().join(a2.groupby("g")[["act", "pred"]].mean(), lsuffix="1", rsuffix="2", how="inner")
            c_act, c_pred = m["act2"] - m["act1"], m["pred2"] - m["pred1"]
            if len(m) >= MIN_GAMES and a2.shape[0] >= MIN_CASES["sale_carry"] and abs(c_pred.mean()) > 1e-6:
                f = lambda ii: c_act.to_numpy()[ii].mean() / c_pred.to_numpy()[ii].mean()
                raw_f = float(f(np.arange(len(m))))
                lo, hi = _boot_ci(m, m.index.to_numpy(), f)
                cal["sale_carry"] = _clip("sale_carry", raw_f)
                rows.append(("Sale carry-over (next month)", "extra actual / extra predicted in month +1", len(a2), len(m), raw_f, lo, hi, cal["sale_carry"], True))
            else:
                rows.append(("Sale carry-over (next month)", "too few matched cases: fallback", len(a2), len(m), np.nan, np.nan, np.nan, cal["sale_carry"], False))
        else:
            rows.append(("Sale carry-over (next month)", "not available: fallback", 0, 0, np.nan, np.nan, np.nan, cal["sale_carry"], False))
    except Exception as e:  # pragma: no cover
        rows.append(("Sale effects", f"could not run ({type(e).__name__}): fallback", 0, 0, np.nan, np.nan, np.nan, cal["sale_long"], False))
    det = pd.DataFrame(rows, columns=["Factor", "How it is measured", "Cases", "Games", "Raw ratio", "90% low", "90% high", "Used", "From this data"])
    cal["detail"] = det
    cal["from_data"] = bool(det["From this data"].all()) if len(det) else False
    return cal
