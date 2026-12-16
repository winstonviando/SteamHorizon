"""sustain.py - Long-term player-count planner: baseline curve + event "bumps" + cadence.

Question answered: given what a game is (genre, age, size now), how long can it
keep a viable player count, and which routine (patches per year, sales per year)
sustains it for the least effort?

Model (monthly, log players):
    ln CCU_t = (current level - current bump) + baseline drift + event bumps
  * baseline drift   : average monthly growth by life stage x genre (negative = decay),
                       plus an "update cadence" term (association, can be switched off)
  * event bumps      : response to a patch / sale that fades back to zero within
                       3 months (estimated with game AND calendar-month fixed effects)
Static choices (genre, free-to-play, DLC) are checked for an effect on the decay rate.

Ranges are NOT model-based: they are the 10th-90th percentile of real forecast errors
from a game-grouped backtest on the games' own multi-year histories, per horizon.

Everything is an ASSOCIATION from observational data (developers choose when to
patch); the cadence term is the most exposed to that (healthy games keep patching).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.model_selection import GroupKFold

import core
import panel as pnl

STAGE_BINS = [-1, 5, 11, 23, 47, 10_000]
STAGES = ["Months 1-6", "Months 7-12", "Year 2", "Years 3-4", "Year 5+"]
BUMP_H = 3          # bump response is modelled for 0..3 months, zero afterwards
FIT_K = 12          # lags used when estimating bumps (tail used only for display)
MAX_H = 60          # months ahead covered by the backtest ranges
CAD_FROM_AGE = 13   # cadence (patches in months t-12..t-4) needs a full year of history
MIN_PREV = 50.0
SHRINK_N = 300      # cells with fewer rows are pulled towards the stage average
# FALLBACK cautious scales, used only when the active dataset is too small to calibrate them (see calibration.py,
# which measures them from the matched real-game tests on the data actually loaded). On the original 874-game CSV the
# measured values were about 0.6 (patches), 0.77 (long sales) and 0.25 (sale carry-over).
DAYS_PER_MONTH = 30.4375   # average month; sale fraction = min(days / DAYS_PER_MONTH, 1)
CAUTIOUS_PATCH = 0.60
SALE_LONG_SCALE = 0.77     # applied to the sale effect when the sale covers >= half the month
SALE_CARRY_SCALE = 0.25    # applied to the sale effect 1+ months after the sale
Z = 1.96


def stage_index(age) -> np.ndarray:
    return np.digitize(np.asarray(age), STAGE_BINS[1:-1], right=True)


def _first_mo(d: pd.DataFrame) -> np.ndarray:
    return d.groupby("g")["mo"].transform("min").to_numpy()


def _lagfill(d: pd.DataFrame, series: pd.Series, k: int, first: np.ndarray) -> np.ndarray:
    """Value k months earlier; 0 before the game existed; NaN if unknown."""
    v = series.to_numpy() if k == 0 and series.index.equals(d.index) else pnl._lag(d, series, k)
    return np.where(d["mo"].to_numpy() - k < first, 0.0, v)


def _absorb(M: pd.DataFrame, d: pd.DataFrame, iters: int = 25) -> pd.DataFrame:
    """Remove game and calendar-month means (alternating projections)."""
    for _ in range(iters):
        for gcol in ("g", "cal_month"):
            M = M - M.groupby(d[gcol].to_numpy()).transform("mean")
    return M


class Sustain:
    def __init__(self):
        self.r_patch = np.zeros(BUMP_H + 1)   # log level response h months after a patch
        self.r_sale = np.zeros(BUMP_H + 1)    # per fully-discounted month
        self.drift: dict = {}
        self.cad_coef = 0.0
        self.q: dict[int, tuple[float, float, float]] = {}
        self.err: dict[int, np.ndarray] = {}
        self.q_by: dict = {}
        self.err_by: dict = {}
        self.bumps = pd.DataFrame()
        self.drift_table = pd.DataFrame()
        self.drivers = pd.DataFrame()
        self.backtest = pd.DataFrame()
        self.panel = pd.DataFrame()
        self.latest_mo = 0
        self.cad_robust = None
        # cautious-view scales; start at the module fallbacks, replaced by calibration.derive() on the active data
        self.cal_patch, self.cal_sale_long, self.cal_sale_carry = CAUTIOUS_PATCH, SALE_LONG_SCALE, SALE_CARRY_SCALE
        self.cal_detail = pd.DataFrame()
        self.cal_from_data = False

    def set_calibration(self, cal: dict | None) -> "Sustain":
        """Install dataset-derived cautious scales (see calibration.py). None keeps the fallbacks."""
        if cal:
            self.cal_patch = float(cal.get("patch", CAUTIOUS_PATCH))
            self.cal_sale_long = float(cal.get("sale_long", SALE_LONG_SCALE))
            self.cal_sale_carry = float(cal.get("sale_carry", SALE_CARRY_SCALE))
            self.cal_detail = cal.get("detail", pd.DataFrame())
            self.cal_from_data = bool(cal.get("from_data", False))
        return self

    # ================================================================== fit
    @classmethod
    def fit(cls, raw: pd.DataFrame, panel: pd.DataFrame) -> "Sustain":
        self = cls()
        self.panel = panel.sort_values(["g", "mo"]).reset_index(drop=True)
        self.latest_mo = int(self.panel["mo"].max())
        self._fit_bumps()
        self._prepare()
        full = self._fit_baseline(self.bd)
        self.drift, self.cad_coef = full["drift"], full["cad"]
        self._describe(raw)
        self._backtest()
        return self

    # --------------------------------------------------------------- bumps
    def _fit_bumps(self) -> None:
        p = self.panel
        d = p[(p["age"] >= 2) & (p["prev_ccu"] >= MIN_PREV)].dropna(subset=["y", "patch", "sale"]).copy()
        first = d["g"].map(p.groupby("g")["mo"].min()).to_numpy()
        S = {e: p.set_index(["g", "mo"])[e] for e in ("patch", "sale")}
        cols = []
        for e in ("patch", "sale"):
            for k in range(FIT_K + 1):
                c = f"{e}_{k}"
                d[c] = d[e].to_numpy() if k == 0 else np.where(
                    d["mo"].to_numpy() - k < first, 0.0, pnl._lag(d, S[e], k))
                cols.append(c)
        d = d.dropna(subset=cols).reset_index(drop=True)
        ab = pd.get_dummies(d["age_bucket"], drop_first=True, dtype=float)
        ab.columns = [f"ab{i}" for i in range(ab.shape[1])]
        d = pd.concat([d, ab], axis=1)
        X = cols + list(ab.columns)
        M = _absorb(d[["y"] + X].copy(), d)
        m = sm.OLS(M["y"], M[X]).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["g"])[0]})
        b, V = m.params, m.cov_params()
        rows = []
        for e in ("patch", "sale"):
            idx = [f"{e}_{k}" for k in range(FIT_K + 1)]
            cum = np.cumsum(b[idx].to_numpy())
            for h in range(FIT_K + 1):
                one = np.ones(h + 1)
                se = float(np.sqrt(one @ V.loc[idx[: h + 1], idx[: h + 1]].to_numpy() @ one))
                rows.append({
                    "event": e, "months_after": h,
                    "effect_pct": 100 * (np.exp(cum[h]) - 1),
                    "ci_low": 100 * (np.exp(cum[h] - Z * se) - 1),
                    "ci_high": 100 * (np.exp(cum[h] + Z * se) - 1),
                    "used_in_model": h <= BUMP_H,
                })
            vec = cum[: BUMP_H + 1]
            if e == "patch":
                self.r_patch = vec
            else:
                self.r_sale = vec
        self.bumps = pd.DataFrame(rows)
        self.bump_rows = len(d)
        self.bump_games = int(d["g"].nunique())

    def _bump_level(self, d: pd.DataFrame, S: dict) -> np.ndarray:
        """Event 'bump' level E_t (log points) for each row of d."""
        first = _first_mo(d)
        E = np.zeros(len(d))
        for h in range(BUMP_H + 1):
            E = E + self.r_patch[h] * _lagfill(d, S["patch"], h, first)
            E = E + self.r_sale[h] * _lagfill(d, S["sale"], h, first)
        return E

    # ------------------------------------------------------------ baseline
    def _prepare(self) -> None:
        p = self.panel
        S = {e: p.set_index(["g", "mo"])[e] for e in ("patch", "sale")}
        p["E"] = self._bump_level(p, S)
        Es = p.set_index(["g", "mo"])["E"]
        p["E_prev"] = pnl._lag(p, Es, 1)
        p["yadj"] = p["y"] - (p["E"] - p["E_prev"])
        win = np.column_stack([pnl._lag(p, S["patch"], k) for k in range(4, 13)])
        cad = np.where(p["age"].to_numpy() >= CAD_FROM_AGE, np.nanmean(win, axis=1), 0.0)
        p["cad"] = cad
        p["below_peak"] = p["lc"] - p.groupby("g")["lc"].cummax()
        p["mom"] = pnl._lag(p, p.set_index(["g", "mo"])["lc"], 4) - pnl._lag(p, p.set_index(["g", "mo"])["lc"], 12)
        p["stage_i"] = stage_index(p["age"].to_numpy())
        p["cell"] = p["stage_i"].astype(str) + "|" + p["genre"].astype(str)
        self.panel = p
        bd = p[(p["age"] >= 2) & (p["prev_ccu"] >= MIN_PREV)].dropna(subset=["yadj", "cad", "E"])
        self.bd = bd.reset_index(drop=True)

    @staticmethod
    def _fit_baseline(bd: pd.DataFrame, want_se: bool = False) -> dict:
        cells = sorted(bd["cell"].unique())
        Xc = np.column_stack([(bd["cell"].to_numpy() == c).astype(float) for c in cells])
        months = pd.get_dummies(bd["cal_month"], drop_first=True, dtype=float).to_numpy()
        XX = np.column_stack([Xc, bd["cad"].to_numpy(), months])
        y = bd["yadj"].to_numpy()
        beta = np.linalg.lstsq(XX, y, rcond=None)[0]
        nc = len(cells)
        adj = float((months @ beta[nc + 1:]).mean())
        n = {c: int((bd["cell"] == c).sum()) for c in cells}
        raw_drift = {c: beta[i] + adj for i, c in enumerate(cells)}
        stage_mean = {}
        for s in range(len(STAGES)):
            cs = [c for c in cells if c.startswith(f"{s}|")]
            tot = sum(n[c] for c in cs)
            stage_mean[s] = sum(n[c] * raw_drift[c] for c in cs) / tot if tot else 0.0
        drift = {}
        for c in cells:
            w = n[c] / (n[c] + SHRINK_N)
            drift[c] = w * raw_drift[c] + (1 - w) * stage_mean[int(c.split("|")[0])]
        out = {"drift": drift, "cad": float(beta[nc]), "stage_mean": stage_mean, "n": n}
        if want_se:
            m = sm.OLS(y, XX).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(bd["g"])[0]})
            out["cad_ci"] = tuple(m.conf_int()[nc])
        return out

    def drift_for(self, stage_i: int, genre: str, drift=None, stage_mean=None) -> float:
        drift = drift or self.drift
        key = f"{stage_i}|{genre}"
        if key in drift:
            return drift[key]
        vals = [v for k, v in drift.items() if k.startswith(f"{stage_i}|")]
        return float(np.mean(vals)) if vals else 0.0

    def _describe(self, raw: pd.DataFrame) -> None:
        full = self._fit_baseline(self.bd, want_se=True)
        self.cad_ci = full["cad_ci"]
        rows = []
        for c, v in sorted(self.drift.items()):
            s, g = c.split("|")
            rows.append({"Life stage": STAGES[int(s)], "genre": g, "monthly_change_pct": 100 * (np.exp(v) - 1),
                         "yearly_change_pct": 100 * (np.exp(12 * v) - 1), "n": full["n"][c]})
        self.drift_table = pd.DataFrame(rows)
        # static factors: do free-to-play / DLC change the decay rate? (reported, not used)
        try:
            r = raw.copy()
            r.columns = [str(c).strip().lstrip("﻿").lower() for c in r.columns]
            r = r.reset_index(drop=True)
            rel = pd.to_datetime(r.get("release_date"), errors="coerce")
            price = [core._parse_price_history(core._price_json_to_pairs(v, x))[0] if isinstance(v, str) else np.nan
                     for v, x in zip(r["price_history"], rel)]
            st = pd.DataFrame({"g": r.index, "free": (pd.Series(price) <= 0).astype(float),
                               "dlc_any": (pd.to_numeric(r["dlc_count"], errors="coerce") > 0).astype(float)})
            late = self.bd[self.bd["age"] >= CAD_FROM_AGE].merge(st, on="g").dropna(subset=["free", "dlc_any"])
            late = late.copy()
            late["gid"] = pd.factorize(late["g"])[0]
            m = smf.ols("yadj ~ C(cell) + cad + free + dlc_any + C(cal_month)", late).fit(
                cov_type="cluster", cov_kwds={"groups": late["gid"]})
            rows = []
            for name, lab in (("cad", "Regular patching (every month vs never)"),
                              ("free", "Free-to-play (vs paid)"), ("dlc_any", "Has DLC (vs none)")):
                ci = m.conf_int().loc[name]
                rows.append({"factor": lab, "monthly_growth_pp": 100 * m.params[name],
                             "ci_low": 100 * ci[0], "ci_high": 100 * ci[1], "p_value": float(m.pvalues[name])})
            alt = late.dropna(subset=["mom", "below_peak"])
            ma = smf.ols("yadj ~ C(cell) + cad + mom + below_peak + C(cal_month)", alt).fit(
                cov_type="cluster", cov_kwds={"groups": alt["gid"]})
            ci = ma.conf_int().loc["cad"]
            self.cad_robust = (100 * ma.params["cad"], 100 * ci[0], 100 * ci[1])
            rows.append({"factor": "Regular patching, also controlling for the game's growth and distance below its past peak",
                         "monthly_growth_pp": 100 * ma.params["cad"], "ci_low": 100 * ci[0], "ci_high": 100 * ci[1],
                         "p_value": float(ma.pvalues["cad"])})
            self.drivers = pd.DataFrame(rows)
        except Exception:
            self.drivers = pd.DataFrame()

    # ------------------------------------------------------------ backtest
    def _inc_for(self, d: pd.DataFrame, drift: dict, cad_coef: float) -> np.ndarray:
        base = np.array([self.drift_for(s, g, drift) for s, g in zip(d["stage_i"], d["genre"])])
        return base + cad_coef * d["cad"].to_numpy()

    def _errors(self, incname: str):
        """Replay each game's real events from every origin; return error arrays by horizon."""
        p = self.panel
        errs = {h: [] for h in range(1, MAX_H + 1)}
        naive = {h: [] for h in range(1, MAX_H + 1)}
        for g, d in p.groupby("g", sort=False):
            mo, lc, E, ic, age = (d[c].to_numpy() for c in ("mo", "lc", "E", incname, "age"))
            ok = np.isfinite(lc) & np.isfinite(E) & np.isfinite(ic)
            cut = np.r_[True, np.diff(mo) != 1] | ~ok
            run_id = np.cumsum(cut)
            for r in np.unique(run_id[ok]):
                ix = np.where((run_id == r) & ok)[0]
                if len(ix) < 6:
                    continue
                l, e_, i_, a_ = lc[ix], E[ix], ic[ix], age[ix]
                C = np.cumsum(i_)
                origin = a_ >= 3
                for h in range(1, min(MAX_H, len(ix) - 1) + 1):
                    o = np.where(origin[: len(ix) - h])[0]
                    if len(o) == 0:
                        continue
                    errs[h].append((l[o + h] - l[o]) - (C[o + h] - C[o]) - (e_[o + h] - e_[o]))
                    naive[h].append(l[o + h] - l[o])
        err = {h: np.concatenate(v) for h, v in errs.items() if v}
        q, last = {}, None
        for h in range(1, MAX_H + 1):
            e = err.get(h)
            if e is not None and len(e) >= 300:
                last = (float(np.quantile(e, 0.10)), float(np.quantile(e, 0.50)), float(np.quantile(e, 0.90)))
                q[h] = last
            elif last is not None:
                q[h] = last
                err[h] = err[max(k for k in err if k < h and len(err[k]) >= 300)]
        return err, q, naive

    def _backtest(self) -> None:
        p = self.panel
        games = p["g"].unique()
        gset = {}
        for f, (_, te) in enumerate(GroupKFold(5).split(games, groups=games)):
            for g in games[te]:
                gset[g] = f
        fold_of = p["g"].map(gset).to_numpy()
        inc_off = np.full(len(p), np.nan)
        inc_on = np.full(len(p), np.nan)
        for f in range(5):
            fit = self._fit_baseline(self.bd[self.bd["g"].map(gset) != f])
            m = fold_of == f
            inc_off[m] = self._inc_for(p[m], fit["drift"], 0.0)
            inc_on[m] = self._inc_for(p[m], fit["drift"], fit["cad"])
        p["inc_off"], p["inc_on"] = inc_off, inc_on
        # ranges are calibrated separately for each mode, so they match the path they are applied to
        self.err_by, self.q_by = {}, {}
        naive = None
        for mode, name in ((False, "inc_off"), (True, "inc_on")):
            self.err_by[mode], self.q_by[mode], nv = self._errors(name)
            naive = naive or nv
        self.err, self.q = self.err_by[False], self.q_by[False]
        rows = []
        for h in (3, 6, 12, 24, 36, 48, 60):
            e = self.err.get(h)
            nvh = np.concatenate(naive[h]) if naive.get(h) else None
            if e is None or nvh is None or len(e) < 300:
                continue
            ape = np.abs(np.exp(-(e - self.q[h][1])) - 1)   # error of the centred (calibrated) path
            ape0 = np.abs(np.exp(-nvh) - 1)
            rows.append({
                "Months ahead": h, "Forecasts tested": len(e),
                "Typical error if players stay flat": 100 * float(np.median(ape0)),
                "Typical error of the planner": 100 * float(np.median(ape)),
                "Within 30% of actual": 100 * float((ape < 0.30).mean()),
                "80% range, low": 100 * (np.exp(self.q[h][0]) - 1),
                "80% range, high": 100 * (np.exp(self.q[h][2]) - 1),
            })
        self.backtest = pd.DataFrame(rows)

    # ---------------------------------------------------------- simulation
    @staticmethod
    def spread(n: int, length: int = 12, frac: float = 1.0, offset: float = 0.5) -> np.ndarray:
        """n events spread evenly over `length` months (each with intensity `frac`)."""
        out = np.zeros(length)
        n = int(min(max(n, 0), length * 3))
        for i in range(n):
            out[min(length - 1, int((i + offset) * length / n))] += 1
        return np.minimum(out, 1.0) * frac if frac != 1.0 else np.minimum(out, 1.0)

    def plan(self, years: int, patches_per_year: int, sales_per_year: int, sale_days: int = 14):
        L = 12 * years
        pt = np.zeros(L)
        sl = np.zeros(L)
        for y in range(years):
            pt[12 * y: 12 * y + 12] = self.spread(patches_per_year, 12, 1.0, 0.5)
            sl[12 * y: 12 * y + 12] = self.spread(sales_per_year, 12, min(sale_days / DAYS_PER_MONTH, 1.0), 0.25)
        return pt, sl

    def path(self, state: dict, fut_patch: np.ndarray, fut_sale: np.ndarray, use_cadence: bool = False, patch_scale: float = 1.0,
             sale_cautious: bool = False) -> np.ndarray:
        """Expected ln(1+CCU) for months +1..+N (no ranges)."""
        N = len(fut_patch)
        tp = np.concatenate([np.asarray(state["hist_patch"], float)[-12:], fut_patch])
        ts = np.concatenate([np.asarray(state["hist_sale"], float)[-12:], fut_sale])
        def sale_term(h, idx):
            v = ts[idx - h]
            if not sale_cautious:
                return self.r_sale[h] * v
            v = v * self.cal_sale_long if v >= 0.5 else v
            return self.r_sale[h] * v * (1.0 if h == 0 else self.cal_sale_carry)
        def bump(idx):
            return sum(patch_scale * self.r_patch[h] * tp[idx - h] + sale_term(h, idx) for h in range(BUMP_H + 1))
        lc0 = float(np.log1p(state["ccu"]))
        base = lc0 - bump(11)
        out, cum = np.zeros(N), 0.0
        for j in range(1, N + 1):
            age = state["age"] + j
            inc = self.drift_for(int(stage_index(age)), state["genre"])
            if use_cadence and age >= CAD_FROM_AGE:
                idx = 11 + j
                inc += self.cad_coef * float(np.mean(tp[idx - 12: idx - 3]))
            cum += inc
            out[j - 1] = base + cum + bump(11 + j)
        return out

    def simulate(self, state: dict, fut_patch, fut_sale, use_cadence: bool = False, patch_scale: float = 1.0,
                 sale_cautious: bool = False) -> pd.DataFrame:
        ln = self.path(state, np.asarray(fut_patch, float), np.asarray(fut_sale, float), use_cadence, patch_scale, sale_cautious)
        h = np.arange(1, len(ln) + 1)
        qd = self.q_by.get(bool(use_cadence), self.q)
        q = np.array([qd.get(int(min(k, MAX_H)), (0.0, 0.0, 0.0)) for k in h])
        return pd.DataFrame({
            "month": h,
            "expected": np.expm1(ln + q[:, 1]),
            "low": np.expm1(ln + q[:, 0]),
            "high": np.expm1(ln + q[:, 2]),
            "ln": ln,
        })

    def central(self, ln_path: np.ndarray, use_cadence: bool = False) -> np.ndarray:
        """Calibrated (median) path: model path + median backtest error at each horizon."""
        qd = self.q_by.get(bool(use_cadence), self.q)
        q50 = np.array([qd.get(int(min(k, MAX_H)), (0.0, 0.0, 0.0))[1] for k in range(1, len(ln_path) + 1)])
        return np.expm1(ln_path + q50)

    def prob_above(self, ln_path: np.ndarray, month: int, threshold: float, use_cadence: bool = False) -> float:
        e = self.err_by.get(bool(use_cadence), self.err).get(int(min(month, MAX_H)))
        if e is None or len(e) == 0:
            return float("nan")
        return float((ln_path[month - 1] + e >= np.log1p(threshold)).mean())

    # --------------------------------------------------------- strategies
    def strategy_grid(self, state: dict, years: int, threshold: float, wk_patch: float, wk_sale: float,
                      sale_days: int = 14, use_cadence: bool = False, patch_scale: float = 1.0,
                      sale_cautious: bool = False,
                      patch_opts=(0, 1, 2, 4, 6, 12), sale_opts=(0, 1, 2, 4)) -> pd.DataFrame:
        zero_p, zero_s = np.zeros(12 * years), np.zeros(12 * years)
        base_ln = self.path(state, zero_p, zero_s, use_cadence, patch_scale, sale_cautious)
        base_pm = float(self.central(base_ln, use_cadence).sum())
        rows = []
        for np_ in patch_opts:
            for ns in sale_opts:
                pt, sl = self.plan(years, np_, ns, sale_days)
                ln = self.path(state, pt, sl, use_cadence, patch_scale, sale_cautious)
                exp = self.central(ln, use_cadence)
                below = np.where(exp < threshold)[0]
                effort = (np_ * wk_patch + ns * wk_sale) * years
                pm = float(exp.sum())
                rows.append({
                    "Patches per year": np_, "Sales per year": ns,
                    "Dev effort (weeks)": effort,
                    "Chance above threshold at end": 100 * self.prob_above(ln, 12 * years, threshold, use_cadence),
                    "Months above threshold": (int(below[0]) if len(below) else 12 * years),
                    "Still above at end (typical case)": bool(len(below) == 0),
                    "Player-months": pm,
                    "Extra player-months vs stopping": pm - base_pm,
                    "Extra player-months per dev-week": (pm - base_pm) / effort if effort > 0 else np.nan,
                })
        return pd.DataFrame(rows)

    # ------------------------------------------------------------- states
    def games(self) -> pd.DataFrame:
        p = self.panel
        last = p.groupby("g")["mo"].transform("max")
        cur = p[(p["mo"] == last) & (p["mo"] >= self.latest_mo - 1) & (p["age"] >= 6)].copy()
        cur["label"] = cur["game"].astype(str) + " (" + cur["app_id"].astype(str) + ")"
        return cur[["g", "label", "genre", "age", "ccu"]].sort_values("label").reset_index(drop=True)

    def state_for_game(self, g) -> tuple[dict, dict]:
        d = self.panel[self.panel["g"] == g].sort_values("mo")
        h = d.tail(12)
        unknown = bool(h[["patch", "sale"]].isna().any().any())
        hp = np.nan_to_num(h["patch"].to_numpy(float))
        hs = np.nan_to_num(h["sale"].to_numpy(float))
        pad = 12 - len(hp)
        if pad > 0:
            hp, hs = np.r_[np.zeros(pad), hp], np.r_[np.zeros(pad), hs]
        r = d.iloc[-1]
        state = {"ccu": float(r["ccu"]), "age": int(r["age"]), "genre": r["genre"],
                 "hist_patch": hp, "hist_sale": hs}
        info = {"name": r["game"], "month": str(r["month"]), "unknown_events": unknown,
                "history": pd.DataFrame({"month": d["month"].astype(str), "ccu": d["ccu"]}),
                "patch_months_12": int(hp.sum()), "sale_days_12": float(hs.sum() * DAYS_PER_MONTH)}
        return state, info

    def state_manual(self, ccu: float, age: int, genre: str, patches_12m: int, sale_days_12m: int) -> dict:
        n_sales = max(1, round(sale_days_12m / 14)) if sale_days_12m > 0 else 0
        frac = min(sale_days_12m / n_sales / DAYS_PER_MONTH, 1.0) if n_sales else 0.0
        return {"ccu": float(ccu), "age": int(age), "genre": genre,
                "hist_patch": self.spread(patches_12m, 12, 1.0, 0.5),
                "hist_sale": self.spread(n_sales, 12, frac, 0.25) if n_sales else np.zeros(12)}


if __name__ == "__main__":
    import sys
    pd.set_option("display.width", 220)
    raw = pd.read_csv(sys.argv[1])
    sus = Sustain.fit(raw, pnl.build_panel(raw))
    print(sus.bumps[sus.bumps.months_after <= 4].round(1).to_string(index=False))
    print(sus.drift_table.round(2).to_string(index=False))
    print(sus.drivers.round(3).to_string(index=False))
    print("cadence coef (per month, patch every month vs never): %.4f CI %s" % (sus.cad_coef, np.round(sus.cad_ci, 4)))
    print(sus.backtest.round(1).to_string(index=False))
