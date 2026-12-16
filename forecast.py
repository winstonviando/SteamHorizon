"""forecast.py - 3-month-ahead player forecast for a game of ANY age, with event plans.

Trained on the game x month panel from panel.py (every month of every game, not
just the first six). For a month t it predicts ln(CCU_{t+h}) - ln(CCU_t), h = 1..3,
from:
  * current size, 1- and 3-month trend, recent volatility, game age, genre
  * patches / sales that already happened (this month and the 2 before)
  * the patches / sales you PLAN for the next h months (what-if inputs)

One LightGBM model per horizon. Accuracy is measured out-of-sample with
game-grouped cross-validation (a game is never in both train and test).
Ranges are the 10th-90th percentile of those out-of-sample residuals (80% range).

Planned events are inputs, so the output answers "if I do X, what do we expect",
conditional on the model. Differences between scenarios are associations, not
proven causal effects (see panel.pretrend_check).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import GroupKFold

import core
import panel as pnl

HORIZONS = (1, 2, 3)
MIN_CCU = 50.0      # training rows need at least this many players now
MIN_AGE = 4         # and at least this many months of history
GENRE_COLS = [f"g_{g}" for g in core.GENRES]
BASE = ["lc", "t1", "t3", "vol", "age"] + GENRE_COLS
PAST = [f"{e}_p{k}" for e in ("patch", "sale") for k in (0, 1, 2)]


def _cols(h: int) -> list[str]:
    fut = [f"{e}_f{k}" for k in range(1, h + 1) for e in ("patch", "sale")]
    return BASE + PAST + fut


def _lgbm(seed: int = 0) -> LGBMRegressor:
    return LGBMRegressor(
        n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=30,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
        random_state=seed, verbose=-1, n_jobs=2,
    )


def make_frame(panel: pd.DataFrame) -> pd.DataFrame:
    """Feature + target frame, one row per game-month (NaN where unavailable)."""
    d = panel.sort_values(["g", "mo"]).reset_index(drop=True).copy()
    lc = d.set_index(["g", "mo"])["lc"]
    lag = lambda s, k: pnl._lag(d, s, k)  # noqa: E731
    l1, l2, l3 = lag(lc, 1), lag(lc, 2), lag(lc, 3)
    d["lag1"], d["lag2"], d["lag3"] = l1, l2, l3
    d["t1"] = d["lc"] - l1
    d["t3"] = d["lc"] - l3
    d["vol"] = np.std(np.column_stack([l1, l2, l3]), axis=1)  # NaN if any lag missing
    for h in HORIZONS:
        d[f"y{h}"] = lag(lc, -h) - d["lc"]
    for ev in ("patch", "sale"):
        s = d.set_index(["g", "mo"])[ev]
        for k in (0, 1, 2):
            d[f"{ev}_p{k}"] = d[ev] if k == 0 else lag(s, k)
        for k in (1, 2, 3):
            d[f"{ev}_f{k}"] = lag(s, -k)
    for g in core.GENRES:
        d[f"g_{g}"] = (d["genre"] == g).astype(int)
    return d


class Forecaster:
    def __init__(self):
        self.models: dict[int, LGBMRegressor] = {}
        self.resid_q: dict[int, tuple[float, float]] = {}
        self.metrics = pd.DataFrame()
        self.frame = pd.DataFrame()
        self.last_month = None

    # ------------------------------------------------------------------ fit
    @classmethod
    def fit(cls, panel: pd.DataFrame, n_splits: int = 5) -> "Forecaster":
        self = cls()
        d = make_frame(panel)
        self.frame = d
        self.last_month = int(d["mo"].max())
        elig = d[(d["ccu"] >= MIN_CCU) & (d["age"] >= MIN_AGE)]
        rows = []
        for h in HORIZONS:
            cols = _cols(h)
            tr = elig.dropna(subset=cols + [f"y{h}"]).reset_index(drop=True)
            if tr["g"].nunique() < 50 or len(tr) < 2000:
                raise ValueError("Not enough monthly history to train the forecaster.")
            X, y, grp = tr[cols], tr[f"y{h}"].to_numpy(), tr["g"].to_numpy()
            oof = np.zeros(len(tr))
            for a, b in GroupKFold(n_splits).split(X, y, grp):
                oof[b] = _lgbm().fit(X.iloc[a], y[a]).predict(X.iloc[b])
            res = y - oof
            self.resid_q[h] = (float(np.quantile(res, 0.10)), float(np.quantile(res, 0.90)))
            actual = np.expm1(tr["lc"].to_numpy() + y)
            ape = lambda pred: np.abs(actual - pred) / (actual + 1)  # noqa: E731
            naive = ape(np.expm1(tr["lc"].to_numpy()))
            model = ape(np.expm1(tr["lc"].to_numpy() + oof))
            rows.append({
                "Months ahead": h,
                "Game-months tested": len(tr),
                "Games": int(tr["g"].nunique()),
                "Typical error if players stay flat": 100 * float(np.median(naive)),
                "Typical error of this model": 100 * float(np.median(model)),
                "Within 25% of actual": 100 * float((model < 0.25).mean()),
                "Change explained (R2)": 1 - float((res**2).sum() / ((y - y.mean()) ** 2).sum()),
            })
            self.models[h] = _lgbm().fit(X, y)
        self.metrics = pd.DataFrame(rows)
        return self

    # -------------------------------------------------------------- predict
    def _features(self, state: dict, plan: dict, h: int) -> pd.DataFrame:
        lcs = np.log1p(np.asarray(state["ccu"], float))  # [t-3, t-2, t-1, t]
        f = {
            "lc": lcs[3], "t1": lcs[3] - lcs[2], "t3": lcs[3] - lcs[0],
            "vol": float(np.std(lcs[:3])), "age": float(state["age"]),
        }
        for g in core.GENRES:
            f[f"g_{g}"] = int(state["genre"] == g)
        for k in range(3):
            f[f"patch_p{k}"] = float(state["past_patch"][k])
            f[f"sale_p{k}"] = float(state["past_sale"][k])
        for k in range(1, h + 1):
            f[f"patch_f{k}"] = float(plan["patch"][k - 1])
            f[f"sale_f{k}"] = float(plan["sale"][k - 1])
        return pd.DataFrame([f])[_cols(h)]

    def predict(self, state: dict, plan: dict) -> pd.DataFrame:
        """Expected players and an 80% range for the next 1..3 months.

        plan = {"patch": [0/1]*3, "sale": [share of month on discount 0..1]*3}
        """
        out = []
        base = float(np.log1p(state["ccu"][3]))
        for h in HORIZONS:
            pred = float(self.models[h].predict(self._features(state, plan, h))[0])
            lo, hi = self.resid_q[h]
            out.append({
                "months_ahead": h,
                "expected": float(np.expm1(base + pred)),
                "low": float(np.expm1(base + pred + lo)),
                "high": float(np.expm1(base + pred + hi)),
            })
        return pd.DataFrame(out)

    # ------------------------------------------------------------ scenarios
    def scenarios(self, state: dict, sale_days: int = 14) -> pd.DataFrame:
        """Standard what-ifs, ranked by average players over the next 3 months."""
        s = min(sale_days / 30.4375, 1.0)
        z = [0, 0, 0]
        plans = {
            "Do nothing": (z, z),
            "Patch next month": ([1, 0, 0], z),
            "Patch in 2 months": ([0, 1, 0], z),
            "Patch in 3 months": ([0, 0, 1], z),
            f"{sale_days}-day sale next month": (z, [s, 0, 0]),
            f"{sale_days}-day sale in 2 months": (z, [0, s, 0]),
            f"{sale_days}-day sale in 3 months": (z, [0, 0, s]),
            "Patch next month + sale in 2 months": ([1, 0, 0], [0, s, 0]),
            "Patch and sale together next month": ([1, 0, 0], [s, 0, 0]),
            "Patch every month": ([1, 1, 1], z),
        }
        rows, base_avg = [], None
        for name, (pt, sl) in plans.items():
            p = self.predict(state, {"patch": pt, "sale": sl})
            avg = float(p["expected"].mean())
            if name == "Do nothing":
                base_avg = avg
            rows.append({
                "Plan": name,
                "Average players, next 3 months": avg,
                "Players in 3 months": float(p["expected"].iloc[-1]),
            })
        out = pd.DataFrame(rows)
        out["vs doing nothing"] = 100 * (out["Average players, next 3 months"] / base_avg - 1)
        return out.sort_values("Average players, next 3 months", ascending=False).reset_index(drop=True)

    # --------------------------------------------------------- game picker
    def games(self, max_stale_months: int = 1) -> pd.DataFrame:
        """Games that have a recent, complete state (latest month, 4 months of CCU)."""
        d = self.frame
        ok = d.dropna(subset=["t3", "vol"])
        last = ok.groupby("g")["mo"].transform("max")
        cur = ok[(ok["mo"] == last) & (ok["mo"] >= self.last_month - max_stale_months) & (ok["age"] >= 3)]
        cur = cur.copy()
        cur["label"] = cur["game"].astype(str) + " (" + cur["app_id"].astype(str) + ")"
        return cur[["g", "label", "genre", "age", "ccu", "mo"]].sort_values("label").reset_index(drop=True)

    def state_for_game(self, g) -> tuple[dict, dict]:
        d = self.frame[self.frame["g"] == g].dropna(subset=["t3", "vol"])
        r = d.sort_values("mo").iloc[-1]
        ccu = list(np.expm1([r["lag3"], r["lag2"], r["lag1"], r["lc"]]))
        pp = [r[f"patch_p{k}"] for k in range(3)]
        ps = [r[f"sale_p{k}"] for k in range(3)]
        unknown = bool(np.isnan(pp + ps).any())
        state = {
            "ccu": ccu, "age": int(r["age"]), "genre": r["genre"],
            "past_patch": list(np.nan_to_num(pp)), "past_sale": list(np.nan_to_num(ps)),
        }
        hist = self.frame[self.frame["g"] == g].sort_values("mo").tail(12)
        info = {
            "name": r["game"], "month": str(r["month"]), "unknown_events": unknown,
            "history": pd.DataFrame({"month": hist["month"].astype(str), "ccu": hist["ccu"]}),
        }
        return state, info


if __name__ == "__main__":
    import sys
    raw = pd.read_csv(sys.argv[1])
    fc = Forecaster.fit(pnl.build_panel(raw))
    pd.set_option("display.width", 200)
    print(fc.metrics.round(1).to_string(index=False))
    gm = fc.games()
    st_, info = fc.state_for_game(gm.iloc[0]["g"])
    print(info["name"], st_)
    print(fc.scenarios(st_).round(1).to_string(index=False))
