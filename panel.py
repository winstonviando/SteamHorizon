"""panel.py - Event-impact model on a game x month panel.

Goal: for a game, estimate how a short-term event (a patch, a sale) changes the
player count over the following weeks/months, separately from long-term
launch decisions (genre, base price, DLC), which never change inside one game.

Data needed: the RAW scrape, i.e. `ccu_history` as the JSON list of monthly
`avg_players` (full life of the game), `patch_dates` as a JSON list of dates and
`price_history` as the JSON list of price changes (with `shop_name`,
`discount_percent`, `timestamp`).

Method (short-term): two-way fixed-effects style regression on monthly growth
    d ln(CCU)_{i,t} = sum_k b_k * event_{i,t-k} + age bucket + calendar month + e
so Steam-wide seasonality (calendar month) and normal ageing decay (age bucket)
are removed. The cumulative effect after h months is sum_{k<=h} b_k, i.e. the
change of the player count relative to the same game with no event.
Standard errors are clustered by game.

IMPORTANT: results are ASSOCIATIONS, not proven causal effects (developers choose
when to patch or discount).

CLI:  python panel.py path/to/raw_export.csv
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

import core

Z95 = 1.96
SALE_BINS = {  # label -> (min %, max %) of discount depth
    "sale_lt25": (0.01, 24.99),
    "sale_25_49": (25.0, 49.99),
    "sale_50p": (50.0, 100.0),
}
EVENT_LABELS = {
    "patch": "Patch / update (in month)",
    "sale": "Sale (share of month on discount)",
    "sale_lt25": "Sale, discount under 25%",
    "sale_25_49": "Sale, discount 25-49%",
    "sale_50p": "Sale, discount 50%+",
}


# --------------------------------------------------------------------------- #
# Panel construction
# --------------------------------------------------------------------------- #
def _norm_cols(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw.copy()
    raw.columns = [str(c).strip().lstrip("﻿").lower() for c in raw.columns]
    return raw


def supports_panel(raw: pd.DataFrame | None) -> bool:
    """True when the upload still has the full JSON monthly history."""
    if raw is None or not isinstance(raw, pd.DataFrame):
        return False
    raw = _norm_cols(raw)
    if "ccu_history" not in raw.columns:
        return False
    s = raw["ccu_history"].dropna().astype(str).str.lstrip()
    return len(s) > 0 and bool(s.str.startswith("[{").mean() > 0.5)


def _loads(v):
    if not isinstance(v, str):
        return None
    try:
        out = json.loads(v)
        return out if isinstance(out, list) else None
    except Exception:
        return None


def _month_overlap_days(start: pd.Timestamp, end: pd.Timestamp):
    """Yield (Period, days) for [start, end) split across calendar months."""
    cur = start
    while cur < end:
        p = cur.to_period("M")
        nxt = min(end, (p + 1).start_time)
        yield p, (nxt - cur).days
        cur = nxt


def _sale_intervals(entries: list[dict]):
    """Steam price entries (sorted) -> list of (start, end, discount_pct)."""
    out = []
    for a, b in zip(entries, entries[1:] + [None]):
        try:
            disc = float(a.get("discount_percent", 0) or 0)
            if disc <= 0:
                continue
            s = pd.Timestamp(str(a["timestamp"])[:10])
            e = pd.Timestamp(str(b["timestamp"])[:10]) if b else s + pd.Timedelta(days=14)
            if (e - s).days > 60 or e <= s:  # missing end record: assume a 2-week sale
                e = s + pd.Timedelta(days=14)
            out.append((s, e, disc))
        except Exception:
            continue
    return out


def build_panel(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per game x month with player count, growth and event flags.

    Unknown event data (no patch list, no Steam price record, months before the
    price record starts) is NaN, never 0, so it is excluded instead of being
    mistaken for "no event".
    """
    raw = _norm_cols(raw)
    id_col = next((c for c in raw.columns if c.endswith("app_id") or c.endswith("pp_id")), None)
    rows = []
    for i, r in raw.reset_index(drop=True).iterrows():
        items = _loads(r.get("ccu_history"))
        if not items:
            continue
        months = {}
        for it in items:
            if str(it.get("month", "")).strip().lower() == "last 30 days":
                continue
            m = pd.to_datetime(it.get("month"), format="%B %Y", errors="coerce")
            try:
                v = float(it.get("avg_players"))
            except (TypeError, ValueError):
                continue
            if pd.notna(m) and np.isfinite(v) and v >= 0:
                months[m.to_period("M")] = v
        if len(months) < 4:
            continue

        # patches
        plist = _loads(r.get("patch_dates"))
        patch_known = plist is not None
        pcount: dict = {}
        if patch_known:
            for x in pd.to_datetime(pd.Series(plist, dtype=object), errors="coerce").dropna().dt.normalize().unique():
                p = pd.Timestamp(x).to_period("M")
                pcount[p] = pcount.get(p, 0) + 1

        # sales (Steam shop only)
        price = _loads(r.get("price_history"))
        steam = []
        if price:
            steam = sorted(
                (p for p in price if str(p.get("shop_name", "")).strip().lower() == "steam"),
                key=lambda p: str(p.get("timestamp", "")),
            )
        cover = None
        sdays: dict = {}
        if steam:
            try:
                cover = pd.Timestamp(str(steam[0]["timestamp"])[:10]).to_period("M")
            except Exception:
                cover = None
            for s, e, disc in _sale_intervals(steam):
                label = next(k for k, (lo, hi) in SALE_BINS.items() if lo <= disc <= hi) if disc >= 0.01 else None
                if label is None:
                    continue
                for p, nd in _month_overlap_days(s, e):
                    d = sdays.setdefault(p, {k: 0 for k in SALE_BINS})
                    d[label] += nd

        genre_raw = r.get("genre")
        genre = genre_raw if genre_raw in core.GENRES else core._map_genre(genre_raw)
        gid = r[id_col] if id_col else i
        first = min(months)
        for p, v in sorted(months.items()):
            row = {
                "g": i,
                "app_id": gid,
                "game": r.get("game_name"),
                "genre": genre,
                "month": p,
                "mo": p.ordinal,
                "age": p.ordinal - first.ordinal,
                "ccu": v,
                "patch_n": float(pcount.get(p, 0)) if patch_known else np.nan,
                "patch": float(pcount.get(p, 0) > 0) if patch_known else np.nan,
            }
            if cover is not None and p >= cover:
                dim = p.days_in_month
                parts = sdays.get(p, {k: 0 for k in SALE_BINS})
                for k in SALE_BINS:
                    row[k] = min(parts[k] / dim, 1.0)
                row["sale"] = min(sum(parts.values()) / dim, 1.0)
            else:
                row["sale"] = np.nan
                for k in SALE_BINS:
                    row[k] = np.nan
            rows.append(row)

    d = pd.DataFrame(rows)
    if d.empty:
        raise ValueError("No usable monthly history found (need the raw JSON `ccu_history`).")
    d = d.drop_duplicates(["g", "mo"]).sort_values(["g", "mo"]).reset_index(drop=True)
    d["lc"] = np.log1p(d["ccu"])

    lc_s = d.set_index(["g", "mo"])["lc"]
    d["prev_lc"] = _lag(d, lc_s, 1)
    d["y"] = d["lc"] - d["prev_lc"]
    d["prev_ccu"] = np.expm1(d["prev_lc"])

    gm = d.groupby("g")["ccu"].median()
    q = gm.rank(pct=True)
    tier = pd.cut(q, [0, 1 / 3, 2 / 3, 1.0], labels=["Small games", "Mid-size games", "Large games"])
    d["size_tier"] = d["g"].map(tier.astype(str))
    d["life_stage"] = pd.cut(
        d["age"], [-1, 12, 36, 10_000], labels=["Year 1", "Years 2-3", "Year 4+"]
    ).astype(str)
    d["age_bucket"] = pd.cut(d["age"], [-1, 0, 3, 6, 12, 24, 48, 10_000]).astype(str)
    d["cal_month"] = d["month"].astype(str)
    return d


def _lag(d: pd.DataFrame, series: pd.Series, k: int) -> np.ndarray:
    """Value of `series` (indexed by g, mo) k months earlier; NaN if missing."""
    idx = pd.MultiIndex.from_arrays([d["g"].to_numpy(), d["mo"].to_numpy() - k])
    return series.reindex(idx).to_numpy()


# --------------------------------------------------------------------------- #
# Short-term event effects
# --------------------------------------------------------------------------- #
def fit_effects(
    panel: pd.DataFrame,
    events: tuple[str, ...] = ("patch", "sale"),
    lags: int = 3,
    group_col: str | None = None,
    min_prev_ccu: float = 50.0,
    min_obs: int = 500,
) -> pd.DataFrame:
    """Cumulative effect (%) of each event on CCU after 0..lags months.

    Returns one row per (group, event, horizon). `group` is "All games" when
    group_col is None. Effects are relative to the same game with no event.
    """
    d = panel[(panel["age"] >= 2) & (panel["prev_ccu"] >= min_prev_ccu)].copy()
    d = d.dropna(subset=["y"])
    ev_series = {ev: panel.set_index(["g", "mo"])[ev] for ev in events}
    lagcols: dict[str, list[str]] = {}
    for ev in events:
        lagcols[ev] = []
        for k in range(lags + 1):
            c = f"{ev}_l{k}"
            d[c] = d[ev] if k == 0 else _lag(d, ev_series[ev], k)
            lagcols[ev].append(c)
    allcols = [c for cs in lagcols.values() for c in cs]
    d = d.dropna(subset=allcols)

    groups = [("All games", d)] if group_col is None else [
        (str(k), sub) for k, sub in d.groupby(group_col) if str(k) not in ("nan", "None")
    ]
    out = []
    for gname, sub in groups:
        if len(sub) < min_obs or sub["g"].nunique() < 30:
            continue
        keep = [c for c in allcols if sub[c].std() > 0]
        if len(keep) < len(allcols):  # an event never varies here: cannot estimate
            continue
        sub = sub.copy()
        sub["gid"] = pd.factorize(sub["g"])[0]
        formula = "y ~ " + " + ".join(allcols) + " + C(age_bucket) + C(cal_month)"
        try:
            m = smf.ols(formula, sub).fit(cov_type="cluster", cov_kwds={"groups": sub["gid"]})
        except Exception:
            continue
        names, beta, cov = list(m.params.index), m.params.to_numpy(), m.cov_params().to_numpy()
        for ev in events:
            idxs = [names.index(c) for c in lagcols[ev]]
            for h in range(lags + 1):
                L = np.zeros(len(beta))
                L[idxs[: h + 1]] = 1.0
                est = float(L @ beta)
                se = float(np.sqrt(max(L @ cov @ L, 0.0)))
                out.append(
                    {
                        "group": gname,
                        "event": ev,
                        "horizon": h,
                        "effect_pct": 100 * (np.exp(est) - 1),
                        "ci_low": 100 * (np.exp(est - Z95 * se) - 1),
                        "ci_high": 100 * (np.exp(est + Z95 * se) - 1),
                        "log_effect": est,
                        "log_se": se,
                        "n_obs": len(sub),
                        "n_games": int(sub["g"].nunique()),
                    }
                )
    return pd.DataFrame(out)


def pretrend_check(
    panel: pd.DataFrame, events: tuple[str, ...] = ("patch", "sale"), min_prev_ccu: float = 50.0
) -> pd.DataFrame:
    """Placebo test: does an event NEXT month 'predict' growth THIS month?

    A real effect should be ~0 here. A clearly non-zero value means developers
    time events to what players are already doing, so the main estimates carry
    that bias (they are then associations, not clean effects).
    """
    d = panel[(panel["age"] >= 2) & (panel["prev_ccu"] >= min_prev_ccu)].dropna(subset=["y"]).copy()
    ev_series = {ev: panel.set_index(["g", "mo"])[ev] for ev in events}
    cols = []
    for ev in events:
        d[f"{ev}_c0"] = d[ev]
        d[f"{ev}_c1"] = _lag(d, ev_series[ev], 1)
        d[f"{ev}_lead1"] = _lag(d, ev_series[ev], -1)
        cols += [f"{ev}_c0", f"{ev}_c1", f"{ev}_lead1"]
    d = d.dropna(subset=cols)
    d["gid"] = pd.factorize(d["g"])[0]
    m = smf.ols("y ~ " + " + ".join(cols) + " + C(age_bucket) + C(cal_month)", d).fit(
        cov_type="cluster", cov_kwds={"groups": d["gid"]}
    )
    ci = m.conf_int()
    rows = []
    for ev in events:
        c = f"{ev}_lead1"
        rows.append(
            {
                "event": ev,
                "lead_effect_pct": 100 * (np.exp(m.params[c]) - 1),
                "ci_low": 100 * (np.exp(ci.loc[c, 0]) - 1),
                "ci_high": 100 * (np.exp(ci.loc[c, 1]) - 1),
                "p_value": float(m.pvalues[c]),
            }
        )
    return pd.DataFrame(rows)


def project(effects: pd.DataFrame, event: str, group: str, base_ccu: float, intensity: float = 1.0) -> pd.DataFrame:
    """Expected player count path after an event vs doing nothing.

    `base_ccu` is the player count you would expect without the event.
    `intensity` scales a sale (1.0 = discounted the whole month, 0.5 = ~2 weeks);
    leave at 1.0 for a patch.
    """
    e = effects[(effects["event"] == event) & (effects["group"] == group)].sort_values("horizon")
    if e.empty:
        raise ValueError("No estimate for this event / group.")
    le, se = e["log_effect"].to_numpy() * intensity, e["log_se"].to_numpy() * intensity
    return pd.DataFrame(
        {
            "horizon": e["horizon"].to_numpy(),
            "expected_ccu": base_ccu * np.exp(le),
            "low": base_ccu * np.exp(le - Z95 * se),
            "high": base_ccu * np.exp(le + Z95 * se),
            "effect_pct": 100 * (np.exp(le) - 1),
        }
    )


# --------------------------------------------------------------------------- #
# Long-term (launch decision) factors
# --------------------------------------------------------------------------- #
def long_term_model(raw: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Game-level regression of launch decisions on early size and retention.

    size      = ln(1 + mean CCU over months 2-7 of the game's life)
    retention = ln(1+CCU month 7) - ln(1+CCU month 2)   (higher = decays less)
    Predictors are things a developer decides at the start: genre, free-to-play,
    base price, DLC count, release year. Robust (HC3) standard errors.
    """
    raw = _norm_cols(raw).reset_index(drop=True)
    early = panel[(panel["age"] >= 1) & (panel["age"] <= 6)]
    cnt = early.groupby("g")["ccu"].count()
    ok = cnt[cnt == 6].index
    early = early[early["g"].isin(ok)]
    size = np.log1p(early.groupby("g")["ccu"].mean())
    first = early[early["age"] == 1].set_index("g")["lc"]
    last = early[early["age"] == 6].set_index("g")["lc"]
    ret = last - first

    rel = pd.to_datetime(raw.get("release_date"), errors="coerce")
    base_price = []
    for v, r in zip(raw.get("price_history", pd.Series(index=raw.index, dtype=object)), rel):
        pairs = core._price_json_to_pairs(v, r) if isinstance(v, str) else ""
        base_price.append(core._parse_price_history(pairs)[0] if pairs else np.nan)
    g = pd.DataFrame(
        {
            "price": base_price,
            "dlc": pd.to_numeric(raw.get("dlc_count"), errors="coerce"),
            "year": rel.dt.year + rel.dt.dayofyear / 366.0,
        },
        index=raw.index,
    )
    genre = panel.drop_duplicates("g").set_index("g")["genre"]
    g = g.join(genre, how="inner")
    g["size"], g["retention"] = size, ret
    g = g.dropna()
    g["free"] = (g["price"] <= 0).astype(int)
    g["log_price"] = np.log1p(g["price"])
    g["log_dlc"] = np.log1p(g["dlc"].clip(lower=0))
    ref_genre = g["genre"].value_counts().idxmax()
    if len(g) < 60:
        raise ValueError("Too few games with price, release date and 7+ months of history.")

    rows = []
    for outcome in ("size", "retention"):
        f = (
            f"{outcome} ~ C(genre, Treatment(reference='{ref_genre}')) + free + log_price + log_dlc + year"
        )
        m = smf.ols(f, g).fit(cov_type="HC3")
        ci = m.conf_int()
        for term in m.params.index:
            if term == "Intercept":
                continue
            clean = (
                term.replace("C(genre, Treatment(reference='%s'))[T." % ref_genre, "Genre: ").rstrip("]")
                .replace("free", "Free-to-play (vs paid)")
                .replace("log_price", "Price (ln of USD+1)")
                .replace("log_dlc", "DLC count (ln of count+1)")
                .replace("year", "Release year (+1 year)")
            )
            b, lo, hi = m.params[term], ci.loc[term, 0], ci.loc[term, 1]
            rows.append(
                {
                    "outcome": outcome,
                    "factor": clean,
                    "effect_pct": 100 * (np.exp(b) - 1),
                    "ci_low": 100 * (np.exp(lo) - 1),
                    "ci_high": 100 * (np.exp(hi) - 1),
                    "p_value": float(m.pvalues[term]),
                    "n_games": len(g),
                    "reference_genre": ref_genre,
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Convenience: everything at once (used by the app and the CLI)
# --------------------------------------------------------------------------- #
def run_all(raw: pd.DataFrame, min_prev_ccu: float = 50.0, lags: int = 3, panel: pd.DataFrame | None = None) -> dict:
    if panel is None:
        panel = build_panel(raw)
    main = fit_effects(panel, ("patch", "sale"), lags, None, min_prev_ccu)
    by_genre = fit_effects(panel, ("patch", "sale"), lags, "genre", min_prev_ccu)
    by_size = fit_effects(panel, ("patch", "sale"), lags, "size_tier", min_prev_ccu)
    by_stage = fit_effects(panel, ("patch", "sale"), lags, "life_stage", min_prev_ccu)
    depth = fit_effects(panel, ("patch",) + tuple(SALE_BINS), lags, None, min_prev_ccu)
    try:
        longterm = long_term_model(raw, panel)
    except Exception:
        longterm = pd.DataFrame()
    try:
        pretrend = pretrend_check(panel, ("patch", "sale"), min_prev_ccu)
    except Exception:
        pretrend = pd.DataFrame()
    return {
        "panel": panel,
        "pretrend": pretrend,
        "main": main,
        "by_genre": by_genre,
        "by_size": by_size,
        "by_stage": by_stage,
        "depth": depth,
        "longterm": longterm,
    }


def _print_report(res: dict) -> None:
    pd.set_option("display.width", 200)
    p = res["panel"]
    print(f"games {p['g'].nunique()}, game-months {len(p):,}")
    show = lambda df: print(df[["group", "event", "horizon", "effect_pct", "ci_low", "ci_high", "n_games"]].round(1).to_string(index=False))
    print("\n== All games ==");           show(res["main"])
    print("\n== By genre ==");            show(res["by_genre"])
    print("\n== By game size ==");        show(res["by_size"])
    print("\n== By life stage ==");       show(res["by_stage"])
    print("\n== Sale depth ==");          show(res["depth"])
    if not res["longterm"].empty:
        print("\n== Long-term factors ==")
        print(res["longterm"].round(3).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: python panel.py raw_export.csv")
    _print_report(run_all(pd.read_csv(sys.argv[1])))
