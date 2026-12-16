"""Transparent clusters (static variables) -> launch benchmark and settled-phase baseline decay.

The static variables are used ONLY to group similar games. Nothing here is a black box:
every cluster shows how many games it holds and the median path of those games.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import core

MIN_CLUSTER = 15  # clusters smaller than this are folded into their genre


def static_attrs(raw: pd.DataFrame) -> pd.DataFrame:
    r = raw.copy()
    r.columns = [str(c).strip().lstrip("﻿").lower() for c in r.columns]
    r = r.reset_index(drop=True)
    tags = r["genre"].fillna("").astype(str).str.lower()
    out = pd.DataFrame({"g": r.index})
    out["mode"] = np.where(tags.str.contains("multiplayer|co-op|online co-op|pvp|mmo"), "Multiplayer", "Single-player")
    rel = pd.to_datetime(r.get("release_date"), errors="coerce")
    price = []
    for v, x in zip(r["price_history"], rel):
        try:
            price.append(core._parse_price_history(core._price_json_to_pairs(v, x))[0] if isinstance(v, str) else np.nan)
        except Exception:
            price.append(np.nan)
    price = pd.Series(price)
    out["price_tier"] = np.where(price <= 0, "Free", np.where(price.isna(), "Unknown", "Paid"))
    return out


def build(panel: pd.DataFrame, raw: pd.DataFrame) -> dict:
    st = static_attrs(raw)
    p = panel.merge(st, on="g", how="left")
    p["price_tier"] = p["price_tier"].fillna("Unknown")
    game = p.groupby("g").agg(genre=("genre", "first"), mode=("mode", "first"), price_tier=("price_tier", "first"))
    game["cluster"] = game["genre"] + " | " + game["mode"] + " | " + game["price_tier"]
    size = game["cluster"].map(game["cluster"].value_counts())
    game.loc[size < MIN_CLUSTER, "cluster"] = game["genre"] + " | (other)"
    p = p.merge(game[["cluster"]], left_on="g", right_index=True)

    # launch benchmark: peak of months 1-3 after release, only for games whose first months were captured
    early = p[(p["age"] >= 1) & (p["age"] <= 3)]
    launch = early.groupby("g")["ccu"].max().rename("launch_ccu")
    cnt = early.groupby("g").size()
    launch = launch[cnt.reindex(launch.index) >= 2]
    game = game.join(launch)
    # path relative to launch for months 1..60
    q = p.merge(launch.reset_index(), on="g")
    q["rel"] = q["ccu"] / q["launch_ccu"]
    q = q[(q["age"] >= 1) & (q["age"] <= 60)]
    paths = (q.groupby(["cluster", "age"])
               .agg(median_rel=("rel", "median"), q25=("rel", lambda s: s.quantile(.25)),
                    q75=("rel", lambda s: s.quantile(.75)), n=("g", "nunique")).reset_index())
    summary = (game.dropna(subset=["launch_ccu"]).groupby("cluster")
               .agg(games=("launch_ccu", "size"), median_launch_ccu=("launch_ccu", "median"),
                    p25=("launch_ccu", lambda s: s.quantile(.25)), p75=("launch_ccu", lambda s: s.quantile(.75))))

    def _at(age):
        s = paths[paths["age"] == age].set_index("cluster")
        return s["median_rel"].where(s["n"] >= 8)
    for a, name in ((6, "kept_m6"), (12, "kept_m12"), (24, "kept_m24"), (36, "kept_m36")):
        summary[name] = _at(a)
    # settled decay: median monthly change from month 13 on, per cluster (calendar-month adjusted)
    late = p[(p["age"] >= 13) & (p["prev_ccu"] >= 50)].dropna(subset=["y"]).copy()
    # remove calendar seasonality but keep the overall level, so values are real monthly changes
    seas = late.groupby("cal_month")["y"].transform("mean") - late["y"].mean()
    late["y_adj"] = late["y"] - seas
    dec = late.groupby("cluster").agg(m=("y_adj", "mean"), games=("g", "nunique"))
    summary["settled_monthly_pct"] = 100 * (np.exp(dec["m"]) - 1)
    summary["settled_games"] = dec["games"]
    summary = summary.sort_values("games", ascending=False)
    return {"panel": p, "game": game, "summary": summary, "paths": paths}
