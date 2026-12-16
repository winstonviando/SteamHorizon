"""
Core pipeline for the Steam Indie Game player-retention forecaster.

Implements Chapter 3 spec:
  3.2  dataset schema + raw ccu_history, patch_dates & price_history parser + synthetic generator
  3.3  genre-median tier stratification
  3.4  progressive feature horizons H1/H2/H3, targets (log M6, survival, stagnancy)
  3.5  regressors (XGB / LGBM / RF / MLP), survival (KM / CoxPH / RSF), prescriptive rules
  3.6  metrics (MAE, RMSE, MAPE, A%, dA%, C-index, IBS)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Protocol, Sequence, cast

import json
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

try:
    from sksurv.ensemble import RandomSurvivalForest
    from sksurv.metrics import integrated_brier_score
    from sksurv.util import Surv
except ImportError:
    RandomSurvivalForest = None
    integrated_brier_score = None
    Surv = None

from xgboost import XGBRegressor

EPS = 1e-5

GENRES = [
    "Action_Roguelike",
    "RPG_Tactical",
    "Simulation_Strategy",
    "Platformer_Puzzle",
    "Casual_Sandbox",
]
REQUIRED_COLS = [
    "app_id",
    "game_name",
    "genre",
    "release_date",
    "ccu_history",
    "price_history",
    "dlc_count",
    "patch_dates",
    "positive_review_pct",
]
MODELS = ["XGBoost", "LightGBM", "Random Forest", "MLP"]
HORIZONS = ["H1", "H2", "H3"]


# --------------------------------------------------------------------------- #
# Raw sequence parsers (ccu_history, patch_dates & price_history)
# --------------------------------------------------------------------------- #
def _is_blank(value) -> bool:
    """Return True for missing or empty CSV values without failing on arrays."""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in {"", "[]", "none", "nan", "null"}
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _parse_ccu_history(val, min_months: int = 6) -> list[float]:
    """Parse monthly CCU sequence into [m1, m2, m3, m4, m5, m6]."""
    if _is_blank(val):
        return [np.nan] * 6

    if isinstance(val, (list, tuple, set, np.ndarray)):
        tokens = list(val)
    else:
        raw_tokens = re.split(r"[;|,]", str(val))
        tokens = [t.strip().strip("[]()'\\\"") for t in raw_tokens if t.strip()]

    values: list[float] = []
    for token in tokens:
        s = str(token).strip()
        if ":" in s:
            _, s = s.rsplit(":", 1)
        try:
            num = float(s.replace(",", "").strip())
        except (TypeError, ValueError):
            return [np.nan] * 6
        if not np.isfinite(num) or num < 0:
            return [np.nan] * 6
        values.append(num)

    if len(values) < min_months:
        return [np.nan] * 6

    return (values + [np.nan] * 6)[:6]


def _extract_ccu_matrix(df: pd.DataFrame, min_months: int = 6) -> np.ndarray:
    """Extract an (N, 6) float array of monthly CCU from `ccu_history`."""
    if "ccu_history" not in df.columns:
        raise ValueError("Missing required column: ccu_history")
    parsed = [_parse_ccu_history(v, min_months=min_months) for v in df["ccu_history"]]
    return np.asarray(parsed, dtype=float).reshape(-1, 6)

def _parse_patch_dates(
    val, release_dt: pd.Timestamp | None = None
) -> tuple[int, float]:
    """Return patch count in the first 90 days and days since last patch."""
    if _is_blank(val):
        return 0, 90.0

    if isinstance(val, (list, tuple, set, np.ndarray)):
        tokens = list(val)
    else:
        raw_tokens = re.split(r"[;|,]", str(val))
        tokens = [t.strip().strip("[]()'\\\"") for t in raw_tokens if t.strip()]

    parsed = []
    for token in tokens:
        dt = pd.to_datetime(token, errors="coerce")
        if pd.notna(dt):
            parsed.append(pd.Timestamp(dt).normalize())

    if not parsed:
        return 0, 90.0

    parsed = sorted(set(parsed))
    if release_dt is not None and pd.notna(release_dt):
        release_dt = pd.Timestamp(release_dt).normalize()
        cutoff = release_dt + pd.Timedelta(days=90)
        window = [d for d in parsed if release_dt <= d <= cutoff]
        if not window:
            return 0, 90.0
        return len(window), max(0.0, float((cutoff - window[-1]).days))

    return len(parsed), 15.0


def _parse_price_history(val) -> tuple[float, int, float]:
    """Parse price history into (base_price_usd, discount_count, max_discount_pct)."""
    if _is_blank(val):
        return np.nan, 0, 0.0

    if isinstance(val, (list, tuple, set, np.ndarray)):
        tokens = list(val)
    else:
        raw_tokens = re.split(r"[;|,]", str(val))
        tokens = [t.strip().strip("[]()'\\\"") for t in raw_tokens if t.strip()]

    entries = []
    for position, token in enumerate(tokens):
        token = str(token).strip()
        if ":" in token:
            date_part, price_part = token.rsplit(":", 1)
            parsed_date = pd.to_datetime(date_part.strip(), errors="coerce")
        else:
            parsed_date = pd.NaT
            price_part = token

        price_part = price_part.replace("$", "").replace("USD", "").strip()
        try:
            price = float(price_part)
        except (TypeError, ValueError):
            continue
        if np.isfinite(price) and price >= 0:
            entries.append((parsed_date, position, price))

    if not entries:
        return np.nan, 0, 0.0

    if any(pd.notna(item[0]) for item in entries):
        entries.sort(
            key=lambda item: (
                "" if pd.isna(item[0]) else pd.Timestamp(item[0]).isoformat(),
                item[1],
            )
        )
    prices = [item[2] for item in entries]

    base_price = float(max(prices))
    if base_price <= 0:
        return 0.0, 0, 0.0

    discount_count = 0
    in_sale = False
    for p in prices:
        if p < base_price - 1e-4:
            if not in_sale:
                discount_count += 1
                in_sale = True
        else:
            in_sale = False

    max_discount_pct = max(0.0, (base_price - min(prices)) / base_price * 100.0)
    return round(base_price, 2), int(discount_count), round(max_discount_pct, 1)


# --------------------------------------------------------------------------- #
# 3.2  Data: synthetic generator + validation
# --------------------------------------------------------------------------- #
_GENRE_PARAMS = {
    "Action_Roguelike": (5.0, 1.25, 0.45, [0.05, 0.15, 0.35, 0.30, 0.10, 0.05]),
    "RPG_Tactical": (4.7, 1.20, 0.38, [0.02, 0.08, 0.25, 0.35, 0.20, 0.10]),
    "Simulation_Strategy": (4.9, 1.30, 0.34, [0.03, 0.10, 0.27, 0.30, 0.20, 0.10]),
    "Platformer_Puzzle": (4.4, 1.15, 0.50, [0.10, 0.30, 0.35, 0.18, 0.05, 0.02]),
    "Casual_Sandbox": (4.6, 1.35, 0.30, [0.15, 0.30, 0.30, 0.15, 0.07, 0.03]),
}
_PRICE_POINTS = [0.0, 4.99, 9.99, 14.99, 19.99, 24.99]


def generate_synthetic(n_total: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Synthetic indie-game telemetry with single-column `ccu_history`."""
    rng = np.random.default_rng(seed)
    n_per = max(200, int(np.ceil(n_total / len(GENRES))))
    rows = []
    for genre, (mu, sigma, base_decay, price_w) in _GENRE_PARAMS.items():
        m1 = np.clip(np.exp(rng.normal(mu, sigma, n_per)), 3, None)
        price = rng.choice(_PRICE_POINTS, size=n_per, p=price_w)
        positive = np.clip(rng.normal(78, 13, n_per), 30, 98)
        updates = rng.poisson(1.3, n_per)
        dlc = rng.poisson(0.35, n_per)

        k = (
            base_decay
            + 0.30 * (positive < 70)
            - 0.06 * np.minimum(updates, 4)
            - 0.05 * np.minimum(dlc, 2)
            - 0.004 * (positive - 78)
            + rng.normal(0, 0.10, n_per)
        )
        k = np.clip(k, -0.10, 1.3)
        floor = np.clip(
            rng.uniform(0.02, 0.30, n_per) + 0.002 * (positive - 78), 0.01, 0.5
        )

        months = np.arange(1, 7)
        ccu = np.empty((n_per, 6))
        for j, t in enumerate(months):
            shape = floor + (1 - floor) * np.exp(-k * (t - 1))
            noise = np.exp(rng.normal(0, 0.07, n_per))
            ccu[:, j] = m1 * shape * (noise if t > 1 else 1.0)
        ccu = np.maximum(1, np.round(ccu)).astype(int)

        rel_offsets = rng.integers(0, 1800, n_per)
        base_dt = pd.Timestamp("2019-01-01")
        rel_dates = [base_dt + pd.Timedelta(days=int(d)) for d in rel_offsets]
        patch_strs, price_hist_strs = [], []
        disc_counts, max_discs, days_since_list = [], [], []

        for idx_i in range(n_per):
            rd = rel_dates[idx_i]
            n_u = int(updates[idx_i])
            if n_u == 0:
                patch_strs.append("")
                days_since_list.append(90.0)
            else:
                p_days = sorted(
                    rng.choice(np.arange(3, 89), size=min(n_u, 20), replace=False)
                )
                p_dts = [rd + pd.Timedelta(days=int(x)) for x in p_days]
                patch_strs.append(";".join(d.strftime("%Y-%m-%d") for d in p_dts))
                days_since_list.append(float(90 - p_days[-1]))

            p0 = float(price[idx_i])
            if p0 == 0.0:
                price_hist_strs.append(f"{rd.strftime('%Y-%m-%d')}:0.00")
                disc_counts.append(0)
                max_discs.append(0.0)
            elif rng.random() < 0.45:
                sale_dt = rd + pd.Timedelta(days=int(rng.integers(35, 85)))
                end_dt = sale_dt + pd.Timedelta(days=7)
                disc_rate = float(rng.choice([0.15, 0.20, 0.25, 0.30]))
                sale_p = round(p0 * (1.0 - disc_rate), 2)
                price_hist_strs.append(
                    f"{rd.strftime('%Y-%m-%d')}:{p0:.2f};"
                    f"{sale_dt.strftime('%Y-%m-%d')}:{sale_p:.2f};"
                    f"{end_dt.strftime('%Y-%m-%d')}:{p0:.2f}"
                )
                disc_counts.append(1)
                max_discs.append(round(disc_rate * 100.0, 1))
            else:
                price_hist_strs.append(f"{rd.strftime('%Y-%m-%d')}:{p0:.2f}")
                disc_counts.append(0)
                max_discs.append(0.0)

        df = pd.DataFrame(
            {
                "genre": genre,
                "release_date": [d.strftime("%Y-%m-%d") for d in rel_dates],
                "ccu_history": [";".join(map(str, row)) for row in ccu],
                "price_history": price_hist_strs,
                "price_usd": price,
                "discount_count": disc_counts,
                "max_discount_pct": max_discs,
                "dlc_count": dlc,
                "patch_dates": patch_strs,
                "update_count": updates,
                "days_since_last_patch": days_since_list,
                "positive_review_pct": np.round(positive, 1),
            }
        )
        rows.append(df)

    out = (
        pd.concat(rows, ignore_index=True)
        .sample(frac=1, random_state=seed)
        .reset_index(drop=True)
    )
    out["app_id"] = np.arange(100001, 100001 + len(out))
    out["game_name"] = [f"Indie Title {i:04d}" for i in range(1, len(out) + 1)]
    int_cols = ["dlc_count", "update_count", "discount_count"]
    out[int_cols] = out[int_cols].astype(int)
    derived_cols = [
        "price_usd",
        "update_count",
        "discount_count",
        "max_discount_pct",
        "days_since_last_patch",
    ]
    return out[REQUIRED_COLS + derived_cols].head(n_total)

# --------------------------------------------------------------------------- #
# Raw Steam export adapter (JSON columns, tag-list genres)
# --------------------------------------------------------------------------- #
_TAG_MAP = {
    "Action_Roguelike": ["roguelike", "roguelite", "bullet hell", "hack and slash",
                         "shooter", "fps", "battle royale", "action", "fighting"],
    "RPG_Tactical": ["rpg", "crpg", "jrpg", "turn-based", "tactical rpg", "tactics",
                     "story rich", "choices matter"],
    "Simulation_Strategy": ["strategy", "moba", "rts", "simulation", "city builder",
                            "management", "tower defense", "4x", "grand strategy",
                            "space sim"],
    "Platformer_Puzzle": ["platformer", "puzzle", "metroidvania", "puzzle platformer"],
    "Casual_Sandbox": ["sandbox", "casual", "farming sim", "life sim", "crafting",
                       "building", "relaxing", "open world survival craft",
                       "survival", "open world"],
}


def _map_genre(tags) -> str:
    """Map a Steam tag list (';' separated) to one of the 5 model genres."""
    if not isinstance(tags, str) or not tags.strip():
        return "Casual_Sandbox"
    toks = [t.strip().lower() for t in tags.split(";") if t.strip()]
    score = {g: 0.0 for g in _TAG_MAP}
    for pos, tok in enumerate(toks[:10]):
        w = 1.0 / (1 + pos)  # earlier tag = heavier weight
        for g, kws in _TAG_MAP.items():
            if tok in kws:
                score[g] += w
    best = max(score, key=lambda genre: score[genre])
    return best if score[best] > 0 else "Casual_Sandbox"


def _ccu_json_to_semicolon(v):
    """JSON monthly list (newest first) -> 'm1;...;m6' oldest first."""
    try:
        items = json.loads(v)
        months = [
            it for it in items
            if str(it.get("month", "")).strip().lower() != "last 30 days"
        ]
        months = months[::-1]
        vals = [round(float(m["avg_players"])) for m in months[:6]]
        return ";".join(str(x) for x in vals) if len(vals) >= 6 else ""
    except Exception:
        return ""


def _price_json_to_pairs(v, release):
    """JSON price list -> 'YYYY-MM-DD:price;...' (Steam shop, first 90 days)."""
    try:
        items = json.loads(v)
    except Exception:
        return ""
    rows = []
    for it in items:
        if str(it.get("shop_name", "")).strip().lower() != "steam":
            continue
        try:
            d = pd.Timestamp(str(it["timestamp"])[:10])
            rows.append((d, float(it["price"])))
        except Exception:
            continue
    if not rows:
        return ""
    rows.sort()
    if pd.notna(release):
        cutoff = release + pd.Timedelta(days=90)
        early = [r for r in rows if r[0] <= cutoff]
        rows = early or rows[:1]
    return ";".join(f"{d.strftime('%Y-%m-%d')}:{p:.2f}" for d, p in rows)


def _patch_json_to_semicolon(v):
    try:
        return ";".join(json.loads(v))
    except Exception:
        return v


def adapt_raw_steam_export(df: pd.DataFrame) -> pd.DataFrame:
    """Convert a raw Steam export to the core.py schema; clean files pass through."""
    df = df.copy()
    df.columns = [str(c).strip().lstrip("\ufeff").lower() for c in df.columns]
    for c in list(df.columns):
        if c.endswith("pp_id") and c != "app_id":
            df = df.rename(columns={c: "app_id"})

    rel = (
        pd.to_datetime(df["release_date"], errors="coerce")
        if "release_date" in df.columns
        else pd.Series(pd.NaT, index=df.index)
    )

    if "ccu_history" in df.columns and (
        df["ccu_history"].astype(str).str.lstrip().str.startswith("[{").any()
    ):
        df["ccu_history"] = df["ccu_history"].map(_ccu_json_to_semicolon)
    if "price_history" in df.columns and (
        df["price_history"].astype(str).str.lstrip().str.startswith("[{").any()
    ):
        df["price_history"] = [
            _price_json_to_pairs(v, r) for v, r in zip(df["price_history"], rel)
        ]
    if "patch_dates" in df.columns:
        df["patch_dates"] = df["patch_dates"].map(
            lambda v: _patch_json_to_semicolon(v)
            if isinstance(v, str) and v.lstrip().startswith("[")
            else v
        )
    if "genre" in df.columns:
        df["genre"] = df["genre"].map(
            lambda g: g if g in GENRES else _map_genre(g)
        )
    return df

def validate_dataset(
    df: pd.DataFrame, need_m6: bool = True
) -> tuple[pd.DataFrame, list[str]]:
    """Clean a dataset into a single `ccu_history` column plus derived features."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("The uploaded CSV is empty or is not a valid table.")

    msgs: list[str] = []
    df = adapt_raw_steam_export(df)

    min_months = 6 if need_m6 else 3
    needed_legacy = [f"m{i}_ccu" for i in range(1, min_months + 1)]
    has_ccu_hist = "ccu_history" in df.columns
    has_legacy_ccu = all(c in df.columns for c in needed_legacy)

    missing = [
        c for c in ("genre", "dlc_count", "positive_review_pct") if c not in df.columns
    ]
    if not has_ccu_hist and not has_legacy_ccu:
        missing.append("ccu_history")
    if "price_history" not in df.columns and "price_usd" not in df.columns:
        missing.append("price_history (or price_usd)")
    if "patch_dates" not in df.columns and "update_count" not in df.columns:
        missing.append("patch_dates (or update_count)")
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    if "app_id" not in df.columns:
        df["app_id"] = np.arange(1, len(df) + 1)
    if "game_name" not in df.columns:
        df["game_name"] = [f"Game {i + 1}" for i in range(len(df))]

    if not has_ccu_hist and has_legacy_ccu:
        legacy_cols = [f"m{i}_ccu" for i in range(1, 7) if f"m{i}_ccu" in df.columns]
        for c in legacy_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["ccu_history"] = df[legacy_cols].apply(
            lambda r: ";".join(str(int(round(x))) for x in r if pd.notna(x)), axis=1
        )
        msgs.append("Packed monthly CCU columns into single `ccu_history` column.")
    else:
        msgs.append(f"Validated `ccu_history` ({'M1-M6' if need_m6 else 'M1-M3'}).")

    split_cols_present = [
        c for c in [f"m{i}_ccu" for i in range(1, 7)] if c in df.columns
    ]
    if split_cols_present:
        df = df.drop(columns=split_cols_present)

    rel_series = (
        pd.to_datetime(df["release_date"], errors="coerce")
        if "release_date" in df.columns
        else pd.Series(pd.NaT, index=df.index)
    )

    if "price_history" in df.columns:
        parsed_prices = [_parse_price_history(v) for v in df["price_history"]]
        parsed_base = pd.Series(
            [p[0] for p in parsed_prices], index=df.index, dtype=float
        )
        if "price_usd" in df.columns:
            parsed_base = parsed_base.fillna(
                pd.to_numeric(df["price_usd"], errors="coerce")
            )
        df["price_usd"] = parsed_base
        parsed_discount_count = pd.Series(
            [p[1] for p in parsed_prices], index=df.index
        )
        parsed_max_discount = pd.Series(
            [p[2] for p in parsed_prices], index=df.index
        )
        if "discount_count" in df.columns:
            parsed_discount_count = parsed_discount_count.where(
                parsed_base.notna(),
                pd.to_numeric(df["discount_count"], errors="coerce"),
            )
        if "max_discount_pct" in df.columns:
            parsed_max_discount = parsed_max_discount.where(
                parsed_base.notna(),
                pd.to_numeric(df["max_discount_pct"], errors="coerce"),
            )
        df["discount_count"] = parsed_discount_count.fillna(0)
        df["max_discount_pct"] = parsed_max_discount.fillna(0.0)
        msgs.append(
            "Parsed `price_history` into `price_usd`, `discount_count`, and `max_discount_pct`."
        )
    else:
        df["price_usd"] = pd.to_numeric(df["price_usd"], errors="coerce")
        df["discount_count"] = pd.to_numeric(
            df["discount_count"]
            if "discount_count" in df
            else pd.Series(0, index=df.index),
            errors="coerce",
        ).fillna(0)
        df["max_discount_pct"] = pd.to_numeric(
            df["max_discount_pct"]
            if "max_discount_pct" in df
            else pd.Series(0.0, index=df.index),
            errors="coerce",
        ).fillna(0.0)

    if "patch_dates" in df.columns:
        parsed_patches = [
            _parse_patch_dates(v, rdt) for v, rdt in zip(df["patch_dates"], rel_series)
        ]
        parsed_update_count = pd.Series(
            [p[0] for p in parsed_patches], index=df.index
        )
        parsed_days_since = pd.Series(
            [p[1] for p in parsed_patches], index=df.index
        )
        if "update_count" in df.columns:
            explicit_updates = pd.to_numeric(df["update_count"], errors="coerce")
            parsed_update_count = parsed_update_count.where(
                df["patch_dates"].map(_is_blank).eq(False), explicit_updates
            )
        df["update_count"] = parsed_update_count.fillna(0)
        df["days_since_last_patch"] = parsed_days_since
        msgs.append(
            "Parsed `patch_dates` into `update_count` and `days_since_last_patch`."
        )
    else:
        df["update_count"] = pd.to_numeric(
            df["update_count"], errors="coerce"
        ).fillna(0)
        df["days_since_last_patch"] = pd.to_numeric(
            df["days_since_last_patch"]
            if "days_since_last_patch" in df
            else pd.Series(30.0, index=df.index),
            errors="coerce",
        ).fillna(30.0)

    df["genre"] = df["genre"].astype("string").str.strip()
    unknown = sorted(set(df["genre"].dropna().unique()) - set(GENRES))
    if unknown:
        msgs.append(
            f"Dropped rows with unsupported genres: {', '.join(map(str, unknown))}"
        )
        df = df[df["genre"].isin(GENRES)]
    if df.empty:
        raise ValueError("Genre must be one of: " + ", ".join(GENRES))

    num_cols = [
        "dlc_count",
        "positive_review_pct",
        "price_usd",
        "update_count",
        "discount_count",
        "max_discount_pct",
        "days_since_last_patch",
    ]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    ccu_mat = _extract_ccu_matrix(df, min_months=min_months)
    valid_ccu = np.isfinite(ccu_mat[:, :min_months]).all(axis=1) & (
        ccu_mat[:, :min_months] >= 0
    ).all(axis=1)

    before = len(df)
    df = df.replace([np.inf, -np.inf], np.nan)
    keep_mask = valid_ccu & df[num_cols + ["genre"]].notna().all(axis=1).to_numpy()
    df = df.loc[keep_mask].copy()
    ccu_mat = ccu_mat[keep_mask]
    if len(df) < before:
        msgs.append(f"Dropped {before - len(df)} rows with missing/invalid values.")

    if (
        (df[["price_usd", "discount_count", "max_discount_pct", "update_count"]] < 0)
        .any()
        .any()
    ):
        raise ValueError(
            "Price, discount counts, discount percentages, and update counts cannot be negative."
        )
    if (df["positive_review_pct"] > 100).any() or (
        df["positive_review_pct"] < 0
    ).any():
        raise ValueError("positive_review_pct must be between 0 and 100.")

    formatted_ccu = []
    for row in ccu_mat:
        vals = [str(int(round(x))) for x in row if np.isfinite(x)]
        formatted_ccu.append(";".join(vals))
    df["ccu_history"] = formatted_ccu

    df["update_count"] = df["update_count"].round().astype(int)
    df["discount_count"] = df["discount_count"].round().astype(int)
    df = df.reset_index(drop=True)

    if need_m6:
        if len(df) < 10:
            raise ValueError(
                f"Only {len(df)} usable rows after cleaning; need at least 10 to train."
            )
        counts = df["genre"].value_counts()
        thin = [g for g in GENRES if counts.get(g, 0) < 20]
        if thin:
            msgs.append(
                f"Warning: very few rows for {', '.join(thin)}; stratified results may be unstable."
            )
        if len(df) < 1000:
            msgs.append(
                f"Note: dataset has {len(df)} games; the spec targets N >= 1,000 (n >= 200 per genre)."
            )
    elif len(df) == 0:
        raise ValueError("No usable rows remain after cleaning the batch CSV.")

    return df, msgs


# --------------------------------------------------------------------------- #
# 3.3  Stratification
# --------------------------------------------------------------------------- #
@dataclass
class Reference:
    """Genre-level reference stats learned from the training dataset."""

    m1_median: dict = field(default_factory=dict)
    price_median: dict = field(default_factory=dict)
    pos_median: dict = field(default_factory=dict)
    drop_median: dict = field(default_factory=dict)
    upd_median: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, df: pd.DataFrame) -> "Reference":
        if df is None or df.empty:
            raise ValueError("Cannot fit Reference on an empty dataset.")
        ccu = _extract_ccu_matrix(df, min_months=6)
        m1_s = pd.Series(ccu[:, 0], index=df.index)
        m6_s = pd.Series(ccu[:, 5], index=df.index)
        observed_drop = (m1_s - m6_s) / (m1_s + EPS) * 100.0
        return cls(
            m1_median=m1_s.groupby(df["genre"]).median().to_dict(),
            price_median=df.groupby("genre")["price_usd"].median().to_dict(),
            pos_median=df.groupby("genre")["positive_review_pct"].median().to_dict(),
            drop_median=observed_drop.groupby(df["genre"]).median().to_dict(),
            upd_median=df.groupby("genre")["update_count"].median().to_dict(),
        )


def assign_tier(df: pd.DataFrame, ref: Reference) -> pd.Series:
    ccu = _extract_ccu_matrix(df, min_months=1)
    m1_s = pd.Series(ccu[:, 0], index=df.index)
    med = df["genre"].map(ref.m1_median)
    if ref.m1_median:  # genre unseen in the training split -> use the overall median of genre medians
        med = med.fillna(float(np.nanmedian(list(ref.m1_median.values()))))
    return (m1_s >= med).astype(int)


# --------------------------------------------------------------------------- #
# 3.4  Features and targets
# --------------------------------------------------------------------------- #
def build_features(df: pd.DataFrame, ref: Reference) -> dict[str, pd.DataFrame]:
    """Progressive horizons H1 ⊂ H2 ⊂ H3 (exact column order from spec 3.4.1)."""
    ccu = _extract_ccu_matrix(df, min_months=3)
    m1 = pd.Series(ccu[:, 0], index=df.index, dtype=float)
    m2 = pd.Series(ccu[:, 1], index=df.index, dtype=float)
    m3 = pd.Series(ccu[:, 2], index=df.index, dtype=float)

    out = pd.DataFrame(index=df.index)
    out["m1_ccu"] = m1
    out["tier"] = assign_tier(df, ref)
    for g in GENRES:
        out[f"g_{g}"] = (df["genre"] == g).astype(int)
    h1 = out.copy()

    d12_pct = (m2 - m1) / (m1 + EPS)
    out["m2_ccu"] = m2
    out["d12_pct"] = d12_pct
    out["r12"] = m2 / (m1 + EPS)
    out["d12_abs"] = m2 - m1
    h2 = out.copy()

    d23_pct = (m3 - m2) / (m2 + EPS)
    out["m3_ccu"] = m3
    out["d23_pct"] = d23_pct
    out["d13_pct"] = (m3 - m1) / (m1 + EPS)
    out["alpha_decel"] = d23_pct - d12_pct
    h3 = out.copy()
    return {"H1": h1, "H2": h2, "H3": h3}


def log_target(m6: np.ndarray | pd.Series) -> np.ndarray:
    arr = (
        m6.to_numpy(dtype=float)
        if isinstance(m6, pd.Series)
        else np.asarray(m6, dtype=float)
    )
    return np.log(np.maximum(0.0, arr) + 1.0)


def inverse_target(y_hat: object) -> np.ndarray:
    values = np.asarray(y_hat, dtype=float)
    return np.maximum(0.0, np.exp(np.clip(values, -20.0, 20.0)) - 1.0)


def survival_targets(df: pd.DataFrame) -> pd.DataFrame:
    """T_i in {1..6}, delta_i in {0,1} with tau_i = max(10, 0.05 * M1)."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["T", "event", "tau"])
    ccu = _extract_ccu_matrix(df, min_months=6)
    tau = np.maximum(10.0, 0.05 * ccu[:, 0])
    below = ccu < tau[:, None]
    event = below.any(axis=1)
    first = np.where(event, below.argmax(axis=1) + 1, 6)
    return pd.DataFrame(
        {"T": first.astype(int), "event": event.astype(int), "tau": tau},
        index=df.index,
    )


def stagnancy_horizon(df: pd.DataFrame) -> pd.Series:
    """t*_i: earliest t in 2..6 with MoM decay < 5% or launch-relative loss < 2%."""
    if df is None or df.empty:
        return pd.Series(dtype=int, name="t_star")
    ccu = _extract_ccu_matrix(df, min_months=6)
    m1 = ccu[:, 0]
    t_star = np.full(len(df), 6)
    found = np.zeros(len(df), bool)
    for t in range(2, 7):
        prev, cur = ccu[:, t - 2], ccu[:, t - 1]
        cond = (((prev - cur) / (prev + EPS)) < 0.05) | (
            ((prev - cur) / (m1 + EPS)) < 0.02
        )
        hit = cond & ~found
        t_star[hit] = t
        found |= cond
    return pd.Series(t_star, index=df.index, name="t_star")


# --------------------------------------------------------------------------- #
# 3.5.1 / 3.6.1  Regression engine
# --------------------------------------------------------------------------- #
def make_model(name: str, seed: int, n_train: int = 1000):
    """Regularised for small tabular data (a few hundred rows, heavy-tailed CCU)."""
    if name == "XGBoost":
        return XGBRegressor(
            n_estimators=400,
            learning_rate=0.03,
            max_depth=3,
            min_child_weight=3,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=seed,
            n_jobs=2,
        )
    if name == "LightGBM":
        return LGBMRegressor(
            n_estimators=400,
            learning_rate=0.03,
            num_leaves=7,
            min_child_samples=10,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=seed,
            n_jobs=2,
            verbose=-1,
        )
    if name == "Random Forest":
        return RandomForestRegressor(
            n_estimators=300, min_samples_leaf=3, random_state=seed, n_jobs=-1
        )
    if name == "MLP":
        # Quantile transform tames the heavy-tailed CCU features that made the
        # plain StandardScaler MLP explode (MAE in the millions).
        return make_pipeline(
            QuantileTransformer(
                n_quantiles=max(10, min(200, n_train)),
                output_distribution="normal",
                random_state=seed,
            ),
            MLPRegressor(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                solver="adam",
                alpha=1e-2,
                max_iter=2000,
                early_stopping=n_train >= 50,
                random_state=seed,
            ),
        )
    raise ValueError(name)


# "median": Accuracy % = 100 - median APE  (robust; recommended for skewed CCU)
# "mape"  : Accuracy % = 100 - MAPE        (original spec; collapses to 0 on tiny-CCU games)
ACCURACY_BASIS = "median"


def regression_metrics(m6_true: np.ndarray, m6_hat: np.ndarray) -> dict:
    err = m6_true - m6_hat
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    ape = np.abs(((m6_true + 1) - (m6_hat + 1)) / (m6_true + 1))
    mape = float(100.0 * np.mean(ape))
    median_ape = float(100.0 * np.median(ape))
    wmape = float(100.0 * np.abs(err).sum() / max(float(np.sum(m6_true)), EPS))
    la, lh = np.log1p(m6_true), np.log1p(m6_hat)
    ss_tot = float(np.sum((la - la.mean()) ** 2))
    log_r2 = float(1.0 - np.sum((la - lh) ** 2) / ss_tot) if ss_tot > 0 else float("nan")
    basis = median_ape if ACCURACY_BASIS == "median" else mape
    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape,
        "Median APE": median_ape,
        "wMAPE": wmape,
        "Log R2": log_r2,
        "Accuracy %": max(0.0, 100.0 - basis),
    }


@dataclass
class RegressionBundle:
    results: pd.DataFrame
    predictions: pd.DataFrame
    fitted: dict
    feature_columns: dict
    ref: Reference
    ref_max_log: float = 12.0


def train_regressors(
    df: pd.DataFrame, test_size: float = 0.2, seed: int = 42
) -> RegressionBundle:
    """Month-6 regressors. The split happens FIRST; genre reference statistics (tier cut-offs etc.)
    are learned from the training rows only, so nothing from the test games leaks into features."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    ccu = _extract_ccu_matrix(df, min_months=6)
    m6_all = ccu[:, 5]
    y = log_target(m6_all)
    strata = df["genre"].astype(str)
    counts = strata.value_counts()
    stratify = strata if len(counts) > 1 and counts.min() >= 2 else None
    idx_tr, idx_te = train_test_split(
        np.arange(len(df)), test_size=test_size, random_state=seed, stratify=stratify
    )
    ref = Reference.fit(df.iloc[idx_tr])
    feats = build_features(df, ref)
    rows, preds, fitted = [], [], {}
    for h in HORIZONS:
        X = feats[h]
        for name in MODELS:
            mdl = make_model(name, seed, n_train=len(idx_tr))
            mdl.fit(X.iloc[idx_tr], y[idx_tr])
            y_hat = np.clip(mdl.predict(X.iloc[idx_te]), 0.0, y[idx_tr].max() + 0.5)
            m6_hat = inverse_target(y_hat)
            m6_true = m6_all[idx_te]
            met = regression_metrics(m6_true, m6_hat)
            rows.append({"Model": name, "Horizon": h, **met})
            fitted[(name, h)] = mdl
            preds.append(
                pd.DataFrame(
                    {
                        "Model": name,
                        "Horizon": h,
                        "actual": m6_true,
                        "predicted": m6_hat,
                        "tier": feats["H1"]["tier"].to_numpy()[idx_te],
                        "genre": df["genre"].to_numpy()[idx_te],
                    }
                )
            )
    res = pd.DataFrame(rows)
    res["dA %"] = np.nan
    for name in MODELS:
        a = res[res.Model == name].set_index("Horizon")["Accuracy %"]
        if "H1" in a and "H2" in a:
            res.loc[(res.Model == name) & (res.Horizon == "H2"), "dA %"] = (
                a["H2"] - a["H1"]
            )
        if "H2" in a and "H3" in a:
            res.loc[(res.Model == name) & (res.Horizon == "H3"), "dA %"] = (
                a["H3"] - a["H2"]
            )
    return RegressionBundle(
        res,
        pd.concat(preds, ignore_index=True),
        fitted,
        {h: list(feats[h].columns) for h in HORIZONS},
        ref,
        float(y[idx_tr].max()),
    )


def predict_m6(
    bundle: RegressionBundle, df: pd.DataFrame, model: str, horizon: str
) -> np.ndarray:
    X = build_features(df, bundle.ref)[horizon][bundle.feature_columns[horizon]]
    y_hat = bundle.fitted[(model, horizon)].predict(X)
    return inverse_target(np.clip(y_hat, 0.0, bundle.ref_max_log + 0.5))


# --------------------------------------------------------------------------- #
# 3.5.2 / 3.6.2  Survival engine
# --------------------------------------------------------------------------- #
_CONT = [
    "log_m1",
    "price_usd",
    "discount_count",
    "max_discount_pct",
    "dlc_count",
    "update_count",
    "positive_review_pct",
    "d13_pct",
    "alpha_decel",
]
_BIN = ["tier"] + [f"g_{g}" for g in GENRES[1:]]
COX_FEATURES = _CONT + _BIN


class SurvivalCovariates:
    """Month-3 covariates for Cox/RSF; continuous ones winsorised then z-scored."""

    def fit(self, df: pd.DataFrame, ref: Reference) -> "SurvivalCovariates":
        raw = self._raw(df, ref).replace([np.inf, -np.inf], np.nan)
        raw[_CONT] = raw[_CONT].fillna(raw[_CONT].median()).fillna(0.0)
        self.lo = raw[_CONT].quantile(0.01)
        self.hi = raw[_CONT].quantile(0.99)
        clipped = raw[_CONT].clip(self.lo, self.hi, axis=1)
        self.mu, self.sd = clipped.mean(), clipped.std().replace(0, 1.0)
        self.ref = ref
        return self

    @staticmethod
    def _raw(df: pd.DataFrame, ref: Reference) -> pd.DataFrame:
        f = build_features(df, ref)["H3"]
        out = pd.DataFrame(index=df.index)
        out["log_m1"] = np.log(np.maximum(0.0, f["m1_ccu"]) + 1.0)
        out["price_usd"] = df["price_usd"].astype(float)
        out["discount_count"] = df.get(
            "discount_count", pd.Series(0, index=df.index)
        ).astype(float)
        out["max_discount_pct"] = df.get(
            "max_discount_pct", pd.Series(0.0, index=df.index)
        ).astype(float)
        out["dlc_count"] = df["dlc_count"].astype(float)
        out["update_count"] = df["update_count"].astype(float)
        out["positive_review_pct"] = df["positive_review_pct"].astype(float)
        out["d13_pct"] = f["d13_pct"]
        out["alpha_decel"] = f["alpha_decel"]
        out["tier"] = f["tier"]
        for g in GENRES[1:]:
            out[f"g_{g}"] = f[f"g_{g}"]
        return out

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        raw = self._raw(df, self.ref).replace([np.inf, -np.inf], np.nan)
        raw[_CONT] = raw[_CONT].fillna(self.mu).fillna(0.0)
        z = raw[_CONT].clip(self.lo, self.hi, axis=1)
        raw[_CONT] = (z - self.mu) / self.sd
        return raw[COX_FEATURES]


class SurvivalPredictor(Protocol):
    def predict_survival_function(
        self, X: pd.DataFrame
    ) -> Sequence[Callable[[np.ndarray], np.ndarray]]:
        ...


@dataclass
class SurvivalBundle:
    cov: SurvivalCovariates
    cox: CoxPHFitter
    cox_summary: pd.DataFrame
    cox_cindex: float
    rsf: SurvivalPredictor | None
    rsf_cindex: float | None
    ibs: float | None
    km_data: pd.DataFrame
    notes: list[str]
    cox_cindex_test: float | None = None      # Cox C-index on held-out games
    cox_cindex_late: float | None = None      # held-out, only games still alive after month 3 (no look-ahead)
    rsf_cindex_late: float | None = None


def _cindex(T, E, risk) -> float | None:
    from lifelines.utils import concordance_index
    try:
        if len(T) < 10 or int(np.sum(E)) < 3:
            return None
        return float(concordance_index(np.asarray(T, float), -np.asarray(risk, float), np.asarray(E, int)))
    except Exception:
        return None


def fit_survival(
    df: pd.DataFrame, ref: Reference | None = None, test_size: float = 0.2, seed: int = 42
) -> SurvivalBundle:
    """Cox + RSF. The 80/20 split happens first; covariates, the genre reference and the Cox model
    are learned on the training games only. `ref` is accepted for backwards compatibility and ignored."""
    notes: list[str] = []
    st = survival_targets(df)
    idx_tr, idx_te = train_test_split(
        np.arange(len(df)), test_size=test_size, random_state=seed,
        stratify=st["event"] if st["event"].nunique() > 1 and st["event"].value_counts().min() >= 2 else None,
    )
    ref = Reference.fit(df.iloc[idx_tr])
    cov = SurvivalCovariates().fit(df.iloc[idx_tr], ref)
    X = cov.transform(df)
    X_tr_all, X_te_all = X.iloc[idx_tr], X.iloc[idx_te]
    st_tr, st_te = st.iloc[idx_tr], st.iloc[idx_te]

    # Constant columns (e.g. a genre with no games) make the Cox fit diverge.
    const_cols = [c for c in X_tr_all.columns if X_tr_all[c].nunique() <= 1]
    if const_cols:
        notes.append(
            "Cox PH ignored constant covariates: " + ", ".join(const_cols) + "."
        )
    cox_df = pd.concat([X_tr_all.drop(columns=const_cols), st_tr[["T", "event"]]], axis=1)
    cph = None
    last_err: Exception | None = None
    # Small / low-event datasets can fail to converge; retry with stronger shrinkage.
    for pen in (0.05, 0.5, 5.0, 50.0):
        try:
            cph = CoxPHFitter(penalizer=pen)
            cph.fit(cox_df, duration_col="T", event_col="event", fit_options={"step_size": 0.3})
            if pen > 0.05:
                notes.append(
                    f"Cox PH needed a stronger penalizer ({pen}) to converge; "
                    "dataset is small or has few events."
                )
            break
        except Exception as e:  # lifelines ConvergenceError etc.
            last_err = e
            cph = None
    if cph is None:
        raise RuntimeError(
            f"Cox PH failed to converge even with strong regularisation: {last_err}. "
            "The dataset likely has too few rows or too few viability events."
        )
    if cph.summary is None:
        raise RuntimeError("CoxPHFitter did not produce a summary table.")
    summ = cph.summary[
        ["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]
    ].rename(
        columns={
            "exp(coef)": "Hazard Ratio",
            "exp(coef) lower 95%": "HR lower 95%",
            "exp(coef) upper 95%": "HR upper 95%",
            "p": "p-value",
        }
    )
    cox_c = float(cph.concordance_index_)          # training (in-sample) C-index
    keep = [c for c in X.columns if c not in const_cols]
    cox_te = _cindex(st_te["T"], st_te["event"], cph.predict_partial_hazard(X_te_all[keep]).to_numpy())
    late = (st_te["T"] >= 4).to_numpy() | (st_te["event"] == 0).to_numpy()
    cox_late = _cindex(st_te["T"][late], st_te["event"][late],
                       cph.predict_partial_hazard(X_te_all[keep][late]).to_numpy()) if late.any() else None
    rsf_late = None

    rsf = rsf_c = ibs = None
    if RandomSurvivalForest is None or Surv is None:
        notes.append(
            "Random Survival Forest unavailable: scikit-survival is not installed."
        )
    else:
        try:
            y = Surv.from_arrays(
                st["event"].astype(bool).to_numpy(), st["T"].astype(float).to_numpy()
            )
            rsf = RandomSurvivalForest(
                n_estimators=200,
                min_samples_leaf=10,
                n_jobs=-1,
                random_state=seed,
            )
            rsf.fit(X.iloc[idx_tr], y[idx_tr])
            rsf_c = float(rsf.score(X.iloc[idx_te], y[idx_te]))
            if late.any():
                rsf_late = _cindex(st_te["T"][late], st_te["event"][late], rsf.predict(X_te_all[late]))
            t_lo, t_hi = y[idx_te]["time"].min(), y[idx_te]["time"].max()
            times = np.array([t for t in range(1, 7) if t_lo <= t < t_hi], float)
            if len(times) >= 2 and integrated_brier_score is not None:
                sf = cast(
                    Sequence[Callable[[np.ndarray], np.ndarray]],
                    rsf.predict_survival_function(X.iloc[idx_te]),
                )
                surv = np.asarray([fn(times) for fn in sf])
                ibs = float(integrated_brier_score(y[idx_tr], y[idx_te], surv, times))
            else:
                notes.append("IBS skipped: test set follow-up range too narrow.")
            rsf.fit(X, y)
        except Exception as e:
            notes.append(f"Random Survival Forest unavailable: {e}")
            rsf = None

    km = df[["genre"]].copy()
    km["tier"] = X["tier"].astype(int).to_numpy()
    km = pd.concat([km, st[["T", "event"]]], axis=1)
    return SurvivalBundle(
        cov,
        cph,
        summ,
        cox_c,
        cast(SurvivalPredictor | None, rsf),
        rsf_c,
        ibs,
        km,
        notes,
        cox_cindex_test=cox_te,
        cox_cindex_late=cox_late,
        rsf_cindex_late=rsf_late,
    )


def km_curve(T: pd.Series, E: pd.Series) -> pd.DataFrame:
    kmf = KaplanMeierFitter().fit(T, E)
    s = kmf.survival_function_at_times(np.arange(0, 7))
    return pd.DataFrame({"month": np.arange(0, 7), "S": s.to_numpy()})


def survival_curve(sb: SurvivalBundle, game: pd.DataFrame) -> pd.DataFrame:
    X = sb.cov.transform(game)
    t = np.arange(0, 7)
    cox_s = (
        sb.cox.predict_survival_function(X, times=np.arange(1, 7))
        .iloc[:, 0]
        .to_numpy()
    )
    out = pd.DataFrame({"month": t, "Cox PH": np.r_[1.0, cox_s]})
    if sb.rsf is not None:
        rsf = cast(SurvivalPredictor, sb.rsf)
        fn = rsf.predict_survival_function(X)[0]
        lo, hi = fn.domain
        out["Random Survival Forest"] = [1.0] + [
            float(fn(np.clip(x, lo, hi))) for x in range(1, 7)
        ]
    return out


# --------------------------------------------------------------------------- #
# 3.5.3  Prescriptive engine
# --------------------------------------------------------------------------- #
def drop_pct(m1: float, m6_hat: float) -> float:
    return (m1 - m6_hat) / (m1 + EPS) * 100.0


_SPEC_ACTIONS = {
    "quality": "Prioritize bug hotfixes, crash resolution, and performance patches over new content.",
    "content": "Release a free content update or publish a public Month 3 roadmap to re-engage players.",
    "pricing": "Join upcoming Steam Seasonal Sales with a targeted 20%-30% discount to boost user acquisition.",
    "maintain": "Continue regular community updates and baseline live-ops cadence.",
}
_COLORS = {
    "quality": "#c0392b",
    "content": "#d68910",
    "pricing": "#1f6feb",
    "maintain": "#1e8449",
}


def _status(level: str) -> str:
    return {
        "good": "🟢 Good",
        "watch": "🟡 Watch",
        "risk": "🔴 Risk",
        "info": "⚪ Info",
    }[level]


def _primary_card(
    g: dict, drop: float, tier: int, ref: Reference, d12: float, d23: float
) -> dict:
    genre, m1, m3 = g["genre"], g["m1"], g["m3"]
    price, dlc, upd, pos = g["price"], g["dlc"], g["upd"], g["pos"]
    pmed = ref.price_median.get(genre, price)
    posmed = ref.pos_median.get(genre, 75.0)
    dropmed = ref.drop_median.get(genre, 50.0)
    updmed = ref.upd_median.get(genre, 1.0)
    m1med = ref.m1_median.get(genre, m1)
    gname = genre.replace("_", " ")

    if drop > 60 and pos < 70:
        key = "quality"
    elif 30 <= drop <= 60 and dlc == 0 and upd == 0:
        key = "content"
    elif drop < 30 and tier == 0 and price > pmed:
        key = "pricing"
    else:
        key = "maintain"

    card: dict[str, object] = {
        "key": key,
        "color": _COLORS[key],
        "headline": _SPEC_ACTIONS[key],
    }

    if key == "quality":
        card.update(
            title="Quality & Technical",
            priority="High: act now",
            why=(
                f"Projected drop-off is {drop:.0f}%, above the 60% alert line, and only "
                f"{pos:.0f}% of reviews are positive (typical for {gname}: {posmed:.0f}%). "
                "Players are most likely leaving because of technical or gameplay friction "
                "rather than a lack of content."
            ),
            steps=[
                (
                    "Week 1",
                    "Read your recent negative reviews and sort them into groups: crashes, "
                    "low frame rate or lag, freezes, and gameplay friction. Fix the group "
                    "mentioned most often first.",
                ),
                (
                    "Weeks 2-3",
                    "Try to reproduce the top problems on low-end and mid-range PCs (many "
                    "Steam complaints come from older hardware), then ship a stability hotfix.",
                ),
                (
                    "Right after the patch",
                    "Post clear patch notes on your Steam page and Community Hub listing "
                    "what was fixed. This shows players you are listening.",
                ),
                (
                    "While fixing",
                    "Hold new content and paid DLC. Adding content to an unstable build "
                    "usually makes players leave faster.",
                ),
                (
                    "2-4 weeks later",
                    "Politely reply to recent negative reviews that your patch fixed. "
                    "Players can edit their review, which can lift your positive %.",
                ),
            ],
            track=[
                f"Positive review % (goal: 70% or more; typical for {gname}: {posmed:.0f}%)",
                "Share of new negative reviews mentioning technical or balance issues (goal: going down)",
                f"Month-to-month player change after the patch (your M2 to M3 change was {d23:+.0f}%)",
            ],
            goal="Get reviews above 70% and slow the decline, so the projected drop-off falls below 60%.",
        )
    elif key == "content":
        card.update(
            title="Content Roadmap",
            priority="Medium: plan within 2-4 weeks",
            why=(
                f"Projected drop-off is {drop:.0f}% (inside the 30-60% watch range) and you "
                "have released no DLC and no updates in the first 3 months, so players "
                f"have had no new reason to come back. Typical {gname} game: "
                f"{dropmed:.0f}% drop-off and {updmed:.0f} update(s)."
            ),
            steps=[
                (
                    "This week",
                    "Publish a short public roadmap (what is coming and roughly when) on "
                    "your Steam page and Community Hub. A roadmap alone gives players a "
                    "reason to stay.",
                ),
                (
                    "Within 2-4 weeks",
                    "Release one free update that players can feel: a new mode, level, "
                    "character, difficulty option, or a balance pass based on community feedback.",
                ),
                (
                    "When you release it",
                    "Use Steam's update announcement so followers and wishlisters are "
                    "notified, and add a short trailer or GIF.",
                ),
                (
                    "Next 2-3 months",
                    "Keep a steady rhythm of one meaningful update every 4-8 weeks. Save "
                    "paid DLC for after a free update has brought players back.",
                ),
            ],
            track=[
                f"Players (CCU) in the 2 weeks after the update compared with now ({m3:,.0f} in Month 3)",
                f"Number of updates shipped (typical for {gname}: {updmed:.0f})",
                f"Positive review % (typical for {gname}: {posmed:.0f}%)",
            ],
            goal="Bring the projected drop-off below 30%. Stable player numbers are the sign your updates work.",
        )
    elif key == "pricing":
        lo, hi = price * 0.7, price * 0.8
        card.update(
            title="Commercial & Pricing",
            priority="Medium: use the next sale window",
            why=(
                f"Players who join are staying (projected drop-off {drop:.0f}%), but the "
                f"game reaches fewer players than most {gname} games (Month 1: {m1:,.0f} "
                f"vs typical {m1med:,.0f}) and costs ${price:.2f}, above the genre median "
                f"of ${pmed:.2f}. Price may be what keeps new buyers away."
            ),
            steps=[
                (
                    "Next Steam seasonal sale",
                    f"Join with a 20-30% discount: that is ${lo:.2f} to ${hi:.2f} "
                    f"(from ${price:.2f}).",
                ),
                (
                    "A few days before",
                    "Tell your wishlisters: post on your Community Hub and social media "
                    "so the sale starts with attention.",
                ),
                (
                    "During the sale",
                    "Check daily players and sales in Steamworks to see whether the "
                    "discount lifts them.",
                ),
                (
                    "After the sale",
                    "If players and reviews rise, think about a permanent price closer to "
                    f"the genre median (${pmed:.2f}). Avoid frequent deep sales, because "
                    "buyers learn to wait.",
                ),
            ],
            track=[
                f"Players during the sale and in the 2 weeks after, compared with your Month 3 level ({m3:,.0f})",
                "Units sold and new wishlist adds (Steamworks)",
                "Number of new reviews (more buyers should mean more reviews)",
            ],
            goal="Grow the number of players while keeping the good retention you already have.",
        )
    else:
        if drop < 0:
            why = (
                f"Projected players at Month 6 are higher than in Month 1 (drop-off "
                f"{drop:.0f}%; a negative number means growth). No risk threshold was triggered."
            )
            steps = [
                (
                    "Now",
                    "Keep your usual update and community rhythm. Do not change what is working.",
                ),
                (
                    "While players grow",
                    "Check that the game stays stable with more players online. More "
                    "players means more chances for crashes and server load.",
                ),
                (
                    "Next 4-6 weeks",
                    "Announce what comes next (roadmap or DLC teaser) while attention is "
                    "high. Growth rarely lasts without a reason to return.",
                ),
                ("Ongoing", "Reply to reviews and community posts regularly."),
            ]
            goal = "Turn the growth into a lasting player base."
            priority = "Low: keep the momentum"
        elif drop < 30:
            why = (
                f"Projected drop-off is {drop:.0f}%, under the 30% watch line, and no rule "
                f"was triggered. Typical {gname} game: {dropmed:.0f}%."
            )
            steps = [
                (
                    "Monthly",
                    "Ship a small update or a balance patch and post patch notes.",
                ),
                (
                    "Weekly",
                    "Post in the Community Hub and answer questions to keep players engaged.",
                ),
                (
                    "Every month",
                    "Look at your review score and top complaints so small problems do not grow.",
                ),
                (
                    "Each quarter",
                    f"Compare your numbers with the {gname} typical values in the health check above.",
                ),
            ]
            goal = "Stay under 30% drop-off while keeping reviews healthy."
            priority = "Low: keep the routine"
        elif drop > 60:
            extra_upd = " (you have not shipped any updates yet)." if upd == 0 else "."
            why = (
                f"Projected drop-off is high ({drop:.0f}%), but reviews are healthy "
                f"({pos:.0f}% positive). This looks like the normal fall after a launch "
                f"spike rather than a quality problem. Typical {gname} game: {dropmed:.0f}%."
            )
            steps = [
                (
                    "Now",
                    f"Compare your drop-off with the {gname} typical value ({dropmed:.0f}%). "
                    "If you are close, the fall is normal for this genre.",
                ),
                (
                    "Next 2-4 weeks",
                    "Plan a content update or event to give players a reason to return"
                    + extra_upd,
                ),
                (
                    "Watch closely",
                    f"Check whether the decline is slowing between months (M1 to M2: "
                    f"{d12:+.0f}%, M2 to M3: {d23:+.0f}%).",
                ),
                (
                    "Ongoing",
                    "Keep your review score above 70% and keep patch notes regular.",
                ),
            ]
            goal = "Slow the decline so players settle at a stable level."
            priority = "Low-Medium: watch closely"
        else:
            why = (
                f"Projected drop-off is {drop:.0f}% (watch range), but you already released "
                f"{dlc} DLC and {upd} update(s), so the content rule does not apply. "
                f"Typical {gname} game: {dropmed:.0f}%."
            )
            steps = [
                (
                    "Now",
                    "Check whether your last update or DLC lifted players. Compare daily "
                    "players before and after its release date.",
                ),
                (
                    "Next 4-8 weeks",
                    "Keep the update rhythm going. Updates that players asked for work best.",
                ),
                ("Ongoing", "Keep an eye on review score and top complaints."),
                (
                    "Watch",
                    "If the decline speeds up, act before the next review cycle.",
                ),
            ]
            goal = "Bring the projected drop-off under 30%."
            priority = "Low-Medium: keep the rhythm"
        card.update(
            title="Maintain Trajectory",
            priority=priority,
            why=why,
            steps=steps,
            track=[
                f"Projected drop-off (now {drop:.0f}%; typical for {gname}: {dropmed:.0f}%)",
                f"Positive review % (now {pos:.0f}%; typical: {posmed:.0f}%)",
                "Players each month: is the decline slowing, flat, or speeding up?",
            ],
            goal=goal,
        )
    return card


def _signals(
    g: dict,
    drop: float,
    key: str,
    ref: Reference,
    d12: float,
    d23: float,
    surv6: float | None,
) -> list[dict]:
    genre = g["genre"]
    gname = genre.replace("_", " ")
    pmed = ref.price_median.get(genre, g["price"])
    dropmed = ref.drop_median.get(genre, 50.0)
    out: list[dict] = []

    if surv6 is not None:
        if surv6 < 0.5:
            out.append(
                {
                    "level": "risk",
                    "text": (
                        f"The survival model gives only a {surv6 * 100:.0f}% chance that "
                        "the game stays above its viability cutoff through Month 6."
                    ),
                }
            )
        elif surv6 < 0.8:
            out.append(
                {
                    "level": "watch",
                    "text": (
                        f"The survival model gives a {surv6 * 100:.0f}% chance that the "
                        "game stays above its viability cutoff through Month 6, so there is some risk."
                    ),
                }
            )
    if d23 < -5 and d23 < d12 - 5:
        out.append(
            {
                "level": "risk",
                "text": (
                    f"The decline is speeding up: players changed {d12:+.0f}% from Month 1 "
                    f"to 2 and {d23:+.0f}% from Month 2 to 3. Act this month rather than waiting."
                ),
            }
        )
    if g["pos"] < 70 and key != "quality":
        out.append(
            {
                "level": "watch",
                "text": (
                    f"Positive reviews are {g['pos']:.0f}%, below 70%. Low scores make new "
                    "buyers hesitate. Read the most common complaints and answer them in an update."
                ),
            }
        )
    if drop >= 30 and g["upd"] == 0 and key != "content":
        out.append(
            {
                "level": "watch",
                "text": (
                    "No updates in the first 3 months. A first update, even a small one, "
                    "shows players the game is alive."
                ),
            }
        )
    if g["price"] > pmed and drop >= 30 and key != "pricing":
        out.append(
            {
                "level": "watch",
                "text": (
                    f"Price (${g['price']:.2f}) is above the {gname} median (${pmed:.2f}). "
                    "A temporary sale can help, but fix the cause of the drop first."
                ),
            }
        )
    if g.get("disc_cnt", 0) >= 2:
        out.append(
            {
                "level": "watch",
                "text": (
                    f"Game already ran {g['disc_cnt']} discounts (up to "
                    f"{g.get('max_disc', 0):.0f}% off) in its first 3 months. Frequent early "
                    "discounting can train buyers to wait for sales."
                ),
            }
        )
    if drop > dropmed + 15:
        out.append(
            {
                "level": "watch",
                "text": (
                    f"Projected drop-off ({drop:.0f}%) is {drop - dropmed:.0f} points worse "
                    f"than the typical {gname} game ({dropmed:.0f}%)."
                ),
            }
        )
    if drop < dropmed - 15:
        out.append(
            {
                "level": "good",
                "text": (
                    f"Projected drop-off ({drop:.0f}%) is {dropmed - drop:.0f} points better "
                    f"than the typical {gname} game ({dropmed:.0f}%)."
                ),
            }
        )
    if d23 > d12 + 5 and d23 < 0:
        out.append(
            {
                "level": "good",
                "text": (
                    f"The decline is slowing ({d12:+.0f}% then {d23:+.0f}%). Players may be "
                    "settling at a stable level."
                ),
            }
        )
    if d23 >= 0 and drop >= 0:
        out.append(
            {
                "level": "good",
                "text": f"Players held or grew from Month 2 to 3 ({d23:+.0f}%).",
            }
        )
    order = {"risk": 0, "watch": 1, "good": 2}
    return sorted(out, key=lambda s: order[s["level"]])


def _snapshot(
    g: dict,
    m6_hat: float,
    drop: float,
    tier: int,
    ref: Reference,
    surv6: float | None,
) -> list[dict]:
    genre = g["genre"]
    pmed = ref.price_median.get(genre, g["price"])
    posmed = ref.pos_median.get(genre, 75.0)
    dropmed = ref.drop_median.get(genre, 50.0)
    updmed = ref.upd_median.get(genre, 1.0)
    m1med = ref.m1_median.get(genre, g["m1"])
    rows = [
        {
            "Check": "Projected drop-off (Month 1 to 6)",
            "Your game": f"{drop:.0f}%",
            "Typical for genre": f"{dropmed:.0f}%",
            "Status": _status(
                "good" if drop < 30 else "watch" if drop <= 60 else "risk"
            ),
        },
        {
            "Check": "Projected players in Month 6",
            "Your game": f"{m6_hat:,.0f}",
            "Typical for genre": f"(Month 3 was {g['m3']:,.0f})",
            "Status": _status("info"),
        },
        {
            "Check": "Positive reviews",
            "Your game": f"{g['pos']:.0f}%",
            "Typical for genre": f"{posmed:.0f}%",
            "Status": _status(
                "good" if g["pos"] >= 80 else "watch" if g["pos"] >= 70 else "risk"
            ),
        },
        {
            "Check": "Updates in first 3 months",
            "Your game": f"{g['upd']}",
            "Typical for genre": f"{updmed:.0f}",
            "Status": _status("watch" if g["upd"] == 0 else "good"),
        },
        {
            "Check": "Base Price",
            "Your game": f"${g['price']:.2f}",
            "Typical for genre": f"${pmed:.2f}",
            "Status": _status("good" if g["price"] <= pmed else "watch"),
        },
        {
            "Check": "Discounts in first 3 months",
            "Your game": f"{g.get('disc_cnt', 0)} (max {g.get('max_disc', 0):.0f}% off)",
            "Typical for genre": "-",
            "Status": _status("info"),
        },
        {
            "Check": "Launch size (Month 1 players)",
            "Your game": f"{g['m1']:,.0f} ({'High' if tier else 'Low'} tier)",
            "Typical for genre": f"{m1med:,.0f}",
            "Status": _status("info"),
        },
    ]
    if surv6 is not None:
        rows.append(
            {
                "Check": "Chance of staying viable to Month 6",
                "Your game": f"{surv6 * 100:.0f}%",
                "Typical for genre": "-",
                "Status": _status(
                    "good" if surv6 >= 0.8 else "watch" if surv6 >= 0.5 else "risk"
                ),
            }
        )
    return rows


def build_advice(
    game: dict,
    m6_hat: float,
    ref: Reference,
    tier: int,
    surv6: float | None = None,
) -> dict:
    drop = drop_pct(game["m1"], m6_hat)
    d12 = (game["m2"] - game["m1"]) / (game["m1"] + EPS) * 100.0
    d23 = (game["m3"] - game["m2"]) / (game["m2"] + EPS) * 100.0
    primary = _primary_card(game, drop, tier, ref, d12, d23)
    return {
        "primary": primary,
        "signals": _signals(game, drop, primary["key"], ref, d12, d23, surv6),
        "snapshot": _snapshot(game, m6_hat, drop, tier, ref, surv6),
        "drop": drop,
    }


def score_games(
    df: pd.DataFrame, rb: RegressionBundle, sb: SurvivalBundle, model: str
) -> pd.DataFrame:
    ccu = _extract_ccu_matrix(df, min_months=3)
    m6_hat = predict_m6(rb, df, model, "H3")
    tier = assign_tier(df, rb.ref).to_numpy()
    s6 = (
        sb.cox.predict_survival_function(sb.cov.transform(df), times=[6])
        .iloc[0]
        .to_numpy()
    )
    rows = []
    for i, (_, r) in enumerate(df.iterrows()):
        g = {
            "genre": r["genre"],
            "m1": float(ccu[i, 0]),
            "m2": float(ccu[i, 1]),
            "m3": float(ccu[i, 2]),
            "price": float(r["price_usd"]),
            "dlc": int(r["dlc_count"]),
            "upd": int(r["update_count"]),
            "pos": float(r["positive_review_pct"]),
            "disc_cnt": int(r.get("discount_count", 0)),
            "max_disc": float(r.get("max_discount_pct", 0.0)),
        }
        adv = build_advice(g, float(m6_hat[i]), rb.ref, int(tier[i]), float(s6[i]))
        p = adv["primary"]
        flags = [
            s["text"] for s in adv["signals"] if s["level"] in ("risk", "watch")
        ]
        rows.append(
            (
                adv["drop"],
                p["title"],
                p["priority"],
                p["headline"],
                p["steps"][0][1],
                " | ".join(flags),
            )
        )
    out = df.copy()
    out["tier"] = tier
    out["m6_ccu_pred"] = np.round(m6_hat, 1)
    out["drop_pct_pred"] = [round(r[0], 1) for r in rows]
    out["survival_prob_m6"] = np.round(s6, 3)
    out["strategy"] = [r[1] for r in rows]
    out["priority"] = [r[2] for r in rows]
    out["recommended_action"] = [r[3] for r in rows]
    out["first_step"] = [r[4] for r in rows]
    out["also_check"] = [r[5] for r in rows]
    return out