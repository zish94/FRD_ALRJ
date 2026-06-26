"""
Feature engineering for card-fraud detection.

All features are computed in a *leakage-safe* way: velocity / behavioural
aggregates use only transactions that occurred strictly before the current one
(per card, ordered by timestamp). This mirrors what is knowable at scoring time.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

CATEGORICAL = ["merchant_category", "country_code", "channel"]


def _time_features(df: pd.DataFrame) -> pd.DataFrame:
    ts = df["txn_ts"]
    df["hour"] = ts.dt.hour
    df["dayofweek"] = ts.dt.dayofweek
    df["is_weekend"] = (ts.dt.dayofweek >= 5).astype(int)
    df["is_night"] = ((ts.dt.hour < 6) | (ts.dt.hour >= 23)).astype(int)
    return df


def _amount_features(df: pd.DataFrame) -> pd.DataFrame:
    df["log_amount"] = np.log1p(df["amount"])
    # Per-card expanding mean/std using only prior transactions (shifted).
    g = df.groupby("card_id")["amount"]
    prior_mean = g.transform(lambda s: s.shift().expanding().mean())
    prior_std = g.transform(lambda s: s.shift().expanding().std())
    df["amount_z"] = (df["amount"] - prior_mean) / prior_std.replace(0, np.nan)
    df["amount_z"] = df["amount_z"].fillna(0)
    df["amount_vs_card_mean"] = (df["amount"] / prior_mean).replace([np.inf, -np.inf], np.nan).fillna(1)
    return df


def _velocity_features(df: pd.DataFrame) -> pd.DataFrame:
    """Rolling counts/sums per card over time windows (prior txns only)."""
    df = df.sort_values(["card_id", "txn_ts"])
    out = []
    for _, grp in df.groupby("card_id", sort=False):
        g = grp.set_index("txn_ts")
        for win, label in [("1h", "1h"), ("24h", "24h"), ("7d", "7d")]:
            roll = g["amount"].rolling(win, closed="left")
            g[f"cnt_{label}"] = roll.count().fillna(0).values
            g[f"sum_{label}"] = roll.sum().fillna(0).values
        # seconds since previous transaction on this card
        g["secs_since_prev"] = g.index.to_series().diff().dt.total_seconds().fillna(-1).values
        out.append(g.reset_index())
    res = pd.concat(out, ignore_index=True)
    return res.sort_values("txn_ts").reset_index(drop=True)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    log.info("Engineering features on %s rows", f"{len(df):,}")
    df = df.copy()
    df = _time_features(df)
    df = _amount_features(df)
    df = _velocity_features(df)
    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    log.info("Feature matrix ready: %d columns", df.shape[1])
    return df


def feature_columns(df: pd.DataFrame, id_cols, target, ts_col) -> list[str]:
    drop = set(id_cols) | {target, ts_col, "merchant_id"}
    return [c for c in df.columns if c not in drop]
