"""
Batch scoring / inference.

Loads the persisted model bundle, rebuilds the identical feature set, and emits
a fraud score + decision per transaction using the saved cost-optimal threshold.
"""

from __future__ import annotations

import logging

import pandas as pd

from features import build_features
from model import load

log = logging.getLogger(__name__)


def score(df_raw: pd.DataFrame, artifact_dir: str = None) -> pd.DataFrame:
    bundle = load(artifact_dir)
    model, feats = bundle["model"], bundle["features"]
    threshold = bundle["threshold"]

    df = build_features(df_raw)
    for c in bundle["categorical"]:
        df[c] = df[c].astype("category")

    missing = set(feats) - set(df.columns)
    if missing:
        raise ValueError(f"Scoring data missing features: {sorted(missing)}")

    proba = model.predict_proba(df[feats])[:, 1]
    out = df[["txn_id", "card_id", "txn_ts", "amount"]].copy()
    out["fraud_score"] = proba.round(6)
    out["is_flagged"] = (proba >= threshold).astype(int)
    log.info("Scored %s txns, flagged %s (%.2f%%)",
             f"{len(out):,}", f"{int(out.is_flagged.sum()):,}",
             100 * out.is_flagged.mean())
    return out.sort_values("fraud_score", ascending=False).reset_index(drop=True)
