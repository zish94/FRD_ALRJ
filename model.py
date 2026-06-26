"""
Training, evaluation, cost-based threshold selection, and persistence.

Design choices that matter for production fraud:
- Temporal split (train on the past, test on the most recent window) — random
  splits leak future behaviour through velocity features and inflate metrics.
- scale_pos_weight handles the extreme class imbalance instead of resampling,
  which keeps probabilities better calibrated.
- The decision threshold is selected by minimising expected *business cost*
  (FN >> FP for fraud), not by defaulting to 0.5.
- The full preprocessing config is saved alongside the model so scoring is
  guaranteed to match training.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, precision_recall_curve, roc_auc_score)
from xgboost import XGBClassifier

from config import MODEL, ModelConfig
from features import CATEGORICAL, build_features, feature_columns

log = logging.getLogger(__name__)


def temporal_split(df: pd.DataFrame, ts_col: str, test_fraction: float):
    cutoff = df[ts_col].quantile(1 - test_fraction)
    train = df[df[ts_col] <= cutoff]
    test = df[df[ts_col] > cutoff]
    log.info("Temporal split @ %s  -> train=%s  test=%s",
             cutoff, f"{len(train):,}", f"{len(test):,}")
    return train, test


def _best_threshold(y_true, scores, cfg: ModelConfig) -> float:
    """Pick the probability threshold that minimises expected cost."""
    prec, rec, thr = precision_recall_curve(y_true, scores)
    thr = np.append(thr, 1.0)
    pos = y_true.sum()
    neg = len(y_true) - pos
    best_t, best_cost = 0.5, np.inf
    for p, r, t in zip(prec, rec, thr):
        tp = r * pos
        fn = pos - tp
        fp = (tp / p - tp) if p > 0 else neg
        cost = cfg.cost_false_negative * fn + cfg.cost_false_positive * fp
        if cost < best_cost:
            best_cost, best_t = cost, t
    log.info("Cost-optimal threshold=%.4f (min expected cost=%.0f)", best_t, best_cost)
    return float(best_t)


def train(df_raw: pd.DataFrame, cfg: ModelConfig = MODEL) -> dict:
    df = build_features(df_raw)
    feats = feature_columns(df, cfg.id_cols, cfg.target, cfg.ts_col)

    train_df, test_df = temporal_split(df, cfg.ts_col, cfg.test_fraction)
    X_tr, y_tr = train_df[feats], train_df[cfg.target].astype(int)
    X_te, y_te = test_df[feats], test_df[cfg.target].astype(int)

    pos = int(y_tr.sum())
    neg = int(len(y_tr) - pos)
    scale_pos_weight = max(1.0, neg / max(pos, 1))
    log.info("Train fraud=%d / legit=%d  scale_pos_weight=%.1f", pos, neg, scale_pos_weight)

    model = XGBClassifier(
        **cfg.xgb_params,
        scale_pos_weight=scale_pos_weight,
        enable_categorical=True,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_te, y_te)], verbose=False)

    scores = model.predict_proba(X_te)[:, 1]
    threshold = _best_threshold(y_te.values, scores, cfg)
    metrics = evaluate(y_te.values, scores, threshold)

    return {
        "model": model,
        "features": feats,
        "categorical": [c for c in CATEGORICAL if c in feats],
        "threshold": threshold,
        "metrics": metrics,
        "config": asdict(cfg),
    }


def evaluate(y_true, scores, threshold: float) -> dict:
    preds = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    m = {
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        "precision": round(tp / (tp + fp) if (tp + fp) else 0.0, 4),
        "recall": round(tp / (tp + fn) if (tp + fn) else 0.0, 4),
        "threshold": round(threshold, 4),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    log.info("Eval -> PR-AUC=%.4f ROC-AUC=%.4f precision=%.3f recall=%.3f",
             m["pr_auc"], m["roc_auc"], m["precision"], m["recall"])
    print("\n" + classification_report(y_true, preds, target_names=["legit", "fraud"], digits=3, zero_division=0))
    return m


def save(bundle: dict, artifact_dir: str = None) -> str:
    artifact_dir = artifact_dir or bundle["config"]["artifact_dir"]
    os.makedirs(artifact_dir, exist_ok=True)
    path = os.path.join(artifact_dir, "fraud_model.joblib")
    joblib.dump(
        {k: bundle[k] for k in ("model", "features", "categorical", "threshold", "config")},
        path,
    )
    with open(os.path.join(artifact_dir, "metrics.json"), "w") as f:
        json.dump(bundle["metrics"], f, indent=2)
    log.info("Saved model -> %s", path)
    return path


def load(artifact_dir: str = None) -> dict:
    artifact_dir = artifact_dir or MODEL.artifact_dir
    return joblib.load(os.path.join(artifact_dir, "fraud_model.joblib"))
