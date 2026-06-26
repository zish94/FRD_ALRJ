"""
Central configuration.

Credentials are NEVER hardcoded. They are read from environment variables.
If a variable is absent, a *random placeholder* is generated with `secrets`
so the code never ships with a real or static credential. In production you
inject TD_USER / TD_PASSWORD via your secrets manager (Vault, AWS Secrets
Manager, k8s Secret, etc.) and the random fallback is simply never used.
"""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field

try:  # optional: load a local .env in dev. No-op if python-dotenv isn't installed.
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def _env(name: str, default: str) -> str:
    val = os.getenv(name)
    return val if val not in (None, "") else default


@dataclass(frozen=True)
class TeradataConfig:
    """Teradata Vantage connection settings."""
    host: str = field(default_factory=lambda: _env("TD_HOST", "vantage.internal.local"))
    # Random placeholders so nothing static/real is ever committed.
    user: str = field(default_factory=lambda: _env("TD_USER", f"svc_fraud_{secrets.token_hex(4)}"))
    password: str = field(default_factory=lambda: _env("TD_PASSWORD", secrets.token_urlsafe(18)))
    database: str = field(default_factory=lambda: _env("TD_DATABASE", "FRAUD_DB"))
    logmech: str = field(default_factory=lambda: _env("TD_LOGMECH", "TD2"))  # TD2 | LDAP | KRB5 ...

    # Source table / query. Override TD_QUERY to point at your own view.
    query: str = field(default_factory=lambda: _env(
        "TD_QUERY",
        """
        SELECT
            txn_id,
            card_id,
            txn_ts,
            amount,
            merchant_id,
            merchant_category,
            country_code,
            card_present,
            channel,
            is_fraud
        FROM FRAUD_DB.CARD_TRANSACTIONS
        WHERE txn_ts >= CURRENT_DATE - INTERVAL '90' DAY
        """,
    ))


@dataclass(frozen=True)
class ModelConfig:
    target: str = "is_fraud"
    id_cols: tuple[str, ...] = ("txn_id", "card_id")
    ts_col: str = "txn_ts"
    test_fraction: float = 0.2            # most-recent slice held out (temporal split)
    random_state: int = 42

    # XGBoost params tuned for sparse, highly imbalanced fraud signal.
    xgb_params: dict = field(default_factory=lambda: {
        "n_estimators": 600,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "reg_lambda": 1.0,
        "tree_method": "hist",
        "eval_metric": "aucpr",           # PR-AUC: the metric that matters under imbalance
        "n_jobs": -1,
        "random_state": 42,
    })

    # Business cost of errors. A missed fraud (FN) usually costs far more than a
    # false alarm (FP). The decision threshold is chosen to minimise expected cost.
    cost_false_negative: float = 100.0    # avg loss per undetected fraud
    cost_false_positive: float = 5.0      # review / customer-friction cost per false alarm

    artifact_dir: str = field(default_factory=lambda: _env("MODEL_ARTIFACT_DIR", "artifacts"))


TD = TeradataConfig()
MODEL = ModelConfig()
