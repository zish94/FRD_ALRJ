"""
Data access layer.

`load_from_vantage()`  -> pulls the configured query from Teradata Vantage.
`load_synthetic()`     -> generates a realistic, imbalanced transaction set so the
                          full pipeline can be developed / tested without a live
                          Vantage connection (CI, local dev, demos).

Switch via `load_transactions(source="vantage" | "synthetic")`.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from config import TD

log = logging.getLogger(__name__)

# Columns the rest of the pipeline expects, regardless of source.
SCHEMA = [
    "txn_id", "card_id", "txn_ts", "amount", "merchant_id",
    "merchant_category", "country_code", "card_present", "channel", "is_fraud",
]


def load_from_vantage() -> pd.DataFrame:
    """Extract transactions from Teradata Vantage using the teradatasql driver."""
    try:
        import teradatasql  # imported lazily so synthetic mode needs no driver
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "teradatasql is not installed. `pip install teradatasql` "
            "or run with source='synthetic'."
        ) from exc

    log.info("Connecting to Teradata Vantage host=%s db=%s user=%s",
             TD.host, TD.database, TD.user)

    conn_args = dict(
        host=TD.host,
        user=TD.user,
        password=TD.password,
        database=TD.database,
        logmech=TD.logmech,
    )
    with teradatasql.connect(**conn_args) as con:
        df = pd.read_sql(TD.query, con)

    df.columns = [c.lower() for c in df.columns]
    log.info("Pulled %s rows from Vantage", f"{len(df):,}")
    return df


def load_synthetic(n: int = 200_000, fraud_rate: float = 0.005, seed: int = 42) -> pd.DataFrame:
    """Generate an imbalanced synthetic card-transaction dataset for testing."""
    rng = np.random.default_rng(seed)
    n_cards = max(1, n // 40)

    card_id = rng.integers(0, n_cards, size=n)
    start = np.datetime64("2026-01-01T00:00:00")
    offsets = np.sort(rng.integers(0, 90 * 24 * 3600, size=n))  # 90 days, ordered
    txn_ts = start + offsets.astype("timedelta64[s]")

    categories = np.array(["grocery", "fuel", "travel", "electronics",
                           "gambling", "atm", "restaurant", "online_retail"])
    countries = np.array(["SA", "AE", "US", "GB", "IN", "NG", "RU"])
    channels = np.array(["pos", "ecom", "atm", "contactless"])

    amount = np.round(rng.lognormal(mean=3.2, sigma=1.1, size=n), 2)
    merchant_category = rng.choice(categories, size=n)
    country_code = rng.choice(countries, size=n, p=[.55, .15, .1, .07, .07, .03, .03])
    card_present = rng.integers(0, 2, size=n)
    channel = rng.choice(channels, size=n)

    # A subset of cards get "compromised" — bursts of high-risk activity. This,
    # combined with transaction-level risk drivers, gives a separable signal.
    compromised = rng.random(n_cards) < 0.02
    card_compromised = compromised[card_id].astype(int)

    # Fraud risk rises with: high amount, ecom/atm, foreign, risky category,
    # card-not-present, and being on a compromised card.
    logit = (
        -6.0
        + 2.6 * (amount > np.quantile(amount, 0.95))
        + 2.2 * (channel == "ecom")
        + 1.8 * (channel == "atm")
        + 2.6 * np.isin(country_code, ["NG", "RU"])
        + 2.4 * np.isin(merchant_category, ["gambling", "electronics"])
        - 1.2 * card_present
        + 1.5 * card_compromised
    )
    p = 1 / (1 + np.exp(-logit))
    is_fraud = (rng.random(n) < p).astype(int)

    df = pd.DataFrame({
        "txn_id": np.arange(n),
        "card_id": card_id,
        "txn_ts": txn_ts,
        "amount": amount,
        "merchant_id": rng.integers(0, n_cards * 3, size=n),
        "merchant_category": merchant_category,
        "country_code": country_code,
        "card_present": card_present,
        "channel": channel,
        "is_fraud": is_fraud,
    })
    log.info("Synthetic data: %s rows, fraud rate %.3f%%",
             f"{len(df):,}", 100 * df.is_fraud.mean())
    return df


def load_transactions(source: str = "vantage", **kwargs) -> pd.DataFrame:
    df = load_from_vantage() if source == "vantage" else load_synthetic(**kwargs)
    missing = set(SCHEMA) - set(df.columns)
    if missing:
        raise ValueError(f"Source is missing required columns: {sorted(missing)}")
    df["txn_ts"] = pd.to_datetime(df["txn_ts"])
    return df.sort_values("txn_ts").reset_index(drop=True)
