# Card-Fraud ML Pipeline (Teradata Vantage)

Production-oriented credit-card fraud detection: extract from **Teradata Vantage**,
engineer leakage-safe features, train an imbalance-aware **XGBoost** classifier,
pick a **cost-optimal decision threshold**, and score transactions in batch.

## Layout

| File | Responsibility |
|---|---|
| `config.py` | Env-driven config + **credentials** (random placeholder fallback) |
| `data.py` | Vantage extraction (`teradatasql`) + synthetic generator for testing |
| `features.py` | Temporal, amount-anomaly, and velocity features (no future leakage) |
| `model.py` | Temporal split, training, cost threshold, evaluation, persistence |
| `predict.py` | Batch scoring with the saved model |
| `run.py` | CLI (`train` / `score`) |

## Credentials (the "random user/pass" part)

Nothing is hardcoded. The connector reads from environment variables and, when
they are absent, generates a **random placeholder** via `secrets` so the code
never ships with a real or static credential:

```python
user     = os.getenv("TD_USER")     or f"svc_fraud_{secrets.token_hex(4)}"
password = os.getenv("TD_PASSWORD") or secrets.token_urlsafe(18)
```

In production inject the real values from your secrets manager:

```bash
export TD_HOST=vantage.yourbank.com
export TD_USER=svc_fraud
export TD_PASSWORD='***'          # from Vault / AWS Secrets Manager / k8s Secret
export TD_DATABASE=FRAUD_DB
# optional: override the source query
export TD_QUERY="SELECT ... FROM FRAUD_DB.CARD_TRANSACTIONS WHERE ..."
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Train on a live Vantage pull
python run.py train --source vantage

# Train offline on synthetic data (no Vantage / no driver required)
python run.py train --source synthetic

# Score transactions -> CSV (txn_id, fraud_score, is_flagged)
python run.py score --source vantage --out scored.csv
```

Artifacts (`fraud_model.joblib`, `metrics.json`) are written to `artifacts/`.

## Key design decisions

- **Temporal split** — train on the past, test on the most recent window.
  Random splits leak future behaviour through velocity features and overstate metrics.
- **Imbalance via `scale_pos_weight`** rather than oversampling, keeping
  probabilities better calibrated.
- **PR-AUC** is the headline metric (ROC-AUC is optimistic under heavy imbalance).
- **Cost-based threshold** — chosen to minimise expected loss given
  `cost_false_negative` ≫ `cost_false_positive` (tune both in `config.py`).
- **Train/score parity** — the feature set and threshold are persisted with the
  model so scoring cannot silently diverge from training.

## Productionising further

- Schedule `train` weekly and `score` on your transaction stream / micro-batch.
- Persist scores back to Vantage and log feature distributions for **drift
  monitoring** (PSI / KS) against the training baseline.
- Add a champion/challenger gate: promote a new model only if PR-AUC on the
  most recent window beats the incumbent.
- Register each model version with its `metrics.json` for audit / governance
  (model inventory, lineage, approval).
