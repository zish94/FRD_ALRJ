"""
CLI entry point.

    # Train on a live Vantage pull
    python run.py train --source vantage

    # Train offline on synthetic data (no Vantage / no driver needed)
    python run.py train --source synthetic

    # Score the most recent transactions and write results to CSV
    python run.py score --source synthetic --out scored.csv
"""

from __future__ import annotations

import argparse
import logging

from data import load_transactions
from model import save, train
from predict import score


def _setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def main():
    _setup_logging()
    p = argparse.ArgumentParser(description="Card-fraud ML pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train and persist a model")
    t.add_argument("--source", choices=["vantage", "synthetic"], default="vantage")

    s = sub.add_parser("score", help="score transactions with the saved model")
    s.add_argument("--source", choices=["vantage", "synthetic"], default="vantage")
    s.add_argument("--out", default="scored.csv")

    args = p.parse_args()
    df = load_transactions(source=args.source)

    if args.cmd == "train":
        bundle = train(df)
        path = save(bundle)
        print(f"\nModel saved to {path}")
        print("Metrics:", bundle["metrics"])
    elif args.cmd == "score":
        result = score(df)
        result.to_csv(args.out, index=False)
        print(f"\nWrote {len(result):,} scored rows to {args.out}")
        print(result.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
