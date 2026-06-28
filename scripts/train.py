#!/usr/bin/env python
"""Train AAVAIL revenue models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aavail.model import train_models


def write_baseline_plots(bundles: dict) -> None:
    figures = Path("figures")
    figures.mkdir(exist_ok=True)
    for country, bundle in bundles.items():
        holdout = bundle["holdout"]
        if holdout.empty:
            continue
        dates = holdout["date"].astype("datetime64[ns]")
        plt.figure(figsize=(10, 5))
        plt.plot(dates, holdout["actual"], label="actual")
        plt.plot(dates, holdout["baseline"], label="baseline")
        plt.plot(dates, holdout["selected"], label="selected")
        plt.title(f"Holdout comparison: {country}")
        plt.xlabel("Prediction date")
        plt.ylabel("Next 30-day revenue")
        plt.legend()
        plt.tight_layout()
        plt.savefig(figures / f"model_baseline_comparison_{country}.png")
        plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="cs-train")
    parser.add_argument("--mode", choices=["production", "test"], default="production")
    args = parser.parse_args()

    bundles = train_models(data_dir=args.data_dir, mode=args.mode)
    write_baseline_plots(bundles)
    summary = {
        country: {
            "selected_model": bundle["selected_model"],
            "metrics": bundle["metrics"][bundle["selected_model"]],
            "train_date_range": bundle["train_date_range"],
        }
        for country, bundle in bundles.items()
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
