#!/usr/bin/env python
"""Evaluate trained models on held-out production-style data."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aavail.model import train_models
from aavail.monitoring import evaluate_production


def main() -> None:
    all_model = Path("models/production/all.joblib")
    uk_model = Path("models/production/united_kingdom.joblib")
    if not all_model.exists() or not uk_model.exists():
        train_models("cs-train", mode="production")

    results = evaluate_production()
    out = Path("reports/production_monitoring_results.csv")
    out.parent.mkdir(exist_ok=True)
    results.to_csv(out, index=False)
    print(results.groupby("country")["absolute_error"].mean().round(2).to_string())
    print(f"Monitoring results written to {out}")


if __name__ == "__main__":
    main()
