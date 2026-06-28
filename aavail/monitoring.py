"""Post-production style monitoring utilities."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from aavail.features import make_features
from aavail.ingestion import aggregate_daily, country_to_slug, load_json_files
from aavail.model import load_model


def evaluate_production(
    train_dir: str | Path = "cs-train",
    production_dir: str | Path = "cs-production",
    mode: str = "production",
    figures_dir: str | Path = "figures",
) -> pd.DataFrame:
    train_tx = load_json_files(train_dir)
    prod_tx = load_json_files(production_dir)
    combined = pd.concat([train_tx, prod_tx], ignore_index=True)
    countries = ["all", "united_kingdom"]
    rows = []
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    for country in countries:
        daily = aggregate_daily(combined, None if country == "all" else country)
        X, y, dates = make_features(daily, training=True)
        prod_start = prod_tx["invoice_date"].min()
        mask = dates >= prod_start
        if not mask.any():
            continue
        bundle = load_model(country, mode=mode)
        preds = bundle["model"].predict(X.loc[mask, bundle["feature_columns"]])
        actual = y.loc[mask].to_numpy()
        out = pd.DataFrame(
            {
                "country": country,
                "date": dates.loc[mask].dt.strftime("%Y-%m-%d").to_list(),
                "actual_30d_revenue": actual,
                "predicted_30d_revenue": preds,
                "absolute_error": abs(actual - preds),
            }
        )
        rows.append(out)

        plt.figure(figsize=(10, 5))
        plt.plot(pd.to_datetime(out["date"]), out["actual_30d_revenue"], label="actual")
        plt.plot(pd.to_datetime(out["date"]), out["predicted_30d_revenue"], label="predicted")
        plt.title(f"Production monitoring: {country}")
        plt.xlabel("Prediction date")
        plt.ylabel("Next 30-day revenue")
        plt.legend()
        plt.tight_layout()
        plt.savefig(fig_dir / f"monitoring_{country_to_slug(country)}.png")
        plt.close()

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
