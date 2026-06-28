#!/usr/bin/env python
"""Generate EDA figures for AAVAIL invoices."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aavail.ingestion import aggregate_daily, country_to_slug, load_json_files


def main() -> None:
    figures = Path("figures")
    figures.mkdir(exist_ok=True)
    df = load_json_files("cs-train")
    daily = aggregate_daily(df)

    country_revenue = df.groupby("country")["price"].sum().sort_values(ascending=False).head(10)
    plt.figure(figsize=(10, 6))
    country_revenue.sort_values().plot(kind="barh")
    plt.title("Top countries by training revenue")
    plt.xlabel("Revenue")
    plt.tight_layout()
    plt.savefig(figures / "eda_top_countries.png")
    plt.close()

    plt.figure(figsize=(12, 5))
    plt.plot(daily["date"], daily["revenue"])
    plt.title("Daily revenue, all countries")
    plt.xlabel("Date")
    plt.ylabel("Revenue")
    plt.tight_layout()
    plt.savefig(figures / "eda_daily_revenue_all.png")
    plt.close()

    plt.figure(figsize=(8, 5))
    df.groupby(df["invoice_date"].dt.to_period("M"))["price"].sum().plot(kind="bar")
    plt.title("Monthly revenue")
    plt.xlabel("Month")
    plt.ylabel("Revenue")
    plt.tight_layout()
    plt.savefig(figures / "eda_monthly_revenue.png")
    plt.close()

    for country in country_revenue.head(3).index:
        c_daily = aggregate_daily(df, country)
        plt.figure(figsize=(10, 4))
        plt.plot(c_daily["date"], c_daily["revenue"])
        plt.title(f"Daily revenue: {country}")
        plt.xlabel("Date")
        plt.ylabel("Revenue")
        plt.tight_layout()
        plt.savefig(figures / f"eda_daily_revenue_{country_to_slug(country)}.png")
        plt.close()

    print(f"EDA figures written to {figures.resolve()}")


if __name__ == "__main__":
    main()
