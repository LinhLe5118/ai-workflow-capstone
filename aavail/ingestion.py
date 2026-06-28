"""Data ingestion and daily aggregation for AAVAIL invoice JSON files."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {
    "country",
    "customer_id",
    "day",
    "invoice",
    "month",
    "price",
    "stream_id",
    "times_viewed",
    "year",
}

COLUMN_ALIASES = {
    "StreamID": "stream_id",
    "TimesViewed": "times_viewed",
    "total_price": "price",
}


def country_to_slug(country: str) -> str:
    """Normalize a country name for model ids and API query strings."""
    if country is None:
        return "all"
    slug = re.sub(r"[^a-z0-9]+", "_", str(country).strip().lower())
    return slug.strip("_") or "all"


def slug_to_country(slug: str, countries: list[str]) -> str | None:
    """Resolve a slug back to its display country name."""
    wanted = country_to_slug(slug)
    for country in countries:
        if country_to_slug(country) == wanted:
            return country
    return None


def load_json_files(data_dir: str | Path) -> pd.DataFrame:
    """Load, normalize, and concatenate all invoice JSON files in a directory."""
    data_path = Path(data_dir)
    if not data_path.exists() or not data_path.is_dir():
        raise FileNotFoundError(f"data directory does not exist: {data_path}")

    json_files = sorted(data_path.glob("*.json"))
    if not json_files:
        raise ValueError(f"no JSON files found in {data_path}")

    frames = []
    for json_file in json_files:
        frame = pd.read_json(json_file)
        frame = frame.rename(columns=COLUMN_ALIASES)
        missing = REQUIRED_COLUMNS.difference(frame.columns)
        if missing:
            raise ValueError(f"{json_file.name} is missing columns: {sorted(missing)}")
        frames.append(frame[list(REQUIRED_COLUMNS)])

    df = pd.concat(frames, ignore_index=True, sort=False)
    return clean_transactions(df)


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Clean transaction-level invoice data and add invoice_date."""
    clean = df.copy()
    clean = clean.rename(columns=COLUMN_ALIASES)
    clean["invoice"] = clean["invoice"].astype(str).str.replace(r"\D+", "", regex=True)
    clean["invoice"] = clean["invoice"].replace("", pd.NA)
    clean["country"] = clean["country"].astype(str).str.strip()
    clean["price"] = pd.to_numeric(clean["price"], errors="coerce").fillna(0.0)
    clean["times_viewed"] = pd.to_numeric(clean["times_viewed"], errors="coerce").fillna(0)
    clean["stream_id"] = clean["stream_id"].astype(str)
    clean["invoice_date"] = pd.to_datetime(
        clean[["year", "month", "day"]].astype(str).agg("-".join, axis=1),
        errors="coerce",
    )
    clean = clean.dropna(subset=["invoice_date", "country"])
    clean = clean.sort_values("invoice_date").reset_index(drop=True)
    return clean


def aggregate_daily(df: pd.DataFrame, country: str | None = None) -> pd.DataFrame:
    """Aggregate transactions to a complete daily time series."""
    source = df.copy()
    if "invoice_date" not in source.columns:
        source = clean_transactions(source)

    if country and country_to_slug(country) != "all":
        resolved = slug_to_country(country, sorted(source["country"].dropna().unique()))
        if resolved is None:
            raise ValueError(f"country not found: {country}")
        source = source[source["country"] == resolved]

    if source.empty:
        raise ValueError("no rows available for daily aggregation")

    grouped = (
        source.groupby("invoice_date")
        .agg(
            revenue=("price", "sum"),
            purchases=("price", "size"),
            unique_invoices=("invoice", "nunique"),
            unique_streams=("stream_id", "nunique"),
            total_views=("times_viewed", "sum"),
        )
        .sort_index()
    )
    idx = pd.date_range(source["invoice_date"].min(), source["invoice_date"].max(), freq="D")
    daily = grouped.reindex(idx, fill_value=0).rename_axis("date").reset_index()
    daily["year_month"] = daily["date"].dt.strftime("%Y-%m")
    return daily


def load_daily_series(data_dir: str | Path, countries: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Load transaction data and return daily series for all and selected countries."""
    transactions = load_json_files(data_dir)
    revenue_by_country = (
        transactions.groupby("country")["price"].sum().sort_values(ascending=False)
    )
    selected = countries or revenue_by_country.head(10).index.tolist()
    series = {"all": aggregate_daily(transactions)}
    for country in selected:
        series[country_to_slug(country)] = aggregate_daily(transactions, country)
    return series
