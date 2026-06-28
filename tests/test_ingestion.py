from pathlib import Path

import pandas as pd

from aavail.ingestion import aggregate_daily, load_json_files


def test_load_json_files_normalizes_schema_and_invoice():
    df = load_json_files("cs-train")
    assert {"invoice_date", "stream_id", "times_viewed", "price"}.issubset(df.columns)
    assert df["invoice"].str.contains(r"\D", regex=True, na=False).sum() == 0
    assert pd.api.types.is_datetime64_any_dtype(df["invoice_date"])


def test_aggregate_daily_has_complete_date_range():
    df = load_json_files("cs-train")
    daily = aggregate_daily(df)
    expected_days = (daily["date"].max() - daily["date"].min()).days + 1
    assert len(daily) == expected_days
    assert {"revenue", "purchases", "unique_invoices", "unique_streams", "total_views"}.issubset(daily.columns)


def test_ingestion_handles_alias_columns(tmp_path: Path):
    rows = [
        {
            "country": "United Kingdom",
            "customer_id": 1,
            "day": "01",
            "invoice": "C123",
            "month": "01",
            "total_price": 2.5,
            "StreamID": "S1",
            "TimesViewed": 3,
            "year": "2019",
        }
    ]
    pd.DataFrame(rows).to_json(tmp_path / "sample.json", orient="records")
    df = load_json_files(tmp_path)
    assert df.loc[0, "invoice"] == "123"
    assert df.loc[0, "price"] == 2.5
