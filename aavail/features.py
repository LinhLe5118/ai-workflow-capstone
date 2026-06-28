"""Feature engineering for 30-day revenue prediction."""

from __future__ import annotations

import pandas as pd

REVENUE_WINDOWS = (7, 14, 28, 30, 60, 90)
NON_REVENUE_WINDOWS = (7, 30, 60)
TARGET_DAYS = 30


def make_features(daily: pd.DataFrame, training: bool = True) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Build supervised features and the next-30-day revenue target."""
    df = daily.copy().sort_values("date").reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"])

    features = pd.DataFrame({"date": df["date"]})
    for window in REVENUE_WINDOWS:
        features[f"revenue_lag_{window}d"] = (
            df["revenue"].shift(1).rolling(window=window, min_periods=1).sum()
        )

    for window in NON_REVENUE_WINDOWS:
        for col in ("unique_invoices", "purchases", "unique_streams", "total_views"):
            features[f"{col}_lag_{window}d"] = (
                df[col].shift(1).rolling(window=window, min_periods=1).sum()
            )

    features["day_of_week"] = df["date"].dt.dayofweek
    features["month"] = df["date"].dt.month
    target = (
        df["revenue"]
        .shift(-1)
        .rolling(window=TARGET_DAYS, min_periods=TARGET_DAYS)
        .sum()
        .shift(-(TARGET_DAYS - 1))
    )

    features = features.fillna(0)
    mask = pd.Series(True, index=df.index)
    if training:
        mask &= target.notna()
    X = features.loc[mask].drop(columns=["date"]).reset_index(drop=True)
    y = target.loc[mask].reset_index(drop=True)
    dates = features.loc[mask, "date"].reset_index(drop=True)
    return X, y, dates


def feature_row_for_date(daily: pd.DataFrame, target_date: str | pd.Timestamp) -> pd.DataFrame:
    """Return a one-row feature matrix for a prediction date."""
    X, _, dates = make_features(daily, training=False)
    target = pd.to_datetime(target_date)
    matches = dates[dates == target]
    if matches.empty:
        first, last = dates.min().date(), dates.max().date()
        raise ValueError(f"date {target.date()} is outside available range {first} to {last}")
    return X.iloc[[matches.index[0]]]
