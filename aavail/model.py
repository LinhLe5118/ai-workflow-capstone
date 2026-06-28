"""Model training, selection, persistence, and prediction."""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from aavail.features import feature_row_for_date, make_features
from aavail.ingestion import load_daily_series
from aavail.logger import write_log

MODEL_VERSION = "1.0.0"


def model_dir_for_mode(mode: str = "production", base_dir: str | Path = "models") -> Path:
    root = Path(base_dir)
    return root / "test" if mode == "test" else root / "production"


def model_path(country: str, mode: str = "production", base_dir: str | Path = "models") -> Path:
    return model_dir_for_mode(mode, base_dir) / f"{country}.joblib"


def _metrics(y_true, y_pred) -> dict[str, float]:
    denom = np.where(np.abs(y_true) < 1e-9, np.nan, np.abs(y_true))
    mape = np.nanmean(np.abs((y_true - y_pred) / denom)) * 100
    if np.isnan(mape):
        mape = 0.0
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": float(mape),
    }


def _candidate_models() -> dict[str, object]:
    return {
        "baseline_rolling_average": DummyRegressor(strategy="mean"),
        "ridge": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]),
        "random_forest": RandomForestRegressor(n_estimators=80, random_state=42, min_samples_leaf=2, n_jobs=-1),
        "gradient_boosting": GradientBoostingRegressor(random_state=42),
    }


def train_one(daily: pd.DataFrame, country: str, mode: str = "production", model_dir: str | Path = "models") -> dict:
    start = time.time()
    X, y, dates = make_features(daily, training=True)
    if len(X) < 60:
        raise ValueError(f"not enough training rows for {country}: {len(X)}")

    if mode == "test":
        X, y, dates = X.tail(min(len(X), 180)), y.tail(min(len(y), 180)), dates.tail(min(len(dates), 180))

    split = max(1, int(len(X) * 0.8))
    if split >= len(X):
        split = len(X) - 1
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    results = {}
    fitted = {}
    for name, estimator in _candidate_models().items():
        estimator.fit(X_train, y_train)
        pred = estimator.predict(X_test)
        results[name] = _metrics(y_test.to_numpy(), pred)
        fitted[name] = estimator

    best_name = min(results, key=lambda key: results[key]["rmse"])
    best_model = _candidate_models()[best_name]
    best_model.fit(X, y)

    baseline_pred = fitted["baseline_rolling_average"].predict(X_test)
    selected_pred = fitted[best_name].predict(X_test)
    bundle = {
        "country": country,
        "model_version": MODEL_VERSION,
        "selected_model": best_name,
        "model": best_model,
        "metrics": results,
        "feature_columns": list(X.columns),
        "train_date_range": [str(dates.iloc[0].date()), str(dates.iloc[-1].date())],
        "holdout": pd.DataFrame(
            {
                "date": dates.iloc[split:].dt.strftime("%Y-%m-%d").to_list(),
                "actual": y_test.to_list(),
                "baseline": baseline_pred,
                "selected": selected_pred,
            }
        ),
        "daily": daily,
    }

    path = model_path(country, mode, model_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)

    runtime = round(time.time() - start, 3)
    write_log(
        "train",
        {
            "country": country,
            "date": bundle["train_date_range"][-1],
            "prediction": None,
            "runtime": runtime,
            "model_version": MODEL_VERSION,
            "selected_model": best_name,
            "metrics": results[best_name],
        },
        mode=mode,
    )
    return bundle


def train_models(data_dir: str | Path = "cs-train", mode: str = "production", model_dir: str | Path = "models") -> dict[str, dict]:
    series = load_daily_series(data_dir)
    bundles = {}
    for country, daily in series.items():
        bundles[country] = train_one(daily, country, mode=mode, model_dir=model_dir)
    return bundles


def load_model(country: str, mode: str = "production", model_dir: str | Path = "models") -> dict:
    path = model_path(country, mode, model_dir)
    if not path.exists() and mode != "production":
        path = model_path(country, "production", model_dir)
    if not path.exists():
        raise FileNotFoundError(f"model not found for {country}; train models first")
    return joblib.load(path)


def predict(country: str, year: str, month: str, day: str, mode: str = "production", model_dir: str | Path = "models") -> dict:
    start = time.time()
    for value in (year, month, day):
        if not str(value).isdigit():
            raise ValueError("year, month, and day must be numeric")
    target_date = f"{int(year):04d}-{int(month):02d}-{int(day):02d}"
    bundle = load_model(country, mode=mode, model_dir=model_dir)
    query = feature_row_for_date(bundle["daily"], target_date)
    query = query[bundle["feature_columns"]]
    value = float(bundle["model"].predict(query)[0])
    runtime = round(time.time() - start, 3)
    record = {
        "country": country,
        "date": target_date,
        "prediction": value,
        "runtime": runtime,
        "model_version": bundle["model_version"],
        "selected_model": bundle["selected_model"],
    }
    write_log("predict", record, mode=mode)
    return record
