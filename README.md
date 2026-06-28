# IBM AI Enterprise Workflow Capstone

Reusable AAVAIL revenue forecasting project for the IBM AI Enterprise Workflow Capstone. The business goal is to predict next 30-day revenue for all countries combined and for selected country markets.

## Project Structure

- `aavail/`: ingestion, feature engineering, model training, API, logging, and monitoring modules.
- `scripts/`: runnable EDA, training, monitoring, and test commands.
- `tests/`: pytest suite for ingestion, model, API, and logging.
- `reports/`: stakeholder and data science reports.
- `models/`, `logs/`, `figures/`: generated runtime artifacts.

Original `cs-train/` and `cs-production/` data folders are preserved.

## Setup

```bash
pip install -r requirements.txt
```

## Run EDA

```bash
python scripts/run_eda.py
```

Figures are written to `figures/`.

## Train Models

```bash
python scripts/train.py --data-dir cs-train --mode production
```

Production models are saved to `models/production/`. Test-mode models are saved to `models/test/`.

## Run Tests

```bash
bash scripts/run_tests.sh
```

## Production-Style Monitoring

```bash
python scripts/post_production_analysis.py
```

This uses `cs-production/` as held-out production-style data and writes monitoring plots to `figures/`.

## API

Start locally:

```bash
python -m aavail.api
```

Examples:

```bash
curl http://localhost:5000/
curl -X POST http://localhost:5000/train -H "Content-Type: application/json" -d '{"mode":"test"}'
curl "http://localhost:5000/predict?country=all&year=2019&month=07&day=01"
curl "http://localhost:5000/predict?country=united_kingdom&year=2019&month=07&day=01"
curl "http://localhost:5000/logs?type=predict&mode=test"
```

Add `&mode=test` to prediction requests when using models created by test-mode training.

## Docker

Build:

```bash
docker build -t aavail-capstone .
```

Run:

```bash
docker run -p 5000:5000 aavail-capstone
```

Then use the same API curl commands against `http://localhost:5000`.

## Peer-Review Checklist

- Automated JSON ingestion handles inconsistent column names and cleaned invoice IDs.
- Daily country and all-country time series are generated from transaction data.
- EDA script and stakeholder report are included.
- Feature engineering builds next 30-day targets and lag/window features.
- Baseline, Ridge, Random Forest, and Gradient Boosting models are compared with time-aware splits.
- Best models are saved separately for each country and `all`.
- Flask API supports health, train, predict, and logs endpoints.
- Logs include timestamp, country, date, prediction, runtime, model version, and mode.
- Test models and logs are isolated from production artifacts.
- Monitoring compares predictions with known production-style actuals.
- Dockerfile exposes the API and installs from `requirements.txt`.
