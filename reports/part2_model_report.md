# Part 2 Model Report

## Target and Features

The supervised learning target is revenue over the next 30 days from a prediction date. Features include previous 7, 14, 28, 30, 60, and 90-day revenue windows plus recent invoice counts, purchase counts, unique streams, total views, day of week, and month.

## Models Compared

The training pipeline compares:

- Baseline rolling average implemented with `DummyRegressor`.
- Ridge regression with standardization.
- Random forest regression.
- Gradient boosting regression.

Models are evaluated with a time-aware split: the earliest 80 percent of rows are used for training and the most recent 20 percent for testing. The selected model is chosen by lowest RMSE and then retrained on all available training rows before being saved.

## Metrics

Each model is scored with RMSE, MAE, and MAPE. The saved model bundle for each country includes the full metric table, the selected model name, the feature columns, the training date range, and holdout predictions for visualization.

## Artifacts

Run:

```bash
python scripts/train.py --data-dir cs-train --mode production
```

Models are saved under `models/production/`. Test-mode models are isolated under `models/test/`.

## Baseline Comparison Visualization

The training script writes holdout comparison plots such as `figures/model_baseline_comparison_all.png`, showing actual next 30-day revenue against the baseline and the selected model. Monitoring and final-report plots are produced by `scripts/post_production_analysis.py`, including actual versus predicted 30-day revenue on production-style data.
