# Car Price ML Benchmark

An end-to-end machine learning project for predicting vehicle listing prices from structured and categorical attributes. The project turns an academic assignment into a reproducible portfolio repository with leakage-safe preprocessing, model comparison, holdout evaluation, explainability, automated tests, and exportable predictions.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-red)](https://xgboost.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)

## Project objective

The goal is to estimate car prices from vehicle specifications, condition, mileage, ratings, drivetrain, engine, transmission, colors, state, and model information.

The original coursework code produced thousands of unnecessary one-hot encoded columns because unique identifiers such as `VIN` and `Stock_#` were treated as predictive features. This version removes those identifiers, extracts meaningful numeric information from text fields, performs all preprocessing inside scikit-learn pipelines, and selects the final model using cross-validated RMSE.

## Key results

The benchmark uses a fixed 80/20 train-test split and 5-fold cross-validation on the training partition.

| Model | CV R² | CV RMSE | Holdout R² | Holdout MAE | Holdout RMSE | Holdout MAPE |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost | 0.9605 | $2,057 | 0.9627 | $1,328 | $1,928 | 4.73% |
| Random Forest | 0.9546 | $2,209 | 0.9572 | $1,397 | $2,064 | 4.97% |
| Ridge Regression | 0.9331 | $2,683 | 0.9399 | $1,825 | $2,447 | 6.68% |
| Dummy Median | -0.0006 | $10,409 | -0.0083 | $8,206 | $10,021 | 31.81% |

**Selected model:** XGBoost

![Actual vs predicted prices](figures/actual_vs_predicted.png)

## Data preparation

The training file originally contains 3,667 rows. Thirty rows have a price of zero, which is treated as a missing target value rather than a real vehicle price. The final training set therefore contains 3,637 rows.

The pipeline:

- removes `VIN`, `Stock_#`, and the constant `Seller_Type` field
- converts visual missing tokens such as `–` into real missing values
- extracts city and highway fuel economy from `MPG`
- extracts engine displacement and cylinder count from `Engine`
- extracts transmission speed count from `Transmission`
- adds vehicle age using 2024 as the reference year
- imputes missing numeric values with the median
- imputes missing categories with the most frequent value
- groups rare categories and one-hot encodes categorical features
- scales numeric features

All fitted preprocessing steps remain inside the model pipeline, preventing train-test leakage and ensuring consistent inference.

## Model comparison

![Cross-validated model comparison](figures/model_comparison_rmse.png)

The benchmark includes:

- Dummy median baseline
- Ridge Regression
- Random Forest
- XGBoost

Models are ranked by mean cross-validated RMSE. The selected model is then retrained on all valid labeled rows and used to predict the 1,034-row evaluation dataset.

## Explainability

![Feature importance](figures/feature_importance.png)

The most influential features in the selected XGBoost model include comfort rating, cylinder count, engine displacement, vehicle age, condition, year, reliability rating, model, drivetrain, and mileage.

Feature importance describes how the fitted model uses the available variables. It does not establish causal relationships.

## Repository structure

```text
car-price-ml-benchmark/
├── data/
│   ├── raw/
│   │   ├── cars.csv
│   │   └── cars_evaluate.csv
│   └── processed/
│       └── cars_evaluate_predictions.csv
├── figures/
├── models/
├── notebooks/
├── results/
├── src/
│   ├── features.py
│   ├── modeling.py
│   ├── predict.py
│   └── train.py
├── tests/
├── DATA_NOTE.md
├── requirements.txt
└── run_project.ps1
```

## Run locally

### Windows PowerShell

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\run_project.ps1
```

### Manual setup

```bash
python -m venv .venv
```

Activate the environment, then run:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pytest -q
python -m src.train
```

The training command writes:

- model comparison metrics to `results/model_metrics.csv`
- fold-level validation scores to `results/cross_validation_scores.csv`
- holdout predictions to `results/holdout_predictions.csv`
- feature importance to `results/feature_importance.csv`
- figures to `figures/`
- evaluation predictions to `data/processed/cars_evaluate_predictions.csv`
- the fitted pipeline to `models/car_price_pipeline.joblib`

The serialized model is ignored by Git because it can be regenerated from the repository.

## Predict a new CSV

After training:

```bash
python -m src.predict \
  --input data/raw/cars_evaluate.csv \
  --output data/processed/new_predictions.csv
```

The input must contain the same raw feature columns used by the supplied evaluation file. Unknown categories are handled automatically by the fitted encoder.

## Limitations

- The dataset is relatively small and concentrated in a limited vehicle market segment.
- Listing price is not necessarily the final transaction price.
- The reference year is fixed at 2024 to match the original dataset period.
- Feature importance is model-specific and should not be interpreted as causality.
- The original data source and a separate data license were not included in the course package. See [DATA_NOTE.md](DATA_NOTE.md).

## Author

**Naor Shem-Tov**  
Data Science and Applied AI  
[Portfolio](https://www.naorshemtov.site/) | [GitHub](https://github.com/naor7749)
