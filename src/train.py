"""Train, compare, evaluate, and export the used-car price model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from src.features import prepare_features
from src.modeling import build_preprocessor, calculate_metrics, candidate_models

TARGET = "Price"
RANDOM_STATE = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, default=Path("data/raw/cars.csv"))
    parser.add_argument(
        "--evaluate-data", type=Path, default=Path("data/raw/cars_evaluate.csv")
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument(
        "--predictions-dir", type=Path, default=Path("data/processed")
    )
    return parser.parse_args()


def save_figure(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def feature_importance_table(pipeline: Pipeline) -> pd.DataFrame:
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        importance = np.asarray(model.feature_importances_)
    elif hasattr(model, "coef_"):
        importance = np.abs(np.ravel(model.coef_))
    else:
        return pd.DataFrame(columns=["Feature", "Importance"])

    table = pd.DataFrame({"Feature": feature_names, "Importance": importance})
    table["Feature"] = (
        table["Feature"]
        .str.replace("numeric__", "", regex=False)
        .str.replace("categorical__", "", regex=False)
    )
    return table.sort_values("Importance", ascending=False).reset_index(drop=True)


def create_plots(
    target: pd.Series,
    metrics: pd.DataFrame,
    holdout: pd.DataFrame,
    importance: pd.DataFrame,
    figures_dir: Path,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.hist(target, bins=30, edgecolor="black", alpha=0.8)
    plt.xlabel("Price (USD)")
    plt.ylabel("Number of vehicles")
    plt.title("Distribution of listed car prices")
    save_figure(figures_dir / "price_distribution.png")

    ordered = metrics.sort_values("CV_RMSE")
    plt.figure(figsize=(9, 5))
    plt.barh(ordered["Model"], ordered["CV_RMSE"])
    plt.xlabel("Cross-validated RMSE (USD, lower is better)")
    plt.title("Model comparison")
    save_figure(figures_dir / "model_comparison_rmse.png")

    plt.figure(figsize=(7, 6))
    plt.scatter(holdout["Actual_Price"], holdout["Predicted_Price"], alpha=0.55)
    lower = min(holdout["Actual_Price"].min(), holdout["Predicted_Price"].min())
    upper = max(holdout["Actual_Price"].max(), holdout["Predicted_Price"].max())
    plt.plot([lower, upper], [lower, upper], linestyle="--")
    plt.xlabel("Actual price (USD)")
    plt.ylabel("Predicted price (USD)")
    plt.title("Actual vs predicted prices - holdout set")
    save_figure(figures_dir / "actual_vs_predicted.png")

    plt.figure(figsize=(8, 5))
    plt.scatter(holdout["Predicted_Price"], holdout["Residual"], alpha=0.55)
    plt.axhline(0, linestyle="--")
    plt.xlabel("Predicted price (USD)")
    plt.ylabel("Residual: actual - predicted (USD)")
    plt.title("Residual analysis - holdout set")
    save_figure(figures_dir / "residuals.png")

    if not importance.empty:
        top = importance.head(20).sort_values("Importance")
        plt.figure(figsize=(9, 7))
        plt.barh(top["Feature"], top["Importance"])
        plt.xlabel("Feature importance")
        plt.title("Top 20 features in the selected model")
        save_figure(figures_dir / "feature_importance.png")


def main() -> None:
    args = parse_args()
    for directory in (
        args.results_dir,
        args.figures_dir,
        args.models_dir,
        args.predictions_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    raw_train = pd.read_csv(args.train_data)
    raw_evaluate = pd.read_csv(args.evaluate_data)

    invalid_target_rows = int((raw_train[TARGET] <= 0).sum())
    train_data = raw_train.loc[raw_train[TARGET] > 0].reset_index(drop=True)

    target = train_data[TARGET]
    features = prepare_features(train_data.drop(columns=TARGET))
    evaluate_features = prepare_features(raw_evaluate)

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    metric_rows: list[dict[str, float | str]] = []
    fold_rows: list[dict[str, float | int | str]] = []
    fitted_holdout_models: dict[str, Pipeline] = {}

    scoring = {
        "r2": "r2",
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
    }

    for model_name, model in candidate_models(RANDOM_STATE).items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(features)),
                ("model", model),
            ]
        )
        cv_scores = cross_validate(
            pipeline,
            x_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
        )
        pipeline.fit(x_train, y_train)
        holdout_predictions = pipeline.predict(x_test)
        holdout_metrics = calculate_metrics(y_test, holdout_predictions)

        metric_rows.append(
            {
                "Model": model_name,
                "CV_R2": float(cv_scores["test_r2"].mean()),
                "CV_R2_STD": float(cv_scores["test_r2"].std()),
                "CV_MAE": float(-cv_scores["test_mae"].mean()),
                "CV_RMSE": float(-cv_scores["test_rmse"].mean()),
                "Holdout_R2": holdout_metrics["R2"],
                "Holdout_MAE": holdout_metrics["MAE"],
                "Holdout_RMSE": holdout_metrics["RMSE"],
                "Holdout_MAPE": holdout_metrics["MAPE"],
            }
        )
        for fold_index in range(cv.get_n_splits()):
            fold_rows.append(
                {
                    "Model": model_name,
                    "Fold": fold_index + 1,
                    "R2": float(cv_scores["test_r2"][fold_index]),
                    "MAE": float(-cv_scores["test_mae"][fold_index]),
                    "RMSE": float(-cv_scores["test_rmse"][fold_index]),
                }
            )
        fitted_holdout_models[model_name] = pipeline

    metrics = pd.DataFrame(metric_rows).sort_values("CV_RMSE").reset_index(drop=True)
    folds = pd.DataFrame(fold_rows)
    best_model_name = str(metrics.iloc[0]["Model"])
    best_holdout_pipeline = fitted_holdout_models[best_model_name]
    best_holdout_predictions = best_holdout_pipeline.predict(x_test)

    holdout = pd.DataFrame(
        {
            "Row_Index": x_test.index,
            "Actual_Price": y_test.to_numpy(),
            "Predicted_Price": best_holdout_predictions,
        }
    )
    holdout["Residual"] = holdout["Actual_Price"] - holdout["Predicted_Price"]
    holdout["Absolute_Error"] = holdout["Residual"].abs()

    final_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(features)),
            ("model", candidate_models(RANDOM_STATE)[best_model_name]),
        ]
    )
    final_pipeline.fit(features, target)
    evaluation_predictions = final_pipeline.predict(evaluate_features)

    exported_predictions = raw_evaluate.copy()
    exported_predictions[TARGET] = np.maximum(evaluation_predictions, 0).round(2)

    importance = feature_importance_table(final_pipeline)

    metrics.to_csv(args.results_dir / "model_metrics.csv", index=False)
    folds.to_csv(args.results_dir / "cross_validation_scores.csv", index=False)
    holdout.to_csv(args.results_dir / "holdout_predictions.csv", index=False)
    importance.to_csv(args.results_dir / "feature_importance.csv", index=False)
    exported_predictions.to_csv(
        args.predictions_dir / "cars_evaluate_predictions.csv", index=False
    )
    joblib.dump(final_pipeline, args.models_dir / "car_price_pipeline.joblib")

    summary = {
        "training_rows_original": int(len(raw_train)),
        "training_rows_used": int(len(train_data)),
        "invalid_zero_price_rows_removed": invalid_target_rows,
        "evaluation_rows": int(len(raw_evaluate)),
        "selected_model": best_model_name,
        "selected_model_metrics": metrics.iloc[0].to_dict(),
        "reference_year_for_vehicle_age": 2024,
        "random_state": RANDOM_STATE,
    }
    with (args.results_dir / "run_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    create_plots(target, metrics, holdout, importance, args.figures_dir)

    print(metrics.to_string(index=False))
    print(f"\nSelected model: {best_model_name}")
    print(
        "Predictions saved to: "
        f"{args.predictions_dir / 'cars_evaluate_predictions.csv'}"
    )


if __name__ == "__main__":
    main()
