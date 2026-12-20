"""Train, evaluate, and export the steel-energy model and project charts."""

import argparse
import json
import math
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RAW_INPUT_COLUMNS,
    SteelFeatureEngineer,
)

ROOT = Path(__file__).resolve().parent
TARGET = "Usage_kWh"
LEAKAGE_COLUMNS = ["CO2(tCO2)"]
RANDOM_STATE = 42


def make_preprocessor():
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def make_pipeline(estimator):
    return Pipeline(
        [
            ("features", SteelFeatureEngineer()),
            ("preprocessor", make_preprocessor()),
            ("regressor", estimator),
        ]
    )


def baseline_estimators():
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=150,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def _metrics(model, X_test, y_test):
    start = time.perf_counter()
    predictions = model.predict(X_test)
    elapsed_ms = (time.perf_counter() - start) * 1000
    return {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(math.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
        "inference_ms_per_row": float(elapsed_ms / len(X_test)),
    }


def _fit_pca_model(estimator, n_components, X_train, y_train):
    model = Pipeline(
        [
            ("features", SteelFeatureEngineer()),
            ("preprocessor", make_preprocessor()),
            ("pca_scaler", StandardScaler()),
            ("pca", PCA(n_components=n_components, random_state=RANDOM_STATE)),
            ("regressor", clone(estimator)),
        ]
    )
    model.fit(X_train, y_train)
    return model


def _write_charts(raw, engineered_train, full_pca, pca_feature_names, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    ink, teal, amber = "#183447", "#087e8b", "#d27a31"

    hourly = raw.assign(hour=pd.to_datetime(raw["date"], dayfirst=True).dt.hour)
    hourly = hourly.groupby("hour", as_index=False)[TARGET].mean()
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.plot(hourly["hour"], hourly[TARGET], color=teal, linewidth=2.8)
    ax.fill_between(hourly["hour"], hourly[TARGET], color=teal, alpha=0.11)
    ax.set(title="Average energy use through the day", xlabel="Hour of day", ylabel="Mean Usage_kWh")
    ax.set_xticks(range(0, 24, 2))
    fig.tight_layout()
    fig.savefig(output_dir / "energy_by_hour.png", dpi=170, facecolor="white")
    plt.close(fig)

    load_order = ["Light_Load", "Medium_Load", "Maximum_Load"]
    by_load = raw.groupby("Load_Type", as_index=False)[TARGET].mean()
    by_load["Load_Type"] = pd.Categorical(by_load["Load_Type"], load_order, ordered=True)
    by_load = by_load.sort_values("Load_Type")
    fig, ax = plt.subplots(figsize=(8, 4.4))
    bars = ax.bar(
        by_load["Load_Type"].astype(str),
        by_load[TARGET],
        color=[teal, "#5297a0", amber],
        width=0.58,
    )
    ax.bar_label(bars, fmt="%.1f", padding=5, color=ink, fontsize=9)
    ax.set(title="Average energy use by load type", xlabel="", ylabel="Mean Usage_kWh")
    ax.margins(y=0.18)
    fig.tight_layout()
    fig.savefig(output_dir / "energy_by_load_type.png", dpi=170, facecolor="white")
    plt.close(fig)

    numeric_for_corr = engineered_train.copy()
    numeric_for_corr[TARGET] = raw[TARGET].to_numpy()
    correlation = numeric_for_corr.select_dtypes(include="number").corr()
    fig, ax = plt.subplots(figsize=(10.5, 7.4))
    sns.heatmap(
        correlation,
        cmap="vlag",
        center=0,
        annot=True,
        fmt=".2f",
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.78, "label": "Pearson correlation"},
        ax=ax,
    )
    ax.set_title("Correlation across numeric model features", color=ink, pad=14)
    fig.tight_layout()
    fig.savefig(output_dir / "correlation_heatmap.png", dpi=170, facecolor="white")
    plt.close(fig)

    ratios = full_pca.explained_variance_ratio_
    components = np.arange(1, len(ratios) + 1)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.bar(components, ratios, color=teal, width=0.78)
    ax.set(title="PCA scree plot", xlabel="Principal component", ylabel="Explained variance ratio")
    ax.set_xticks(components)
    ax.set_xticklabels([f"PC{i}" for i in components], rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(output_dir / "pca_scree.png", dpi=170, facecolor="white")
    plt.close(fig)

    cumulative = np.cumsum(ratios)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(components, cumulative, marker="o", markersize=4, color=teal, linewidth=2.3)
    ax.axhline(0.95, color=amber, linestyle="--", linewidth=1.7, label="95% variance")
    ax.axvline(np.searchsorted(cumulative, 0.95) + 1, color=amber, linestyle=":", linewidth=1.3)
    ax.set(
        title="Cumulative explained variance",
        xlabel="Number of principal components",
        ylabel="Cumulative explained variance",
        ylim=(0, 1.03),
    )
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(output_dir / "pca_cumulative_variance.png", dpi=170, facecolor="white")
    plt.close(fig)

    component_labels = [f"PC{i}" for i in range(1, 4)]
    rows = {}
    for feature in NUMERIC_FEATURES:
        index = list(pca_feature_names).index(f"numeric__{feature}")
        rows[feature] = full_pca.components_[:3, index]
    for feature in CATEGORICAL_FEATURES:
        indexes = [
            index
            for index, name in enumerate(pca_feature_names)
            if name.startswith(f"categorical__{feature}_")
        ]
        rows[feature] = full_pca.components_[:3, indexes].mean(axis=1)
    loadings = pd.DataFrame.from_dict(rows, orient="index", columns=component_labels)

    fig, ax = plt.subplots(figsize=(8.5, 6.6))
    sns.heatmap(
        loadings,
        cmap="vlag",
        center=0,
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        cbar_kws={"label": "Loading (mean for one-hot category levels)"},
        ax=ax,
    )
    ax.set(title="Feature loadings for the first three components", xlabel="", ylabel="Original feature")
    fig.tight_layout()
    fig.savefig(output_dir / "pca_feature_loadings.png", dpi=170, facecolor="white")
    plt.close(fig)


def _render_reports(metrics):
    baseline = metrics["best_baseline"]
    comparison = metrics["model_comparison"]
    baseline_rows = "\n".join(
        f"| {name} | {item['test']['mae']:.3f} | {item['test']['rmse']:.3f} | "
        f"{item['test']['r2']:.4f} | {item['cv_mean_rmse']:.3f} |"
        for name, item in metrics["baselines"].items()
    )
    comparison_rows = "\n".join(
        f"| {name} | {item['rmse']:.3f} | {item['r2']:.4f} | "
        f"{item['feature_count']} | {item['inference_ms_per_row']:.5f} |"
        for name, item in comparison.items()
    )
    three_delta = comparison["PCA (3 components)"]["rmse"] - comparison["Best baseline"]["rmse"]
    ninetyfive_delta = comparison["PCA (95% variance)"]["rmse"] - comparison["Best baseline"]["rmse"]
    removable = (
        "The raw `date`, source `Day_of_week`, source `WeekStatus`, target `Usage_kWh` "
        "from the feature matrix, and target-derived `CO2(tCO2)` are not model inputs. "
        "`NSM` is reconstructed from the timestamp. Calendar fields and power-factor ratio "
        "are derived instead of stored as redundant inputs."
    )
    dimensionality = f"""# Dimensionality Reduction Report

## Method

The source timestamp is converted to hour, month, day of week, weekday/weekend, and seconds since midnight. `Power_Factor_Ratio` is leading power factor divided by lagging power factor; zero denominators are treated as missing and imputed from the training fold. `CO2(tCO2)` is excluded because it is derived from energy consumption and would leak the target. `Day_of_week`, `WeekStatus`, and `Load_Type` use one-hot encoding, not ordinal codes: category labels have no meaningful numeric distance. Unknown categories at inference are safely ignored by the fitted encoder.

The 80/20 split uses `random_state=42`. Imputation, one-hot encoding, scaling, and PCA are fit inside training-fold pipelines only. Five-fold CV is run on the training partition. The PCA scaler and full-component PCA are fit on the training partition, then reused unchanged for the held-out test partition.

## Baseline selection

Best model by five-fold mean RMSE: **{baseline['name']}** (CV RMSE {baseline['cv_mean_rmse']:.3f} kWh). Test MAE {baseline['test']['mae']:.3f} kWh, RMSE {baseline['test']['rmse']:.3f} kWh, and R-squared {baseline['test']['r2']:.4f}.

| Baseline | Test MAE (kWh) | Test RMSE (kWh) | Test R-squared | 5-fold mean RMSE (kWh) |
|---|---:|---:|---:|---:|
{baseline_rows}

## PCA comparison

| Version | Test RMSE (kWh) | Test R-squared | Transformed feature count | Inference ms/row |
|---|---:|---:|---:|---:|
{comparison_rows}

Three-component PCA changes RMSE by {three_delta:+.3f} kWh relative to the selected baseline; 95%-variance PCA changes RMSE by {ninetyfive_delta:+.3f} kWh. Compare both RMSE and R-squared before choosing a compressed representation; the PCA variants reuse the selected estimator and are evaluated on the same held-out split.

## Safe reductions and deployment suitability

{removable}

For a memory-constrained device, PCA can reduce the model's input dimensionality to {metrics['pca']['components_95']} components for at least 95% of training variance (from {metrics['pca']['transformed_feature_count']} encoded features). Whether that tradeoff is worthwhile depends on the measured test error above and the cost of the fitted estimator itself; PCA does not automatically make a large tree ensemble small. The exported `model.joblib` is the best baseline selected by cross-validation, not an unvalidated PCA variant. It includes feature engineering, imputation, category encoding, scaling, and the estimator.

## Interpretation notes

PCA optimizes representation variance, not target predictiveness. The loading heatmap averages the signed one-hot loadings within each original categorical feature so each engineered source feature has one row; individual category-level loadings remain available from the fitted encoder/PCA pipeline.
"""
    (ROOT / "reports" / "dimensionality_reduction_report.md").write_text(
        dimensionality, encoding="utf-8"
    )

    final_report = f"""# Final Report — Steel Energy Consumption

## Executive summary

This project predicts `Usage_kWh` from timestamp-derived operating context, reactive power and power-factor measurements, and load type. The best baseline by 5-fold cross-validation is **{baseline['name']}**. The production artifact is `model.joblib`; it accepts raw form inputs and includes the fitted feature-engineering and preprocessing pipeline.

## Evaluation

The held-out test set is 20% of the data (`random_state=42`). PCA and baseline variants use the same split.

| Model version | RMSE (kWh) | R-squared | Feature count | Inference time (ms/row) |
|---|---:|---:|---:|---:|
{comparison_rows}

### Baseline model selection

Selected using the lowest mean RMSE across five folds on the training set. Full four-model results and test MAE are in `training_metrics.json` and `reports/dimensionality_reduction_report.md`.

## Recommendation

Use the best cross-validated baseline as the production model unless the measured PCA accuracy and device resource budget justify a compressed alternative. Treat predictions as exploratory estimates, not control-system setpoints; validate with plant-specific operating data before operational use.

## Limitations and next work

- The public dataset covers 2018 and may not represent current equipment, process schedules, or sensor calibration.
- The random split does not measure future-time generalization; add a chronological holdout before operational deployment.
- The model does not provide prediction intervals or causal explanations.
- Confirm sensor units, permissible ranges, and category mappings with plant instrumentation owners.

## Deployment

- Live URL: **[Add deployed URL]**
- LinkedIn post: **[Add post URL]**
- Model artifact/version: `model.joblib` — **[Record release identifier]**
- Deployment date and owner: **[Fill in]**
"""
    (ROOT / "reports" / "final_report.md").write_text(final_report, encoding="utf-8")


def run_experiment(dataset_path=None):
    dataset_path = Path(dataset_path) if dataset_path else ROOT / "data" / "steel_industry_energy_consumption.csv"
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}. Download the UCI CSV and pass --dataset PATH."
        )

    raw = pd.read_csv(dataset_path)
    required = set(RAW_INPUT_COLUMNS + [TARGET] + LEAKAGE_COLUMNS)
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}")

    y = pd.to_numeric(raw[TARGET], errors="raise")
    X = raw.loc[:, RAW_INPUT_COLUMNS].copy()
    if TARGET in X.columns or any(column in X.columns for column in LEAKAGE_COLUMNS):
        raise ValueError("Target or target-leaking columns must not enter the model features.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    baselines = {}
    fitted_baselines = {}
    for name, estimator in baseline_estimators().items():
        pipeline = make_pipeline(estimator)
        scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
        )
        pipeline.fit(X_train, y_train)
        baselines[name] = {
            "cv_mean_rmse": float(-scores.mean()),
            "cv_std_rmse": float(scores.std()),
            "test": _metrics(pipeline, X_test, y_test),
        }
        fitted_baselines[name] = pipeline
        print(f"{name}: CV RMSE={-scores.mean():.3f}, test RMSE={baselines[name]['test']['rmse']:.3f}")

    best_name = min(baselines, key=lambda name: baselines[name]["cv_mean_rmse"])
    best_pipeline = fitted_baselines[best_name]

    feature_engineer = SteelFeatureEngineer().fit(X_train)
    engineered_train = feature_engineer.transform(X_train)
    preprocessor = make_preprocessor().fit(engineered_train)
    encoded_train = preprocessor.transform(engineered_train)
    pca_scaler = StandardScaler().fit(encoded_train)
    scaled_train = pca_scaler.transform(encoded_train)
    full_pca = PCA(random_state=RANDOM_STATE).fit(scaled_train)
    cumulative_variance = np.cumsum(full_pca.explained_variance_ratio_)
    components_95 = int(np.searchsorted(cumulative_variance, 0.95) + 1)
    encoded_feature_names = preprocessor.get_feature_names_out()

    pca_3_model = _fit_pca_model(
        fitted_baselines[best_name].named_steps["regressor"], 3, X_train, y_train
    )
    pca_95_model = _fit_pca_model(
        fitted_baselines[best_name].named_steps["regressor"], components_95, X_train, y_train
    )
    model_comparison = {
        "Best baseline": {
            **_metrics(best_pipeline, X_test, y_test),
            "feature_count": int(len(encoded_feature_names)),
        },
        "PCA (3 components)": {
            **_metrics(pca_3_model, X_test, y_test),
            "feature_count": 3,
        },
        "PCA (95% variance)": {
            **_metrics(pca_95_model, X_test, y_test),
            "feature_count": components_95,
        },
    }

    engineered_all = feature_engineer.transform(X)
    metrics = {
        "dataset": {
            "source": "UCI Machine Learning Repository, dataset 851",
            "rows": int(len(raw)),
            "date_start": str(pd.to_datetime(raw["date"], dayfirst=True).min()),
            "date_end": str(pd.to_datetime(raw["date"], dayfirst=True).max()),
        },
        "target": TARGET,
        "best_baseline": {
            "name": best_name,
            "cv_mean_rmse": baselines[best_name]["cv_mean_rmse"],
            "test": baselines[best_name]["test"],
        },
        "baselines": baselines,
        "model_comparison": model_comparison,
        "feature_count": int(len(encoded_feature_names)),
        "pca": {
            "components_95": components_95,
            "explained_variance_ratio": full_pca.explained_variance_ratio_.tolist(),
            "transformed_feature_count": int(len(encoded_feature_names)),
        },
        "feature_encoding": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
            "method": "StandardScaler for numeric features; one-hot encoding for categories",
            "dropped": ["date (raw)", "CO2(tCO2) (target leakage)", "source NSM (derived from date)"],
        },
    }

    charts_dir = ROOT / "static" / "charts"
    _write_charts(raw, engineered_all, full_pca, encoded_feature_names, charts_dir)

    defaults = {
        "Lagging_Current_Reactive.Power_kVarh": float(
            pd.to_numeric(raw["Lagging_Current_Reactive.Power_kVarh"]).median()
        ),
        "Leading_Current_Reactive_Power_kVarh": float(
            pd.to_numeric(raw["Leading_Current_Reactive_Power_kVarh"]).median()
        ),
        "Lagging_Current_Power_Factor": float(
            pd.to_numeric(raw["Lagging_Current_Power_Factor"]).median()
        ),
        "Leading_Current_Power_Factor": float(
            pd.to_numeric(raw["Leading_Current_Power_Factor"]).median()
        ),
        "date": "2018-06-30T12:00",
        "Load_Type": str(raw["Load_Type"].mode().iloc[0]),
    }
    metadata = {
        "load_types": sorted(raw["Load_Type"].dropna().unique().tolist()),
        "form_defaults": defaults,
        "feature_count": int(len(encoded_feature_names)),
        "best_model": best_name,
        "test_rmse": model_comparison["Best baseline"]["rmse"],
        "test_r2": model_comparison["Best baseline"]["r2"],
    }

    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, ROOT / "model.joblib", compress=3)
    joblib.dump(
        {"pca_3_components": pca_3_model, "pca_95_percent_variance": pca_95_model},
        ROOT / "pca_models.joblib",
        compress=3,
    )
    (ROOT / "training_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    (ROOT / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    _render_reports(metrics)
    print(f"\nBest baseline by CV RMSE: {best_name}")
    print(f"Saved model: {ROOT / 'model.joblib'}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", help="Path to the UCI CSV file")
    args = parser.parse_args()
    run_experiment(args.dataset)


if __name__ == "__main__":
    main()
