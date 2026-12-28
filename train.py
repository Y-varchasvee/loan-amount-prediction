"""End-to-end training and evaluation for INT234 Project 25: Loan Amount Prediction.

Run from the project folder:

    python train.py

Steps: load -> inspect -> clean -> EDA plots -> 80/20 split -> 5-fold CV and
GridSearchCV on the training data -> choose model by CV MAE -> evaluate every
model once on the untouched test set -> explanations -> save artifacts.
"""

import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

import charts
import download_data as source
import preprocessing as pp

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
# If a simpler model's CV MAE is within 1% of the best, prefer the simpler model.
SIMPLICITY_TOLERANCE = 0.01
SCORING = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}
# Order of increasing complexity (used for the tie-breaker).
CANDIDATE_MODELS = ["Linear Regression", "Decision Tree", "Random Forest"]
BASELINE = "Mean baseline"

DECISION_TREE_GRID = {
    "model__max_depth": [3, 5, 8, None],
    "model__min_samples_split": [2, 10],
    "model__min_samples_leaf": [2, 5],
}
RANDOM_FOREST_GRID = {
    "model__n_estimators": [50, 100],
    "model__max_depth": [4, 8, None],
    "model__min_samples_leaf": [2, 5],
    "model__max_features": [1.0, "sqrt"],
}

PLOT_FILES = {
    "histogram": "01_loan_amount_histogram.png",
    "outliers": "02_outlier_boxplots.png",
    "income_scatter": "03_total_income_vs_loan_amount.png",
    "education": "04_loan_amount_by_education.png",
    "property_area": "05_loan_amount_by_property_area.png",
    "correlation": "06_correlation_heatmap.png",
    "credit_history": "07_loan_amount_by_credit_history.png",
    "dependents": "08_loan_amount_by_dependents.png",
    "model_comparison": "09_model_comparison_test_error.png",
    "train_vs_cv": "10_train_vs_cv_vs_test_mae.png",
    "actual_vs_predicted": "11_actual_vs_predicted_selected_model.png",
    "residuals": "12_residuals_selected_model.png",
    "importance_forest": "13_feature_importance_random_forest.png",
    "importance_tree": "14_feature_importance_decision_tree.png",
    "linear_coefficients": "15_linear_regression_coefficients.png",
}


def section(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def regression_metrics(y_true, y_pred):
    """MAE, MSE, RMSE, R2 and MAPE (percent, only for non-zero actual values)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse = mean_squared_error(y_true, y_pred)
    nonzero = y_true != 0
    mape = np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": r2_score(y_true, y_pred),
        "mape_pct": float(mape),
        "mape_rows_used": int(nonzero.sum()),
        "mape_rows_excluded_zero_actual": int((~nonzero).sum()),
    }


def make_pipeline(estimator, drop_first_category):
    return Pipeline(
        steps=[
            ("preprocess", pp.build_preprocessor(drop_first_category)),
            ("model", estimator),
        ]
    )


# ---------------------------------------------------------------------------
# Data inspection, cleaning and EDA
# ---------------------------------------------------------------------------
def inspect_raw_data(raw):
    section("1. Raw data inspection")
    print(f"Shape: {raw.shape}")
    print("\nColumn types:\n" + raw.dtypes.to_string())
    print("\nSample rows:\n" + raw.head(5).to_string())
    print("\nNumeric summary:\n" + raw.describe().round(2).to_string())
    for column in ["Dependents", "Education", "Self_Employed", "Credit_History",
                   "Property_Area", "Loan_Amount_Term"]:
        counts = raw[column].value_counts(dropna=False).to_dict()
        print(f"{column}: {counts}")
    missing = pp.missing_values_summary(raw)
    print("\nMissing values (raw):\n" + missing.to_string(index=False))
    return missing


def eda_facts(df):
    """Real descriptive numbers used in the docs and dashboard text."""
    target = df[pp.TARGET]
    q1, q3 = target.quantile([0.25, 0.75])
    facts = {
        "loan_amount": {
            "count": int(target.count()), "mean": round(float(target.mean()), 2),
            "median": float(target.median()), "std": round(float(target.std()), 2),
            "min": float(target.min()), "q1": float(q1), "q3": float(q3),
            "max": float(target.max()), "skewness": round(float(target.skew()), 2),
            "count_above_1_5_iqr": int((target > q3 + 1.5 * (q3 - q1)).sum()),
        },
        "pearson_correlation_with_loan_amount": {
            column: round(float(df[[column, pp.TARGET]].corr().iloc[0, 1]), 3)
            for column in charts.correlation_columns() if column != pp.TARGET
        },
        "group_medians": {},
    }
    for column in ["Education", "Property_Area", "Credit_History", "Dependents", "Self_Employed"]:
        table = charts.group_summary(df, column)
        facts["group_medians"][column] = {
            str(row[column]): {"count": int(row["count"]), "median": float(row["median"]),
                               "mean": float(row["mean"])}
            for _, row in table.iterrows()
        }
    return facts


def create_eda_outputs(df, raw_missing):
    section("3. Exploratory data analysis (descriptive, full usable dataset)")
    pp.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    figures = {
        "histogram": charts.plot_loan_amount_histogram(df),
        "outliers": charts.plot_outlier_boxplots(df),
        "income_scatter": charts.plot_income_vs_loan(df),
        "education": charts.plot_loan_by_category(df, "Education"),
        "property_area": charts.plot_loan_by_category(df, "Property_Area"),
        "correlation": charts.plot_correlation_heatmap(df),
        "credit_history": charts.plot_loan_by_category(df, "Credit_History"),
        "dependents": charts.plot_loan_by_category(df, "Dependents"),
    }
    for key, fig in figures.items():
        charts.save_figure(fig, pp.PLOTS_DIR / PLOT_FILES[key])
    print(f"Saved {len(figures)} EDA plots to {pp.PLOTS_DIR}")

    raw_missing.to_csv(pp.OUTPUTS_DIR / "missing_values_summary.csv", index=False)
    describe = df[charts.correlation_columns()].describe().T.round(3)
    describe.to_csv(pp.OUTPUTS_DIR / "descriptive_statistics.csv")
    outliers = pp.outlier_summary(df, ["LoanAmount", "ApplicantIncome", "CoapplicantIncome", "TotalIncome"])
    outliers.round(2).to_csv(pp.OUTPUTS_DIR / "outlier_summary.csv", index=False)
    print("\nOutlier investigation (1.5 x IQR rule; rows are kept, not deleted):")
    print(outliers.round(1).to_string(index=False))

    facts = eda_facts(df)
    print("\nLoanAmount summary:", facts["loan_amount"])
    print("Correlation with LoanAmount:", facts["pearson_correlation_with_loan_amount"])
    for column, groups in facts["group_medians"].items():
        print(f"Median LoanAmount by {column}:",
              {k: (v["median"], f"n={v['count']}") for k, v in groups.items()})
    return facts


# ---------------------------------------------------------------------------
# Modelling
# ---------------------------------------------------------------------------
def cross_validate_fixed(pipeline, X_train, y_train, cv):
    scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=SCORING,
                            return_train_score=True)
    return {
        "cv_mae_mean": -scores["test_mae"].mean(),
        "cv_mae_std": scores["test_mae"].std(),
        "cv_rmse_mean": -scores["test_rmse"].mean(),
        "cv_r2_mean": scores["test_r2"].mean(),
    }


def grid_search(pipeline, grid, X_train, y_train, cv, name):
    search = GridSearchCV(pipeline, grid, cv=cv, scoring=SCORING, refit="mae",
                          return_train_score=True, n_jobs=-1)
    search.fit(X_train, y_train)
    best = search.best_index_
    results = pd.DataFrame(search.cv_results_)
    keep = ["params", "mean_test_mae", "std_test_mae", "mean_test_rmse", "mean_test_r2",
            "mean_train_mae", "rank_test_mae"]
    table = results[keep].copy()
    for column in ["mean_test_mae", "mean_test_rmse", "mean_train_mae"]:
        table[column] = -table[column]
    table["params"] = table["params"].map(lambda p: json.dumps({k.replace("model__", ""): v for k, v in p.items()}))
    table.sort_values("rank_test_mae").to_csv(
        pp.ARTIFACTS_DIR / f"grid_search_{name.lower().replace(' ', '_')}.csv", index=False)
    cv_summary = {
        "cv_mae_mean": -results.loc[best, "mean_test_mae"],
        "cv_mae_std": results.loc[best, "std_test_mae"],
        "cv_rmse_mean": -results.loc[best, "mean_test_rmse"],
        "cv_r2_mean": results.loc[best, "mean_test_r2"],
    }
    best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    print(f"{name}: {len(results)} combinations x {CV_FOLDS} folds; best params {best_params}; "
          f"CV MAE {cv_summary['cv_mae_mean']:.2f}")
    return search.best_estimator_, cv_summary, best_params


def select_model(cv_table):
    """Lowest mean CV MAE wins; a simpler model within 1% of it is preferred."""
    candidates = cv_table[cv_table["model"].isin(CANDIDATE_MODELS)]
    best_mae = candidates["cv_mae_mean"].min()
    for name in CANDIDATE_MODELS:  # simplest first
        mae = candidates.loc[candidates["model"] == name, "cv_mae_mean"].iloc[0]
        if mae <= best_mae * (1 + SIMPLICITY_TOLERANCE):
            return name
    raise RuntimeError("No candidate model found")


def linear_coefficients(pipeline):
    preprocess = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]
    names = preprocess.get_feature_names_out()
    encoder = preprocess.named_transformers_["categorical"].named_steps["one_hot"]
    references = {
        column: str(categories[drop_index])
        for column, categories, drop_index in zip(pp.CATEGORICAL_FEATURES, encoder.categories_, encoder.drop_idx_)
    }
    # (raw unit, readable display step, multiplier from raw unit to display step)
    unit_notes = {
        "TotalIncome": ("+1 income unit", "+1,000 income units", 1000),
        "CoapplicantIncomeShare": ("+1.0 share (0 -> 100%)", "+0.10 share (10 points)", 0.1),
        "IncomePerDependentUnit": ("+1 income unit per dependency unit", "+1,000 income units per dependency unit", 1000),
        "DependentsNumeric": ("+1 dependent (3+ coded as 3)", "+1 dependent", 1),
        "Loan_Amount_Term": ("+1 month", "+12 months", 12),
    }
    rows = [{"term": "Intercept", "coefficient": float(model.intercept_), "kind": "intercept",
             "reference_category": "", "raw_unit": "", "display_step": "",
             "effect_per_display_step": float(model.intercept_),
             "interpretation": "prediction when all numeric inputs are 0 and categories are at reference"}]
    for name, coefficient in zip(names, model.coef_):
        if name in pp.NUMERIC_FEATURES:
            raw_unit, step, multiplier = unit_notes[name]
            rows.append({"term": name, "coefficient": float(coefficient), "kind": "numeric",
                         "reference_category": "", "raw_unit": raw_unit, "display_step": step,
                         "effect_per_display_step": float(coefficient) * multiplier,
                         "interpretation": f"change in predicted LoanAmount per {step}, other inputs fixed"})
        else:
            column = next(c for c in pp.CATEGORICAL_FEATURES if name.startswith(c + "_"))
            rows.append({"term": name, "coefficient": float(coefficient), "kind": "category",
                         "reference_category": f"{column} = {references[column]}",
                         "raw_unit": "category indicator (0/1)", "display_step": "vs reference",
                         "effect_per_display_step": float(coefficient),
                         "interpretation": f"difference vs reference {column} = {references[column]}"})
    table = pd.DataFrame(rows)
    table.insert(0, "model", "Linear Regression")
    table.insert(1, "method", "OLS coefficient (raw units, unscaled inputs)")
    return table, references


def tree_importance(pipeline, model_name):
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    importances = pipeline.named_steps["model"].feature_importances_
    table = pd.DataFrame({"feature": names, "importance": importances})
    table = table.sort_values("importance", ascending=False).reset_index(drop=True)
    table.insert(0, "model", model_name)
    table.insert(1, "method", "impurity-based importance (mean decrease in squared error)")
    table["rank"] = np.arange(1, len(table) + 1)
    return table


def input_bounds_and_defaults(train_rows):
    """Ranges, categories and defaults taken from the TRAINING rows only."""
    engineered = pp.add_engineered_features(train_rows)
    bounds = {}
    for column in ["ApplicantIncome", "CoapplicantIncome", "TotalIncome"]:
        values = engineered[column].dropna()
        bounds[column] = {"min": float(values.min()), "max": float(values.max()),
                          "median": float(values.median())}
    categories = {
        "Dependents": sorted(train_rows["Dependents"].dropna().astype(str).unique().tolist()),
        "Education": sorted(train_rows["Education"].dropna().unique().tolist()),
        "Self_Employed": sorted(train_rows["Self_Employed"].dropna().unique().tolist()),
        "Credit_History": sorted(pp.credit_history_to_label(train_rows["Credit_History"]).dropna().unique().tolist()),
        "Property_Area": sorted(train_rows["Property_Area"].dropna().unique().tolist()),
    }
    terms = sorted(float(t) for t in train_rows["Loan_Amount_Term"].dropna().unique())
    defaults = {
        "ApplicantIncome": bounds["ApplicantIncome"]["median"],
        "CoapplicantIncome": bounds["CoapplicantIncome"]["median"],
        "Dependents": str(train_rows["Dependents"].mode().iloc[0]),
        "Education": str(train_rows["Education"].mode().iloc[0]),
        "Self_Employed": str(train_rows["Self_Employed"].mode().iloc[0]),
        "Credit_History": str(pp.credit_history_to_label(train_rows["Credit_History"]).mode().iloc[0]),
        "Property_Area": str(train_rows["Property_Area"].mode().iloc[0]),
        "Loan_Amount_Term": float(train_rows["Loan_Amount_Term"].mode().iloc[0]),
    }
    return bounds, categories, terms, defaults


def package_versions():
    names = ["pandas", "numpy", "scikit-learn", "matplotlib", "seaborn", "joblib", "streamlit"]
    versions = {"python": platform.python_version()}
    for name in names:
        try:
            versions[name] = version(name)
        except Exception:
            versions[name] = "not installed"
    return versions


def to_builtin(value):
    """Make numpy values JSON-serialisable."""
    if isinstance(value, dict):
        return {str(k): to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


# ---------------------------------------------------------------------------
# Main workflow
# ---------------------------------------------------------------------------
def main():
    for folder in [pp.ARTIFACTS_DIR, pp.PLOTS_DIR]:
        folder.mkdir(parents=True, exist_ok=True)

    raw = pp.load_raw_data()
    file_sha256 = source.sha256_of(pp.DATA_PATH)
    if file_sha256 != source.EXPECTED_SHA256:
        print("WARNING: dataset checksum differs from the documented source file.")
    raw_missing = inspect_raw_data(raw)

    section("2. Cleaning")
    clean, cleaning_report = pp.clean_data(raw)
    for key, value in cleaning_report.items():
        print(f"{key}: {value}")
    df = pp.add_engineered_features(clean)

    facts = create_eda_outputs(df, raw_missing)

    section("4. Train/test split (80/20, random_state=42)")
    X = pp.prepare_model_input(clean)
    y = clean[pp.TARGET].astype(float)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_rows = clean.loc[X_train.index]
    print(f"Training rows: {len(X_train)}, test rows: {len(X_test)}")
    print(f"Target mean/median/std  train: {y_train.mean():.1f}/{y_train.median():.1f}/{y_train.std():.1f}"
          f"  test: {y_test.mean():.1f}/{y_test.median():.1f}/{y_test.std():.1f}")
    print(f"Model features: {pp.MODEL_FEATURES}")

    train_corr = df.loc[X_train.index, charts.correlation_columns()].corr().round(3)
    train_corr.to_csv(pp.ARTIFACTS_DIR / "train_feature_correlation.csv")
    print("\nTraining-only correlation among candidate numeric model features:")
    print(train_corr.loc[pp.NUMERIC_FEATURES, pp.NUMERIC_FEATURES].to_string())

    section(f"5. Cross-validation and GridSearchCV ({CV_FOLDS}-fold KFold, shuffle, seed 42)")
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fitted, cv_rows, best_params = {}, [], {}

    baseline = make_pipeline(DummyRegressor(strategy="mean"), drop_first_category=False)
    cv_rows.append({"model": BASELINE, **cross_validate_fixed(baseline, X_train, y_train, cv)})
    fitted[BASELINE] = baseline.fit(X_train, y_train)
    best_params[BASELINE] = {}

    linear = make_pipeline(LinearRegression(), drop_first_category=True)
    cv_rows.append({"model": "Linear Regression", **cross_validate_fixed(linear, X_train, y_train, cv)})
    fitted["Linear Regression"] = linear.fit(X_train, y_train)
    best_params["Linear Regression"] = {}
    print(f"Linear Regression: no hyperparameters tuned; CV MAE {cv_rows[-1]['cv_mae_mean']:.2f}")

    tree = make_pipeline(DecisionTreeRegressor(random_state=RANDOM_STATE), drop_first_category=False)
    fitted["Decision Tree"], tree_cv, best_params["Decision Tree"] = grid_search(
        tree, DECISION_TREE_GRID, X_train, y_train, cv, "Decision Tree")
    cv_rows.append({"model": "Decision Tree", **tree_cv})

    forest = make_pipeline(RandomForestRegressor(random_state=RANDOM_STATE), drop_first_category=False)
    fitted["Random Forest"], forest_cv, best_params["Random Forest"] = grid_search(
        forest, RANDOM_FOREST_GRID, X_train, y_train, cv, "Random Forest")
    cv_rows.append({"model": "Random Forest", **forest_cv})

    cv_table = pd.DataFrame(cv_rows)
    selected = select_model(cv_table)
    print(f"\nSelected by training CV MAE (simplicity tie-breaker {SIMPLICITY_TOLERANCE:.0%}): {selected}")

    section("6. Held-out test evaluation (test set used once, after selection)")
    metric_rows, test_predictions = [], {}
    for _, row in cv_table.iterrows():
        name = row["model"]
        pipeline = fitted[name]
        train_pred = pipeline.predict(X_train)
        test_pred = pipeline.predict(X_test)
        test_predictions[name] = test_pred
        train_metrics = regression_metrics(y_train, train_pred)
        test_metrics = regression_metrics(y_test, test_pred)
        metric_rows.append({
            "model": name,
            "tuned_with_gridsearch": name in ["Decision Tree", "Random Forest"],
            "best_params": json.dumps(to_builtin(best_params[name])),
            "cv_mae_mean": row["cv_mae_mean"], "cv_mae_std": row["cv_mae_std"],
            "cv_rmse_mean": row["cv_rmse_mean"], "cv_r2_mean": row["cv_r2_mean"],
            "train_mae": train_metrics["mae"], "train_r2": train_metrics["r2"],
            "test_mae": test_metrics["mae"], "test_mse": test_metrics["mse"],
            "test_rmse": test_metrics["rmse"], "test_r2": test_metrics["r2"],
            "test_mape_pct": test_metrics["mape_pct"],
            "mape_rows_used": test_metrics["mape_rows_used"],
            "negative_test_predictions": int((test_pred < 0).sum()),
            "selected": name == selected,
        })
    metrics = pd.DataFrame(metric_rows)
    metrics.round(6).to_csv(pp.METRICS_PATH, index=False)
    print(metrics.drop(columns=["best_params"]).round(3).to_string(index=False))

    negatives = {name: int((pred < 0).sum()) for name, pred in test_predictions.items()}
    if any(negatives.values()):
        print(f"NOTE: negative predictions on the test set (not clipped): {negatives}")

    section("7. Predictions CSV")
    selected_pred = test_predictions[selected]
    predictions = pd.DataFrame({
        "source_row": clean.loc[X_test.index, "source_row"].to_numpy(),
        "actual_loan_amount": y_test.to_numpy(),
        "predicted_loan_amount": selected_pred,
    })
    predictions["residual"] = predictions["actual_loan_amount"] - predictions["predicted_loan_amount"]
    predictions["absolute_error"] = predictions["residual"].abs()
    predictions["absolute_percentage_error"] = (
        predictions["absolute_error"] / predictions["actual_loan_amount"] * 100)
    predictions["selected_model"] = selected
    for name, pred in test_predictions.items():
        predictions["pred_" + name.lower().replace(" ", "_")] = pred
    predictions.round(4).to_csv(pp.PREDICTIONS_PATH, index=False)
    print(f"Saved {len(predictions)} held-out predictions to {pp.PREDICTIONS_PATH}")

    section("8. Model explanations")
    coefficients, references = linear_coefficients(fitted["Linear Regression"])
    coefficients.round(6).to_csv(pp.COEFFICIENTS_PATH, index=False)
    print("Linear Regression coefficients:\n" + coefficients[["term", "coefficient", "display_step", "effect_per_display_step", "reference_category"]].round(4).to_string(index=False))
    importance = pd.concat([
        tree_importance(fitted["Random Forest"], "Random Forest"),
        tree_importance(fitted["Decision Tree"], "Decision Tree"),
    ], ignore_index=True)
    importance.round(6).to_csv(pp.FEATURE_IMPORTANCE_PATH, index=False)
    print("\nRandom Forest importance:\n" + importance[importance["model"] == "Random Forest"][["feature", "importance"]].round(4).to_string(index=False))
    print("\nDecision Tree importance:\n" + importance[importance["model"] == "Decision Tree"][["feature", "importance"]].round(4).to_string(index=False))

    section("9. Evaluation plots")
    charts.save_figure(charts.plot_model_comparison(metrics), pp.PLOTS_DIR / PLOT_FILES["model_comparison"])
    charts.save_figure(charts.plot_train_vs_cv(metrics), pp.PLOTS_DIR / PLOT_FILES["train_vs_cv"])
    charts.save_figure(charts.plot_actual_vs_predicted(y_test.to_numpy(), selected_pred, selected),
                       pp.PLOTS_DIR / PLOT_FILES["actual_vs_predicted"])
    charts.save_figure(charts.plot_residuals(y_test.to_numpy(), selected_pred, selected),
                       pp.PLOTS_DIR / PLOT_FILES["residuals"])
    for model_name, key in [("Random Forest", "importance_forest"), ("Decision Tree", "importance_tree")]:
        charts.save_figure(charts.plot_feature_importance(importance[importance["model"] == model_name], model_name),
                           pp.PLOTS_DIR / PLOT_FILES[key])
    charts.save_figure(charts.plot_linear_coefficients(coefficients), pp.PLOTS_DIR / PLOT_FILES["linear_coefficients"])
    print(f"Saved evaluation plots to {pp.PLOTS_DIR}")

    section("10. Teaching extra: Simple Linear Regression (TotalIncome only)")
    simple = LinearRegression().fit(X_train[["TotalIncome"]], y_train)
    simple_metrics = regression_metrics(y_test, simple.predict(X_test[["TotalIncome"]]))
    simple_summary = {
        "description": "LoanAmount = intercept + slope * TotalIncome, fitted on training rows only. "
                       "Not part of model selection.",
        "intercept": float(simple.intercept_), "slope": float(simple.coef_[0]),
        "test_mae": simple_metrics["mae"], "test_rmse": simple_metrics["rmse"], "test_r2": simple_metrics["r2"],
    }
    print(simple_summary)

    section("11. Save model and metadata")
    joblib.dump(fitted[selected], pp.MODEL_PATH)
    reloaded = joblib.load(pp.MODEL_PATH)
    same = np.allclose(reloaded.predict(X_test), selected_pred)
    print(f"Saved {pp.MODEL_PATH.name}; reloaded predictions identical: {same}")

    bounds, categories, terms, defaults = input_bounds_and_defaults(train_rows)
    selected_row = metrics[metrics["model"] == selected].iloc[0]
    metadata = {
        "project": "INT234 Project 25 - Loan Amount Prediction (regression)",
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": {
            "title": source.DATASET_TITLE,
            "publisher": "Analytics Vidhya (DataHack practice problem)",
            "source_url": source.SOURCE_URL,
            "problem_page_url": source.PROBLEM_PAGE_URL,
            "verified_mirror_url": source.MIRROR_URL,
            "original_filename": source.ORIGINAL_FILENAME,
            "local_file": "data/loan_data.csv",
            "sha256": file_sha256,
            "license": "Not stated by the publisher (unclear); file kept local and not redistributed.",
            "raw_rows": cleaning_report["raw_rows"],
            "raw_columns": cleaning_report["raw_columns"],
            "column_names": raw.columns.tolist(),
        },
        "target": {
            "column": pp.TARGET,
            "definition": "Loan amount recorded in the historical application data.",
            "units": "Dataset units; data dictionary says 'Loan amount in thousands'. Currency not stated.",
            "income_units": "ApplicantIncome / CoapplicantIncome: units and period not stated in the source.",
        },
        "cleaning": cleaning_report,
        "excluded_columns": pp.EXCLUDED_COLUMNS,
        "raw_input_columns": pp.RAW_INPUT_COLUMNS,
        "engineered_features": {
            "TotalIncome": "ApplicantIncome + CoapplicantIncome",
            "CoapplicantIncomeShare": "CoapplicantIncome / TotalIncome (missing if TotalIncome <= 0 or unknown)",
            "IncomePerDependentUnit": "TotalIncome / (DependentsNumeric + 1); '3+' dependents coded as 3",
        },
        "model_features": {"numeric": pp.NUMERIC_FEATURES, "categorical": pp.CATEGORICAL_FEATURES},
        "categories_in_training": categories,
        "loan_terms_in_training_months": terms,
        "input_bounds_training": bounds,
        "input_defaults_training": defaults,
        "linear_regression_reference_categories": references,
        "split": {"method": "train_test_split (random, no grouping needed: no repeated Loan_IDs)",
                  "test_size": TEST_SIZE, "random_state": RANDOM_STATE,
                  "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
                  "train_target_summary": {"mean": float(y_train.mean()), "median": float(y_train.median()),
                                           "std": float(y_train.std()), "max": float(y_train.max())},
                  "test_target_summary": {"mean": float(y_test.mean()), "median": float(y_test.median()),
                                          "std": float(y_test.std()), "max": float(y_test.max())}},
        "cross_validation": {"strategy": f"KFold(n_splits={CV_FOLDS}, shuffle=True, random_state={RANDOM_STATE})",
                             "scoring": SCORING, "refit_and_selection_metric": "mean CV MAE (lower is better)",
                             "simplicity_tie_breaker": f"prefer simpler model within {SIMPLICITY_TOLERANCE:.0%} of best CV MAE",
                             "complexity_order": CANDIDATE_MODELS},
        "grids": {"Decision Tree": {k.replace("model__", ""): v for k, v in DECISION_TREE_GRID.items()},
                  "Random Forest": {k.replace("model__", ""): v for k, v in RANDOM_FOREST_GRID.items()}},
        "best_params": best_params,
        "selected_model": selected,
        "selected_model_test_metrics": {k: float(selected_row[k]) for k in
                                        ["test_mae", "test_mse", "test_rmse", "test_r2", "test_mape_pct"]},
        "selected_model_cv_mae": float(selected_row["cv_mae_mean"]),
        "negative_test_predictions": negatives,
        "eda_facts": facts,
        "teaching_experiments": {"simple_linear_regression": simple_summary},
        "plots": PLOT_FILES,
        "package_versions": package_versions(),
        "reloaded_model_predictions_identical": bool(same),
    }
    pp.METADATA_PATH.write_text(json.dumps(to_builtin(metadata), indent=2))
    print(f"Saved {pp.METADATA_PATH.name}")
    section("Done")


if __name__ == "__main__":
    main()
