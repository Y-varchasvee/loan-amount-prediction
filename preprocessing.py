"""Shared data loading, cleaning, feature engineering and input preparation.

Both train.py and app.py import from this file, so the training data and a
new dashboard input always go through exactly the same deterministic steps.
Anything that is *learned* from data (imputation values, one-hot categories)
is not done here: it lives inside the scikit-learn Pipeline built by
build_preprocessor() and is fitted on the training split only.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ---------------------------------------------------------------------------
# Paths (relative to this file, so the project works on any computer)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "loan_data.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"

MODEL_PATH = ARTIFACTS_DIR / "loan_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "model_metrics.csv"
PREDICTIONS_PATH = ARTIFACTS_DIR / "predictions.csv"
FEATURE_IMPORTANCE_PATH = ARTIFACTS_DIR / "feature_importance.csv"
COEFFICIENTS_PATH = ARTIFACTS_DIR / "linear_coefficients.csv"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"

# ---------------------------------------------------------------------------
# Column definitions (verified against the real CSV header)
# ---------------------------------------------------------------------------
TARGET = "LoanAmount"
ID_COLUMN = "Loan_ID"
TARGET_LABEL = "LoanAmount (dataset units, documented as 'in thousands')"

# Raw fields the user types into the dashboard form.
RAW_INPUT_COLUMNS = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "Dependents",
    "Education",
    "Self_Employed",
    "Credit_History",
    "Property_Area",
    "Loan_Amount_Term",
]

# Columns present in the CSV that are deliberately NOT used as model inputs.
EXCLUDED_COLUMNS = {
    "Loan_ID": "Unique identifier; carries no information about the amount.",
    "Loan_Status": "Approval outcome decided after the application (target leakage).",
    "Gender": "Sensitive personal attribute; excluded by design for fairness.",
    "Married": "Sensitive personal attribute; excluded by design for fairness.",
}

# Final columns given to the scikit-learn pipeline.
NUMERIC_FEATURES = [
    "TotalIncome",
    "CoapplicantIncomeShare",
    "IncomePerDependentUnit",
    "DependentsNumeric",
    "Loan_Amount_Term",
]
CATEGORICAL_FEATURES = ["Education", "Self_Employed", "Credit_History", "Property_Area"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
ENGINEERED_FEATURES = ["TotalIncome", "CoapplicantIncomeShare", "IncomePerDependentUnit"]

NUMERIC_SOURCE_COLUMNS = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
]

CREDIT_HISTORY_LABELS = {
    "1": "1 = credit history meets guidelines",
    "0": "0 = credit history does not meet guidelines",
}


# ---------------------------------------------------------------------------
# Loading and cleaning
# ---------------------------------------------------------------------------
def load_raw_data(path=DATA_PATH):
    """Read the original CSV without changing it on disk."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python download_data.py` first."
        )
    return pd.read_csv(path)


def clean_data(raw_df):
    """Return (clean_df, report).

    Steps: keep a reference to the source row, coerce numeric columns,
    drop exact duplicate rows, then drop rows whose target is missing or
    not positive. The target is never imputed. Outliers are NOT removed.
    """
    df = raw_df.copy()
    report = {"raw_rows": int(len(df)), "raw_columns": int(df.shape[1])}

    # 1-based row number in the source CSV (row 1 = first data row).
    df.insert(0, "source_row", np.arange(1, len(df) + 1))

    # Trim stray spaces in text columns.
    for column in df.columns:
        if df[column].dtype == object or pd.api.types.is_string_dtype(df[column]):
            df[column] = df[column].str.strip()

    # Safely convert numeric columns; count values that could not be parsed.
    coerced = {}
    for column in NUMERIC_SOURCE_COLUMNS:
        before_missing = df[column].isna().sum()
        df[column] = pd.to_numeric(df[column], errors="coerce")
        coerced[column] = int(df[column].isna().sum() - before_missing)
    report["values_coerced_to_missing"] = coerced

    # Exact duplicates (ignoring our helper source_row column) and repeated IDs.
    data_columns = [c for c in df.columns if c != "source_row"]
    exact_duplicates = df.duplicated(subset=data_columns)
    report["exact_duplicate_rows_removed"] = int(exact_duplicates.sum())
    report["repeated_loan_ids"] = int(df[ID_COLUMN].duplicated().sum())
    df = df.loc[~exact_duplicates]

    missing_target = df[TARGET].isna()
    report["rows_removed_missing_target"] = int(missing_target.sum())
    df = df.loc[~missing_target]

    nonpositive_target = df[TARGET] <= 0
    report["rows_removed_nonpositive_target"] = int(nonpositive_target.sum())
    df = df.loc[~nonpositive_target]

    df = df.reset_index(drop=True)
    report["usable_rows"] = int(len(df))
    return df, report


def missing_values_summary(df):
    """Table of missing counts and percentages per column."""
    summary = pd.DataFrame(
        {
            "missing_count": df.isna().sum(),
            "missing_percent": (df.isna().mean() * 100).round(2),
        }
    )
    summary.index.name = "column"
    return summary.reset_index()


def outlier_summary(df, columns):
    """Count values outside the usual 1.5 x IQR whiskers (investigation only)."""
    rows = []
    for column in columns:
        values = df[column].dropna()
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        rows.append(
            {
                "column": column,
                "q1": q1,
                "median": values.median(),
                "q3": q3,
                "upper_whisker_limit": upper,
                "count_above_upper": int((values > upper).sum()),
                "count_below_lower": int((values < lower).sum()),
                "max": values.max(),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Deterministic feature engineering (shared by training and the dashboard)
# ---------------------------------------------------------------------------
def dependents_to_number(series):
    """Map '0','1','2','3+' to numbers. '3+' becomes 3 (a lower bound)."""
    text = series.astype("object").where(series.notna(), np.nan)
    text = text.map(lambda v: v.strip() if isinstance(v, str) else v)
    text = text.replace("3+", "3")
    return pd.to_numeric(text, errors="coerce")


def credit_history_to_label(series):
    """Turn the 1.0 / 0.0 flag into the category labels '1' / '0'; keep missing."""
    numeric = pd.to_numeric(series, errors="coerce")
    labels = numeric.map({1.0: "1", 0.0: "0"})
    return labels.astype("object").where(labels.notna(), np.nan)


def add_engineered_features(df):
    """Add DependentsNumeric and the three engineered income features.

    Missing inputs stay missing (NaN) so that the training-only imputer can
    handle them later. Unknown income is never treated as zero.
    """
    out = df.copy()
    applicant = pd.to_numeric(out["ApplicantIncome"], errors="coerce")
    coapplicant = pd.to_numeric(out["CoapplicantIncome"], errors="coerce")

    out["DependentsNumeric"] = dependents_to_number(out["Dependents"])

    # 1) Combined recorded income of the applicant and co-applicant.
    out["TotalIncome"] = applicant + coapplicant  # NaN if either part is NaN

    # 2) Share of combined income contributed by the co-applicant (0 to 1).
    safe_total = out["TotalIncome"].where(out["TotalIncome"] > 0)
    out["CoapplicantIncomeShare"] = coapplicant / safe_total

    # 3) Income per dependency unit: applicant household "units" = dependents + 1.
    out["IncomePerDependentUnit"] = out["TotalIncome"] / (out["DependentsNumeric"] + 1)
    return out


def prepare_model_input(df):
    """Return exactly the MODEL_FEATURES columns with consistent dtypes.

    Used on the full training table in train.py and on the one-row form
    input in app.py.
    """
    out = add_engineered_features(df)
    out["Credit_History"] = credit_history_to_label(out["Credit_History"])
    out["Loan_Amount_Term"] = pd.to_numeric(out["Loan_Amount_Term"], errors="coerce")

    X = pd.DataFrame(index=out.index)
    for column in NUMERIC_FEATURES:
        X[column] = pd.to_numeric(out[column], errors="coerce").astype(float)
    for column in CATEGORICAL_FEATURES:
        values = out[column].astype("object")
        X[column] = values.where(values.notna(), np.nan)
    return X


# ---------------------------------------------------------------------------
# Learned preprocessing (fitted inside the Pipeline on training data only)
# ---------------------------------------------------------------------------
def build_preprocessor(drop_first_category):
    """ColumnTransformer: median imputation for numbers, mode + one-hot for categories.

    drop_first_category=True is used for Linear Regression so that one
    reference category per variable is dropped (avoids the dummy-variable
    trap with an intercept). Tree models keep every category column.
    No scaling: OLS predictions and tree splits do not need it.
    """
    numeric_steps = Pipeline(steps=[("impute_median", SimpleImputer(strategy="median"))])
    categorical_steps = Pipeline(
        steps=[
            ("impute_most_frequent", SimpleImputer(strategy="most_frequent")),
            (
                "one_hot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    drop="first" if drop_first_category else None,
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_steps, NUMERIC_FEATURES),
            ("categorical", categorical_steps, CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )


# ---------------------------------------------------------------------------
# Dashboard input helpers
# ---------------------------------------------------------------------------
def make_input_frame(values):
    """Turn a dict of form values into a one-row DataFrame of raw inputs."""
    return pd.DataFrame([{column: values.get(column) for column in RAW_INPUT_COLUMNS}])


def validate_applicant_input(values, allowed_categories, allowed_terms):
    """Return a list of human-readable problems; an empty list means valid."""
    problems = []
    incomes = {}
    for column in ["ApplicantIncome", "CoapplicantIncome"]:
        raw = values.get(column)
        try:
            number = float(raw)
        except (TypeError, ValueError):
            problems.append(f"{column} must be a number.")
            continue
        if not np.isfinite(number):
            problems.append(f"{column} must be a finite number.")
        elif number < 0:
            problems.append(f"{column} cannot be negative.")
        else:
            incomes[column] = number

    if len(incomes) == 2 and incomes["ApplicantIncome"] + incomes["CoapplicantIncome"] <= 0:
        problems.append("Total income (applicant + co-applicant) must be greater than zero.")

    for column, allowed in allowed_categories.items():
        value = values.get(column)
        if value is None or str(value) not in allowed:
            problems.append(f"{column} must be one of: {', '.join(allowed)}.")

    term = values.get("Loan_Amount_Term")
    try:
        term_value = float(term)
        if term_value not in allowed_terms:
            problems.append("Loan_Amount_Term must be one of the loan terms observed in training.")
    except (TypeError, ValueError):
        problems.append("Loan_Amount_Term must be a number of months.")
    return problems


def out_of_range_warnings(values, bounds):
    """Warn when a numeric input lies outside the observed training range."""
    warnings = []
    applicant = float(values["ApplicantIncome"])
    coapplicant = float(values["CoapplicantIncome"])
    checks = {
        "ApplicantIncome": applicant,
        "CoapplicantIncome": coapplicant,
        "TotalIncome": applicant + coapplicant,
    }
    for column, value in checks.items():
        low, high = bounds[column]["min"], bounds[column]["max"]
        if value < low or value > high:
            warnings.append(
                f"{column} = {value:,.0f} is outside the training range "
                f"[{low:,.0f}, {high:,.0f}]; the prediction is an extrapolation and less reliable."
            )
    return warnings
