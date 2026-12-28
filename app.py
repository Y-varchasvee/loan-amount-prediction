"""Streamlit dashboard for INT234 Project 25: Loan Amount Prediction.

Run from the project folder (after `python train.py`):

    python -m streamlit run app.py

Four sections, chosen in the sidebar: Overview, Data Analysis, Model Comparison
and Loan Prediction. The app never retrains. It reads the real dataset, the
artifacts written by train.py and the saved pipeline (artifacts/loan_model.joblib).
"""

import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import charts
import preprocessing as pp

st.set_page_config(page_title="Loan Amount Prediction", layout="wide")

REQUIRED_ARTIFACTS = [
    pp.MODEL_PATH, pp.METRICS_PATH, pp.PREDICTIONS_PATH,
    pp.FEATURE_IMPORTANCE_PATH, pp.COEFFICIENTS_PATH, pp.METADATA_PATH,
]
UNITS_NOTE = "Amounts are in dataset units (documented as 'in thousands'; currency not stated)."
DISCLAIMER = ("Educational model of historical data. Not a loan approval, eligibility "
              "or financial-advice tool.")


# ---------------------------------------------------------------------------
# Cached loaders (the file modification time is part of the cache key, so a
# new training run is picked up automatically)
# ---------------------------------------------------------------------------
def _mtime(path):
    try:
        return path.stat().st_mtime
    except OSError:  # missing or unreadable file
        return 0.0


def file_available(path):
    """True if the file exists; an operating-system read/permission error counts as unavailable."""
    try:
        return path.exists()
    except OSError:
        return False


@st.cache_data
def load_json(path_text, _mtime_key):
    with open(path_text) as handle:
        return json.load(handle)


@st.cache_data
def load_csv(path_text, _mtime_key):
    return pd.read_csv(path_text)


@st.cache_data
def load_dataset(_mtime_key):
    raw = pp.load_raw_data()
    clean, report = pp.clean_data(raw)
    return raw, pp.add_engineered_features(clean), report


@st.cache_resource
def load_model(_mtime_key):
    # Only the trusted, locally generated artifact is ever loaded.
    return joblib.load(pp.MODEL_PATH)


def metadata():
    return load_json(str(pp.METADATA_PATH), _mtime(pp.METADATA_PATH))


def artifact_csv(path):
    return load_csv(str(path), _mtime(path))


def usable_data():
    return load_dataset(_mtime(pp.DATA_PATH))


def artifacts_ready():
    missing = [p.relative_to(pp.PROJECT_ROOT).as_posix() for p in REQUIRED_ARTIFACTS if not file_available(p)]
    if missing:
        st.error("Model artifacts are missing or unreadable: " + ", ".join(missing) +
                 ".\n\nCreate them from the project folder with:\n\n"
                 "```\npython download_data.py\npython train.py\n```\n\n"
                 "If the files exist, check that Python may read this folder, then reload the page.")
        return False
    return True


def dataset_ready():
    if not file_available(pp.DATA_PATH):
        st.error("The dataset file data/loan_data.csv is missing or unreadable. Download and verify it with "
                 "`python download_data.py` (see data/README.md), or use the button below.")
        if st.button("Download the dataset from the original source (SHA-256 verified)"):
            import download_data

            if download_data.main() == 0:
                st.rerun()
            st.error("Download failed. Follow the manual steps in data/README.md.")
        return False
    return True


def selected_and_baseline(metrics):
    selected = metrics[metrics["selected"]].iloc[0]
    baseline = metrics[metrics["model"] == "Mean baseline"].iloc[0]
    return selected, baseline


def show_chart(fig):
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def chart_grid(left_chart, right_chart, left_note=None, right_note=None):
    """Two charts side by side, each with an optional one-sentence note."""
    left, right = st.columns(2, gap="medium")
    with left:
        show_chart(left_chart)
        if left_note:
            st.caption(left_note)
    with right:
        show_chart(right_chart)
        if right_note:
            st.caption(right_note)


def category_note(df, column, extra=""):
    table = charts.group_summary(df, column)
    parts = [f"{charts.display_label(column, row[column])} {row['median']:.0f}" for _, row in table.iterrows()]
    return f"Median loan amount: {', '.join(parts)}.{extra}"


# ---------------------------------------------------------------------------
# 1. Overview
# ---------------------------------------------------------------------------
def overview_page():
    st.title("Loan Amount Prediction")
    st.markdown("A regression model that estimates the **recorded loan amount** of an application "
                "from income and applicant details.")
    if not (artifacts_ready() and dataset_ready()):
        return
    meta = metadata()
    metrics = artifact_csv(pp.METRICS_PATH)
    _, df, _ = usable_data()
    selected, baseline = selected_and_baseline(metrics)
    loan = meta["eda_facts"]["loan_amount"]
    cleaning = meta["cleaning"]
    test_rows = meta["split"]["test_rows"]

    k1, k2, k3, k4 = st.columns([1, 1, 1.35, 1])  # wider card for the model name
    k1.metric("Usable applicants", f"{cleaning['usable_rows']}", border=True,
              help=f"{cleaning['raw_rows']} applications in the file; {cleaning['rows_removed_missing_target']} "
                   "without a recorded loan amount were removed.")
    k2.metric("Average loan amount", f"{loan['mean']:.1f}", border=True,
              help=f"Mean recorded LoanAmount (median {loan['median']:.0f}). {UNITS_NOTE}")
    k3.metric("Selected model", selected["model"], border=True,
              help="Lowest average error (MAE) in 5-fold cross-validation on the training data.")
    k4.metric("Held-out R²", f"{selected['test_r2']:.3f}", border=True,
              help=f"Share of loan-amount variance explained on {test_rows} unseen test applications "
                   "(0 = no better than the average, 1 = perfect). R² is not accuracy.")
    st.caption(f"Data: Analytics Vidhya Loan Prediction · amounts in dataset units ('in thousands', no currency "
               f"stated) · R² measured on {test_rows} unseen test applications.")

    chart_grid(charts.plot_loan_amount_histogram(df), charts.plot_income_vs_loan(df, "ApplicantIncome"))
    chart_grid(charts.plot_loan_by_category(df, "Property_Area"), charts.plot_test_mae_by_model(metrics))

    r = meta["eda_facts"]["pearson_correlation_with_loan_amount"]["ApplicantIncome"]
    areas = meta["eda_facts"]["group_medians"]["Property_Area"]
    area_text = ", ".join(f"{name} {values['median']:.0f}" for name, values in areas.items())
    st.markdown(
        f"**Findings:** loan amounts are right-skewed (median {loan['median']:.0f}, mean {loan['mean']:.1f}) and "
        f"rise with applicant income (r = {r:.2f}); median amounts differ only slightly by area ({area_text}). "
        f"The {selected['model']} cuts the test MAE from {baseline['test_mae']:.1f} (always predicting the "
        f"average) to {selected['test_mae']:.1f}, but explains only {selected['test_r2']:.0%} of test-set "
        "variance, so individual estimates remain uncertain."
    )


# ---------------------------------------------------------------------------
# 2. Data Analysis
# ---------------------------------------------------------------------------
def data_analysis_page():
    st.title("Data Analysis")
    if not dataset_ready():
        return
    raw, df, report = usable_data()
    raw_missing = pp.missing_values_summary(raw)
    missing = raw_missing[raw_missing["missing_count"] > 0].sort_values("missing_count", ascending=False)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Raw applications", report["raw_rows"], border=True)
    k2.metric("Usable applications", report["usable_rows"], border=True,
              help=f"{report['rows_removed_missing_target']} rows without LoanAmount removed (target never imputed).")
    k3.metric("Columns with gaps", f"{len(missing)} of {report['raw_columns']}", border=True)
    k4.metric("Exact duplicate rows", report["exact_duplicate_rows_removed"], border=True)

    areas = sorted(df["Property_Area"].unique())
    chosen = st.pills("Property area", areas, selection_mode="multi", default=areas, key="area_filter")
    view = df[df["Property_Area"].isin(chosen or [])]
    st.caption(f"Showing {len(view)} of {len(df)} applications. "
               "The filter changes these charts only, never the model or its metrics.")
    if view.empty:
        st.warning("No rows match the filter. Select at least one property area.")
        return
    if len(view) < 20:
        st.warning("Very small sample: patterns in this view may not be reliable.")

    target = view[pp.TARGET]
    q1, q3 = target.quantile([0.25, 0.75])
    over_loan = int((target > q3 + 1.5 * (q3 - q1)).sum())
    income = view["TotalIncome"]
    i1, i3 = income.quantile([0.25, 0.75])
    over_income = int((income > i3 + 1.5 * (i3 - i1)).sum())
    chart_grid(
        charts.plot_loan_amount_histogram(view), charts.plot_outlier_boxplots(view),
        f"Right-skewed: median {target.median():.0f} is below the mean {target.mean():.1f}; "
        f"half of the loans lie between {q1:.0f} and {q3:.0f}.",
        f"{over_loan} loan amounts and {over_income} incomes lie above the whisker; they are kept "
        "because large values are plausible, not errors.",
    )

    chart_grid(
        charts.plot_income_vs_loan(view), charts.plot_loan_by_category(view, "Property_Area"),
        "Higher combined income goes with larger loans, but the spread widens at high incomes.",
        category_note(view, "Property_Area"),
    )
    chart_grid(
        charts.plot_loan_by_category(view, "Education"), charts.plot_loan_by_category(view, "Credit_History"),
        category_note(view, "Education"),
        category_note(view, "Credit_History", " The flag barely relates to loan size; in this data it is "
                      "mainly linked to approval, which is not modelled."),
    )

    left, right = st.columns(2, gap="medium")
    with left:
        if len(view) >= 3:
            corr = view[charts.correlation_columns()].corr()[pp.TARGET].drop(pp.TARGET)
            top = corr.abs().idxmax()
            show_chart(charts.plot_correlation_heatmap(view))
            st.caption(f"{top} has the strongest correlation with LoanAmount (r = {corr[top]:.2f}); "
                       "correlation does not prove causation.")
    with right:
        st.markdown("**Missing values in the raw file**")
        st.dataframe(missing, hide_index=True, width="stretch", column_config={
            "column": "Column",
            "missing_count": st.column_config.NumberColumn("Missing rows"),
            "missing_percent": st.column_config.NumberColumn(f"% of {report['raw_rows']}", format="%.1f%%"),
        })
        st.caption(f"The other {report['raw_columns'] - len(missing)} columns are complete. Missing LoanAmount: "
                   "row removed. Missing inputs: filled inside the model pipeline with the training median "
                   "(numbers) or most frequent value (categories).")

    with st.expander("Dataset preview"):
        columns = ["ApplicantIncome", "CoapplicantIncome", "Dependents", "Education", "Self_Employed",
                   "Credit_History", "Property_Area", "Loan_Amount_Term", pp.TARGET]
        st.dataframe(view[columns].head(50), hide_index=True)
        st.dataframe(view[charts.correlation_columns()].describe().T.round(2))
    with st.expander("Engineered features"):
        st.dataframe(pd.DataFrame([
            ("TotalIncome", "ApplicantIncome + CoapplicantIncome", "Combined recorded income"),
            ("CoapplicantIncomeShare", "CoapplicantIncome / TotalIncome", "Share of income from the co-applicant"),
            ("IncomePerDependentUnit", "TotalIncome / (Dependents + 1)", "Income per dependency unit ('3+' = 3)"),
        ], columns=["Feature", "Formula", "Meaning"]), hide_index=True, width="stretch")
    with st.expander("Source, units and limitations"):
        st.markdown(
            "- **Source:** Analytics Vidhya 'Loan Prediction III' training file, downloaded from the publisher "
            "and verified by SHA-256. Licence not stated, so the CSV is kept local (see data/README.md).\n"
            "- **Units:** LoanAmount is documented 'in thousands' with no currency; income units and period are "
            "not documented; Loan_Amount_Term is in months.\n"
            "- **Meaning:** Credit_History is only a 'meets guidelines' flag; Self_Employed is only an "
            "employment category.\n"
            "- **Not used as inputs:** Loan_ID (identifier), Loan_Status (approval decision, leakage), "
            "Gender and Married (sensitive attributes).\n"
            "- **Limitations:** 592 usable rows; no property value, debt or credit score; unknown whether "
            "LoanAmount is the requested or the sanctioned amount."
        )


# ---------------------------------------------------------------------------
# 3. Model Comparison
# ---------------------------------------------------------------------------
def metrics_table(metrics):
    table = pd.DataFrame({
        "Model": [f"{m} (selected)" if s else m for m, s in zip(metrics["model"], metrics["selected"])],
        "MAE": metrics["test_mae"],
        "MSE": metrics["test_mse"],
        "RMSE": metrics["test_rmse"],
        "R²": metrics["test_r2"],
        "MAPE (%)": metrics["test_mape_pct"],
        "CV MAE (training)": metrics["cv_mae_mean"],
    })
    highlight = ["background-color: #dbeafe" if s else "" for s in metrics["selected"]]
    return (table.style
            .format({"MAE": "{:.2f}", "MSE": "{:.1f}", "RMSE": "{:.2f}", "R²": "{:.3f}",
                     "MAPE (%)": "{:.2f}", "CV MAE (training)": "{:.2f}"})
            .apply(lambda column: highlight, axis=0))


def model_comparison_page():
    st.title("Model Comparison")
    if not artifacts_ready():
        return
    meta = metadata()
    metrics = artifact_csv(pp.METRICS_PATH)
    predictions = artifact_csv(pp.PREDICTIONS_PATH)
    importance = artifact_csv(pp.FEATURE_IMPORTANCE_PATH)
    coefficients = artifact_csv(pp.COEFFICIENTS_PATH)
    selected, baseline = selected_and_baseline(metrics)
    name = selected["model"]

    k1, k2, k3, k4, k5 = st.columns([1.7, 1, 1, 1, 1])  # wider card for the model name
    k1.metric("Selected model", name, border=True)
    k2.metric("Test MAE", f"{selected['test_mae']:.2f}", border=True, delta_color="inverse",
              delta=f"{selected['test_mae'] - baseline['test_mae']:.2f}")
    k3.metric("Test RMSE", f"{selected['test_rmse']:.2f}", border=True, delta_color="inverse",
              delta=f"{selected['test_rmse'] - baseline['test_rmse']:.2f}")
    k4.metric("Test R²", f"{selected['test_r2']:.3f}", border=True,
              delta=f"{selected['test_r2'] - baseline['test_r2']:+.3f}")
    k5.metric("Test MAPE", f"{selected['test_mape_pct']:.2f}%", border=True, delta_color="inverse",
              delta=f"{selected['test_mape_pct'] - baseline['test_mape_pct']:.2f} pts")
    cv_text = ", ".join(f"{row['model']} {row['cv_mae_mean']:.1f}" for _, row in metrics.iterrows())
    st.info(f"**Why {name}?** It had the lowest average error in 5-fold cross-validation on the "
            f"{meta['split']['train_rows']} training rows (CV MAE: {cv_text}). The "
            f"{meta['split']['test_rows']} test rows were used only afterwards, once. Green arrows show the "
            "change from the mean baseline.")

    st.dataframe(metrics_table(metrics), hide_index=True, width="stretch")
    st.caption("MAE, RMSE: average error in dataset units · MSE: squared units · R²: share of variance "
               "explained (not accuracy) · MAPE: average % error. Lower errors and higher R² are better.")

    actual = predictions["actual_loan_amount"]
    predicted = predictions["predicted_loan_amount"]
    residual = predictions["residual"]
    candidates = metrics[metrics["model"] != "Mean baseline"]
    best_mae = candidates.loc[candidates["test_mae"].idxmin(), "model"]
    large = actual > 200
    chart_grid(
        charts.plot_model_comparison(metrics), charts.plot_actual_vs_predicted(actual, predicted, name),
        f"Every model beats the mean baseline; {best_mae} has the lowest test MAE.",
        f"Points on the dashed line are exact. {int((residual[large] > 0).sum())} of the "
        f"{int(large.sum())} test loans above 200 fall below it (under-predicted).",
    )
    if name in set(importance["model"]):
        top = importance[importance["model"] == name].sort_values("importance", ascending=False).iloc[0]
        explain_chart = charts.plot_feature_importance(importance[importance["model"] == name], name)
        explain_note = (f"{top['feature']} provides {top['importance']:.0%} of the model's importance. "
                        "Importance shows what the model relies on, not cause and effect.")
    else:
        explain_chart = charts.plot_linear_coefficients(coefficients)
        explain_note = "Coefficients use unscaled inputs, so their sizes are not directly comparable."
    abs_error = predictions["absolute_error"]
    chart_grid(
        charts.plot_residuals(actual, predicted, name), explain_chart,
        f"Median error {abs_error.median():.1f}; {(abs_error <= 30).mean():.0%} of test predictions are "
        f"within 30 units, but {int((abs_error > 150).sum())} miss by more than 150.",
        explain_note,
    )

    st.download_button("Download test-set predictions (CSV)", data=pp.PREDICTIONS_PATH.read_bytes(),
                       file_name="predictions.csv", mime="text/csv", on_click="ignore")
    st.caption(f"{len(predictions)} held-out applications: actual, predicted, residual (actual - predicted) "
               "and absolute error for every model.")

    with st.expander("How the model was selected: cross-validation and tuning"):
        cv = metrics[["model", "cv_mae_mean", "cv_mae_std", "cv_rmse_mean", "cv_r2_mean", "train_mae"]]
        st.dataframe(cv.round(3), hide_index=True, width="stretch", column_config={
            "model": "Model", "cv_mae_mean": "CV MAE", "cv_mae_std": "CV MAE std",
            "cv_rmse_mean": "CV RMSE", "cv_r2_mean": "CV R²", "train_mae": "Training MAE"})
        st.markdown(
            f"- Split: 80/20, random_state = 42 ({meta['split']['train_rows']} training / "
            f"{meta['split']['test_rows']} test rows).\n"
            f"- Cross-validation: {meta['cross_validation']['strategy']}, the same folds for every model.\n"
            "- GridSearchCV tuned the two tree models (scoring = negative MAE; scikit-learn maximises scores, "
            "so errors are negated).\n"
            f"- Rule: lowest CV MAE wins; a simpler model within 1% would be preferred.")
        params = pd.DataFrame([
            {"Model": model, "Best parameters": json.dumps(meta["best_params"][model]),
             "Grid searched": json.dumps(meta["grids"][model])}
            for model in ["Decision Tree", "Random Forest"]])
        st.dataframe(params, hide_index=True, width="stretch")
        left, _ = st.columns(2)
        with left:
            show_chart(charts.plot_train_vs_cv(metrics))
        st.caption("A training MAE far below the CV MAE means overfitting (the model memorises training rows).")
    with st.expander("Metric definitions"):
        st.markdown(
            "- **MAE** = mean of |actual - predicted|; typical error size in dataset units.\n"
            "- **MSE** = mean of (actual - predicted)²; squared units, punishes big misses strongly.\n"
            "- **RMSE** = √MSE; back in dataset units. RMSE much larger than MAE means a few large errors.\n"
            "- **R²** = 1 - Σ(actual - predicted)² / Σ(actual - mean)²; 1 is perfect, 0 equals predicting "
            "the mean, negative is worse. It is not classification accuracy.\n"
            "- **MAPE** = mean of |actual - predicted| / |actual| × 100; average percentage error "
            "(all test amounts are non-zero).")
    with st.expander("How the three algorithms work"):
        st.markdown(
            "- **Mean baseline:** always predicts the training average; the reference point.\n"
            "- **Linear Regression (OLS):** fits ŷ = b0 + b1·x1 + … + bn·xn by minimising the sum of squared "
            "residuals.\n"
            "- **Decision Tree:** repeatedly splits applicants into groups with similar loan amounts "
            "(squared-error criterion) and predicts each group's mean.\n"
            "- **Random Forest:** averages many trees grown on bootstrap samples (bagging), which reduces "
            "the variance of a single tree.")
    with st.expander("Explanations for the other models"):
        others = [m for m in ["Random Forest", "Decision Tree"] if m != name and m in set(importance["model"])]
        left, right = st.columns(2, gap="medium")
        with left:
            for model in others:
                show_chart(charts.plot_feature_importance(importance[importance["model"] == model], model))
        with right:
            if name != "Linear Regression":
                show_chart(charts.plot_linear_coefficients(coefficients))
        st.caption("Linear coefficients are shown per stated step (for example per +1,000 income units); "
                   "categories are compared with a reference group.")


# ---------------------------------------------------------------------------
# 4. Loan Prediction
# ---------------------------------------------------------------------------
def entered_summary(values):
    """One compact line describing the inputs, e.g. 'Applicant income 4,500 · ... · 360 months'."""
    credit = {"1": "credit history meets guidelines", "0": "credit history does not meet guidelines"}
    employment = "self-employed" if values["Self_Employed"] == "Yes" else "not self-employed"
    return " · ".join([
        f"Applicant income {values['ApplicantIncome']:,.0f}",
        f"coapplicant income {values['CoapplicantIncome']:,.0f}",
        f"{values['Dependents']} dependents",
        values["Education"],
        employment,
        credit.get(values["Credit_History"], values["Credit_History"]),
        values["Property_Area"],
        f"{values['Loan_Amount_Term']:.0f} months",
    ])


def engineered_table(engineered):
    rows = [
        ("TotalIncome", "Applicant + coapplicant income", f"{engineered['TotalIncome']:,.0f}"),
        ("CoapplicantIncomeShare", "Coapplicant income / TotalIncome", f"{engineered['CoapplicantIncomeShare']:.2f}"),
        ("IncomePerDependentUnit", "TotalIncome / (dependents + 1)", f"{engineered['IncomePerDependentUnit']:,.0f}"),
    ]
    return pd.DataFrame(rows, columns=["Feature", "Formula", "Value"]).set_index("Feature")


def loan_prediction_page():
    st.title("Loan Prediction")
    if not artifacts_ready():
        return
    meta = metadata()
    model = load_model(_mtime(pp.MODEL_PATH))
    categories = meta["categories_in_training"]
    terms = meta["loan_terms_in_training_months"]
    defaults = meta["input_defaults_training"]
    bounds = meta["input_bounds_training"]
    typical_error = meta["selected_model_test_metrics"]["test_mae"]

    form_column, result_column = st.columns(2, gap="large")
    with form_column:
        with st.form("prediction_form"):
            applicant = st.number_input(
                "Applicant income (dataset units)", min_value=0.0, step=100.0, format="%.0f",
                value=float(defaults["ApplicantIncome"]), key="applicant_income",
                help=f"Training range {bounds['ApplicantIncome']['min']:,.0f} to {bounds['ApplicantIncome']['max']:,.0f}")
            coapplicant = st.number_input(
                "Coapplicant income (dataset units)", min_value=0.0, step=100.0, format="%.0f",
                value=float(defaults["CoapplicantIncome"]), key="coapplicant_income",
                help=f"Training range {bounds['CoapplicantIncome']['min']:,.0f} to "
                     f"{bounds['CoapplicantIncome']['max']:,.0f}; 0 = no co-applicant income")
            left, right = st.columns(2)
            dependents = left.selectbox("Dependents", categories["Dependents"], key="dependents",
                                        index=categories["Dependents"].index(defaults["Dependents"]))
            term = right.selectbox("Loan term", terms, key="loan_term",
                                   index=terms.index(defaults["Loan_Amount_Term"]),
                                   format_func=lambda months: f"{months:.0f} months")
            education = st.radio("Education", categories["Education"], horizontal=True, key="education",
                                 index=categories["Education"].index(defaults["Education"]))
            self_employed = st.radio("Self-employed", categories["Self_Employed"], horizontal=True,
                                     key="self_employed",
                                     index=categories["Self_Employed"].index(defaults["Self_Employed"]))
            credit = st.radio("Credit history meets guidelines", categories["Credit_History"], horizontal=True,
                              key="credit_history", format_func=lambda v: {"1": "Yes (1)", "0": "No (0)"}.get(v, v),
                              index=categories["Credit_History"].index(defaults["Credit_History"]))
            area = st.radio("Property area", categories["Property_Area"], horizontal=True, key="property_area",
                            index=categories["Property_Area"].index(defaults["Property_Area"]))
            submitted = st.form_submit_button("Predict Loan Amount", type="primary", width="stretch")
        st.caption("Defaults are the training medians and most common categories.")

    if submitted:
        values = {
            "ApplicantIncome": applicant, "CoapplicantIncome": coapplicant, "Dependents": dependents,
            "Education": education, "Self_Employed": self_employed, "Credit_History": credit,
            "Property_Area": area, "Loan_Amount_Term": term,
        }
        allowed = {k: categories[k] for k in ["Dependents", "Education", "Self_Employed",
                                              "Credit_History", "Property_Area"]}
        problems = pp.validate_applicant_input(values, allowed, terms)
        st.session_state["prediction_errors"] = problems
        if problems:
            st.session_state.pop("last_prediction", None)
        else:
            model_input = pp.prepare_model_input(pp.make_input_frame(values))  # same step as training
            st.session_state["last_prediction"] = {
                "values": values,
                "engineered": model_input[pp.ENGINEERED_FEATURES].iloc[0].to_dict(),
                "warnings": pp.out_of_range_warnings(values, bounds),
                "prediction": float(model.predict(model_input)[0]),
                "model": meta["selected_model"],
            }

    with result_column:
        result = st.session_state.get("last_prediction")
        for problem in st.session_state.get("prediction_errors", []):
            st.error(problem)
        if not result:
            if not st.session_state.get("prediction_errors"):
                st.info("Enter the applicant details and press **Predict Loan Amount**.")
            st.caption(f"Model: {meta['selected_model']} · typical test error (MAE) {typical_error:.1f} dataset units.")
        else:
            # The predicted number is the largest element on the right: a blue st.title inside a card.
            with st.container(border=True):
                st.caption("Predicted historical loan amount")
                st.title(f":blue[{result['prediction']:,.1f}]", anchor=False)
                st.caption(f"Dataset units ('in thousands', currency not stated) · {result['model']} · "
                           f"typical test error ±{typical_error:.1f}")
            for warning in result["warnings"]:
                st.warning(warning)
            st.markdown(f"**Entered:** {entered_summary(result['values'])}")
            with st.expander("Engineered features used by the model"):
                st.table(engineered_table(result["engineered"]))
            if file_available(pp.DATA_PATH):
                _, df, _ = usable_data()
                amounts = df[pp.TARGET]
                share_below = (amounts < result["prediction"]).mean()
                with st.expander(f"Compare with the {len(amounts)} historical loans (above {share_below:.0%})"):
                    show_chart(charts.plot_prediction_in_context(amounts, result["prediction"]))
            single = pd.DataFrame([{**result["values"], **result["engineered"],
                                    "predicted_loan_amount": round(result["prediction"], 2),
                                    "model": result["model"]}])
            st.download_button("Download this prediction (CSV)", data=single.to_csv(index=False).encode(),
                               file_name="my_prediction.csv", mime="text/csv", on_click="ignore")
        st.caption("The estimate reproduces historical patterns. It is not an eligible or approved amount, a loan "
                   "decision or financial advice. Inputs are not saved.")


# ---------------------------------------------------------------------------
# Sidebar navigation: exactly four sections, Overview first
# ---------------------------------------------------------------------------
SECTIONS = {
    "Overview": overview_page,
    "Data Analysis": data_analysis_page,
    "Model Comparison": model_comparison_page,
    "Loan Prediction": loan_prediction_page,
}
with st.sidebar:
    st.subheader("Loan Amount Prediction")
    st.caption("INT234 Predictive Analytics · Project 25")
    section = st.radio("Section", list(SECTIONS), key="page", label_visibility="collapsed")
    st.divider()
    st.caption(DISCLAIMER)
SECTIONS[section]()
