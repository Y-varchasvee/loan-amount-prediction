"""Verification tests for the trained project. Run after `python train.py`:

    python -m unittest discover -s tests -v
"""

import json
import re
import sys
import unittest
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import preprocessing as pp  # noqa: E402
import train  # noqa: E402

VALID_INPUT = {
    "ApplicantIncome": 4500.0, "CoapplicantIncome": 1500.0, "Dependents": "1",
    "Education": "Graduate", "Self_Employed": "No", "Credit_History": "1",
    "Property_Area": "Semiurban", "Loan_Amount_Term": 360.0,
}


def setUpModule():
    # unittest resets warning filters; re-hide seaborn's harmless Matplotlib 3.11 boxplot notice.
    warnings.filterwarnings("ignore", message="vert: bool was deprecated")


def load_metadata():
    return json.loads(pp.METADATA_PATH.read_text())


class FeatureEngineeringTests(unittest.TestCase):
    def test_engineered_values(self):
        frame = pp.make_input_frame({**VALID_INPUT, "Dependents": "3+"})
        X = pp.prepare_model_input(frame)
        self.assertEqual(X.loc[0, "TotalIncome"], 6000.0)
        self.assertAlmostEqual(X.loc[0, "CoapplicantIncomeShare"], 0.25)
        self.assertEqual(X.loc[0, "DependentsNumeric"], 3.0)  # '3+' -> 3
        self.assertAlmostEqual(X.loc[0, "IncomePerDependentUnit"], 1500.0)
        self.assertEqual(list(X.columns), pp.MODEL_FEATURES)

    def test_missing_income_is_not_treated_as_zero(self):
        frame = pp.make_input_frame({**VALID_INPUT, "CoapplicantIncome": None})
        X = pp.prepare_model_input(frame)
        self.assertTrue(np.isnan(X.loc[0, "TotalIncome"]))
        self.assertTrue(np.isnan(X.loc[0, "CoapplicantIncomeShare"]))

    def test_zero_total_income_gives_missing_share(self):
        frame = pp.make_input_frame({**VALID_INPUT, "ApplicantIncome": 0, "CoapplicantIncome": 0})
        self.assertTrue(np.isnan(pp.prepare_model_input(frame).loc[0, "CoapplicantIncomeShare"]))

    def test_no_leakage_or_excluded_columns_in_features(self):
        forbidden = {pp.TARGET, "Loan_Status", "Loan_ID", "Gender", "Married"}
        self.assertFalse(forbidden & set(pp.MODEL_FEATURES))


class ValidationTests(unittest.TestCase):
    def setUp(self):
        meta = load_metadata()
        self.allowed = meta["categories_in_training"]
        self.terms = meta["loan_terms_in_training_months"]

    def test_valid_input_passes(self):
        self.assertEqual(pp.validate_applicant_input(VALID_INPUT, self.allowed, self.terms), [])

    def test_negative_income_rejected(self):
        problems = pp.validate_applicant_input({**VALID_INPUT, "ApplicantIncome": -5}, self.allowed, self.terms)
        self.assertTrue(any("negative" in p for p in problems))

    def test_zero_total_income_rejected(self):
        values = {**VALID_INPUT, "ApplicantIncome": 0, "CoapplicantIncome": 0}
        problems = pp.validate_applicant_input(values, self.allowed, self.terms)
        self.assertTrue(any("greater than zero" in p for p in problems))

    def test_unsupported_category_and_term_rejected(self):
        values = {**VALID_INPUT, "Property_Area": "Metro", "Loan_Amount_Term": 999}
        problems = pp.validate_applicant_input(values, self.allowed, self.terms)
        self.assertTrue(any("Property_Area" in p for p in problems))
        self.assertTrue(any("Loan_Amount_Term" in p for p in problems))

    def test_out_of_range_warning(self):
        meta = load_metadata()
        values = {**VALID_INPUT, "ApplicantIncome": meta["input_bounds_training"]["ApplicantIncome"]["max"] * 2}
        self.assertTrue(pp.out_of_range_warnings(values, meta["input_bounds_training"]))
        self.assertEqual(pp.out_of_range_warnings(VALID_INPUT, meta["input_bounds_training"]), [])


class ArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = load_metadata()
        cls.metrics = pd.read_csv(pp.METRICS_PATH)
        cls.predictions = pd.read_csv(pp.PREDICTIONS_PATH)
        cls.model = joblib.load(pp.MODEL_PATH)

    def test_artifact_paths_resolve(self):
        for path in [pp.MODEL_PATH, pp.METRICS_PATH, pp.PREDICTIONS_PATH, pp.FEATURE_IMPORTANCE_PATH,
                     pp.COEFFICIENTS_PATH, pp.METADATA_PATH, pp.DATA_PATH]:
            self.assertTrue(path.exists(), path)
        for filename in self.meta["plots"].values():
            self.assertTrue((pp.PLOTS_DIR / filename).exists(), filename)

    def test_row_counts_agree(self):
        split = self.meta["split"]
        self.assertEqual(len(self.predictions), split["test_rows"])
        self.assertEqual(split["train_rows"] + split["test_rows"], self.meta["cleaning"]["usable_rows"])
        self.assertTrue(self.predictions["source_row"].is_unique)

    def test_prediction_columns_are_numeric_and_consistent(self):
        p = self.predictions
        for column in ["actual_loan_amount", "predicted_loan_amount", "residual", "absolute_error"]:
            self.assertTrue(pd.api.types.is_float_dtype(p[column]), column)
            self.assertFalse(p[column].isna().any(), column)
        np.testing.assert_allclose(p["residual"], p["actual_loan_amount"] - p["predicted_loan_amount"], atol=1e-3)
        np.testing.assert_allclose(p["absolute_error"], p["residual"].abs(), atol=1e-3)

    def test_saved_metrics_match_recomputation(self):
        for _, row in self.metrics.iterrows():
            column = "pred_" + row["model"].lower().replace(" ", "_")
            recomputed = train.regression_metrics(self.predictions["actual_loan_amount"], self.predictions[column])
            for key in ["mae", "mse", "rmse", "r2", "mape_pct"]:
                self.assertAlmostEqual(row[f"test_{key}"], recomputed[key], places=2, msg=(row["model"], key))
            sk_mape = mean_absolute_percentage_error(self.predictions["actual_loan_amount"], self.predictions[column])
            self.assertAlmostEqual(recomputed["mape_pct"], sk_mape * 100, places=6)

    def test_selection_follows_cv_rule(self):
        candidates = self.metrics[self.metrics["model"].isin(train.CANDIDATE_MODELS)]
        expected = train.select_model(candidates[["model", "cv_mae_mean"]])
        self.assertEqual(self.metrics.loc[self.metrics["selected"], "model"].tolist(), [expected])
        self.assertEqual(self.meta["selected_model"], expected)

    def test_saved_model_reproduces_test_predictions(self):
        raw = pp.load_raw_data()
        clean, _ = pp.clean_data(raw)
        X = pp.prepare_model_input(clean)
        y = clean[pp.TARGET]
        _, X_test, _, _ = train_test_split(X, y, test_size=train.TEST_SIZE, random_state=train.RANDOM_STATE)
        self.assertEqual(clean.loc[X_test.index, "source_row"].tolist(), self.predictions["source_row"].tolist())
        np.testing.assert_allclose(self.model.predict(X_test), self.predictions["predicted_loan_amount"], atol=1e-3)

    def test_unseen_category_and_missing_inputs_do_not_crash(self):
        unseen = pp.make_input_frame({**VALID_INPUT, "Property_Area": "Metro", "Education": "PhD"})
        missing = pp.make_input_frame({**VALID_INPUT, "Dependents": None, "Self_Employed": None,
                                       "Credit_History": None, "Loan_Amount_Term": None})
        for frame in [unseen, missing]:
            prediction = self.model.predict(pp.prepare_model_input(frame))
            self.assertEqual(prediction.shape, (1,))
            self.assertTrue(np.isfinite(prediction[0]))

    def test_feature_importance_and_coefficients_files(self):
        importance = pd.read_csv(pp.FEATURE_IMPORTANCE_PATH)
        for model_name in ["Random Forest", "Decision Tree"]:
            subset = importance[importance["model"] == model_name]
            self.assertAlmostEqual(subset["importance"].sum(), 1.0, places=3)
        coefficients = pd.read_csv(pp.COEFFICIENTS_PATH)
        self.assertIn("Intercept", coefficients["term"].tolist())


def shown_prediction(at):
    """The predicted amount is shown as a blue st.title like ':blue[141.6]'; None if absent."""
    for title in at.title:
        match = re.fullmatch(r":blue\[([\d,.]+)\]", title.value)
        if match:
            return float(match.group(1).replace(",", ""))
    return None


class StreamlitAppTests(unittest.TestCase):
    """Programmatic smoke test of every dashboard section with Streamlit's AppTest."""

    def setUp(self):
        from streamlit.testing.v1 import AppTest
        self.at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=180)
        self.at.run()

    def go(self, page):
        self.at.sidebar.radio(key="page").set_value(page).run()
        self.assertFalse(self.at.exception, [e.value for e in self.at.exception])

    def test_exactly_four_sections_with_overview_first(self):
        radio = self.at.sidebar.radio(key="page")
        self.assertEqual(list(radio.options),
                         ["Overview", "Data Analysis", "Model Comparison", "Loan Prediction"])
        self.assertEqual(radio.value, "Overview")

    def test_all_pages_render(self):
        expected = {  # section -> (title, minimum number of charts)
            "Overview": ("Loan Amount Prediction", 4),
            "Data Analysis": ("Data Analysis", 7),
            "Model Comparison": ("Model Comparison", 4),
            "Loan Prediction": ("Loan Prediction", 0),
        }
        for page, (title, charts) in expected.items():
            self.go(page)
            self.assertEqual(self.at.title[0].value, title)
            self.assertFalse(self.at.error, [e.value for e in self.at.error])
            self.assertGreaterEqual(len(self.at.image), charts, page)

    def test_overview_kpis_come_from_artifacts(self):
        meta = load_metadata()
        metrics = pd.read_csv(pp.METRICS_PATH)
        selected = metrics[metrics["selected"]].iloc[0]
        values = {m.label: m.value for m in self.at.metric}
        self.assertEqual(values["Usable applicants"], str(meta["cleaning"]["usable_rows"]))
        self.assertEqual(values["Average loan amount"], f"{meta['eda_facts']['loan_amount']['mean']:.1f}")
        self.assertEqual(values["Selected model"], meta["selected_model"])
        self.assertEqual(values["Held-out R²"], f"{selected['test_r2']:.3f}")

    def test_overview_findings_quote_applicant_income_correlation(self):
        r = load_metadata()["eda_facts"]["pearson_correlation_with_loan_amount"]["ApplicantIncome"]
        text = " ".join(m.value for m in self.at.markdown)
        self.assertIn(f"rise with applicant income (r = {r:.2f})", text)

    def test_data_analysis_empty_filter_is_handled(self):
        self.go("Data Analysis")
        self.at.pills(key="area_filter").set_value([]).run()
        self.assertFalse(self.at.exception)
        self.assertTrue(any("No rows match" in w.value for w in self.at.warning))

    def test_model_comparison_shows_selected_model_and_download(self):
        self.go("Model Comparison")
        values = {m.label: m.value for m in self.at.metric}
        self.assertEqual(values["Selected model"], load_metadata()["selected_model"])
        self.assertEqual(len(self.at.download_button), 1)

    def test_valid_prediction_matches_pipeline(self):
        self.go("Loan Prediction")
        self.at.number_input(key="applicant_income").set_value(VALID_INPUT["ApplicantIncome"])
        self.at.number_input(key="coapplicant_income").set_value(VALID_INPUT["CoapplicantIncome"])
        self.at.selectbox(key="dependents").set_value(VALID_INPUT["Dependents"])
        self.at.radio(key="self_employed").set_value(VALID_INPUT["Self_Employed"])
        self.at.radio(key="property_area").set_value(VALID_INPUT["Property_Area"])
        self.at.button[0].click().run()
        self.assertFalse(self.at.exception)
        shown = shown_prediction(self.at)
        self.assertIsNotNone(shown)
        self.assertEqual(len(self.at.metric), 0)  # the number is a title, not a small KPI card
        model = joblib.load(pp.MODEL_PATH)
        expected = model.predict(pp.prepare_model_input(pp.make_input_frame(VALID_INPUT)))[0]
        self.assertAlmostEqual(shown, round(expected, 1), places=1)
        self.assertEqual(len(self.at.download_button), 1)  # single-prediction CSV

    def test_invalid_prediction_shows_error(self):
        self.go("Loan Prediction")
        self.at.number_input(key="applicant_income").set_value(0.0)
        self.at.number_input(key="coapplicant_income").set_value(0.0)
        self.at.button[0].click().run()
        self.assertFalse(self.at.exception)
        self.assertTrue(any("greater than zero" in e.value for e in self.at.error))
        self.assertIsNone(shown_prediction(self.at))


if __name__ == "__main__":
    unittest.main()
