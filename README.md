# Loan Amount Prediction

**INT234 Predictive Analytics, Project 25** · Supervised learning (regression) · B.Tech, Lovely Professional University, 2026-27
**Student:** Varchasvee Yaduvanshee (roll number 8)

> Educational project. The model estimates the loan amount *recorded* in historical application data. It is **not** a loan approval, eligibility or credit-decision tool and must not be used to approve, reject or advise anyone.

---

## 1. Problem statement and objective

The assignment: *"Develop a regression model to predict the loan amount an applicant may be eligible for using income, employment, credit information, dependents, education, property area and financial history. Analyze the factors affecting loan amount."*

- **Business question:** which applicant characteristics go with larger or smaller recorded loan amounts, and how accurately can those characteristics predict the amount?
- **Learning type:** supervised **regression**. The target `LoanAmount` is a continuous number, not a class.
- **Honest scope:** the data records historical loan amounts. A model trained on it can only reproduce historical patterns. It cannot say what someone is *eligible* for or whether a lender would approve them.

## 2. Dataset

| | |
|---|---|
| Source | Analytics Vidhya DataHack practice problem "Loan Prediction III", training file `train_u6lujuX_CVtuZ9i.csv` |
| File URL | https://datahack-prod.s3.amazonaws.com/train_file/train_u6lujuX_CVtuZ9i.csv |
| Size | 614 rows × 13 columns → **592 usable rows** after removing the 22 rows with no `LoanAmount` |
| Target | `LoanAmount`, documented as "Loan amount in thousands"; **currency not stated**, so reported as *dataset units* |
| Licence | Not stated by the publisher (unclear). The CSV is **not** committed; `python download_data.py` re-downloads it and verifies the SHA-256 |

Full provenance, data dictionary, units and cleaning counts are in [`data/README.md`](data/README.md).

**Columns used as inputs:** ApplicantIncome, CoapplicantIncome, Dependents, Education, Self_Employed, Credit_History, Property_Area, Loan_Amount_Term (months).
**Columns deliberately not used:** `Loan_ID` (identifier), `Loan_Status` (approval outcome, so using it would be leakage), and `Gender` and `Married` (sensitive personal attributes).

**Missing values in the raw file:** Credit_History 50, Self_Employed 32, LoanAmount 22, Dependents 15, Loan_Amount_Term 14, Gender 13, Married 3. No other column has gaps. There are no duplicate rows or repeated IDs.

**Limitations of the data:** it is small (592 rows); income units and period are undocumented; `Credit_History` is only a "meets guidelines" yes/no flag; there are no fields for property value, existing debt, credit score or employment duration; and it is unknown whether `LoanAmount` is the requested or the sanctioned amount.

## 3. Installation and running (local)

Requires Python 3 (tested with **Python 3.13.5** on macOS). From inside the `INT234_Loan_Amount_Prediction` folder:

```bash
python3 -m venv .venv                      # Windows: py -m venv .venv
source .venv/bin/activate                  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python download_data.py                    # fetch + checksum-verify the dataset
python train.py                            # ~20 s: EDA, CV, GridSearchCV, evaluation, artifacts
python -m unittest discover -s tests -v    # 25 verification tests
python -m streamlit run app.py             # opens http://localhost:8501
```

If port 8501 is already in use, choose another one, for example `python -m streamlit run app.py --server.port 8502`. During verification on the development machine, 8501 was occupied by an unrelated app, so the dashboard ran at **http://localhost:8502**. The first time Streamlit runs it may ask for an e-mail address in the terminal; press Enter to skip.

## 4. Project structure and workflow

```text
INT234_Loan_Amount_Prediction/
├── app.py               # Streamlit dashboard: Overview, Data Analysis, Model Comparison, Loan Prediction
├── train.py             # End-to-end training + evaluation; writes artifacts/ and outputs/
├── preprocessing.py     # Shared loading, cleaning, feature engineering, input validation
├── charts.py            # All Matplotlib/Seaborn figures, one size and blue/slate palette (train.py + app.py)
├── download_data.py     # Downloads the CSV from the publisher and verifies SHA-256
├── requirements.txt     # Pinned, tested versions
├── tests/test_project.py# unittest suite incl. Streamlit AppTest smoke tests
├── .streamlit/config.toml
├── data/README.md       # Provenance, dictionary, units (CSV itself is git-ignored)
├── artifacts/           # loan_model.joblib, model_metrics.csv, predictions.csv, ...
├── outputs/plots/       # 15 generated PNG charts
├── outputs/screenshots/ # Real browser screenshots of the running dashboard
├── docs/                # VIVA_GUIDE.md, SYLLABUS_MAPPING.md, LINKEDIN_DRAFT.md
└── documents/           # Final report (DOCX, PDF), presentation (PPTX), viva revision notes
```

```text
Raw CSV -> inspection/cleaning -> engineered features -> 80/20 train/test split
       -> training-only imputation + one-hot encoding (inside Pipeline)
       -> 5-fold CV / GridSearchCV on training rows -> select by CV MAE
       -> one-time test evaluation -> saved fitted pipeline (joblib)
       -> Streamlit form -> same feature preparation -> pipeline.predict()
```

## 5. Preprocessing and feature engineering

**Cleaning (`preprocessing.clean_data`):** numeric columns are safely converted; exact duplicates are dropped (none found); rows with a missing or non-positive target are removed (22 and 0). The target is never imputed. Outliers were investigated with boxplots and the 1.5 × IQR rule (39 loans above 270; 48 total incomes above 12,604) but **kept**, because large loans and high incomes are plausible and are not errors.

**Engineered features (`preprocessing.add_engineered_features`):** these are deterministic row-by-row formulas, applied identically in training and in the dashboard.

| Feature | Formula | Why |
|---|---|---|
| TotalIncome | ApplicantIncome + CoapplicantIncome | Combined recorded income of the application; strongest single correlate (r = 0.625) |
| CoapplicantIncomeShare | CoapplicantIncome / TotalIncome | How much of the income comes from the co-applicant (0 = none). Missing if total ≤ 0 or unknown |
| IncomePerDependentUnit | TotalIncome / (Dependents + 1) | Simple income-per-dependency proxy (not real household size or disposable income) |

`Dependents` value `3+` is coded as 3, which is a lower bound, so some information is lost. Missing incomes stay missing and are never turned into 0.

**Final model inputs:** TotalIncome, CoapplicantIncomeShare, IncomePerDependentUnit, DependentsNumeric, Loan_Amount_Term (numeric) plus Education, Self_Employed, Credit_History, Property_Area (categorical). The raw income pair is replaced by TotalIncome and the share, so the linear model never sees an exact linear duplicate (raw incomes + their sum).

**Learned preprocessing (`preprocessing.build_preprocessor`, a `ColumnTransformer` fitted on training data only):**
- numeric columns: `SimpleImputer(strategy="median")`
- categorical columns: `SimpleImputer(strategy="most_frequent")` then `OneHotEncoder(handle_unknown="ignore")`. Linear Regression drops one reference category per variable (`drop="first"`) to avoid the dummy-variable trap; the tree models keep all categories.
- **no scaling:** OLS predictions do not change when inputs are rescaled, and tree splits are scale-free. Scaling would only matter for distance- or gradient-based models, which are not used here.

## 6. Models

| Model | Idea |
|---|---|
| Mean baseline (`DummyRegressor(strategy="mean")`) | Always predicts the training mean (149.3). A reference point, not counted as a model |
| Multiple Linear Regression (`LinearRegression`) | ŷ = b0 + b1·x1 + … + bn·xn, fitted by Ordinary Least Squares (minimises the sum of squared residuals) |
| Decision Tree Regression (`DecisionTreeRegressor`) | Repeatedly splits the data to make groups with similar loan amounts (squared-error criterion); predicts the group mean. This is the regression form of the Unit III decision-tree concept |
| Random Forest Regression (`RandomForestRegressor`) | Averages many trees, each grown on a bootstrap sample; averaging reduces variance (bagging, Unit VI) |

## 7. Methodology: split, cross-validation and tuning

- `train_test_split(test_size=0.2, random_state=42)` gives 473 training and 119 test rows. A random split is appropriate because there are no repeated applicant IDs or time order.
- All model choices use the **training rows only**: `KFold(n_splits=5, shuffle=True, random_state=42)` for every model (baseline and Linear Regression included).
- `GridSearchCV` (scoring `neg_mean_absolute_error`; scikit-learn maximises scores, so errors are negated) tuned:
  - Decision Tree: `max_depth` [3, 5, 8, None] × `min_samples_split` [2, 10] × `min_samples_leaf` [2, 5], 16 combinations
  - Random Forest: `n_estimators` [50, 100] × `max_depth` [4, 8, None] × `min_samples_leaf` [2, 5] × `max_features` [1.0, "sqrt"], 24 combinations
- **Selection rule:** lowest mean CV MAE; if a simpler model is within 1% of the best, the simpler one wins. The test set was used **once**, after selection, and nothing was retuned afterwards.

## 8. Results (actual output of `python train.py`)

Errors are in LoanAmount dataset units (MSE in squared units). CV = mean of 5 training folds.

| Model | CV MAE (± std) | CV RMSE | CV R² | Test MAE | Test MSE | Test RMSE | Test R² | Test MAPE |
|---|---|---|---|---|---|---|---|---|
| Mean baseline | 58.78 ± 6.18 | 89.81 | −0.012 | 45.80 | 3897.67 | 62.43 | −0.057 | 48.03% |
| Linear Regression | 43.69 ± 3.18 | 73.41 | 0.305 | 36.45 | 3408.50 | 58.38 | 0.075 | 35.35% |
| Decision Tree (tuned) | 42.32 ± 3.70 | 70.31 | 0.361 | 33.45 | 3190.58 | 56.49 | 0.134 | 31.08% |
| **Random Forest (tuned, selected)** | **39.47 ± 3.01** | **64.57** | **0.440** | **32.15** | **2839.72** | **53.29** | **0.230** | **30.45%** |

**Best hyperparameters:** Decision Tree `max_depth=3, min_samples_leaf=5, min_samples_split=2`. Random Forest `n_estimators=50, max_depth=4, min_samples_leaf=2, max_features=1.0` (1.0 means all features are considered at each split, i.e. plain bagging; `"sqrt"` did worse in CV).

**Selected model: Random Forest**, because it had the lowest CV MAE (39.47; no simpler model was within 1%). On the untouched test set it also has the lowest MAE, RMSE and MAPE and the highest R².

**How to read these numbers honestly**
- Every model beats the mean baseline. The forest's test MAE is 30% lower than the baseline's (32.15 vs 45.80).
- R² is modest. The forest explains about 44% of the variance in cross-validation and 23% on this particular test set. Much of the variation in LoanAmount is **not explained** by the available columns.
- The test set happens to contain fewer extreme loans than the training set (test std 61.0 and max 436, vs training std 90.6 and max 700). This is why test MAE is *lower* than CV MAE while test R² is *lower* than CV R² (R² is measured against a smaller total variance). With only 119 test rows, the test numbers are noisy; the CV standard deviation (about 3 MAE units) is a fairer indication of uncertainty.
- No negative loan amounts were predicted by any model on the test set (predictions range from 68.1 to 416.8).
- RMSE (53.3) is much larger than MAE (32.2), so a few large errors dominate. The median absolute error is 17.8, and 68.9% of test predictions are within 30 units.
- **Bias-variance check:** an unpruned tree (`max_depth=None, min_samples_leaf=2`) reached training MAE 15.69 but CV MAE 51.81, which is clear overfitting. The depth-3 tree (CV 42.32) and the averaged forest generalise much better.

## 9. What influences the predictions (model-native explanations)

| Model | Top features |
|---|---|
| Random Forest (impurity importance) | TotalIncome 0.826, CoapplicantIncomeShare 0.063, IncomePerDependentUnit 0.062; every categorical column below 0.011 |
| Decision Tree (depth 3) | TotalIncome 0.903, CoapplicantIncomeShare 0.097; all other features 0 |
| Linear Regression (OLS coefficients) | +6.94 per +1,000 TotalIncome units; +12.61 per extra dependent; Self_Employed = Yes +18.36 vs No; Not Graduate −15.53 vs Graduate; Urban −12.03 and Semiurban −3.54 vs Rural; Credit_History = 1 +3.34 vs 0; +1.41 per +12 months of term; intercept 42.83 |

**EDA and model insights (all from this dataset):**
1. **Income dominates.** TotalIncome has Pearson r = 0.625 with LoanAmount and provides about 83% of the forest's importance. Higher recorded income goes with larger recorded loans.
2. **The other categories add little once income is known.** The median loan is 132 for graduates vs 115 for non-graduates, 150 for self-employed vs 125 for not self-employed, and 133 (Rural) / 127.5 (Semiurban) / 120 (Urban) by area. Yet each categorical column has forest importance below 0.011. Part of these group gaps may be explained by income differences between groups.
3. **Credit_History barely relates to the amount.** Medians are 125 (flag 0) vs 128 (flag 1). The flag is mainly relevant to *approval*, which this project does not model.
4. **The same income can come with very different loans.** Two test applicants with almost identical incomes (≈14,600 and ≈14,900) had recorded loans of 436 and 70. The largest test error is an applicant with total income 43,897 and a recorded loan of 120 (predicted 411.6). Information such as property value is missing from the data.
5. **Predictions shrink towards typical amounts.** 8 of the 9 test loans above 200 are under-predicted, and 28 of the 30 loans below 100 are over-predicted.

Importance shows what the model relies on; it is **not** a causal effect and not evidence of fair lending. Linear coefficients use unscaled inputs, so their sizes are not directly comparable, and correlated inputs (TotalIncome vs IncomePerDependentUnit, r = 0.74 on training rows) make individual coefficients unstable.

**Teaching extra (Unit II, simple linear regression):** LoanAmount = 88.27 + 0.00843 × TotalIncome, fitted on the training rows only, gives test MAE 34.82, RMSE 56.40 and R² 0.137. It is recorded in `metadata.json` and is not part of model selection.

## 10. Dashboard

`python -m streamlit run app.py` opens a graph-first dashboard with exactly four sections, chosen with a sidebar radio. **Overview** is the landing page. Charts come first; each has at most one or two sentences of computed observation underneath. Theory (metric formulas, algorithms, cross-validation, other models' explanations, data source and limitations) sits in collapsed expanders. All numbers are read from the saved artifacts or computed from the real data; nothing is typed in by hand.

| Section | What it shows |
|---|---|
| **Overview** | Title and one-sentence purpose; 4 KPI cards (592 usable applicants, average loan amount 146.4, selected model Random Forest, held-out R² 0.230); a 2 × 2 chart grid: loan amount histogram, applicant income vs loan amount scatter (ApplicantIncome, r = 0.57), loan amount by property area, test MAE by model; two sentences of findings. The combined-income scatter (TotalIncome, r = 0.62) is on Data Analysis. At a 1440 × 900 laptop window all four charts are visible without scrolling. |
| **Data Analysis** | 4 KPI cards (614 raw, 592 usable, 7 of 13 columns with gaps, 0 duplicates); a Property area filter (pills) that shows the row count and never touches the model; 7 charts (distribution, outlier boxplots for LoanAmount and TotalIncome, income vs loan, by property area, by education, by credit history, correlation heatmap) plus the missing-values table; expanders for dataset preview, engineered-feature formulas, and source/units/limitations. |
| **Model Comparison** | KPI cards for the selected model's test MAE, RMSE, R² and MAPE, with arrows showing the change from the mean baseline; the reason for selection (lowest 5-fold CV MAE on training data); a metrics table with the selected row highlighted; 4 charts (test MAE/RMSE by model, actual vs predicted, residuals, Random Forest feature importance); the test-predictions CSV download; expanders for cross-validation and tuning (CV table, best parameters, training-vs-CV-vs-test chart), metric definitions, how the algorithms work, and the Decision Tree importance and linear coefficients. |
| **Loan Prediction** | Left: a form with the 8 fields the pipeline uses (defaults are training medians/modes) and one **Predict Loan Amount** button. Right: the predicted historical loan amount as the largest element (a blue `st.title` inside a bordered card), one caption with units, model name and typical test error, range warnings, a one-line summary of the entered inputs, two collapsed expanders (the three engineered features; a histogram placing the estimate among the 592 historical loans) and a single-prediction CSV download. Invalid inputs show an error instead of a prediction. There is no approval badge, probability, confidence score or advice. |

Real screenshots from a headless Google Chrome session against the local server are in [`outputs/screenshots/`](outputs/screenshots/). Files ending in `1440x900` show exactly what fits in a laptop window; `_full` files show the whole page.

| Overview (1440 × 900) | Model comparison (1440 × 900) | Prediction (1440 × 900) |
|---|---|---|
| ![Overview](outputs/screenshots/01_overview_1440x900.png) | ![Model comparison](outputs/screenshots/04_model_comparison_1440x900.png) | ![Prediction](outputs/screenshots/07_prediction_valid_1440x900.png) |

## 11. Regenerating everything

`python train.py` rebuilds every file in `artifacts/` and `outputs/plots/` from `data/loan_data.csv`. Fixed seeds (`random_state=42` for the split, the CV folds and the models) make the results repeatable. `python -m unittest discover -s tests -v` then checks:
- artifact paths and plot files exist;
- row counts agree;
- saved metrics match a recomputation from `predictions.csv`;
- the reloaded model reproduces the saved predictions on the same split;
- the selection rule holds;
- unseen categories and missing inputs do not crash;
- input validation works;
- the sidebar has exactly the four sections with Overview first; each section renders its charts without errors; the Overview KPIs match the artifacts; an empty filter is handled; a valid prediction matches the pipeline; and an invalid input shows an error.

Generated files: `artifacts/loan_model.joblib`, `model_metrics.csv`, `predictions.csv` (119 held-out rows; residual = actual − predicted), `feature_importance.csv`, `linear_coefficients.csv`, `grid_search_*.csv`, `train_feature_correlation.csv`, `metadata.json`, and `outputs/missing_values_summary.csv`, `descriptive_statistics.csv`, `outlier_summary.csv`.

## 12. Responsible use and academic integrity

- This is an academic regression demonstration of historical data. Do not use it for lending decisions or financial advice.
- Gender and marital status are excluded from the model. Group differences in the data may reflect sampling or historical bias.
- The dashboard does not store or transmit the values typed into the form.
- Dataset credit: Analytics Vidhya, "Loan Prediction III" practice problem. All code and documentation in this folder were written for this project. AI assistance (GitHub Copilot) was used during development, and its use should be declared according to the university's rules.

## 13. Future GitHub and Streamlit Community Cloud checklist (**not deployed**)

Status: **local only. No repository has been created, nothing has been pushed, and there is no public app.** Links will be added only after they really exist.

Git decision: commit the code, docs, `requirements.txt`, `.streamlit/config.toml`, `artifacts/` and `outputs/` (all small, about 2.5 MB, and generated by this project). Do **not** commit `data/loan_data.csv` (licence unclear) or `.venv/`.

1. [ ] Re-run `python train.py` and the tests; review `git status` to confirm no CSV, secrets or `.venv` are staged.
2. [ ] Decide whether to publish `artifacts/predictions.csv`. It contains the 119 held-out *actual* LoanAmount values with source row numbers, which is a small derived extract of the dataset. If unsure, keep it private; the app's download buttons and diagnostics depend on it.
3. [ ] Create the GitHub repository (with the student's own account) and push.
4. [ ] On Streamlit Community Cloud choose Python 3.13, the entry point `app.py` and `requirements.txt`.
5. [ ] On first use of the EDA page in the cloud, click **"Download the dataset from the original source"**. The app fetches the CSV from the publisher and verifies its SHA-256 instead of redistributing it.
6. [ ] Test all four sections in the public app, then add the real repository and app URLs here and in `docs/LINKEDIN_DRAFT.md`.
