# Viva Guide: Loan Amount Prediction (INT234, Project 25)

Student: **Varchasvee Yaduvanshee** (roll number 8)

Every number in this guide comes from the actual run of `python train.py` on the real dataset (Random Forest selected; test MAE 32.15, RMSE 53.29, R² 0.230, MAPE 30.45%). If you retrain after changing code, re-check the numbers in `artifacts/model_metrics.csv` and `artifacts/metadata.json`.

---

## A. 60-90 second opening presentation

> "My project is **Loan Amount Prediction**, a supervised **regression** problem. The target, `LoanAmount`, is a continuous number, so this is regression, not classification.
>
> I used the public **Loan Prediction dataset from Analytics Vidhya**: 614 loan applications with 13 columns. I downloaded the original file and verified it with a SHA-256 checksum. Twenty-two rows had no loan amount, so I removed them instead of inventing a target, which left **592 rows**. The amount is documented as 'in thousands' with no currency, so I report it in dataset units.
>
> I excluded `Loan_ID`, `Loan_Status` (approval happens after the application, so it would leak information), and Gender and Married (sensitive attributes). I engineered three features: **TotalIncome**, **CoapplicantIncomeShare** and **IncomePerDependentUnit**.
>
> After an **80/20 split**, median/mode imputation and one-hot encoding are learned **only from the 473 training rows**, inside a scikit-learn Pipeline. I compared a **mean baseline** with **Linear Regression**, a **Decision Tree** and a **Random Forest**, tuning the two tree models with **GridSearchCV** and 5-fold cross-validation.
>
> The **Random Forest** had the lowest cross-validated MAE (39.5), so I selected it before looking at the test set. On the 119 test rows it has **MAE 32.2** versus 45.8 for the baseline, RMSE 53.3 and R² 0.23. That is a real improvement, but the R² shows that much of the variation is not explained by the available columns. Income is by far the most important feature.
>
> Finally, the **Streamlit dashboard** has four sections. The Overview shows the key numbers and four charts on one screen. Data Analysis has the EDA charts, Model Comparison the metrics and diagnostics, and Loan Prediction a form that runs the same feature preparation and the saved pipeline. It is an educational demo, not a loan approval tool."

---

## B. End-to-end workflow

```text
Raw data (data/loan_data.csv, 614 rows)
  -> inspection / cleaning            preprocessing.clean_data              (deterministic)
  -> engineered features              preprocessing.add_engineered_features (deterministic, row by row)
  -> train/test split 80/20           train.py: train_test_split(random_state=42)
  -> training-only preprocessing      Pipeline step "preprocess" (median/mode imputer, one-hot)  <- LEARNED
  -> feature representation           numeric columns + 0/1 category columns
  -> model fitting / tuning           cross_validate + GridSearchCV on training rows             <- LEARNED
  -> evaluation                       one-time test-set metrics (MAE, MSE, RMSE, R², MAPE)
  -> saved fitted pipeline            artifacts/loan_model.joblib
  -> Streamlit form                   app.py: loan_prediction_page
  -> new prediction                   prepare_model_input -> model.predict
```

**Deterministic vs learned.** Feature creation (TotalIncome and the others) is a fixed formula applied to each row by itself. It uses no information from other rows, so computing it before the split causes no leakage. Everything that **learns from data** happens only on the training rows, inside the Pipeline: the median and most-frequent values used for imputation, the list of categories for one-hot encoding, the OLS coefficients, the tree splits and the hyperparameter choice.

*Hinglish:* "Formula wala kaam har row pe alag se hota hai, isliye split se pehle karna safe hai. Jo cheez data se seekhi jaati hai (median, categories, model) woh sirf training data se seekhi jaati hai."

---

## C. File-by-file and function-by-function explanation

### `preprocessing.py`: shared by training and the dashboard
| Function / item | Input → output | Purpose and packages |
|---|---|---|
| Path constants (`DATA_PATH`, `MODEL_PATH`, …) | n/a | Built with `pathlib` relative to the file, so the project runs on any computer |
| `TARGET`, `RAW_INPUT_COLUMNS`, `NUMERIC_FEATURES`, `CATEGORICAL_FEATURES`, `EXCLUDED_COLUMNS` | n/a | Single definition of what is used and what is excluded (and why) |
| `load_raw_data(path)` | CSV path → DataFrame | `pandas.read_csv`. Raises a clear error telling you to run `download_data.py` if the file is missing. **Dataset loading starts here.** |
| `clean_data(raw_df)` | raw DataFrame → (clean DataFrame, report dict) | Adds `source_row`, trims text, `pd.to_numeric(errors="coerce")`, removes exact duplicates and rows with missing or ≤ 0 `LoanAmount`; counts everything. Does **not** delete outliers |
| `missing_values_summary(df)` | DataFrame → table | Missing count and % per column (shown on the EDA page) |
| `outlier_summary(df, columns)` | → table | Q1, Q3 and the 1.5 × IQR limit per column, for investigation only |
| `dependents_to_number(series)` | '0','1','2','3+' → 0, 1, 2, 3 | `3+` becomes 3 (a lower bound) |
| `credit_history_to_label(series)` | 1.0/0.0 → "1"/"0" | Treats the flag as a category; keeps missing values missing |
| `add_engineered_features(df)` | → df + DependentsNumeric, TotalIncome, CoapplicantIncomeShare, IncomePerDependentUnit | **Feature engineering lives here.** Unknown income stays NaN, never 0 |
| `prepare_model_input(df)` | any table with the raw columns → exactly the 9 model columns | Called on the full data in `train.py` **and** on the one-row form input in `app.py`, so both go through the same path |
| `build_preprocessor(drop_first_category)` | → `ColumnTransformer` | **Imputation and encoding:** `SimpleImputer(median)` for numbers; `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore")` for categories; `drop="first"` for Linear Regression |
| `make_input_frame(values)` | dict → 1-row DataFrame | Converts the form values into a table |
| `validate_applicant_input(values, allowed, terms)` | → list of problems | Rejects non-numbers, negatives, zero total income, unknown categories and unknown terms |
| `out_of_range_warnings(values, bounds)` | → list of warnings | Warns when incomes are outside the training min–max |

### `train.py`: run once to produce all results
| Function | Purpose |
|---|---|
| Constants `RANDOM_STATE=42`, `TEST_SIZE=0.2`, `CV_FOLDS=5`, `SIMPLICITY_TOLERANCE=0.01`, `SCORING`, `DECISION_TREE_GRID`, `RANDOM_FOREST_GRID` | All experiment settings in one place |
| `regression_metrics(y_true, y_pred)` | **Metric calculation:** MAE, MSE, RMSE (√MSE), R², MAPE (non-zero actuals only, ×100) |
| `make_pipeline(estimator, drop_first)` | `Pipeline([("preprocess", …), ("model", estimator)])` |
| `inspect_raw_data(raw)` | Prints shape, dtypes, sample rows, summaries, category counts and missing values |
| `create_eda_outputs(df, raw_missing)` | Saves the 8 EDA PNGs and the missing/descriptive/outlier CSVs; returns `eda_facts` |
| `eda_facts(df)` | Real numbers (medians, correlations, group medians) stored in `metadata.json` |
| `cross_validate_fixed(pipeline, X, y, cv)` | 5-fold CV for the baseline and Linear Regression (same folds as the grid search) |
| `grid_search(pipeline, grid, X, y, cv, name)` | **Tuning:** `GridSearchCV(..., scoring=SCORING, refit="mae")`; saves the full grid table to `artifacts/grid_search_*.csv` |
| `select_model(cv_table)` | Lowest CV MAE, with a 1% simplicity tie-breaker (Linear < Tree < Forest) |
| `linear_coefficients(pipeline)` | **Coefficients** with reference categories and readable steps → `linear_coefficients.csv` |
| `tree_importance(pipeline, name)` | **Feature importance** (`feature_importances_`) → `feature_importance.csv` |
| `input_bounds_and_defaults(train_rows)` | Training min/max/median and categories → used by the form |
| `main()` | Runs everything in order; **model training** happens in steps 5–6; **model persistence** is `joblib.dump` in step 11, which reloads the file and checks the predictions are identical |

### `charts.py`
Every chart is a function that takes data and returns a Matplotlib figure. `train.py` saves the figures as PNGs in `outputs/plots/`, and `app.py` draws them live, so the saved report charts and the dashboard always match.

- **Shared style:** the constants `BLUE`, `LIGHT_BLUE`, `SLATE`, `SLATE_LIGHT`, `SLATE_DARK` and `HIGHLIGHT` hold the palette. `FIG_SIZE = (5.2, 2.6)` inches is the size of every grid chart; small inches keep the text readable once Streamlit shrinks the image into a half-width column. `sns.set_theme(..., rc={...})` sets fonts, left-aligned bold titles and removes the top/right borders. `new_figure()` creates a figure with `layout="constrained"` so labels are not cut off.
- **EDA charts:** `plot_loan_amount_histogram`, `plot_outlier_boxplots`, `plot_income_vs_loan`, `plot_loan_by_category`, `plot_correlation_heatmap`.
- **Model charts:** `plot_test_mae_by_model`, `plot_model_comparison`, `plot_train_vs_cv`, `plot_actual_vs_predicted`, `plot_residuals`, `plot_feature_importance`, `plot_linear_coefficients`.
- **Prediction chart:** `plot_prediction_in_context`.
- **Helpers:** `category_labels` (text categories, missing → "Missing"), `display_label` (e.g. Credit_History "1" → "1 (meets)"), `group_summary` (count/median/mean per category), `correlation_columns`, `save_figure`.

### `app.py`: Streamlit dashboard (**app display**)
| Part | Purpose |
|---|---|
| `load_json`, `load_csv`, `load_dataset` (`@st.cache_data`) and `load_model` (`@st.cache_resource`) | Read the files once and cache them; the file modification time is part of the cache key |
| `artifacts_ready()`, `dataset_ready()` | Show a clear error with the exact command if files are missing (plus a verified download button for the data) |
| `selected_and_baseline(metrics)` | Picks the selected-model row and the mean-baseline row from `model_metrics.csv` |
| `show_chart(fig)` and `chart_grid(left, right, left_note, right_note)` | Draw a figure with `st.pyplot`; place two charts side by side with `st.columns(2)` and a one-sentence `st.caption` under each |
| `category_note(df, column)` | Builds the "Median loan amount: …" sentence from `charts.group_summary` |
| `overview_page()` | Section 1: title, one-sentence purpose, 4 KPI cards (`st.metric`), 2 × 2 chart grid, two-sentence findings |
| `data_analysis_page()` | Section 2: 4 KPI cards, `st.pills` property-area filter, 7 charts with notes, missing-values table, 3 expanders |
| `metrics_table(metrics)` | Builds the comparison table and highlights the selected row with a pandas `Styler` |
| `model_comparison_page()` | Section 3: KPI cards with deltas vs baseline, selection reason (`st.info`), table, 4 charts, CSV download, 4 expanders |
| `entered_summary(values)` and `engineered_table(engineered)` | The one-line "Entered:" summary, and the 3-row engineered-feature table shown in an expander |
| `loan_prediction_page()` | Section 4, **prediction:** `st.form` → `validate_applicant_input` → `make_input_frame` → `prepare_model_input` → `model.predict` → large result number, summary line, expanders, download |
| `SECTIONS` dict + `st.sidebar.radio` | Exactly four sections; the first (Overview) is the default |

### `download_data.py`
`sha256_of(path)`, `download(url, destination)` and `main()` fetch the CSV from the publisher (with the verified mirror as a fallback) and accept it only if the SHA-256 matches.

### `tests/test_project.py`
25 `unittest` tests: feature formulas, validation, artifact consistency, metric recomputation, reproducibility of the saved model, unseen categories, and Streamlit `AppTest` checks: exactly four sections with Overview first, each section renders its charts without errors, Overview KPIs match the artifacts, the Overview findings quote ApplicantIncome's r, empty filter handling, Model Comparison download, and valid and invalid predictions.

**Where to look if the examiner asks you to show…**
- dataset loading → `preprocessing.load_raw_data`
- imputation and encoding → `preprocessing.build_preprocessor`
- training and tuning → `train.main` steps 5–6, `train.grid_search`
- metrics → `train.regression_metrics`
- feature importance → `train.tree_importance`, `train.linear_coefficients`
- saving the model → `joblib.dump` in `train.main` step 11
- prediction → `app.loan_prediction_page`
- charts → `charts.py` (one function per chart; see section C2)
- display → `app.py` page functions and `chart_grid`

---

## C2. Dashboard sections and every graph

**Design idea:** graph first, explanation second. Numbers and charts are visible; theory (formulas, algorithms, cross-validation, source details) is inside collapsed `st.expander` sections. Every number on screen is read from `artifacts/` or computed from the real data at run time. Navigation: `st.sidebar.radio` with four options; `SECTIONS[section]()` calls the matching page function.

### Section 1: Overview (`overview_page`), the default landing page
| Element | What it shows (real values) | Why it is there | Code |
|---|---|---|---|
| KPI: Usable applicants | 592 (614 raw − 22 missing targets) | Size of the data actually modelled | `st.metric`, value from `metadata.json → cleaning.usable_rows` |
| KPI: Average loan amount | 146.4 dataset units (median 128 in the tooltip) | Typical size of the target | `metadata.json → eda_facts.loan_amount.mean` |
| KPI: Selected model | Random Forest | Which model the app uses | `model_metrics.csv` row where `selected` is True |
| KPI: Held-out R² | 0.230 | Honest test performance (not accuracy) | `test_r2` of the selected row |
| Histogram | Right-skewed loan amounts with median and mean lines | Shows the target's shape and why the mean > median | `charts.plot_loan_amount_histogram` (`ax.hist` + `ax.axvline`) |
| Scatter | ApplicantIncome vs LoanAmount, r = 0.57, dashed least-squares line (the combined-income version, r = 0.62, is on Data Analysis) | The brief asks for applicant income vs loan amount; income is the strongest signal | `charts.plot_income_vs_loan(df, "ApplicantIncome")` (`ax.scatter` + `np.polyfit(..., 1)`) |
| Boxplot by property area | Medians 133 / 128 / 120 with group sizes in the labels | A categorical factor and its (small) effect | `charts.plot_loan_by_category(df, "Property_Area")` (`sns.boxplot`) |
| Model bars | Test MAE: baseline 45.8, Linear 36.5, Tree 33.5, Forest 32.2 (blue = selected) | ML vs the naive baseline at a glance | `charts.plot_test_mae_by_model` (`ax.barh` + `ax.bar_label`) |
| Findings | Two sentences built with f-strings from `metadata.json` and the metrics (they quote ApplicantIncome's r = 0.57 to match the scatter) | One-line summary for the examiner | `st.markdown` in `overview_page` |

### Section 2: Data Analysis (`data_analysis_page`)
| Element | What it shows | Code |
|---|---|---|
| KPI cards | 614 raw, 592 usable, 7 of 13 columns with gaps, 0 duplicates | `st.metric` from the cleaning report |
| Property area filter | `st.pills` (multi-select); the caption shows "Showing n of 592"; an empty selection shows a warning; the model is never retrained | `view = df[df["Property_Area"].isin(chosen)]` |
| 1. Loan amount distribution | Histogram; median 128 < mean 146.4; IQR 100–168 | `plot_loan_amount_histogram` |
| 2. Outlier check | Two boxplots: 39 loan amounts and 48 total incomes above the 1.5 × IQR whisker (kept, not deleted) | `plot_outlier_boxplots` (`plt.subplots(1, 2)` + `sns.boxplot`) |
| 3. Income vs loan amount | TotalIncome (applicant + coapplicant) scatter with least-squares line, r = 0.62 | `plot_income_vs_loan(view)` (default column TotalIncome) |
| 4. By property area | Boxplots; medians 133 / 128 / 120 | `plot_loan_by_category(view, "Property_Area")` |
| 5. By education | Graduate median 132 vs Not Graduate 115 | `plot_loan_by_category(view, "Education")` |
| 6. By credit history | Medians 125 (0) / 128 (1) / 130 (missing). The flag barely relates to size; in this data it is linked to approval (8.2% approved when 0 vs 80.1% when 1), which is not modelled | `plot_loan_by_category(view, "Credit_History")` |
| 7. Correlation heatmap | Lower triangle of Pearson r for 8 numeric fields (incl. the 3 engineered ones); TotalIncome r = 0.62 with LoanAmount | `plot_correlation_heatmap` (`sns.heatmap` with an `np.triu` mask) |
| Missing-values table | Credit_History 50, Self_Employed 32, LoanAmount 22, Dependents 15, Loan_Amount_Term 14, Gender 13, Married 3 | `preprocessing.missing_values_summary` + `st.dataframe` |
| Expanders | Dataset preview (first 50 rows + summary), engineered-feature formulas, source/units/limitations | `st.expander` |

### Section 3: Model Comparison (`model_comparison_page`)
| Element | What it shows | Code |
|---|---|---|
| KPI cards | Selected model; test MAE 32.15, RMSE 53.29, R² 0.230, MAPE 30.45%; arrows = change from the mean baseline (e.g. MAE −13.65) | `st.metric(..., delta=..., delta_color="inverse")`; "inverse" makes a decrease green because lower error is better |
| Selection reason | "Lowest CV MAE on the 473 training rows" with every model's CV MAE | `st.info` built from `model_metrics.csv` |
| Metrics table | MAE, MSE, RMSE, R², MAPE and CV MAE for all four rows; selected row highlighted | `metrics_table` (pandas `Styler.apply` sets a background colour) |
| Test error by model | Grouped MAE/RMSE bars; shaded band behind the selected model | `plot_model_comparison` (`ax.bar` + `ax.axvspan`) |
| Actual vs predicted | 119 test points vs the y = x line; 8 of 9 loans above 200 are under-predicted | `plot_actual_vs_predicted` |
| Residuals | Residual = actual − predicted vs prediction; median error 17.8, 69% within 30 units, 3 misses over 150 | `plot_residuals` |
| Feature importance | Random Forest: TotalIncome 0.826, then CoapplicantIncomeShare 0.063, IncomePerDependentUnit 0.062 | `plot_feature_importance` (reads `feature_importance.csv`) |
| CSV download | The 119 held-out predictions | `st.download_button` with `predictions.csv` |
| Expanders | Cross-validation and tuning (CV table, best parameters, training-vs-CV-vs-test chart), metric definitions, how the algorithms work, Decision Tree importance and linear coefficients | `plot_train_vs_cv`, `plot_linear_coefficients` |

### Section 4: Loan Prediction (`loan_prediction_page`)
| Element | What it does | Code |
|---|---|---|
| Left: form | Two incomes (`st.number_input`), dependents and loan term (`st.selectbox`), education, self-employed, credit history and property area (horizontal `st.radio`), one **Predict Loan Amount** button | `st.form` so nothing runs until the button is pressed |
| Validation | Errors for negative incomes, zero total income, unknown categories or terms; no prediction is shown | `preprocessing.validate_applicant_input` |
| Right: result card | Small label "Predicted historical loan amount" and the number as the largest element, e.g. **141.6** for incomes 4,500 + 1,500 with the default categories | `model.predict(prepare_model_input(make_input_frame(values)))`; shown with `st.title(":blue[141.6]", anchor=False)` inside `st.container(border=True)`; `st.title` is Streamlit's largest native text style, so no custom HTML/CSS is needed |
| Caption | Model name, units, typical test error ±32.2 (the real test MAE; not a confidence interval) | `metadata.json → selected_model_test_metrics` |
| Range warning | Appears if an income is outside the training range (extrapolation) | `preprocessing.out_of_range_warnings` |
| Entered summary | One line, e.g. "Applicant income 4,500 · coapplicant income 1,500 · 0 dependents · Graduate · …" | `entered_summary` + `st.markdown` |
| Expander: engineered features | TotalIncome 6,000, CoapplicantIncomeShare 0.25, IncomePerDependentUnit 6,000 with their formulas | `engineered_table` + `st.table` |
| Expander: compare with historical loans | The label states the percentile (141.6 is above 63% of the 592 loans); inside, a histogram with the estimate marked | `plot_prediction_in_context` |
| CSV download | This single prediction | `st.download_button` |

The result is kept in `st.session_state["last_prediction"]` so it stays visible while you scroll. Nothing is written to disk.

---

## D. Mathematical revision sheet

- **Simple linear regression:** ŷ = b0 + b1·x. One input. Teaching extra in this project: LoanAmount = 88.27 + 0.00843 × TotalIncome (training rows), test R² 0.137.
- **Multiple linear regression:** ŷ = b0 + b1x1 + … + bnxn. Each coefficient is the change in ŷ for a one-unit change in that input **while the others are held fixed**.
- **Ordinary Least Squares (OLS):** chooses b0…bn to minimise the **sum of squared residuals** Σ(yᵢ − ŷᵢ)².
- **Residual:** actual − predicted (the sign used in `predictions.csv`). A positive residual means under-prediction.
- **Decision tree regression:** tries splits like "TotalIncome ≤ t". It keeps the split that most reduces the squared error (equivalently, makes each side's loan amounts most similar), repeats, and predicts the **mean** of the leaf. `max_depth` limits the number of levels, `min_samples_split` is the minimum number of rows needed to split a node, and `min_samples_leaf` is the minimum number of rows in each leaf.
- **Random forest:** B trees, each trained on a **bootstrap sample** (rows drawn with replacement) and optionally on a random subset of features at each split. The prediction is the **average** of the trees.
- **Bagging:** bootstrap aggregating, i.e. training on bootstrap samples and averaging. Averaging many noisy but different trees reduces **variance**.
- **Bias vs variance:** bias is error from a model that is too simple (underfitting); variance is error from a model that is too sensitive to the particular training sample (overfitting). The unpruned tree here had training MAE 15.7 but CV MAE 51.8, which is high variance.
- **Train/test split:** the test rows are held back to estimate performance on unseen data.
- **K-fold cross-validation:** split the training rows into k = 5 parts; train on 4 and validate on 1, five times; then average. This gives a more stable estimate than one split and is used for model choice.
- **Data leakage:** information the model would not have at prediction time (for example `Loan_Status`, or statistics computed on the test rows) leaking into training, which makes scores look better than they really are.
- **One-hot encoding:** one 0/1 column per category. With an intercept, one category per variable is dropped (the *reference*) to avoid perfect collinearity (the dummy-variable trap).
- **Median / mode imputation:** fill a missing number with the training median (robust to outliers) and a missing category with the training's most frequent value.
- **Pearson correlation r:** ranges from −1 to +1 and measures **linear** association. r(TotalIncome, LoanAmount) = 0.625. Correlation does not mean causation.
- **MAE** = (1/n)Σ|yᵢ − ŷᵢ|, in target units.
- **MSE** = (1/n)Σ(yᵢ − ŷᵢ)², in squared units.
- **RMSE** = √MSE, in target units; it penalises large errors more than MAE does.
- **R²** = 1 − Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)². 1 is perfect, 0 is as good as predicting the mean, and it can be negative on new data.
- **MAPE** = (100/n)Σ|yᵢ − ŷᵢ|/|yᵢ|, only for yᵢ ≠ 0 (all 119 test amounts are non-zero).

**Hand-worked illustration (made-up numbers, unrelated to the project results).** Actual = [10, 20, 30] and predicted = [12, 18, 35].
- Residuals (actual − predicted) = [−2, +2, −5], so the absolute errors are [2, 2, 5].
- MAE = (2 + 2 + 5)/3 = **3.0**
- MSE = (4 + 4 + 25)/3 = **11.0**
- RMSE = √11 ≈ **3.317**
- MAPE = (2/10 + 2/20 + 5/30)/3 × 100 = (20% + 10% + 16.7%)/3 ≈ **15.6%**
- R²: the mean is 20, so SST = 100 + 0 + 100 = 200 and SSE = 33, giving R² = 1 − 33/200 = **0.835**

---

## E. Probable viva questions and short answers (58)

**Problem and data**
1. **Why is this regression, not classification?** The target `LoanAmount` is a continuous number (9 to 700), not a category.
2. **What is the target and what are the features?** The target is `LoanAmount`. The model features are TotalIncome, CoapplicantIncomeShare, IncomePerDependentUnit, DependentsNumeric, Loan_Amount_Term, Education, Self_Employed, Credit_History and Property_Area.
3. **What is the source of the data?** The Analytics Vidhya "Loan Prediction III" practice problem training file, downloaded from the publisher's S3 URL and verified by SHA-256 (it matches an independent GitHub copy).
4. **What do LoanAmount and its units mean?** It is the loan amount recorded in the application data, documented as "in thousands". The currency is not stated, so I don't add ₹ or $. It is not documented whether it is the requested or the sanctioned amount.
5. **What does Credit_History mean?** It is a flag: 1 means the credit history "meets guidelines", 0 means it does not. It is not a credit score.
6. **Does the dataset contain employment history or debts?** No. Self_Employed is only a Yes/No employment category; there is no employment duration, debt or credit score.
7. **How many rows did you use and why not all 614?** 592. Twenty-two rows had no LoanAmount, and you cannot train or evaluate on a missing target.
8. **Why not impute the missing target values?** Imputed targets would be invented answers. The model would learn from my guesses and the metrics would be dishonest.
9. **Were there duplicates?** No exact duplicate rows (0) and no repeated Loan_IDs (0).
10. **What about outliers?** The 1.5 × IQR rule flags 39 loans above 270. I kept them because large loans and high incomes are plausible, not errors. Deleting them just to improve R² would be manipulation.
11. **Why exclude Loan_Status?** It is the approval decision, which is made *after* the application, so using it would be leakage. It is also a different question (classification).
12. **Why exclude Loan_ID?** It is just an identifier and carries no meaning; it could only cause spurious patterns.
13. **Why not use gender or marital status?** They are sensitive personal attributes. Using them could encode historical bias, and they aren't needed for an educational demo.

**Preprocessing and features**
14. **How did you handle missing inputs?** Inside the Pipeline: numeric columns get the training median, categorical columns the training's most frequent value. For example, a missing Credit_History becomes "1".
15. **Why median and not mean?** Incomes are strongly right-skewed (max 81,000), and the median is not dragged by extreme values.
16. **What is one-hot encoding and why not number the categories 0, 1, 2?** It gives each category its own 0/1 column. Numbering Rural/Semiurban/Urban as 0/1/2 would invent an order and equal spacing that don't exist.
17. **What is the reference category and why drop it?** For Linear Regression I drop the first category (Graduate, Self_Employed = No, Credit_History = 0, Rural). With an intercept, keeping every dummy creates perfect collinearity. The coefficients are then differences from the reference.
18. **What are your three engineered features?** TotalIncome = Applicant + Coapplicant income; CoapplicantIncomeShare = Coapplicant / Total; IncomePerDependentUnit = Total / (Dependents + 1).
19. **Their limitations?** Income units are unknown; `3+` dependents is coded as 3; the per-dependent figure is only a proxy, not disposable income; the share is undefined when the total is 0 (left missing).
20. **Why not keep both raw incomes and TotalIncome?** In linear regression TotalIncome would be an exact linear combination of the two (perfect collinearity). I keep TotalIncome plus the share, which carries the same information without redundancy.
21. **Did you scale the features? Why not?** No. OLS predictions are unchanged by rescaling, and tree splits don't depend on scale. Scaling matters for distance or gradient methods such as KNN, SVM or neural networks, which aren't used here.
22. **What is data leakage and where did you prevent it?** Using information that isn't available at prediction time, or test information during training. I excluded `Loan_Status`, never used LoanAmount in a feature, fitted the imputer and encoder on training folds only (inside the Pipeline), and touched the test set only once, after selection.
23. **Why was creating features before the split not leakage?** Each feature is a fixed formula of the same row and learns nothing from other rows.

**Split, CV and tuning**
24. **Why 80/20 and what does random_state=42 do?** 80/20 is a common balance for a small dataset (473 train / 119 test). random_state fixes the random shuffle so the split, and therefore the results, can be reproduced exactly.
25. **Why cross-validation?** One validation split is noisy with so little data. 5-fold CV averages over 5 different validation parts, giving a steadier estimate for choosing models.
26. **Why GridSearchCV?** It tries every combination in a small grid, evaluates each with the same 5-fold CV, and refits the best one on all training rows.
27. **What did you tune and what won?** Decision Tree: max_depth, min_samples_split, min_samples_leaf; best `max_depth=3, min_samples_leaf=5, min_samples_split=2`. Random Forest: n_estimators, max_depth, min_samples_leaf, max_features; best `n_estimators=50, max_depth=4, min_samples_leaf=2, max_features=1.0`.
28. **Why is the CV score negative in scikit-learn?** scikit-learn always *maximises* a score, so error metrics are reported as negative numbers (`neg_mean_absolute_error`). I flip the sign back for display.
29. **Why select by MAE?** It is in loan-amount units and easy to explain ("off by about 39 on average in CV"), and it is less dominated by the few huge loans than RMSE. RMSE and R² are reported too.
30. **Did you use the test set to choose the model?** No. Selection used only training-fold CV; the test metrics were computed afterwards, once.

**Models**
31. **What is OLS?** It chooses the coefficients that minimise the sum of squared residuals.
32. **Interpret one linear coefficient.** TotalIncome: +6.94 predicted LoanAmount units per +1,000 income units, other inputs fixed. Self_Employed = Yes: +18.36 compared with No.
33. **Assumptions of linear regression?** A linear relationship, independent errors, constant error variance and no perfect multicollinearity. Here the relationship isn't fully linear and the errors grow with income, which is one reason the trees did better.
34. **How does a regression tree choose a split?** It tries thresholds and picks the one that most reduces the squared error, then predicts the mean loan amount in each leaf.
35. **Why is a deep single tree risky?** It memorises noise. The unpruned tree had training MAE 15.69 but CV MAE 51.81.
36. **What is a random forest and how is it related to bagging?** Many trees, each fitted on a bootstrap sample, with their predictions averaged. That is bagging (Unit VI). Random feature subsets at each split are an optional extra; here CV preferred `max_features=1.0`, i.e. all features, which is plain bagged trees.
37. **Why can a forest beat a single tree?** Averaging many different trees cancels part of their individual errors and reduces variance: CV MAE 39.47 vs 42.32.
38. **What is the bias-variance trade-off?** A simple model has high bias (underfits); a complex one has high variance (overfits). Depth limits, leaf sizes and averaging trade a little bias for much less variance.

**Results and metrics**
39. **Which model won and by which criterion?** Random Forest, with the lowest mean 5-fold CV MAE (39.47 ± 3.01) on training data.
40. **What are its test results?** MAE 32.15, MSE 2839.72, RMSE 53.29, R² 0.230, MAPE 30.45%. The baseline had MAE 45.80 and R² −0.057.
41. **Explain MAE, MSE, RMSE, R² and MAPE in one line each.** MAE: average absolute error. MSE: average squared error. RMSE: √MSE, back in units, punishing big misses. R²: variance explained relative to the mean. MAPE: average percentage error.
42. **Why compare RMSE with MAE?** RMSE (53.3) is much bigger than MAE (32.2), which shows that a few large errors exist (median absolute error is only 17.8).
43. **Why can R² be negative?** If predictions are worse than always predicting the actual test mean. The mean baseline predicts the *training* mean (149.3) while the test mean is 134.8, so its test R² is −0.057.
44. **Is R² 0.23 "23% accuracy"?** No. R² is not accuracy. It means the model explains about 23% of the variance on this test set (44% in CV). Accuracy is a classification metric.
45. **Why is test MAE lower than CV MAE?** By chance, the test rows contain fewer extreme loans (test std 61.0, max 436; training std 90.6, max 700). With 119 rows the test numbers are noisy.
46. **What does your residual plot show?** Residuals spread around zero but fan out. Large loans are under-predicted (8 of 9 loans above 200) and small ones over-predicted (28 of 30 below 100); predictions shrink towards typical amounts.
47. **Any negative predictions?** No model produced a negative amount on the test set. Forest predictions range from 68.1 to 416.8.

**Explanation and limitations**
48. **Which inputs matter most?** TotalIncome dominates: forest importance 0.826 and r = 0.625. Next come CoapplicantIncomeShare (0.063) and IncomePerDependentUnit (0.062). Each categorical column is below 0.011.
49. **Does high importance mean income *causes* larger loans?** No. Importance describes what the model relies on, not cause and effect, and it says nothing about fairness.
50. **Main limitations?** Small data (592 rows); missing key variables (property value, debt, credit score); undocumented units; uncertain whether the amount is requested or sanctioned; modest R²; historical bias; a single random split.

**Dashboard and deployment**
51. **How does Streamlit work? Do you need a separate backend?** Streamlit reruns the Python script top to bottom on every interaction and turns the widgets into a web page. The same Python process runs the model, so no Flask, FastAPI or JavaScript is needed.
52. **What exactly happens when "Predict Loan Amount" is clicked?** The form values go into a dict → `validate_applicant_input` → `make_input_frame` (a 1-row DataFrame) → `prepare_model_input` (same engineered features as training) → `model.predict` on the saved pipeline (imputer → one-hot → Random Forest) → the amount is shown with the model name and limitations. Out-of-range incomes trigger a warning.
53. **Why save the model with joblib, and why not retrain in the app?** joblib stores the whole fitted pipeline efficiently, so the app predicts instantly and exactly like the trained model. Retraining on every click would be slow and could change results. The app loads only the locally created file, because pickle-based files from unknown sources can run code.
54. **How are an unseen category or an out-of-range value handled?** The form only offers training categories and validation rejects others. Even so, `OneHotEncoder(handle_unknown="ignore")` turns an unknown category into all zeros instead of crashing (tested). Out-of-range incomes produce a warning; a tree model cannot extrapolate beyond the amounts it saw.
55. **Why isn't the prediction proof of eligibility, and how will you deploy later?** It only reproduces historical recorded amounts, with no lending policy, affordability or approval logic. Deployment comes later, after review: push to GitHub, connect Streamlit Community Cloud with `app.py` and `requirements.txt`, and fetch the data from the original source instead of redistributing it.
56. **Why is the dashboard graph-first, and where did the explanations go?** Examiners should grasp the data and results in about 30 seconds, so KPIs and charts come first and each chart has one computed sentence. Formulas, algorithm descriptions, cross-validation details and data limitations are in collapsed expanders, the README and this guide.
57. **Why does the Overview use only four charts?** Each answers one question: what the target looks like (histogram), how loan size moves with applicant income (scatter), whether a category matters (property area), and whether ML beats the baseline (model bars).
58. **How is the selected model highlighted?** It is blue in the bar charts, has a shaded band in the grouped chart, and its table row has a light-blue background (pandas `Styler`). The other models stay visible for comparison.

---

## F. Live demonstration script (3–5 minutes)

1. **Start (30 s).** In a terminal in the project folder: `source .venv/bin/activate`, then `python -m streamlit run app.py`. Open the URL printed in the terminal (normally http://localhost:8501; use `--server.port 8502` if 8501 is busy).
2. **Overview (45 s).** Read the one-sentence purpose. Point to the 4 KPIs: 592 applicants, average loan 146.4 (dataset units), Random Forest, held-out R² 0.230 (say "not accuracy"). Then the 4 charts: skewed target, applicant income r = 0.57, small property-area differences, model bars (baseline 45.8 → forest 32.2).
3. **Data Analysis (60 s).** Point to the outlier boxplots (39 loans, 48 incomes above the whisker, kept). Show the heatmap (TotalIncome strongest) and the missing-values table. Click the "Urban" pill to remove it: the row count changes to 401 and the model is untouched. Click it again.
4. **Model Comparison (60 s).** Read the KPI arrows (MAE −13.65 vs baseline). Read the "Why Random Forest?" box (lowest CV MAE). Explain MAE in one sentence. Show actual vs predicted (large loans under-predicted) and the importance chart (TotalIncome ≈ 0.83). Open "How the model was selected" to show the best parameters and the overfitting chart.
5. **Loan Prediction (60 s).** Enter applicant income 4500 and coapplicant income 1500, keep the defaults (0 dependents, 360 months, Graduate, not self-employed, credit history Yes, Semiurban) → **Predict Loan Amount**. Recorded result: **141.6** (the large blue number). Read the one-line "Entered" summary, then open "Engineered features used by the model" (TotalIncome 6,000, share 0.25) and "Compare with the 592 historical loans" (above 63%). Then set both incomes to 0 and predict again to show the validation error.
6. **Download (20 s).** On Model Comparison, click "Download test-set predictions (CSV)" and mention the residual sign (actual − predicted).

**Fallback if the laptop or app fails.** Open `outputs/screenshots/` (real screenshots captured from the running redesigned app on 26 Dec 2026) and `outputs/plots/`, and say clearly: *"These are saved outputs from my earlier run, not a live demo."* You can also show `artifacts/model_metrics.csv` and run `python -m unittest discover -s tests -v`.

---

## G. Rapid revision

### One-page cheat sheet
| Item | Value |
|---|---|
| Task | Supervised regression; target `LoanAmount` (dataset units, "thousands", no currency) |
| Data | Analytics Vidhya Loan Prediction III training file; 614 → 592 rows (22 missing targets) |
| Excluded | Loan_ID, Loan_Status (leakage), Gender, Married (sensitive) |
| Engineered | TotalIncome; CoapplicantIncomeShare; IncomePerDependentUnit |
| Preprocessing | median imputation (numbers); mode + one-hot (categories); no scaling; fitted on training data only |
| Split / CV | 80/20, random_state 42 (473/119); KFold 5, shuffle, seed 42 |
| Models | Mean baseline, Linear Regression, Decision Tree, Random Forest |
| Tuning | GridSearchCV, scoring = neg MAE; DT 16 and RF 24 combinations |
| Winner | Random Forest (CV MAE 39.47 ± 3.01); n_estimators 50, max_depth 4, min_samples_leaf 2, max_features 1.0 |
| Test | MAE 32.15 · MSE 2839.72 · RMSE 53.29 · R² 0.230 · MAPE 30.45% (baseline MAE 45.80, R² −0.057) |
| Top feature | TotalIncome (importance 0.826; r = 0.625) |
| App | `python -m streamlit run app.py`; Overview · Data Analysis · Model Comparison · Loan Prediction; saved joblib pipeline; no retraining |

### 10 harder follow-up questions
1. **If income is so important, why is R² only 0.23 on test?** At the same income, loan amounts vary a lot (≈14,600 → 436 vs ≈14,900 → 70) because of factors the data doesn't contain, such as property price, savings and lender policy.
2. **Would a log transform of LoanAmount help?** Possibly, since the target is right-skewed (skewness 2.68). But metrics would then have to be computed on the back-transformed scale and compared fairly. I kept the original scale for simplicity; this is a sensible next experiment.
3. **Why does CV prefer `max_features=1.0` over "sqrt"?** With only one dominant feature, forcing random subsets often hides TotalIncome from a split, which weakens each tree (best sqrt CV MAE 40.57 vs 39.47).
4. **Impurity-based importance has a known bias. What is it?** It can favour continuous, high-cardinality features. Permutation importance would be a check, but it is outside the requested scope.
5. **Is your linear model's Dependents coefficient (+12.6) reliable?** Treat it with caution. DependentsNumeric, TotalIncome and IncomePerDependentUnit are related (r = 0.74 between TotalIncome and IncomePerDependentUnit), so individual coefficients can be unstable.
6. **How would you get a confidence interval for the test MAE?** By bootstrapping the 119 test residuals, or by repeating CV with different seeds. It isn't done here.
7. **Why not a grouped or time-based split?** There are no repeated applicants (0 duplicate IDs) and no dates, so a random split is valid.
8. **What happens to a missing Credit_History at prediction time?** It is imputed with the training mode "1", which is an assumption. A separate "Missing" category would be an alternative.
9. **Could the model be unfair even without gender as an input?** Yes. Other features, such as income or property area, can act as proxies for sensitive attributes, and the history may itself contain bias.
10. **Why does the mean baseline have a negative test R²?** It predicts the training mean (149.3), while the test mean is 134.8. R² compares against the test mean, so a constant at the wrong level is worse than R² = 0.

### What I must genuinely practise before the viva
- [ ] Rerun the full flow myself: create the venv, `python download_data.py`, `python train.py`, the tests, `streamlit run`.
- [ ] Open each `.py` file and explain every function in my own words, without reading this guide.
- [ ] Recompute MAE and RMSE by hand for 3 rows of `artifacts/predictions.csv`.
- [ ] Explain one coefficient, one tree split and why the forest averages.
- [ ] Do the demo script twice with a timer (under 5 minutes).
- [ ] Be able to say clearly what the model **cannot** do (eligibility, approval, causation).
- [ ] Follow the university's rules on declaring AI assistance used in building the project.
