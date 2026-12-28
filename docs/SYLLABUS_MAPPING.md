# INT234 Syllabus Mapping: Project 25, Loan Amount Prediction

The project focuses on **Units I, II and VI**, plus the **decision-tree concept from Unit III**. Note: Unit III teaches decision trees for *classification*. This project uses `DecisionTreeRegressor` and `RandomForestRegressor`, which apply the same splitting and ensemble ideas to a continuous target, using squared error instead of impurity measures such as Gini or entropy.

Clustering (Unit IV), PCA and neural networks (Unit V), and classification metrics (Unit III) are **deliberately not used**. They don't fit a small tabular regression problem, and forcing them in would not add value.

## A. Core syllabus concepts implemented

| Implemented step | Unit / Practical | Where in the project |
|---|---|---|
| Predictive analytics problem framing; supervised vs unsupervised; regression task | Unit I | `README.md` §1; `docs/VIVA_GUIDE.md` §A |
| Exploring data: shape, dtypes, samples, summaries, category counts | Unit I; Practical 1 | `train.inspect_raw_data`; Data Analysis section in `app.data_analysis_page` |
| Handling data: type conversion, duplicates, invalid/missing target removal | Unit I; Practicals 1–2 | `preprocessing.clean_data` |
| Missing data: median (numeric) and most-frequent (categorical) imputation, learned on training data | Unit I; Practical 2 | `preprocessing.build_preprocessor` (SimpleImputer inside the Pipeline) |
| Numeric vs categorical variables; one-hot encoding with reference category | Unit I; Practical 2 | `preprocessing.build_preprocessor` (OneHotEncoder, `drop="first"` for linear) |
| Normalisation discussed (scaling not needed for OLS or trees) | Unit I; Practical 2 | `preprocessing.build_preprocessor` docstring; `README.md` §5 |
| Outlier investigation (IQR, boxplots) | Unit I; Practical 1 | `preprocessing.outlier_summary`; `outputs/outlier_summary.csv`; `charts.plot_outlier_boxplots` → plot `02_outlier_boxplots.png` |
| Feature engineering (3 features) | Unit I (preprocessing) | `preprocessing.add_engineered_features` |
| Correlation analysis | Unit II; Practical 3 | `charts.plot_correlation_heatmap`; `artifacts/train_feature_correlation.csv` |
| Simple linear regression (teaching extra: TotalIncome only) | Unit II; Practical 3 | `train.main` step 10; `metadata.json → teaching_experiments` |
| Multiple linear regression with OLS; coefficients and intercept | Unit II; Practical 3 | `LinearRegression` in `train.main`; `train.linear_coefficients`; `artifacts/linear_coefficients.csv` |
| MAE, MSE, RMSE, R² | Unit II | `train.regression_metrics`; `artifacts/model_metrics.csv` |
| Decision tree (regression form) with depth/leaf controls | Unit III (decision trees); Practical 5 | `DecisionTreeRegressor` + `DECISION_TREE_GRID` in `train.py` |
| Bias-variance trade-off; overfitting check (training vs CV vs test) | Unit VI; Practical 10 | `charts.plot_train_vs_cv`; `artifacts/grid_search_decision_tree.csv` (unpruned tree: training MAE 15.69 vs CV MAE 51.81) |
| Ensemble learning: bagging, random forests | Unit VI; Practical 10 | `RandomForestRegressor` + `RANDOM_FOREST_GRID` in `train.py` |
| Model performance comparison against a baseline | Unit VI; Practical 10 | `DummyRegressor(strategy="mean")`; `charts.plot_model_comparison`, `charts.plot_test_mae_by_model`; Model Comparison section |
| Train/test split and k-fold cross-validation | Units I, VI | `train_test_split` and `KFold(5)` in `train.main` |

## B. Assignment-specific requirements (requested by the project brief, not separate syllabus topics)

| Requirement | Where |
|---|---|
| GridSearchCV hyperparameter tuning | `train.grid_search`; `artifacts/grid_search_*.csv` |
| MAPE | `train.regression_metrics` (`mape_pct`) |
| ≥ 5 EDA visualisations (8 saved, 7 on the dashboard) | `outputs/plots/01`–`08`; Data Analysis section |
| ≥ 3 engineered features | `preprocessing.add_engineered_features` |
| Model-native feature importance / coefficients | `train.tree_importance`, `train.linear_coefficients`; plots 13–15 |
| Prediction results as CSV | `artifacts/predictions.csv` (119 held-out rows) |
| Interactive dashboard with KPIs, EDA, performance and prediction | `app.py`: `overview_page`, `data_analysis_page`, `model_comparison_page`, `loan_prediction_page` (sidebar radio) |
| README, data source documentation, reproducibility | `README.md`, `data/README.md`, `download_data.py`, `requirements.txt` |
| LinkedIn draft | `docs/LINKEDIN_DRAFT.md` |

## C. Supporting tools (implementation only, not new modelling techniques)

| Tool | Role |
|---|---|
| pandas, numpy | Data loading, cleaning and arithmetic |
| scikit-learn `Pipeline`, `ColumnTransformer` | Ensures preprocessing is learned on training data only and reused at prediction time |
| matplotlib, seaborn | Charts |
| Streamlit | Python-only web dashboard (no separate backend or JavaScript) |
| joblib | Saving and loading the fitted pipeline |
| unittest (standard library), Streamlit `AppTest` | Verification tests |
| hashlib / urllib (standard library) | Checksum-verified dataset download |

## D. Syllabus topics intentionally not used

| Topic | Reason |
|---|---|
| Logistic regression, KNN, Naive Bayes, SVM, classification metrics | The target is continuous; these are classification tools |
| Polynomial regression | Optional; not needed to meet the minimum model count. The tree models already capture non-linearity |
| K-Means, hierarchical clustering, association rules | Unsupervised; they don't answer a numeric prediction question |
| PCA | Only 9 input columns; no dimensionality problem |
| Neural networks / MLP | Too little data (592 rows) and harder to explain; outside the requested scope |
