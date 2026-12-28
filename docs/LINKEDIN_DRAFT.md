# LinkedIn draft (NOT posted)

> Status: draft for later. Post only after the project has been reviewed and, if desired, published. The repository and app links below are placeholders until they really exist. Attach 1–2 real screenshots from `outputs/screenshots/` (for example `01_overview_1440x900.png` and `07_prediction_valid_1440x900.png`).

---

For my INT234 Predictive Analytics course project at Lovely Professional University, I built an end-to-end **loan amount regression** project in Python.

📊 **Data:** the public Loan Prediction dataset from Analytics Vidhya (614 applications; 592 with a recorded loan amount).

🔧 **What I did**
• Cleaned the data without imputing the target, and handled missing inputs with training-only median/mode imputation and one-hot encoding in a scikit-learn Pipeline
• Engineered 3 features: total income, co-applicant income share and income per dependency unit
• Left out the approval status (leakage) and gender/marital status (sensitive attributes)
• Compared a mean baseline with Linear Regression, a Decision Tree and a Random Forest, tuned with GridSearchCV and 5-fold cross-validation

📈 **Result:** the Random Forest, chosen on cross-validation before I looked at the test set, reduced the held-out MAE from 45.8 (mean baseline) to 32.2, with R² 0.23 on the test set. Honest takeaway: income is by far the strongest signal, but much of the variation in loan amounts isn't explained by the available columns, and the model under-predicts very large loans.

🖥️ I also built a graph-first **Streamlit** dashboard with four sections (overview, data analysis, model comparison and a prediction form that reuses the same preprocessing). It is an educational demo, not a loan approval tool.

Biggest lessons: avoiding data leakage, the bias-variance trade-off (an unpruned tree overfit badly), and reporting modest results truthfully.

🔗 Code: *[GitHub link pending publication]*
🔗 App: *[Streamlit app link pending deployment]*

#MachineLearning #PredictiveAnalytics #Python #Streamlit #DataScience #Regression #ScikitLearn
