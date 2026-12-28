"""All Matplotlib / Seaborn figures used by train.py (saved as PNG) and app.py (shown live).

Every function receives data and returns a Matplotlib Figure. All charts share
one size (FIG_SIZE), one blue/slate palette and the same label style, so the
two-column dashboard grid looks consistent.
"""

import warnings

import matplotlib

matplotlib.use("Agg")  # draw without opening a window

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import StrMethodFormatter

from preprocessing import TARGET

# seaborn 0.13.2 still passes `vert=` to Matplotlib >= 3.11 boxplots; harmless.
warnings.filterwarnings("ignore", message="vert: bool was deprecated", category=DeprecationWarning)

# ---------------------------------------------------------------------------
# One palette and one size for every chart
# ---------------------------------------------------------------------------
BLUE = "#1f5fa8"          # main data colour and the selected model
LIGHT_BLUE = "#9cc3e6"    # second series / other models
HIGHLIGHT = "#e8f1fb"     # background band behind the selected model
SLATE = "#64748b"         # negative values
SLATE_LIGHT = "#cbd5e1"   # baseline / background data
SLATE_DARK = "#334155"    # text and reference lines

FIG_SIZE = (5.2, 2.6)  # inches; small figures keep text readable in a half-width column
DPI = 110
AMOUNT_LABEL = "LoanAmount (dataset units)"
INCOME_LABEL = "TotalIncome (dataset units)"

sns.set_theme(style="whitegrid", rc={
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": 10,
    "axes.edgecolor": SLATE_LIGHT,
    "axes.labelcolor": SLATE_DARK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": SLATE_DARK,
    "xtick.color": SLATE_DARK,
    "ytick.color": SLATE_DARK,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "grid.color": "#e2e8f0",
    "legend.fontsize": 9,
    "legend.frameon": False,
})

CATEGORY_ORDERS = {
    "Education": ["Graduate", "Not Graduate"],
    "Property_Area": ["Rural", "Semiurban", "Urban"],
    "Credit_History": ["0", "1", "Missing"],
    "Dependents": ["0", "1", "2", "3+", "Missing"],
    "Self_Employed": ["No", "Yes", "Missing"],
}
CATEGORY_NAMES = {
    "Education": "education",
    "Property_Area": "property area",
    "Credit_History": "credit history",
    "Dependents": "number of dependents",
    "Self_Employed": "self-employment",
}
DISPLAY_LABELS = {"Credit_History": {"0": "0 (not met)", "1": "1 (meets)"}}
# Short axis labels for the coefficient chart (full wording is in linear_coefficients.csv).
COEFFICIENT_STEPS = {
    "TotalIncome": "per +1,000",
    "CoapplicantIncomeShare": "per +0.10",
    "IncomePerDependentUnit": "per +1,000",
    "DependentsNumeric": "per +1",
    "Loan_Amount_Term": "per +12 months",
}
HEATMAP_NAMES = {
    "CoapplicantIncomeShare": "CoapplicantShare",
    "IncomePerDependentUnit": "IncomePerDepUnit",
    "DependentsNumeric": "Dependents",
    "Loan_Amount_Term": "LoanTerm",
}


def new_figure(size=FIG_SIZE):
    fig, ax = plt.subplots(figsize=size, dpi=DPI, layout="constrained")
    return fig, ax


def save_figure(fig, path):
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _thousands(axis):
    axis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))


def display_label(column, value):
    """Readable label for a category value, e.g. Credit_History '1' -> '1 (meets)'."""
    return DISPLAY_LABELS.get(column, {}).get(value, value)


def category_labels(df, column):
    """Category values as text, with missing values shown as 'Missing'."""
    values = df[column]
    if column == "Credit_History":
        values = values.map({1.0: "1", 0.0: "0"})
    return values.astype("object").where(values.notna(), "Missing").astype(str)


def group_summary(df, column):
    """Count / median / mean of LoanAmount for each category (missing shown)."""
    data = pd.DataFrame({column: category_labels(df, column), TARGET: df[TARGET]})
    table = data.groupby(column)[TARGET].agg(["count", "median", "mean"]).round(1)
    return table.reset_index()


# ---------------------------------------------------------------------------
# Exploratory data analysis
# ---------------------------------------------------------------------------
def plot_loan_amount_histogram(df):
    values = df[TARGET]
    fig, ax = new_figure()
    ax.hist(values, bins=30, color=BLUE, alpha=0.85, edgecolor="white")
    ax.axvline(values.median(), color=SLATE_DARK, linestyle="--", linewidth=1.5,
               label=f"Median {values.median():.0f}")
    ax.axvline(values.mean(), color=SLATE, linestyle=":", linewidth=2,
               label=f"Mean {values.mean():.1f}")
    ax.set_title(f"Loan amount distribution (n = {len(values)})")
    ax.set_xlabel(AMOUNT_LABEL)
    ax.set_ylabel("Applications")
    ax.legend()
    return fig


def plot_outlier_boxplots(df):
    """Side-by-side boxplots of LoanAmount and TotalIncome with outlier counts."""
    fig, axes = plt.subplots(1, 2, figsize=FIG_SIZE, dpi=DPI, layout="constrained")
    for ax, column, label in zip(axes, [TARGET, "TotalIncome"], [AMOUNT_LABEL, INCOME_LABEL]):
        values = df[column].dropna()
        q1, q3 = values.quantile([0.25, 0.75])
        upper = q3 + 1.5 * (q3 - q1)
        above = int((values > upper).sum())
        sns.boxplot(y=values, color=LIGHT_BLUE, linecolor=SLATE_DARK, width=0.4, fliersize=3, ax=ax)
        ax.set_title(f"{column}: {above} above whisker", fontsize=10)
        ax.set_ylabel(label)
        ax.set_xlabel("")
        _thousands(ax.yaxis)
    fig.suptitle(f"Outlier check, 1.5 x IQR rule (n = {len(df)})", x=0.01, ha="left",
                 fontsize=12, fontweight="bold", color=SLATE_DARK)
    return fig


INCOME_AXES = {  # column -> (name used in the title, x-axis label)
    "TotalIncome": ("Total income", "TotalIncome: applicant + coapplicant (dataset units)"),
    "ApplicantIncome": ("Applicant income", "ApplicantIncome (dataset units)"),
}


def plot_income_vs_loan(df, income_column="TotalIncome"):
    """Scatter of an income column against LoanAmount with a least-squares line and Pearson r."""
    name, x_label = INCOME_AXES[income_column]
    data = df[[income_column, TARGET]].dropna()
    fig, ax = new_figure()
    ax.scatter(data[income_column], data[TARGET], s=16, alpha=0.5, color=BLUE, edgecolors="none")
    title = f"{name} vs loan amount (n = {len(data)})"
    if len(data) >= 3:
        r = data.corr().iloc[0, 1]
        slope, intercept = np.polyfit(data[income_column], data[TARGET], 1)  # least-squares line
        xs = np.linspace(data[income_column].min(), data[income_column].max(), 100)
        ax.plot(xs, intercept + slope * xs, color=SLATE_DARK, linestyle="--", linewidth=1.5,
                label="Least-squares line")
        ax.legend(loc="upper left")
        title = f"{name} vs loan amount (r = {r:.2f}, n = {len(data)})"
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(AMOUNT_LABEL)
    _thousands(ax.xaxis)
    return fig


def plot_loan_by_category(df, column, title=None):
    """Boxplot of LoanAmount for each category; group size and median are in the x labels."""
    data = pd.DataFrame({"group": category_labels(df, column).to_numpy(), "amount": df[TARGET].to_numpy()})
    present = set(data["group"])
    order = [c for c in CATEGORY_ORDERS.get(column, sorted(present)) if c in present]
    counts = data["group"].value_counts()
    medians = data.groupby("group")["amount"].median()

    fig, ax = new_figure()
    sns.boxplot(data=data, x="group", y="amount", order=order, color=LIGHT_BLUE,
                linecolor=SLATE_DARK, width=0.5, fliersize=3, ax=ax)
    separator = "\n" if len(order) > 3 else " · "  # many groups -> stack the labels
    ax.set_xticks(range(len(order)), [
        f"{display_label(column, g)}\nn = {counts[g]}{separator}median {medians[g]:.0f}" for g in order])
    ax.set_title(title or f"Loan amount by {CATEGORY_NAMES.get(column, column)}")
    ax.set_xlabel("")
    ax.set_ylabel(AMOUNT_LABEL)
    return fig


def correlation_columns():
    return [
        "ApplicantIncome", "CoapplicantIncome", "TotalIncome", "CoapplicantIncomeShare",
        "IncomePerDependentUnit", "DependentsNumeric", "Loan_Amount_Term", TARGET,
    ]


def plot_correlation_heatmap(df):
    corr = df[correlation_columns()].corr(method="pearson")
    corr = corr.rename(index=HEATMAP_NAMES, columns=HEATMAP_NAMES)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)  # hide the repeated upper half
    cmap = LinearSegmentedColormap.from_list("slate_blue", [SLATE, "#f8fafc", BLUE])
    fig, ax = new_figure(size=(5.2, 3.6))  # taller than the grid size so the 8 x 8 grid stays readable
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap=cmap, vmin=-1, vmax=1,
                linewidths=0.5, linecolor="white", annot_kws={"size": 7.5},
                cbar_kws={"shrink": 0.8, "label": "Pearson r"}, ax=ax)
    ax.set_title(f"Correlation of numeric fields (n = {len(df)})")
    ax.grid(False)
    ax.tick_params(axis="x", rotation=35, labelsize=8)
    ax.tick_params(axis="y", rotation=0, labelsize=8)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right")
    return fig


# ---------------------------------------------------------------------------
# Model evaluation
# ---------------------------------------------------------------------------
def _model_labels(metrics):
    """Two-line model names, e.g. 'Random\nForest\n(selected)', so the x-axis stays readable."""
    names = [m.replace(" ", "\n", 1) for m in metrics["model"]]
    return [f"{n}\n(selected)" if s else n for n, s in zip(names, metrics["selected"])]


def plot_test_mae_by_model(metrics):
    """Overview chart: one horizontal bar of test MAE per model, selected model in blue."""
    colors = [BLUE if s else (SLATE_LIGHT if m == "Mean baseline" else LIGHT_BLUE)
              for m, s in zip(metrics["model"], metrics["selected"])]
    labels = [f"{m} (selected)" if s else m for m, s in zip(metrics["model"], metrics["selected"])]
    fig, ax = new_figure()
    bars = ax.barh(labels, metrics["test_mae"], color=colors, height=0.6)
    ax.bar_label(bars, fmt="%.1f", padding=4, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, metrics["test_mae"].max() * 1.15)
    ax.grid(axis="y", visible=False)
    ax.set_title("Model comparison: test MAE (lower is better)")
    ax.set_xlabel("Mean absolute error on the test set (dataset units)")
    return fig


def plot_model_comparison(metrics):
    """Grouped bars of test MAE and RMSE; the selected model has a shaded band."""
    x = np.arange(len(metrics))
    width = 0.38
    fig, ax = new_figure()
    selected_index = int(np.flatnonzero(metrics["selected"].to_numpy())[0])
    ax.axvspan(selected_index - 0.5, selected_index + 0.5, color=HIGHLIGHT, zorder=0)
    mae = ax.bar(x - width / 2, metrics["test_mae"], width, color=BLUE, label="MAE")
    rmse = ax.bar(x + width / 2, metrics["test_rmse"], width, color=LIGHT_BLUE, label="RMSE")
    for bars in (mae, rmse):
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    ax.set_xticks(x, _model_labels(metrics))
    ax.set_ylim(0, metrics["test_rmse"].max() * 1.3)  # headroom for the legend
    ax.grid(axis="x", visible=False)
    ax.set_title("Test error by model (lower is better)")
    ax.set_ylabel("Error (dataset units)")
    ax.legend(loc="upper center", ncols=2)
    return fig


def plot_train_vs_cv(metrics):
    data = metrics.melt(id_vars="model", value_vars=["train_mae", "cv_mae_mean", "test_mae"],
                        var_name="split", value_name="MAE")
    data["split"] = data["split"].map(
        {"train_mae": "Training fit", "cv_mae_mean": "5-fold CV (training data)",
         "test_mae": "Held-out test"})
    fig, ax = new_figure()
    sns.barplot(data=data, x="model", y="MAE", hue="split",
                palette=[LIGHT_BLUE, BLUE, SLATE], ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", fontsize=7, padding=1)
    ax.grid(axis="x", visible=False)
    ax.set_title("MAE: training fit vs cross-validation vs test")
    ax.set_xlabel("")
    ax.set_ylabel("MAE (dataset units)")
    ax.legend(title="", loc="upper right")
    return fig


def plot_actual_vs_predicted(actual, predicted, model_name):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    fig, ax = new_figure()
    ax.scatter(actual, predicted, s=20, alpha=0.65, color=BLUE, edgecolors="none")
    low = min(actual.min(), predicted.min()) * 0.9
    high = max(actual.max(), predicted.max()) * 1.05
    ax.plot([low, high], [low, high], color=SLATE_DARK, linestyle="--", linewidth=1.5,
            label="Perfect prediction (y = x)")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_title(f"Actual vs predicted: {model_name} (n = {len(actual)})")
    ax.set_xlabel("Actual LoanAmount (dataset units)")
    ax.set_ylabel("Predicted LoanAmount")
    ax.legend(loc="lower right")
    return fig


def plot_residuals(actual, predicted, model_name):
    residuals = np.asarray(actual) - np.asarray(predicted)
    fig, ax = new_figure()
    ax.scatter(predicted, residuals, s=20, alpha=0.65, color=BLUE, edgecolors="none")
    ax.axhline(0, color=SLATE_DARK, linestyle="--", linewidth=1.5, label="Zero error")
    ax.set_title(f"Residuals: {model_name} (actual - predicted)")
    ax.set_xlabel("Predicted LoanAmount (dataset units)")
    ax.set_ylabel("Residual (dataset units)")
    ax.legend(loc="upper right")
    return fig


def plot_feature_importance(importance, model_name, top_n=8):
    data = importance.sort_values("importance", ascending=False).head(top_n).iloc[::-1]
    fig, ax = new_figure()
    bars = ax.barh(data["feature"], data["importance"], color=BLUE, height=0.6)
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax.set_xlim(0, data["importance"].max() * 1.18)
    ax.grid(axis="y", visible=False)
    ax.set_title(f"{model_name}: feature importance (top {len(data)})")
    ax.set_xlabel("Share of the model's total squared-error reduction")
    return fig


def plot_linear_coefficients(coefficients):
    data = coefficients[coefficients["term"] != "Intercept"].copy()
    data["label"] = [
        f"{term} ({COEFFICIENT_STEPS.get(term, step)})" if kind == "numeric" else f"{term} (vs {ref.split(' = ')[-1]})"
        for term, step, kind, ref in zip(data["term"], data["display_step"], data["kind"],
                                         data["reference_category"])
    ]
    data = data.reindex(data["effect_per_display_step"].abs().sort_values(ascending=False).index)
    colors = [BLUE if v >= 0 else SLATE for v in data["effect_per_display_step"]]
    fig, ax = new_figure(size=(5.2, 3.4))
    ax.barh(data["label"], data["effect_per_display_step"], color=colors, height=0.6)
    ax.axvline(0, color=SLATE_DARK, linewidth=1)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=8)
    ax.set_title("Linear Regression coefficients (per stated step)")
    ax.set_xlabel("Change in predicted LoanAmount (dataset units)")
    return fig


def plot_prediction_in_context(historical_amounts, prediction):
    """Histogram of historical loan amounts with the new estimate marked."""
    amounts = pd.Series(historical_amounts).dropna()
    share_below = (amounts < prediction).mean()
    fig, ax = new_figure(size=(5.2, 2.4))
    ax.hist(amounts, bins=30, color=SLATE_LIGHT, edgecolor="white")
    ax.axvline(prediction, color=BLUE, linewidth=2.5, label=f"Estimate {prediction:,.1f}")
    ax.set_title(f"Estimate vs {len(amounts)} historical loans (above {share_below:.0%})")
    ax.set_xlabel(AMOUNT_LABEL)
    ax.set_ylabel("Applications")
    ax.legend(loc="upper right")
    return fig
