# %% =========================================================
# DATASET A — ANGOSS CARCLAIMS: EXPLORATORY DATA ANALYSIS
# Green theme. Main figure filenames are aligned with Chapter 3:
#   01 target distribution
#   02 missingness
#   03 numeric distributions
#   04 categorical associations
#   05 numeric predictors by fraud status
#   06 numeric correlation matrix
# Additional exploratory figures:
#   07 temporal fraud patterns
#   08 mutual information
# =========================================================

# %% IMPORTS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import chi2_contingency, mannwhitneyu
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import OrdinalEncoder
from statsmodels.stats.multitest import multipletests

# %% PLOT THEME — ANGOSS (GREEN)
sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 100

ANGOSS_GREEN = "#2E7D32"
ANGOSS_DARK = "#1B5E20"
ANGOSS_LIGHT = "#A5D6A7"

ANGOSS_CMAP = LinearSegmentedColormap.from_list(
    "angoss_green",
    [ANGOSS_DARK, "#FFFFFF", ANGOSS_LIGHT],
)

# %% PATHS
from fraud_common import ANGOSS, FIG_DIR, TABLE_DIR

DATA_PATH = ANGOSS.raw_path

# %% LOAD RAW DATA
if not DATA_PATH.exists():
    raise FileNotFoundError(f"Angoss dataset was not found: {DATA_PATH}")

angoss = pd.read_csv(DATA_PATH)

if "FraudFound" not in angoss.columns:
    raise ValueError("The Angoss dataset must contain a 'FraudFound' target column.")

# Validate the source target before encoding it.
target_values = angoss["FraudFound"].astype("string").str.strip().str.upper()
target_encoded = target_values.map({"YES": 1, "NO": 0})

if target_encoded.isna().any():
    unexpected = target_values[target_encoded.isna()].value_counts(dropna=False).to_dict()
    raise ValueError(f"Unexpected or missing FraudFound labels: {unexpected}")

angoss["FraudFound"] = target_encoded.astype(int)

# %% BASIC DATA PROFILE
print("\n" + "=" * 70)
print("ANGOSS DATASET PROFILE")
print("=" * 70)
print(f"Rows:              {len(angoss):,}")
print(f"Columns:           {angoss.shape[1]:,}")
print(f"Duplicate rows:    {angoss.duplicated().sum():,}")
print(f"Fraudulent:        {(angoss['FraudFound'] == 1).sum():,}")
print(f"Non-fraudulent:    {(angoss['FraudFound'] == 0).sum():,}")
print(f"Fraud rate:        {angoss['FraudFound'].mean() * 100:.2f}%")

# %% DATA QUALITY SUMMARY
quality_df = pd.DataFrame({
    "column": angoss.columns,
    "dtype": angoss.dtypes.astype(str).values,
    "missing_count": angoss.isna().sum().values,
    "missing_pct": angoss.isna().mean().values * 100,
    "unique_values": angoss.nunique(dropna=False).values,
})
quality_df.to_csv(TABLE_DIR / "angoss_data_quality.csv", index=False)

print("\n--- Columns with missing values ---")
missing_df = quality_df[quality_df["missing_count"] > 0].sort_values(
    "missing_count", ascending=False
)
print(missing_df.to_string(index=False) if not missing_df.empty else "No missing values found.")

# %% FIGURE 2 — MISSINGNESS
fig, ax = plt.subplots(figsize=(8, 5))

if missing_df.empty:
    ax.text(
        0.5, 0.5,
        "No missing values detected",
        ha="center", va="center",
        fontsize=14, color=ANGOSS_DARK,
        fontweight="bold", transform=ax.transAxes,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
else:
    missing_plot = missing_df.sort_values("missing_pct")
    bars = ax.barh(
        missing_plot["column"],
        missing_plot["missing_pct"],
        color=ANGOSS_GREEN,
        edgecolor=ANGOSS_DARK,
    )
    for bar, value in zip(bars, missing_plot["missing_pct"]):
        ax.text(value, bar.get_y() + bar.get_height() / 2, f" {value:.1f}%", va="center")
    ax.set_xlabel("Missing values (%)")

ax.set_title("Angoss — Missingness by feature")
fig.tight_layout()
fig.savefig(FIG_DIR / "angoss_02_missingness.png", bbox_inches="tight")
plt.show()
plt.close(fig)

# %% KNOWN DATA ANOMALY
invalid_dow_claimed = (
    angoss["DayOfWeekClaimed"].astype("string").str.strip().eq("0").sum()
)
print(f"\nRecords with DayOfWeekClaimed = '0': {invalid_dow_claimed}")

# %% FEATURE GROUPS
numeric_features = [
    "Age", "WeekOfMonth", "WeekOfMonthClaimed",
    "Deductible", "DriverRating", "Year",
]

categorical_features = [
    "AccidentArea", "Sex", "MaritalStatus", "Fault", "PolicyType",
    "VehicleCategory", "VehiclePrice", "PastNumberOfClaims", "AgeOfVehicle",
    "PoliceReportFiled", "WitnessPresent", "BasePolicy",
    "Days:Policy-Accident", "Days:Policy-Claim", "AgeOfPolicyHolder",
    "NumberOfSuppliments", "AddressChange-Claim", "NumberOfCars",
    "Make", "Month", "DayOfWeek", "MonthClaimed", "DayOfWeekClaimed", "AgentType",
]

required_features = numeric_features + categorical_features
missing_feature_names = [col for col in required_features if col not in angoss.columns]
if missing_feature_names:
    raise ValueError(f"Expected Angoss predictor columns are missing: {missing_feature_names}")

# %% FIGURE 1 — TARGET DISTRIBUTION
counts = angoss["FraudFound"].value_counts().reindex([0, 1], fill_value=0)
percentages = counts / counts.sum() * 100

fig, ax = plt.subplots(figsize=(7, 4.5))
bars = ax.bar(
    ["Non-fraud", "Fraud"],
    counts.values,
    color=ANGOSS_GREEN,
    edgecolor=ANGOSS_DARK,
    linewidth=0.8,
)
ax.set_title(
    f"Angoss — Class Distribution\n"
    f"(n={len(angoss):,}, fraud rate={angoss['FraudFound'].mean() * 100:.2f}%)"
)
ax.set_ylabel("Number of claims")

for bar, count, pct in zip(bars, counts.values, percentages.values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{count:,}\n({pct:.2f}%)",
        ha="center",
        va="bottom",
    )

fig.tight_layout()
fig.savefig(FIG_DIR / "angoss_01_target_distribution.png", bbox_inches="tight")
plt.show()
plt.close(fig)

# %% TARGET SUMMARY TABLE
target_summary = pd.DataFrame({
    "class": ["Non-fraud", "Fraud"],
    "count": [int(counts.loc[0]), int(counts.loc[1])],
    "percentage": [float(percentages.loc[0]), float(percentages.loc[1])],
})
target_summary.to_csv(TABLE_DIR / "angoss_target_distribution.csv", index=False)

# %% FIGURE 3 — NUMERIC DISTRIBUTIONS
ncols = 3
nrows = int(np.ceil(len(numeric_features) / ncols))

fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.8 * nrows))
axes = np.asarray(axes).flatten()

for i, col in enumerate(numeric_features):
    ax = axes[i]
    ax.hist(
        angoss[col].dropna(),
        bins=20,
        color=ANGOSS_GREEN,
        edgecolor=ANGOSS_DARK,
        alpha=0.85,
    )
    ax.set_title(col, fontsize=10)
    ax.set_xlabel(col)
    ax.set_ylabel("Frequency")

for j in range(len(numeric_features), len(axes)):
    axes[j].axis("off")

fig.suptitle("Angoss — Distributions of numeric variables", fontsize=13, y=1.005)
fig.tight_layout()
fig.savefig(FIG_DIR / "angoss_03_numeric_distributions.png", bbox_inches="tight")
plt.show()
plt.close(fig)

# %% NUMERIC SUMMARY TABLE
numeric_summary = angoss[numeric_features].describe().T
numeric_summary.to_csv(TABLE_DIR / "angoss_numeric_summary.csv")

print("\n--- Numeric summary ---")
print(numeric_summary)

# %% STATISTICAL ASSOCIATION TESTS
test_results = []

# Categorical variables: Chi-square + Cramér's V.
for col in categorical_features:
    contingency = pd.crosstab(angoss[col], angoss["FraudFound"])
    chi2, p_value, dof, expected = chi2_contingency(contingency)
    n = contingency.to_numpy().sum()
    min_dimension = min(contingency.shape[0] - 1, contingency.shape[1] - 1)
    cramers_v = np.sqrt(chi2 / (n * min_dimension)) if min_dimension > 0 else np.nan

    test_results.append({
        "feature": col,
        "type": "categorical",
        "test": "Chi-square",
        "statistic": chi2,
        "p_value": p_value,
        "effect_size": cramers_v,
        "effect_measure": "Cramer's V",
        "expected_cells_below_5": int((expected < 5).sum()),
    })

# Numeric variables: Mann–Whitney U + absolute rank-biserial effect size.
for col in numeric_features:
    fraud = angoss.loc[angoss["FraudFound"] == 1, col].dropna()
    nonfraud = angoss.loc[angoss["FraudFound"] == 0, col].dropna()

    u_stat, p_value = mannwhitneyu(fraud, nonfraud, alternative="two-sided")

    n1, n2 = len(fraud), len(nonfraud)
    rank_biserial = 1 - (2 * u_stat) / (n1 * n2)

    test_results.append({
        "feature": col,
        "type": "numeric",
        "test": "Mann-Whitney U",
        "statistic": u_stat,
        "p_value": p_value,
        "effect_size": abs(rank_biserial),
        "effect_measure": "Rank-biserial correlation",
        "expected_cells_below_5": np.nan,
    })

# %% MULTIPLE-TESTING CORRECTION
tests_df = pd.DataFrame(test_results)
tests_df["p_adjusted"] = multipletests(tests_df["p_value"], method="fdr_bh")[1]
tests_df["significant_fdr_0_05"] = tests_df["p_adjusted"] < 0.05
tests_df = tests_df.sort_values("effect_size", ascending=False).reset_index(drop=True)
tests_df.to_csv(TABLE_DIR / "angoss_association_tests.csv", index=False)

print("\n" + "=" * 70)
print("STATISTICAL ASSOCIATION RESULTS")
print("=" * 70)
print(
    tests_df[[
        "feature", "type", "test", "p_value", "p_adjusted",
        "effect_size", "effect_measure", "significant_fdr_0_05",
    ]].to_string(index=False)
)

# %% FIGURE 4 — STRONGEST CATEGORICAL ASSOCIATIONS
categorical_test_results = (
    tests_df[tests_df["type"] == "categorical"]
    .sort_values("effect_size", ascending=False)
)
top_categorical = categorical_test_results.head(12)["feature"].tolist()
overall_fraud_rate = angoss["FraudFound"].mean() * 100

ncols = 3
nrows = int(np.ceil(len(top_categorical) / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.8 * nrows))
axes = np.asarray(axes).flatten()

for i, col in enumerate(top_categorical):
    ax = axes[i]
    grouped = (
        angoss.groupby(col)["FraudFound"]
        .agg(["mean", "count"])
        .reset_index()
    )
    # Exclude very small categories from the plot only.
    grouped = grouped[grouped["count"] >= 50].sort_values("mean")

    ax.barh(
        grouped[col].astype(str),
        grouped["mean"] * 100,
        color=ANGOSS_GREEN,
        edgecolor=ANGOSS_DARK,
        alpha=0.9,
    )
    ax.axvline(
        overall_fraud_rate,
        color=ANGOSS_DARK,
        linestyle="--",
        linewidth=1.2,
    )
    ax.set_xlabel("Fraud rate (%)")
    ax.set_title(col, fontsize=10)

for j in range(len(top_categorical), len(axes)):
    axes[j].axis("off")

fig.suptitle(
    "Angoss — Strongest categorical associations with fraud\n"
    "(Cramér's V; categories with fewer than 50 claims excluded from plots)",
    fontsize=13,
    y=1.005,
)
fig.tight_layout()
fig.savefig(FIG_DIR / "angoss_04_top_categorical_associations.png", bbox_inches="tight")
plt.show()
plt.close(fig)

# %% CATEGORICAL FRAUD-RATE TABLE
category_tables = []

for col in categorical_features:
    grouped = (
        angoss.groupby(col)["FraudFound"]
        .agg(claims="count", fraud_count="sum", fraud_rate="mean")
        .reset_index()
    )
    grouped.insert(0, "feature", col)
    category_tables.append(grouped)

categorical_rates_df = pd.concat(category_tables, ignore_index=True)
categorical_rates_df["fraud_rate"] *= 100
categorical_rates_df.to_csv(TABLE_DIR / "angoss_categorical_fraud_rates.csv", index=False)

# %% FIGURE 5 — NUMERIC VARIABLES BY FRAUD STATUS
ncols = 3
nrows = int(np.ceil(len(numeric_features) / ncols))

fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.8 * nrows))
axes = np.asarray(axes).flatten()

for i, col in enumerate(numeric_features):
    ax = axes[i]
    data_nonfraud = angoss.loc[angoss["FraudFound"] == 0, col].dropna()
    data_fraud = angoss.loc[angoss["FraudFound"] == 1, col].dropna()

    box = ax.boxplot(
        [data_nonfraud, data_fraud],
        patch_artist=True,
        showfliers=True,
        boxprops={"edgecolor": ANGOSS_DARK},
        medianprops={"color": ANGOSS_DARK, "linewidth": 1.5},
        whiskerprops={"color": ANGOSS_DARK},
        capprops={"color": ANGOSS_DARK},
        flierprops={
            "marker": "o",
            "markerfacecolor": ANGOSS_GREEN,
            "markeredgecolor": ANGOSS_DARK,
            "alpha": 0.3,
        },
    )
    box["boxes"][0].set_facecolor(ANGOSS_LIGHT)
    box["boxes"][1].set_facecolor(ANGOSS_GREEN)

    ax.set_xticks([1, 2], ["Non-fraud", "Fraud"])
    ax.set_title(col, fontsize=10)
    ax.set_ylabel(col)

for j in range(len(numeric_features), len(axes)):
    axes[j].axis("off")

fig.suptitle("Angoss — Numeric variables by fraud status", fontsize=13, y=1.005)
fig.tight_layout()
fig.savefig(FIG_DIR / "angoss_05_numeric_by_fraud.png", bbox_inches="tight")
plt.show()
plt.close(fig)

# %% FIGURE 6 — NUMERIC CORRELATION MATRIX
corr = angoss[numeric_features + ["FraudFound"]].corr()
corr.to_csv(TABLE_DIR / "angoss_numeric_correlation_matrix.csv")

fig, ax = plt.subplots(figsize=(8.5, 6.5))
sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    cmap=ANGOSS_CMAP,
    vmin=-1,
    vmax=1,
    center=0,
    square=True,
    cbar_kws={"shrink": 0.8},
    annot_kws={"size": 9},
    ax=ax,
)
ax.set_title("Angoss — Correlation matrix of numeric variables")
fig.tight_layout()
fig.savefig(FIG_DIR / "angoss_06_correlation.png", bbox_inches="tight")
plt.show()
plt.close(fig)

# %% FIGURE 7 — TEMPORAL FRAUD PATTERNS
month_order = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]
day_order = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday",
]

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

# Accident month.
month_rate = angoss.groupby("Month")["FraudFound"].mean().reindex(month_order) * 100
axes[0].plot(
    month_rate.index,
    month_rate.values,
    marker="o",
    color=ANGOSS_GREEN,
    markerfacecolor=ANGOSS_LIGHT,
    markeredgecolor=ANGOSS_DARK,
)
axes[0].axhline(overall_fraud_rate, color=ANGOSS_DARK, linestyle="--", linewidth=1)
axes[0].set_title("Fraud rate by accident month")
axes[0].set_ylabel("Fraud rate (%)")
axes[0].tick_params(axis="x", rotation=45)

# Accident day.
day_rate = angoss.groupby("DayOfWeek")["FraudFound"].mean().reindex(day_order) * 100
axes[1].plot(
    day_rate.index,
    day_rate.values,
    marker="o",
    color=ANGOSS_GREEN,
    markerfacecolor=ANGOSS_LIGHT,
    markeredgecolor=ANGOSS_DARK,
)
axes[1].axhline(overall_fraud_rate, color=ANGOSS_DARK, linestyle="--", linewidth=1)
axes[1].set_title("Fraud rate by accident day")
axes[1].set_ylabel("Fraud rate (%)")
axes[1].tick_params(axis="x", rotation=45)

# Year.
year_rate = angoss.groupby("Year")["FraudFound"].mean() * 100
axes[2].plot(
    year_rate.index.astype(str),
    year_rate.values,
    marker="o",
    color=ANGOSS_GREEN,
    markerfacecolor=ANGOSS_LIGHT,
    markeredgecolor=ANGOSS_DARK,
)
axes[2].axhline(overall_fraud_rate, color=ANGOSS_DARK, linestyle="--", linewidth=1)
axes[2].set_title("Fraud rate by year")
axes[2].set_ylabel("Fraud rate (%)")

fig.suptitle(
    "Angoss — Temporal variation in fraud rate\n"
    "(dashed line = overall fraud rate)",
    fontsize=13,
)
fig.tight_layout()
fig.savefig(FIG_DIR / "angoss_07_temporal_fraud_patterns.png", bbox_inches="tight")
plt.show()
plt.close(fig)

# %% MUTUAL INFORMATION
# Exploratory only; this is not used as an automatic feature-selection procedure.
mi_features = numeric_features + categorical_features
mi_data = angoss[mi_features].copy()
categorical_mask = np.array([col in categorical_features for col in mi_features], dtype=bool)

# Encode categorical variables temporarily, preserving missingness as a category.
for col in categorical_features:
    mi_data[col] = mi_data[col].astype("string").fillna("Missing").astype(str)

# Convert and fill numeric missing values for this exploratory calculation only.
for col in numeric_features:
    mi_data[col] = pd.to_numeric(mi_data[col], errors="coerce")
    mi_data[col] = mi_data[col].fillna(mi_data[col].median())

encoder = OrdinalEncoder(
    handle_unknown="use_encoded_value",
    unknown_value=-1,
)
mi_data[categorical_features] = encoder.fit_transform(mi_data[categorical_features])

mi_scores = mutual_info_classif(
    mi_data,
    angoss["FraudFound"],
    discrete_features=categorical_mask,
    random_state=42,
)

mi_df = (
    pd.DataFrame({
        "feature": mi_features,
        "mutual_information": mi_scores,
    })
    .sort_values("mutual_information", ascending=False)
    .reset_index(drop=True)
)
mi_df.to_csv(TABLE_DIR / "angoss_mutual_information.csv", index=False)

print("\n" + "=" * 70)
print("TOP FEATURES BY MUTUAL INFORMATION")
print("=" * 70)
print(mi_df.head(20).to_string(index=False))

# %% FIGURE 8 — MUTUAL INFORMATION
top_mi = mi_df.head(15).sort_values("mutual_information")

fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(
    top_mi["feature"],
    top_mi["mutual_information"],
    color=ANGOSS_GREEN,
    edgecolor=ANGOSS_DARK,
)
ax.set_xlabel("Mutual information")
ax.set_title("Angoss — Top 15 features by mutual information")
fig.tight_layout()
fig.savefig(FIG_DIR / "angoss_08_mutual_information.png", bbox_inches="tight")
plt.show()
plt.close(fig)

# %% FINAL EDA SUMMARY
print("\n" + "=" * 70)
print("ANGOSS EDA SUMMARY")
print("=" * 70)
print(f"Rows:              {len(angoss):,}")
print(f"Columns:           {angoss.shape[1]:,}")
print(f"Fraud cases:       {(angoss['FraudFound'] == 1).sum():,}")
print(f"Non-fraud cases:   {(angoss['FraudFound'] == 0).sum():,}")
print(f"Fraud rate:        {angoss['FraudFound'].mean() * 100:.2f}%")
print(f"Imbalance ratio:   1:{counts.loc[0] / counts.loc[1]:.2f}")
print(f"Duplicate rows:    {angoss.duplicated().sum():,}")
print(f"Invalid DOW claim: {invalid_dow_claimed}")
print(f"\nFigures saved to: {FIG_DIR}")
print(f"Tables saved to:  {TABLE_DIR}")