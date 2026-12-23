"""Egyptian step 2: exploratory analysis (descriptive only, no feature selection)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu
from statsmodels.stats.multitest import multipletests

from fraud_common import EGYPT, FIG_DIR, TABLE_DIR, load_clean

X, y = load_clean(EGYPT)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"egypt_{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(["Non-fraud", "Fraud"], y.value_counts().sort_index(), color="#1f5f99")
ax.set(title="Egyptian: class distribution", ylabel="Claims")
save(fig, "01_target_distribution")

missing = (X.isna().mean() * 100).loc[lambda s: s > 0].sort_values()
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(missing.index, missing, color="#1f5f99")
ax.set(title="Egyptian: missingness (as parsed)", xlabel="%")
save(fig, "02_missingness")

fig, axes = plt.subplots(3, 4, figsize=(16, 10))
for ax, col in zip(axes.flat, EGYPT.numeric):
    ax.hist(X[col], bins=25, color="#1f5f99")
    ax.set_title(col)
save(fig, "03_numeric_distributions")

tests = []
for col in EGYPT.categorical:
    table = pd.crosstab(X[col].fillna("Missing"), y)
    chi2, p, _, expected = chi2_contingency(table)
    tests.append({"feature": col, "test": "Chi-square", "statistic": chi2, "p_value": p,
                  "effect_size": np.sqrt(chi2 / len(y)), "effect_measure": "Cramer's V",
                  "expected_cells_below_5": int((expected < 5).sum())})
for col in EGYPT.numeric:
    a, b = X.loc[y == 1, col], X.loc[y == 0, col]
    u, p = mannwhitneyu(a, b)
    tests.append({"feature": col, "test": "Mann-Whitney U", "statistic": u, "p_value": p,
                  "effect_size": abs(1 - 2 * u / (len(a) * len(b))),
                  "effect_measure": "Rank-biserial"})
tests = pd.DataFrame(tests)
tests["p_adjusted"] = multipletests(tests.p_value, method="fdr_bh")[1]
tests.sort_values("p_adjusted").to_csv(TABLE_DIR / "egypt_association_tests.csv", index=False)

top = tests[tests.test == "Chi-square"].nlargest(6, "effect_size").feature
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, col in zip(axes.flat, top):
    rate = y.groupby(X[col].fillna("Missing")).mean().sort_values() * 100
    ax.barh(rate.index, rate, color="#1f5f99")
    ax.axvline(y.mean() * 100, color="black", linestyle="--")
    ax.set(title=col, xlabel="Fraud rate (%)")
save(fig, "04_top_categorical_associations")

fig, axes = plt.subplots(3, 4, figsize=(16, 10))
for ax, col in zip(axes.flat, EGYPT.numeric):
    ax.boxplot([X.loc[y == 0, col], X.loc[y == 1, col]])
    ax.set_xticks([1, 2], ["Non-fraud", "Fraud"])
    ax.set_title(col)
save(fig, "05_numeric_by_fraud")

corr = X[list(EGYPT.numeric)].assign(FraudFound=y).corr()
corr.to_csv(TABLE_DIR / "egypt_numeric_correlation_matrix.csv")
fig, ax = plt.subplots(figsize=(10, 8))
image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
ax.set_yticks(range(len(corr)), corr.columns)
fig.colorbar(image)
save(fig, "06_correlation")
print(tests.sort_values("p_adjusted").head(10).to_string(index=False))
