import pandas as pd
import os
from fraud_common import DATASETS, FIG_DIR, TABLE_DIR, read_table

DS = DATASETS[os.environ.get("FRAUD_DATASET", "angoss")]
P = DS.key

RESULTS_PATH = TABLE_DIR / f"{P}_model_screening_cv.csv"
# %% =========================================================
# VISUALISATION OF SCREENING RESULTS
# =========================================================
results_df = pd.read_csv(RESULTS_PATH, keep_default_na=False, na_values=[""])

import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 100


# Only completed configurations
plot_df = results_df[results_df["status"] == "Completed"].copy()

# =========================================================
# FIGURE 1 — Mean CV AUC-PR by model (top configuration per model)
# =========================================================

best_per_model = (
    plot_df
    .sort_values("CV_AUC_PR_Mean", ascending=False)
    .groupby("model", as_index=False)
    .first()
    .sort_values("CV_AUC_PR_Mean", ascending=True)
)

fig, ax = plt.subplots(figsize=(9, 7))
bars = ax.barh(
    best_per_model["model"],
    best_per_model["CV_AUC_PR_Mean"],
    color="steelblue"
)

# Annotate with strategy and value
for bar, (_, row) in zip(bars, best_per_model.iterrows()):
    ax.text(
        bar.get_width() + 0.002,
        bar.get_y() + bar.get_height() / 2,
        f"{row['CV_AUC_PR_Mean']:.4f}  ({row['strategy']})",
        va="center",
        fontsize=9
    )

ax.set_xlabel("Mean CV AUC-PR")
ax.set_ylabel("Model")
ax.set_title(f"{DS.title} — Best configuration per model\n(best imbalance strategy in parentheses)")
ax.set_xlim(0, best_per_model["CV_AUC_PR_Mean"].max() * 1.25)
plt.tight_layout()
plt.savefig(str(FIG_DIR / f"{P}_08_screening_best_per_model.png"), bbox_inches="tight")
plt.show()


# =========================================================
# FIGURE 2 — Heatmap of AUC-PR by model × strategy
# =========================================================

heatmap_data = (
    plot_df
    .pivot_table(
        index="model",
        columns="strategy",
        values="CV_AUC_PR_Mean",
        aggfunc="mean"
    )
)

# Order rows by best performance
row_order = (
    heatmap_data
    .max(axis=1)
    .sort_values(ascending=False)
    .index
)
heatmap_data = heatmap_data.loc[row_order]

fig, ax = plt.subplots(figsize=(10, 7))
sns.heatmap(
    heatmap_data,
    annot=True,
    fmt=".3f",
    cmap="YlGnBu",
    cbar_kws={"label": "Mean CV AUC-PR"},
    ax=ax
)
ax.set_title(f"{DS.title} — CV AUC-PR by model and imbalance strategy")
ax.set_xlabel("Imbalance strategy")
ax.set_ylabel("Model")
plt.tight_layout()
plt.savefig(str(FIG_DIR / f"{P}_09_screening_heatmap_aucpr.png"), bbox_inches="tight")
plt.show()


# =========================================================
# FIGURE 3 — Strategy comparison across models (grouped bars)
# =========================================================

fig, ax = plt.subplots(figsize=(13, 6))

sns.barplot(
    data=plot_df,
    x="model",
    y="CV_AUC_PR_Mean",
    hue="strategy",
    ax=ax
)

ax.set_ylabel("Mean CV AUC-PR")
ax.set_xlabel("Model")
ax.set_title(f"{DS.title} — Strategy effect by model (CV AUC-PR)")
ax.tick_params(axis="x", rotation=45)
ax.legend(title="Strategy", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig(str(FIG_DIR / f"{P}_10_screening_strategy_by_model.png"), bbox_inches="tight")
plt.show()


# =========================================================
# FIGURE 4 — AUC-PR vs Brier (discrimination vs calibration)
# =========================================================

fig, ax = plt.subplots(figsize=(10, 7))

# One colour per model family for readability
scatter = ax.scatter(
    plot_df["OOF_Brier"],
    plot_df["CV_AUC_PR_Mean"],
    c=plot_df["CV_AUC_PR_Mean"],
    cmap="viridis",
    s=60,
    alpha=0.7,
    edgecolor="k"
)

ax.set_xlabel("OOF Brier score (lower = better calibrated)")
ax.set_ylabel("Mean CV AUC-PR (higher = better discrimination)")
ax.set_title(f"{DS.title} — Discrimination vs calibration trade-off")
plt.colorbar(scatter, label="AUC-PR")

# Label the top configurations
top_label = plot_df.sort_values("CV_AUC_PR_Mean", ascending=False).head(5)
for _, row in top_label.iterrows():
    ax.annotate(
        f"{row['model']} ({row['strategy']})",
        (row["OOF_Brier"], row["CV_AUC_PR_Mean"]),
        fontsize=8,
        xytext=(5, 5),
        textcoords="offset points"
    )

plt.tight_layout()
plt.savefig(str(FIG_DIR / f"{P}_11_screening_aucpr_vs_brier.png"), bbox_inches="tight")
plt.show()


# =========================================================
# FIGURE 5 — Model family boxplot (distribution across strategies)
# =========================================================

family_map = {
    "LogReg": "Statistical",
    "LDA": "Statistical",
    "BernoulliNB": "Statistical",
    "KNN": "Distance",
    "DecisionTree": "Single tree",
    "RF": "Bagging",
    "ExtraTrees": "Bagging",
    "AdaBoost": "Boosting",
    "XGBoost": "Boosting",
    "LightGBM": "Boosting",
    "CatBoost": "Boosting",
    "MLP": "Neural",
}

plot_df["family"] = plot_df["model"].map(family_map)

fig, ax = plt.subplots(figsize=(10, 6))

sns.boxplot(
    data=plot_df,
    x="family",
    y="CV_AUC_PR_Mean",
    ax=ax
)
sns.stripplot(
    data=plot_df,
    x="family",
    y="CV_AUC_PR_Mean",
    color="black",
    alpha=0.4,
    size=4,
    ax=ax
)

ax.set_xlabel("Model family")
ax.set_ylabel("Mean CV AUC-PR")
ax.set_title(f"{DS.title} — CV AUC-PR distribution by model family")
plt.tight_layout()
plt.savefig(str(FIG_DIR / f"{P}_12_screening_family_boxplot.png"), bbox_inches="tight")
plt.show()


# =========================================================
# FIGURE 6 — Summary table figure (top 10 configurations)
# =========================================================

top10_plot = (
    plot_df
    .sort_values("CV_AUC_PR_Mean", ascending=False)
    .head(10)
    .copy()
)
top10_plot["label"] = (
    top10_plot["model"] + " (" + top10_plot["strategy"] + ")"
)

fig, ax = plt.subplots(figsize=(9, 6))
bars = ax.barh(
    top10_plot["label"][::-1],
    top10_plot["CV_AUC_PR_Mean"][::-1],
    color="steelblue"
)

for bar, val in zip(bars, top10_plot["CV_AUC_PR_Mean"][::-1]):
    ax.text(
        bar.get_width() + 0.002,
        bar.get_y() + bar.get_height() / 2,
        f"{val:.4f}",
        va="center",
        fontsize=9
    )

ax.set_xlabel("Mean CV AUC-PR")
ax.set_title(f"{DS.title} — Top 10 screening configurations")
ax.set_xlim(0, top10_plot["CV_AUC_PR_Mean"].max() * 1.15)
plt.tight_layout()
plt.savefig(str(FIG_DIR / f"{P}_13_screening_top10.png"), bbox_inches="tight")
plt.show()


print("\n" + "=" * 80)
print("SCREENING FIGURES SAVED")
print("=" * 80)
print(f"Location: {FIG_DIR}")
print("  Files: {0}_08 ... {0}_13_screening_*.png".format(P))
