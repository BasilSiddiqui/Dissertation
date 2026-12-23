# %% =========================================================
# ANGOSS — FINAL EVALUATION VISUALISATION
# =========================================================

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 100

import os
from fraud_common import DATASETS, FIG_DIR, TABLE_DIR, read_table

DS = DATASETS[os.environ.get("FRAUD_DATASET", "angoss")]
P = DS.key
import json

# %% LOAD SAVED OUTPUTS
final_results_df = pd.read_csv(str(TABLE_DIR / f"{P}_final_test_results.csv"),
                                keep_default_na=False, na_values=[""])
calibration_df   = pd.read_csv(str(TABLE_DIR / f"{P}_calibration_results.csv"),
                                keep_default_na=False, na_values=[""])
risk_summary_df  = pd.read_csv(str(TABLE_DIR / f"{P}_risk_tier_summary.csv"),
                                keep_default_na=False, na_values=[""])
investigation_df = pd.read_csv(str(TABLE_DIR / f"{P}_investigation_priority.csv"),
                                keep_default_na=False, na_values=[""])

def coerce_numeric(df, skip=()):
    for col in df.columns:
        if col in skip:
            continue
        if df[col].dtype == object:
            try:
                df[col] = pd.to_numeric(df[col])
            except (ValueError, TypeError):
                pass
    return df

final_results_df = coerce_numeric(final_results_df, skip={"model", "strategy", "probability_source", "model_file"})
calibration_df   = coerce_numeric(calibration_df,   skip={"model", "strategy", "selected_probability_source"})
risk_summary_df  = coerce_numeric(risk_summary_df,  skip={"model", "strategy", "risk_tier"})
investigation_df = coerce_numeric(investigation_df, skip={"model", "strategy"})

print("=" * 80)
print("LOADED FINAL EVALUATION OUTPUTS")
print("=" * 80)
print(f"Final model results:      {len(final_results_df)} models")
print(f"Calibration results:      {len(calibration_df)} models")
print(f"Risk tier summary rows:   {len(risk_summary_df)}")
print(f"Investigation rows:       {len(investigation_df)}")

# %% FIGURE 1 — Test set metrics by model
plot_df = final_results_df.sort_values("test_AUC_PR", ascending=True).copy()
plot_df["label"] = plot_df["model"] + " (" + plot_df["strategy"] + ")"

fig, axes = plt.subplots(1, 4, figsize=(16, 6), sharey=True)
metrics = [
    ("test_AUC_ROC", "AUC-ROC"),
    ("test_AUC_PR",  "AUC-PR"),
    ("test_F1",      "F1-score"),
    ("test_Brier",   "Brier (lower better)"),
]
for ax, (col, name) in zip(axes, metrics):
    bars = ax.barh(plot_df["label"], plot_df[col], color="steelblue")
    for bar, v in zip(bars, plot_df[col]):
        ax.text(v + max(plot_df[col]) * 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{v:.3f}", va="center", fontsize=9)
    ax.set_title(name, fontsize=11)
    ax.set_xlim(0, max(plot_df[col]) * 1.25)
    if col == "test_Brier":
        ax.invert_xaxis()

plt.suptitle(f"{DS.title} — Final test set performance by model", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig(str(FIG_DIR / f"{P}_21_final_test_metrics.png"), bbox_inches="tight")
plt.show()

# %% FIGURE 2 — Raw vs Calibrated (test set)
cal_plot = final_results_df.sort_values("test_AUC_PR", ascending=True).copy()
cal_plot["label"] = cal_plot["model"] + " (" + cal_plot["strategy"] + ")"

fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
y = np.arange(len(cal_plot))
height = 0.35

axes[0].barh(y + height/2, cal_plot["raw_test_AUC_PR"], height=height,
             label="Raw", color="#9ecae1")
axes[0].barh(y - height/2, cal_plot["calibrated_test_AUC_PR"], height=height,
             label="Calibrated", color="#08519c")
axes[0].set_yticks(y); axes[0].set_yticklabels(cal_plot["label"])
axes[0].set_xlabel("Test AUC-PR")
axes[0].set_title("Discrimination — Raw vs Calibrated")
axes[0].legend(loc="lower right")

axes[1].barh(y + height/2, cal_plot["raw_test_Brier"], height=height,
             label="Raw", color="#fcae91")
axes[1].barh(y - height/2, cal_plot["calibrated_test_Brier"], height=height,
             label="Calibrated", color="#a50f15")
axes[1].set_yticks(y); axes[1].set_yticklabels(cal_plot["label"])
axes[1].set_xlabel("Test Brier (lower better)")
axes[1].set_title("Calibration — Raw vs Calibrated")
axes[1].legend(loc="lower right")

plt.suptitle(f"{DS.title} — Effect of sigmoid calibration on final test performance",
             fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig(str(FIG_DIR / f"{P}_22_final_raw_vs_calibrated.png"), bbox_inches="tight")
plt.show()

# %% FIGURE 3 — Probability source decisions
source_df = calibration_df.sort_values("test_selected_Brier").copy()

fig, ax = plt.subplots(figsize=(10, 5))
colors = source_df["selected_probability_source"].map(
    {"raw": "steelblue", "calibrated": "firebrick"}
)
bars = ax.barh(
    source_df["model"] + " (" + source_df["strategy"] + ")",
    source_df["test_selected_Brier"],
    color=colors
)
for bar, source, val in zip(bars, source_df["selected_probability_source"],
                             source_df["test_selected_Brier"]):
    ax.text(bar.get_width() + 0.002,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f} ({source})",
            va="center", fontsize=9)
ax.set_xlabel("Test Brier of selected source (lower better)")
ax.set_title(f"{DS.title} — Probability source selected per model (blue=raw, red=calibrated)")
plt.tight_layout()
plt.savefig(str(FIG_DIR / f"{P}_23_final_probability_source.png"), bbox_inches="tight")
plt.show()

# %% FIGURE 4 — Risk tier composition per model
tier_order = ["Low", "Medium", "High"]
tier_colors = {"Low": "steelblue", "Medium": "orange", "High": "firebrick"}

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
models = risk_summary_df["model"] + " (" + risk_summary_df["strategy"] + ")"

pivot_share = (
    risk_summary_df
    .assign(label=models)
    .pivot_table(index="label", columns="risk_tier",
                 values="claim_percentage", aggfunc="sum")
    .reindex(columns=tier_order, fill_value=0)
)
bottom = np.zeros(len(pivot_share))
for tier in tier_order:
    axes[0].barh(pivot_share.index, pivot_share[tier],
                 left=bottom, color=tier_colors[tier], label=tier)
    bottom += pivot_share[tier].values
axes[0].set_xlabel("Share of test claims")
axes[0].set_title("Risk tier composition (all claims)")
axes[0].legend(title="Tier", loc="lower right")

pivot_rate = (
    risk_summary_df
    .assign(label=models)
    .pivot_table(index="label", columns="risk_tier",
                 values="observed_fraud_rate", aggfunc="mean")
    .reindex(columns=tier_order, fill_value=0)
)
# Rates of different tiers are not additive, so bars are grouped, not stacked.
y_rate = np.arange(len(pivot_rate))
for i, tier in enumerate(tier_order):
    axes[1].barh(y_rate + (i - 1) * 0.27, pivot_rate[tier], height=0.27,
                 color=tier_colors[tier], label=tier)
axes[1].set_yticks(y_rate, pivot_rate.index)
axes[1].set_xlabel("Fraction of tier")
axes[1].set_title("Observed fraud rate per tier")
axes[1].legend(title="Tier", loc="lower right")

plt.suptitle(f"{DS.title} — Risk tier structure per model", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig(str(FIG_DIR / f"{P}_24_final_risk_tiers.png"), bbox_inches="tight")
plt.show()

# %% FIGURE 5 — Investigation prioritisation (FIXED)
investigation_df["label"] = (
    investigation_df["model"] + " (" + investigation_df["strategy"] + ")"
)

# Create the Investigation_Level column from numeric proportion
investigation_df["Investigation_Level"] = (
    investigation_df["investigation_proportion"]
    .apply(lambda x: f"Top {int(round(x * 100))}%")
)

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

for ax, col, title in zip(
    axes,
    ["precision_at_k", "fraud_capture_rate", "lift_vs_base_rate"],
    ["Precision@k", "Fraud capture rate", "Lift vs base rate"],
):
    sns.barplot(
        data=investigation_df,
        x="Investigation_Level",
        y=col,
        hue="label",
        ax=ax,
        order=["Top 5%", "Top 10%", "Top 20%"],
    )
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Investigation workload")
    if ax.legend_:
        ax.legend_.remove()

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=5,
           bbox_to_anchor=(0.5, -0.02), fontsize=9)

plt.suptitle(f"{DS.title} — Investigation prioritisation by workload", fontsize=13, y=1.02)
plt.tight_layout(rect=[0, 0.06, 1, 1])
plt.savefig(str(FIG_DIR / f"{P}_25_final_investigation.png"), bbox_inches="tight")
plt.show()

# %% FIGURE 6 — Calibration curves
curve_files = sorted(
    glob.glob(str(TABLE_DIR / f"{P}_*_selected_calibration_curve.csv"))
)

fig, ax = plt.subplots(figsize=(8, 7))
ax.plot([0, 1], [0, 1], linestyle="--", color="black",
        label="Perfect calibration", zorder=1)

for path in curve_files:
    basename = os.path.basename(path)
    name = basename.replace(f"{P}_", "").replace(
        "_selected_calibration_curve.csv", ""
    ).replace("_", " ")
    curve = pd.read_csv(path)
    ax.plot(curve["predicted_probability"], curve["observed_fraud_rate"],
            marker="o", label=name, alpha=0.85)

ax.set_xlabel("Mean predicted fraud probability")
ax.set_ylabel("Observed fraud rate")
ax.set_title(f"{DS.title} — Calibration curves (selected probability source, test set)")
ax.legend(loc="upper left", fontsize=9)
plt.tight_layout()
plt.savefig(str(FIG_DIR / f"{P}_26_final_calibration_curves.png"), bbox_inches="tight")
plt.show()

# %% FIGURE 7 — Score distribution for primary model (FIXED)
# The primary model is the one fixed from training CV, never the best on test.
primary = json.loads((TABLE_DIR / f"{P}_primary_model_selection.json").read_text())
primary_row = final_results_df[(final_results_df["model"] == primary["model"])
                               & (final_results_df["strategy"] == primary["strategy"])].iloc[0]
primary_safe = (
    str(primary_row["model"]) + "__" + str(primary_row["strategy"])
).replace(" ", "_")

# Try the double-underscore naming first, fall back to single-underscore
score_path = str(TABLE_DIR / f"{P}_{primary_safe}_test_claim_scores.csv")

if not os.path.exists(score_path):
    raise FileNotFoundError(f"Primary model claim scores not found: {score_path}")

if score_path and os.path.exists(score_path):
    scores = pd.read_csv(score_path)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(scores.loc[scores["observed_fraud"] == 0, "selected_probability"],
            bins=40, alpha=0.5, label="Non-fraud", color="steelblue")
    ax.hist(scores.loc[scores["observed_fraud"] == 1, "selected_probability"],
            bins=40, alpha=0.6, label="Fraud", color="firebrick")

    threshold = float(primary_row["selected_threshold"])
    ax.axvline(threshold, color="black", linestyle="--",
               label=f"Selected threshold = {threshold:.2f}")

    ax.set_xlabel("Predicted fraud probability (selected source)")
    ax.set_ylabel("Number of test claims")
    ax.set_title(f"{DS.title} — Score distribution: "
                 f"{primary_row['model']} ({primary_row['strategy']})")
    ax.legend()
    plt.tight_layout()
    plt.savefig(str(FIG_DIR / f"{P}_27_final_primary_score_distribution.png"),
                bbox_inches="tight")
    plt.show()

    # %% FIGURE 8 — Cumulative gain curve
    scores_sorted = scores.sort_values("selected_probability",
                                        ascending=False).reset_index(drop=True)
    cumulative_fraud = scores_sorted["observed_fraud"].cumsum()
    total_fraud = scores_sorted["observed_fraud"].sum()
    cumulative_share = cumulative_fraud / total_fraud
    x_share = np.arange(1, len(scores_sorted) + 1) / len(scores_sorted)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(x_share, cumulative_share, label="Model gain curve", color="steelblue")
    ax.plot([0, 1], [0, 1], linestyle="--", color="black",
            label="Random baseline")
    ax.set_xlabel("Fraction of claims investigated (highest-risk first)")
    ax.set_ylabel("Fraction of total fraud captured")
    ax.set_title(f"{DS.title} — Cumulative gain curve: "
                 f"{primary_row['model']} ({primary_row['strategy']})")
    ax.legend()
    ax.grid(alpha=0.4)
    plt.tight_layout()
    plt.savefig(str(FIG_DIR / f"{P}_28_final_cumulative_gain.png"),
                bbox_inches="tight")
    plt.show()
else:
    print("Skipping Figures 7 and 8 — claim scores file not found.")
    print("Check the naming pattern in:", TABLE_DIR)

# %% SUMMARY
print("\n" + "=" * 80)
print("FINAL-EVALUATION FIGURES SAVED")
print("=" * 80)
print(f"Location: {FIG_DIR}")