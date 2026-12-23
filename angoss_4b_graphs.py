# %% =========================================================
# ANGOSS — HYPERPARAMETER TUNING VISUALISATION (reads saved CSVs)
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

STAGE1_RESULTS_PATH = TABLE_DIR / f"{P}_stage1_tuning_results.csv"
STAGE2_RESULTS_PATH = TABLE_DIR / f"{P}_stage2_tuning_results.csv"

# =========================================================
# LOAD SAVED RESULTS
# =========================================================

stage1_df = pd.read_csv(STAGE1_RESULTS_PATH, keep_default_na=False, na_values=[""])
stage2_df = pd.read_csv(STAGE2_RESULTS_PATH, keep_default_na=False, na_values=[""])

# Coerce numerics
for df in (stage1_df, stage2_df):
    for col in df.columns:
        if df[col].dtype == object:
            try:
                df[col] = pd.to_numeric(df[col])
            except (ValueError, TypeError):
                pass

print("=" * 80)
print("LOADED TUNING RESULTS")
print("=" * 80)
print(f"Stage 1 models tuned: {len(stage1_df)}")
print(f"Stage 2 models tuned: {len(stage2_df)}")

# =========================================================
# FIGURE 1 — Screening → Stage 1 → Stage 2 progression
# =========================================================

# Merge Stage 1 and Stage 2 on model + strategy
merged = (
    stage2_df
    .merge(
        stage1_df[["model", "strategy", "screening_AUC_PR"]],
        on=["model", "strategy"],
        how="left",
    )
)

merged = merged.sort_values("stage2_AUC_PR", ascending=True)

fig, ax = plt.subplots(figsize=(10, 6))

y = np.arange(len(merged))
height = 0.25

ax.barh(y + height, merged["screening_AUC_PR"], height=height,
        label="Screening", color="#9ecae1")
ax.barh(y,          merged["stage1_AUC_PR"],    height=height,
        label="Stage 1 (20 trials)", color="#4292c6")
ax.barh(y - height, merged["stage2_AUC_PR"],    height=height,
        label="Stage 2 (50 trials)", color="#08519c")

ax.set_yticks(y)
ax.set_yticklabels([f"{m} ({s})" for m, s in zip(merged["model"], merged["strategy"])])
ax.set_xlabel("Mean CV AUC-PR")
ax.set_title(f"{DS.title} — Tuning progression: screening → Stage 1 → Stage 2")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(str(FIG_DIR / f"{P}_14_tuning_progression.png"), bbox_inches="tight")
plt.show()

# =========================================================
# FIGURE 2 — Stage 1 tuning gain per model
# =========================================================

s1 = stage1_df.sort_values("tuned_AUC_PR", ascending=True).copy()
s1["gain"] = s1["tuned_AUC_PR"] - s1["screening_AUC_PR"]

fig, ax = plt.subplots(figsize=(10, 7))

y = np.arange(len(s1))
height = 0.35

ax.barh(y + height / 2, s1["screening_AUC_PR"], height=height,
        label="Screening", color="#9ecae1")
ax.barh(y - height / 2, s1["tuned_AUC_PR"],     height=height,
        label="Stage 1 tuned", color="#08519c")

for i, gain in enumerate(s1["gain"]):
    color = "green" if gain >= 0 else "firebrick"
    sign = "+" if gain >= 0 else ""
    ax.text(
        s1["tuned_AUC_PR"].iloc[i] + 0.002,
        y[i],
        f"{sign}{gain:.4f}",
        va="center", fontsize=8, color=color,
    )

ax.set_yticks(y)
ax.set_yticklabels([f"{m} ({s})" for m, s in zip(s1["model"], s1["strategy"])])
ax.set_xlabel("Mean CV AUC-PR")
ax.set_title(f"{DS.title} — Stage 1 tuning gain per model")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(str(FIG_DIR / f"{P}_15_tuning_stage1_gain.png"), bbox_inches="tight")
plt.show()

# =========================================================
# FIGURE 3 — Optuna optimisation history (Stage 1, per model)
# =========================================================

stage1_history_files = sorted(
    glob.glob(str(TABLE_DIR / f"{P}_stage1_optuna_*.csv"))
)

fig, ax = plt.subplots(figsize=(11, 7))

colors = plt.cm.tab20(np.linspace(0, 1, len(stage1_history_files)))

for color, path in zip(colors, stage1_history_files):
    # Extract model name from filename
    basename = os.path.basename(path).replace(f"{P}_stage1_optuna_", "").replace(".csv", "")
    try:
        hist = pd.read_csv(path)
    except Exception:
        continue

    if "value" not in hist.columns:
        continue

    # Drop failed/pruned trials
    if "state" in hist.columns:
        hist = hist[hist["state"] == "COMPLETE"]

    values = pd.to_numeric(hist["value"], errors="coerce").dropna().values
    if len(values) == 0:
        continue

    # Best-so-far curve
    best_so_far = np.maximum.accumulate(values)
    ax.plot(
        np.arange(1, len(best_so_far) + 1),
        best_so_far,
        marker="o",
        markersize=3,
        linewidth=1.2,
        color=color,
        label=basename,
    )

ax.set_xlabel("Completed trial (pruned trials omitted)")
ax.set_ylabel("Best CV AUC-PR so far")
ax.set_title(f"{DS.title} — Stage 1 Optuna optimisation history")
ax.legend(loc="lower right", fontsize=8, ncol=2)
plt.tight_layout()
plt.savefig(str(FIG_DIR / f"{P}_16_tuning_stage1_history.png"), bbox_inches="tight")
plt.show()

# =========================================================
# FIGURE 4 — Stage 2 Optuna optimisation history (top 5)
# =========================================================

stage2_history_files = sorted(
    glob.glob(str(TABLE_DIR / f"{P}_stage2_optuna_*.csv"))
)

fig, ax = plt.subplots(figsize=(11, 6))

colors = plt.cm.tab10(np.linspace(0, 1, len(stage2_history_files)))

for color, path in zip(colors, stage2_history_files):
    basename = os.path.basename(path).replace(f"{P}_stage2_optuna_", "").replace(".csv", "")
    try:
        hist = pd.read_csv(path)
    except Exception:
        continue

    if "value" not in hist.columns:
        continue

    if "state" in hist.columns:
        hist = hist[hist["state"] == "COMPLETE"]

    values = pd.to_numeric(hist["value"], errors="coerce").dropna().values
    if len(values) == 0:
        continue

    best_so_far = np.maximum.accumulate(values)
    ax.plot(
        np.arange(1, len(best_so_far) + 1),
        best_so_far,
        marker="o",
        markersize=3,
        linewidth=1.5,
        color=color,
        label=basename,
    )

ax.set_xlabel("Completed trial (pruned trials omitted)")
ax.set_ylabel("Best CV AUC-PR so far")
ax.set_title(f"{DS.title} — Stage 2 Optuna optimisation history (top 5 configurations)")
ax.legend(loc="lower right", fontsize=9)
plt.tight_layout()
plt.savefig(str(FIG_DIR / f"{P}_17_tuning_stage2_history.png"), bbox_inches="tight")
plt.show()

# =========================================================
# FIGURE 5 — Distribution of trial scores per model (Stage 1)
# =========================================================

trial_records = []

for path in stage1_history_files:
    basename = os.path.basename(path).replace(f"{P}_stage1_optuna_", "").replace(".csv", "")
    try:
        hist = pd.read_csv(path)
    except Exception:
        continue

    if "value" not in hist.columns:
        continue

    if "state" in hist.columns:
        hist = hist[hist["state"] == "COMPLETE"]

    values = pd.to_numeric(hist["value"], errors="coerce").dropna().values
    for v in values:
        trial_records.append({"configuration": basename, "value": v})

trials_df = pd.DataFrame(trial_records)

if len(trials_df) > 0:
    # Order by median score
    order = (
        trials_df
        .groupby("configuration")["value"]
        .median()
        .sort_values(ascending=False)
        .index
    )

    fig, ax = plt.subplots(figsize=(11, 7))
    sns.boxplot(
        data=trials_df,
        y="configuration",
        x="value",
        order=order,
        ax=ax,
        color="#9ecae1",
    )
    sns.stripplot(
        data=trials_df,
        y="configuration",
        x="value",
        order=order,
        ax=ax,
        color="black",
        alpha=0.4,
        size=3,
    )
    ax.set_xlabel("CV AUC-PR per trial")
    ax.set_ylabel("Configuration")
    ax.set_title(f"{DS.title} — Distribution of Stage 1 trial scores per configuration")
    plt.tight_layout()
    plt.savefig(str(FIG_DIR / f"{P}_18_tuning_trial_distribution.png"), bbox_inches="tight")
    plt.show()

# =========================================================
# FIGURE 6 — Hyperparameter correlation with trial value (Stage 2)
# =========================================================

importance_records = []

for path in stage2_history_files:
    basename = os.path.basename(path).replace(f"{P}_stage2_optuna_", "").replace(".csv", "")
    try:
        hist = pd.read_csv(path)
    except Exception:
        continue

    if "value" not in hist.columns:
        continue

    if "state" in hist.columns:
        hist = hist[hist["state"] == "COMPLETE"]

    param_cols = [c for c in hist.columns if c.startswith("params_")]

    for col in param_cols:
        series = pd.to_numeric(hist[col], errors="coerce")
        value_series = pd.to_numeric(hist["value"], errors="coerce")

        # Only compute correlation if the column has numeric variation
        mask = series.notna() & value_series.notna()
        if mask.sum() < 10 or series[mask].nunique() < 2:
            continue

        corr = series[mask].corr(value_series[mask], method="spearman")
        if pd.isna(corr):
            continue

        importance_records.append({
            "configuration": basename,
            "parameter": col.replace("params_", ""),
            "spearman_corr": corr,
            "abs_corr": abs(corr),
        })

if len(importance_records) > 0:
    importance_df = pd.DataFrame(importance_records)

    # Top parameters per configuration
    top_per_config = (
        importance_df
        .sort_values("abs_corr", ascending=False)
        .groupby("configuration")
        .head(5)
        .sort_values(["configuration", "abs_corr"], ascending=[True, True])
    )

    fig, ax = plt.subplots(figsize=(11, 8))

    labels = []
    values = []
    colors = []

    for _, row in top_per_config.iterrows():
        labels.append(f"{row['configuration']} :: {row['parameter']}")
        values.append(row["spearman_corr"])
        colors.append("steelblue" if row["spearman_corr"] >= 0 else "firebrick")

    ax.barh(labels, values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Spearman correlation with CV AUC-PR")
    ax.set_title(f"{DS.title} — Top hyperparameter associations (Stage 2)\n"
                 "Positive = larger value → higher AUC-PR; negative = inverse")
    plt.tight_layout()
    plt.savefig(str(FIG_DIR / f"{P}_19_tuning_hyperparameter_importance.png"), bbox_inches="tight")
    plt.show()

    # Save the importance table as well
    importance_df.to_csv(str(TABLE_DIR / f"{P}_tuning_hyperparameter_importance.csv"), index=False)

# =========================================================
# FIGURE 7 — Stage 1 vs Stage 2 gain for the top 5
# =========================================================

merged_gain = merged.copy()
merged_gain["stage1_gain"] = merged_gain["stage1_AUC_PR"] - merged_gain["screening_AUC_PR"]
merged_gain["stage2_gain"] = merged_gain["stage2_AUC_PR"] - merged_gain["stage1_AUC_PR"]

merged_gain = merged_gain.sort_values("stage2_AUC_PR", ascending=True)

fig, ax = plt.subplots(figsize=(10, 6))

y = np.arange(len(merged_gain))
height = 0.35

ax.barh(y + height / 2, merged_gain["stage1_gain"], height=height,
        label="Screening → Stage 1", color="#4292c6")
ax.barh(y - height / 2, merged_gain["stage2_gain"], height=height,
        label="Stage 1 → Stage 2", color="#08519c")

ax.axvline(0, color="black", linewidth=0.8)
ax.set_yticks(y)
ax.set_yticklabels([f"{m} ({s})" for m, s in zip(merged_gain["model"], merged_gain["strategy"])])
ax.set_xlabel("Change in CV AUC-PR")
ax.set_title(f"{DS.title} — Tuning gain at each stage (top 5 configurations)")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(str(FIG_DIR / f"{P}_20_tuning_stage_gain.png"), bbox_inches="tight")
plt.show()

# =========================================================
# SUMMARY
# =========================================================

print("\n" + "=" * 80)
print("TUNING FIGURES SAVED")
print("=" * 80)
print(f"Location: {FIG_DIR}")
print(f"  Files: {P}_14 ... {P}_20_tuning_*.png")

print("\nExtra table saved:")
print(f"  {TABLE_DIR / f'{P}_tuning_hyperparameter_importance.csv'}")