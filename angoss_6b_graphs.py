# %% =========================================================
# ANGOSS — SHAP VISUALISATION (reads File 6 outputs)
# =========================================================

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

try:
    import shap
except ImportError:
    shap = None

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 100

import os
from fraud_common import DATASETS, FIG_DIR, TABLE_DIR, read_table

DS = DATASETS[os.environ.get("FRAUD_DATASET", "angoss")]
P = DS.key
_sub = "shap" if P == "angoss" else f"shap_{P}"
SHAP_TABLE_DIR = TABLE_DIR / _sub
SHAP_FIG_DIR = FIG_DIR / _sub
os.makedirs(SHAP_FIG_DIR, exist_ok=True)

MODEL_NAMES = pd.read_csv(SHAP_TABLE_DIR / f"{P}_shap_run_summary.csv")["Model"].tolist()
TOP_N = 15

# %% =========================================================
# LOAD CROSS-MODEL TABLES
# =========================================================

cross_long = pd.read_csv(
    str(SHAP_TABLE_DIR / f"{P}_shap_cross_model_long.csv")
)
cross_ranks = pd.read_csv(
    str(SHAP_TABLE_DIR / f"{P}_shap_cross_model_feature_ranks.csv")
)

print("Loaded cross-model tables.")
print(f"  Long format rows: {len(cross_long)}")
print(f"  Features ranked:  {len(cross_ranks)}")

# %% =========================================================
# FIGURE 1 — Cross-model rank heatmap (top 20 by average rank)
# =========================================================

top_features = cross_ranks.head(20)["OriginalFeature"].tolist()

rank_matrix = cross_ranks.set_index("OriginalFeature")[MODEL_NAMES]
rank_matrix = rank_matrix.loc[top_features]

fig, ax = plt.subplots(figsize=(8, 10))
sns.heatmap(
    rank_matrix,
    annot=True, fmt=".0f",
    cmap="RdYlGn_r",
    cbar_kws={"label": "Rank (1 = most important)"},
    ax=ax,
)
ax.set_title(
    f"{DS.title} — SHAP feature rank across models\n"
    "Top 20 features by average rank (lower = more important)"
)
ax.set_xlabel("Model")
ax.set_ylabel("Original feature")
plt.tight_layout()
plt.savefig(str(SHAP_FIG_DIR / f"{P}_29_shap_rank_heatmap.png"),
            dpi=300, bbox_inches="tight")
plt.show()

# %% =========================================================
# FIGURE 2 — Rank stability (dot plot per feature across models)
# =========================================================

fig, ax = plt.subplots(figsize=(10, 10))

y_positions = np.arange(len(top_features))
colors = plt.cm.tab10(np.linspace(0, 1, len(MODEL_NAMES)))

for model_name, color in zip(MODEL_NAMES, colors):
    ranks = rank_matrix[model_name].values
    ax.scatter(
        ranks, y_positions,
        label=model_name, s=80, alpha=0.85,
        color=color, edgecolor="black", linewidth=0.5,
    )

ax.set_yticks(y_positions)
ax.set_yticklabels(top_features)
ax.invert_yaxis()
ax.set_xlabel("Rank (1 = most important)")
ax.set_title(f"{DS.title} — Per-model SHAP feature rank stability")
ax.legend(title="Model", loc="lower right", fontsize=9)
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(str(SHAP_FIG_DIR / f"{P}_30_shap_rank_stability.png"),
            dpi=300, bbox_inches="tight")
plt.show()

# %% =========================================================
# FIGURE 3 — How many models place feature in top-10 / top-20
# =========================================================

presence = pd.DataFrame({
    "Feature": top_features,
    "Top10_count": (rank_matrix <= 10).sum(axis=1).values,
    "Top20_count": (rank_matrix <= 20).sum(axis=1).values,
})

fig, ax = plt.subplots(figsize=(9, 8))

y_pos = np.arange(len(presence))
height = 0.35

ax.barh(y_pos - height/2, presence["Top10_count"], height=height,
        label="In top-10", color="firebrick")
ax.barh(y_pos + height/2, presence["Top20_count"], height=height,
        label="In top-20", color="steelblue")

ax.set_yticks(y_pos)
ax.set_yticklabels(presence["Feature"])
ax.set_xlabel(f"Number of models (out of {len(MODEL_NAMES)})")
ax.set_title(f"{DS.title} — Cross-model agreement on feature importance")
ax.set_xlim(0, len(MODEL_NAMES) + 0.5)
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(str(SHAP_FIG_DIR / f"{P}_31_shap_agreement.png"),
            dpi=300, bbox_inches="tight")
plt.show()

# %% =========================================================
# FIGURE 4 — Per-model top-10 bar comparison
# =========================================================

fig, axes = plt.subplots(1, len(MODEL_NAMES), figsize=(4.4 * len(MODEL_NAMES), 7),
                         sharey=False, squeeze=False)
axes = axes[0]

for ax, model_name in zip(axes, MODEL_NAMES):
    subset = (
        cross_long[cross_long["Model"] == model_name]
        .nlargest(10, "MeanAbsSHAP")
        .iloc[::-1]
    )
    ax.barh(subset["OriginalFeature"], subset["MeanAbsSHAP"], color="steelblue")
    ax.set_title(model_name, fontsize=11)
    ax.set_xlabel("Mean |SHAP|")
    ax.tick_params(axis="y", labelsize=9)

plt.suptitle(f"{DS.title} — Per-model top 10 SHAP features", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig(str(SHAP_FIG_DIR / f"{P}_32_shap_per_model_top10.png"),
            dpi=300, bbox_inches="tight")
plt.show()

# %% =========================================================
# FIGURE 5 — Normalised importance profile for the big three
# (so shapes can be compared across scales)
# =========================================================

major_models = MODEL_NAMES[:3]
fig, ax = plt.subplots(figsize=(10, 7))

for model_name in major_models:
    subset = (
        cross_long[cross_long["Model"] == model_name]
        .sort_values("MeanAbsSHAP", ascending=False)
        .head(15)
        .copy()
    )
    subset["NormImportance"] = subset["MeanAbsSHAP"] / subset["MeanAbsSHAP"].sum()
    ax.plot(
        np.arange(1, len(subset) + 1),
        subset["NormImportance"],
        marker="o", label=model_name,
    )

ax.set_xlabel("Feature rank")
ax.set_ylabel("Normalised mean |SHAP|")
ax.set_title(f"{DS.title} — Normalised importance profile (three highest-ranked candidates)")
ax.set_xticks(np.arange(1, 16))
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(str(SHAP_FIG_DIR / f"{P}_33_shap_importance_profile.png"),
            dpi=300, bbox_inches="tight")
plt.show()

# %% =========================================================
# FIGURE 6 — Local SHAP contribution bars for the top 3 high-risk claims
# =========================================================

local_files = sorted(glob.glob(
    str(SHAP_TABLE_DIR / f"{P}_shap_*_local_case_*_contributions.csv")
))

# Group by model
for model_name in MODEL_NAMES:
    model_files = [
        f for f in local_files
        if f"{P}_shap_{model_name.lower()}_local_case_" in f
    ]

    if not model_files:
        continue

    fig, axes = plt.subplots(1, len(model_files),
                              figsize=(6 * len(model_files), 6))
    if len(model_files) == 1:
        axes = [axes]

    for ax, path in zip(axes, model_files):
        case_num = path.split("_local_case_")[-1].replace("_contributions.csv", "")
        contrib = pd.read_csv(path).nlargest(15, "AbsSHAPValue").sort_values("SHAPValue")

        colors = ["firebrick" if v > 0 else "steelblue" for v in contrib["SHAPValue"]]
        ax.barh(contrib["OriginalFeature"], contrib["SHAPValue"], color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(f"Case {case_num}", fontsize=11)
        ax.set_xlabel("SHAP value (positive = pushes toward fraud)")
        ax.tick_params(axis="y", labelsize=8)

    plt.suptitle(
        f"{DS.title} — {model_name}: top local SHAP contributors (high-risk test claims)",
        fontsize=13, y=1.02,
    )
    plt.tight_layout()
    plt.savefig(
        str(SHAP_FIG_DIR / f"{P}_34_shap_local_{model_name.lower()}.png"),
        dpi=300, bbox_inches="tight",
    )
    plt.show()

# %% =========================================================
# FIGURE 7 — SHAP value distribution (beeswarm-style) for the primary model
# =========================================================

if shap is not None:
    primary_model = MODEL_NAMES[0]
    npz_path = str(SHAP_TABLE_DIR / f"{P}_shap_{primary_model.lower()}_values.npz")

    if os.path.exists(npz_path):
        data = np.load(npz_path, allow_pickle=True)
        shap_values = data["shap_values"]
        feature_names = list(data["feature_names"])
        feature_to_original = list(data["feature_to_original"])

        # Aggregate one-hot dummies back to original features
        original_features = list(dict.fromkeys(feature_to_original))
        aggregated = np.zeros((shap_values.shape[0], len(original_features)))

        for j, feat in enumerate(original_features):
            cols = [i for i, name in enumerate(feature_to_original) if name == feat]
            aggregated[:, j] = shap_values[:, cols].sum(axis=1)

        plt.figure(figsize=(10, 8))
        try:
            shap.summary_plot(
                aggregated,
                feature_names=original_features,
                max_display=TOP_N,
                show=False,
            )
            plt.title(f"{primary_model} — Aggregated SHAP beeswarm (top {TOP_N})")
            plt.tight_layout()
            plt.savefig(
                str(SHAP_FIG_DIR / f"{P}_35_shap_beeswarm_{primary_model.lower()}.png"),
                dpi=300, bbox_inches="tight",
            )
            plt.show()
        except Exception as e:
            print(f"Beeswarm plot failed: {e}")

# %% =========================================================
# FIGURE 8 — Summary table as a figure (top features × models)
# =========================================================

fig, ax = plt.subplots(figsize=(10, 8))
ax.axis("off")

display_df = cross_ranks.head(15)[
    ["OriginalFeature"] + MODEL_NAMES + ["AverageRank", "ModelsPresent"]
].copy()
display_df = display_df.round({"AverageRank": 2})

table = ax.table(
    cellText=display_df.values,
    colLabels=display_df.columns,
    loc="center",
    cellLoc="center",
)
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 1.5)
ax.set_title(
    f"{DS.title} — Top 15 features by average cross-model SHAP rank",
    fontsize=12, pad=20,
)
plt.tight_layout()
plt.savefig(str(SHAP_FIG_DIR / f"{P}_36_shap_summary_table.png"),
            dpi=300, bbox_inches="tight")
plt.show()

# %% =========================================================
# SUMMARY
# =========================================================

print("\n" + "=" * 80)
print("SHAP FIGURES SAVED")
print("=" * 80)
print(f"Location: {SHAP_FIG_DIR}")
print(f"  Files: {P}_29 ... {P}_36_shap_*.png")