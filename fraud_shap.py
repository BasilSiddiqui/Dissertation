"""SHAP for the final candidates, run after model selection.
Angoss: Tree SHAP on the raw fitted tree model (one-hot sums per predictor).
Egyptian: Permutation SHAP on the selected probability function, original columns."""
from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from fraud_common import *  # noqa: F401,F403

TREE_MODELS = {"DecisionTree", "RF", "ExtraTrees", "XGBoost", "LightGBM", "CatBoost"}
BACKGROUND_SIZE, MAX_GLOBAL_SAMPLES, LOCAL_CASES, TOP_N = 100, 3000, 3, 20


def _positive(explanation_values, base_values):
    values, base = np.asarray(explanation_values), np.asarray(base_values)
    if values.ndim == 3:
        values = values[:, :, -1]
    if base.ndim == 2:
        base = base[:, -1]
    return values, np.broadcast_to(base.reshape(-1), (len(values),))


def _tree_shap(pipeline, X_background, X_explain):
    model = pipeline.named_steps["model"]
    if isinstance(model, BalancedSampleWeight):
        model = model.estimator_

    def transform(X):  # the sampler is training-only and is not applied
        return np.asarray(pipeline.named_steps["onehot"].transform(
            pipeline.named_steps["preprocess"].transform(X)), dtype=float)

    A, B = transform(X_background), transform(X_explain)
    try:
        explainer = shap.TreeExplainer(model, data=A, feature_perturbation="interventional",
                                       model_output="raw")
        ex = explainer(B, check_additivity=False)
        method = "Tree SHAP (interventional; training background; raw model output)"
    except Exception as err:  # reported, then the documented fallback
        print(f"  Interventional Tree SHAP unsupported ({type(err).__name__}: {err}); "
              "using tree-path-dependent.")
        ex = shap.TreeExplainer(model)(B, check_additivity=False)
        method = "Tree SHAP (tree-path-dependent; raw model output)"
    values, base = _positive(ex.values, ex.base_values)
    return values, base, method


def _column_map(ds, pipeline):
    onehot = pipeline.named_steps["onehot"].named_transformers_["categorical"]
    mapping = list(ds.numeric)
    for name, categories in zip(ds.categorical, onehot.categories_):
        mapping += [name] * len(categories)
    return mapping


def _to_original(ds, values, mapping):
    """Signed sum of each predictor's one-hot columns, ordered as ds.features."""
    mapping = np.asarray(mapping)
    return np.column_stack([values[:, mapping == f].sum(axis=1) for f in ds.features])


def _permutation_shap(ds, model, X_background, X_explain):
    """Nominal columns are temporarily coded for the masker and decoded before
    every model call, so code order never reaches the model."""
    reference = pd.concat([X_background, X_explain])
    levels = {c: list(pd.unique(reference[c])) for c in ds.categorical}

    def encode(X):
        Z = X[ds.features].copy()
        for c, lv in levels.items():
            lookup = {("<NA>" if pd.isna(v) else v): i for i, v in enumerate(lv)}
            Z[c] = [lookup["<NA>" if pd.isna(v) else v] for v in X[c]]
        return Z.to_numpy(dtype=float)

    def predict(Z):
        frame = pd.DataFrame(Z, columns=ds.features)
        for c, lv in levels.items():
            frame[c] = pd.Series(np.asarray(lv, dtype=object)[frame[c].round().astype(int)],
                                 index=frame.index, dtype=X_background[c].dtype)
        return positive_probability(model, frame)

    check = predict(encode(X_explain))
    if not np.allclose(check, positive_probability(model, X_explain)):
        raise RuntimeError("Category decoding changes the model's predictions.")
    masker = shap.maskers.Independent(encode(X_background), max_samples=BACKGROUND_SIZE)
    explainer = shap.PermutationExplainer(predict, masker, seed=RANDOM_STATE,
                                          feature_names=ds.features)
    ex = explainer(encode(X_explain), max_evals=10 * (2 * len(ds.features) + 1),
                   silent=True)
    values, base = _positive(ex.values, ex.base_values)
    error = np.abs(base + values.sum(axis=1) - check).max()
    if error > 1e-3:
        raise RuntimeError(f"SHAP additivity error {error:.4f}")
    return values, base


def _cached_permutation(ds, tag, path, model, background, explain):
    """Permutation SHAP is slow, so finished results are reused after a restart."""
    stamp = fingerprint(ds, path.read_bytes(), Path(__file__).read_bytes(), len(explain))
    cache = CHECKPOINT_DIR / f"{ds.key}_shap_{tag}_{stamp}.pkl"
    if cache.exists():
        return joblib.load(cache)
    result = _permutation_shap(ds, model, background, explain)
    joblib.dump(result, cache)
    return result


def _barh(labels, values, title, xlabel, path, signed=False):
    fig, ax = plt.subplots(figsize=(9, 7))
    colours = ["firebrick" if v > 0 else "steelblue" for v in values] if signed else "steelblue"
    ax.barh(range(len(values))[::-1], values, color=colours)
    ax.set_yticks(range(len(values))[::-1], labels)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set(title=title, xlabel=xlabel)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_shap(ds) -> None:
    matplotlib.use("Agg")
    X_train, X_test, _, y_test = load_split(ds)
    table_dir, fig_dir = TABLE_DIR / "shap", FIG_DIR / "shap"
    if ds.key != "angoss":  # Angoss keeps its existing locations
        table_dir, fig_dir = TABLE_DIR / f"shap_{ds.key}", FIG_DIR / f"shap_{ds.key}"
    table_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    finals = read_table(ds.table("final_test_results.csv")).sort_values(
        "training_CV_AUC_PR", ascending=False)

    # One background and one evaluation sample, shared by every model.
    rng = np.random.default_rng(RANDOM_STATE)
    background = X_train.iloc[rng.choice(len(X_train), min(BACKGROUND_SIZE, len(X_train)),
                                         replace=False)]
    positions = np.sort(rng.choice(len(X_test), min(MAX_GLOBAL_SAMPLES, len(X_test)),
                                   replace=False))
    if ds.shap_method == "permutation":
        positions = np.arange(len(X_test))
        if SMOKE:
            positions = positions[:10]
    X_global = X_test.iloc[positions]

    long, summary = [], []
    for row in finals.itertuples():
        name, strategy = row.model, row.strategy
        low, stem = name.lower(), f"{ds.key}_shap_{name.lower()}"
        if ds.shap_method == "tree" and name not in TREE_MODELS:
            print(f"{name}: not a Tree SHAP model, skipped.")
            continue
        source = row.probability_source if ds.shap_method == "permutation" else "raw"
        model_path = MODEL_DIR / f"{ds.key}_{name}__{strategy}_{source}.pkl"
        model = joblib.load(model_path)
        claims = read_table(ds.table(f"{name}__{strategy}_test_claim_scores.csv"))
        local = claims.head(LOCAL_CASES)  # already in investigation order
        X_local = X_test.loc[local.row_index]
        print(f"SHAP: {name} + {strategy} ({source})", flush=True)

        if ds.shap_method == "tree":
            raw_values, base, method = _tree_shap(model, background, X_global)
            mapping = _column_map(ds, model)
            values = _to_original(ds, raw_values, mapping)
            local_raw, local_base, _ = _tree_shap(model, background, X_local)
            local_values = _to_original(ds, local_raw, mapping)
            unit = "SHAP value (raw model output)"
            np.savez_compressed(
                table_dir / f"{stem}_values.npz", shap_values=raw_values,
                global_test_positions=positions, global_original_indices=X_global.index,
                feature_names=np.asarray(mapping, dtype=object),
                feature_to_original=np.asarray(mapping, dtype=object), base_values=base)
        else:
            values, base = _cached_permutation(ds, f"{low}_global", model_path, model,
                                               background, X_global)
            # Local cases are among the explained test claims unless in smoke mode.
            local_values, local_base = _cached_permutation(
                ds, f"{low}_local", model_path, model, background, X_local)
            method = f"Permutation SHAP ({source} probability)"
            unit = "SHAP value (fraud probability)"
            np.savez_compressed(
                table_dir / f"{stem}_values.npz", shap_values=values,
                global_original_indices=X_global.index,
                feature_names=np.asarray(ds.features, dtype=object),
                feature_to_original=np.asarray(ds.features, dtype=object), base_values=base)

        importance = pd.DataFrame({
            "Model": name, "Strategy": strategy, "SHAP_Method": method,
            "OriginalFeature": ds.features, "MeanAbsSHAP": np.abs(values).mean(axis=0),
            "MeanSHAP": values.mean(axis=0), "MaxAbsSHAP": np.abs(values).max(axis=0)}
        ).sort_values("MeanAbsSHAP", ascending=False)
        importance.to_csv(table_dir / f"{stem}_original_feature_importance.csv", index=False)
        top = importance.head(TOP_N)
        _barh(top.OriginalFeature, top.MeanAbsSHAP, f"{name}: global SHAP importance",
              "Mean |SHAP|", fig_dir / f"{stem}_global_bar.png")
        importance["Rank"] = importance.MeanAbsSHAP.rank(method="min", ascending=False)
        long.append(importance[["OriginalFeature", "Model", "MeanAbsSHAP", "Rank"]])

        plt.figure()
        kwargs = dict(features=X_global[ds.features], feature_names=ds.features,
                      max_display=TOP_N, show=False)
        try:
            shap.summary_plot(values, rng=np.random.default_rng(RANDOM_STATE), **kwargs)
        except TypeError:  # SHAP versions without the rng argument
            np.random.seed(RANDOM_STATE)
            shap.summary_plot(values, **kwargs)
        plt.title(f"{name}: SHAP values by original predictor")
        plt.savefig(fig_dir / f"{stem}_beeswarm.png", dpi=300, bbox_inches="tight")
        plt.close()

        cases = []
        for k, claim in enumerate(local.itertuples(), 1):
            contrib = pd.DataFrame({
                "OriginalFeature": ds.features,
                "Value": X_local.iloc[k - 1][ds.features].to_numpy(),
                "SHAPValue": local_values[k - 1],
                "AbsSHAPValue": np.abs(local_values[k - 1])}
            ).sort_values("AbsSHAPValue", ascending=False)
            contrib.to_csv(table_dir / f"{stem}_local_case_{k}_contributions.csv", index=False)
            shown = contrib.head(15)
            labels = [f"{r.OriginalFeature} = {'missing' if pd.isna(r.Value) else r.Value}"
                      for r in shown.itertuples()]
            _barh(labels, shown.SHAPValue, f"{name}: high-risk claim {k} "
                  f"(P={claim.selected_probability:.3f})", unit,
                  fig_dir / f"{stem}_local_case_{k}.png", signed=True)
            cases.append({"Model": name, "Strategy": strategy, "Case": k,
                          "row_index": claim.row_index,
                          "observed_fraud": claim.observed_fraud,
                          "selected_probability": claim.selected_probability,
                          "probability_source": claim.probability_source,
                          "risk_tier": claim.risk_tier,
                          "binary_prediction": claim.binary_prediction,
                          "SHAP_base_value": float(local_base[k - 1])})
        pd.DataFrame(cases).to_csv(table_dir / f"{stem}_local_cases_summary.csv", index=False)
        summary.append({"Model": name, "Strategy": strategy,
                        "SelectedProbabilitySource_File5": row.probability_source,
                        "ExplainedOutput": source, "SHAP_Method": method,
                        "GlobalClaimsExplained": len(X_global),
                        "BackgroundClaims": len(background)})

    if not long:
        raise RuntimeError("No final candidate could be explained.")
    long = pd.concat(long, ignore_index=True)
    long.to_csv(table_dir / f"{ds.key}_shap_cross_model_long.csv", index=False)
    ranks = long.pivot_table(index="OriginalFeature", columns="Model", values="Rank")
    models = [s["Model"] for s in summary]
    ranks["AverageRank"] = ranks[models].mean(axis=1)
    ranks["ModelsPresent"] = ranks[models].notna().sum(axis=1)
    ranks.sort_values("AverageRank").reset_index().to_csv(
        table_dir / f"{ds.key}_shap_cross_model_feature_ranks.csv", index=False)
    pd.DataFrame(summary).to_csv(table_dir / f"{ds.key}_shap_run_summary.csv", index=False)
    print("SHAP complete.")
