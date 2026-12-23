"""Screening, two-stage Optuna tuning and final evaluation (both datasets)."""
from __future__ import annotations

import json
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score
from sklearn.model_selection import cross_val_predict

from fraud_common import *  # noqa: F401,F403  (project constants and helpers)

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ================================================================ screening
def _cv_row(name, strategy, probs, y_train, folds):
    """Fold-mean and pooled out-of-fold metrics for one configuration."""
    per_fold = pd.DataFrame([metrics_at(y_train.to_numpy()[va], probs[va]) for va in folds])
    row = {"strategy": strategy, "model": name, "status": "Completed"}
    for m in ("AUC_PR", "AUC_ROC", "Brier"):
        row[f"CV_{m}_Mean"], row[f"CV_{m}_SD"] = per_fold[m].mean(), per_fold[m].std(ddof=1)
    for m in ("Precision", "Recall", "F1"):
        row[f"CV_{m}_Mean"] = per_fold[m].mean()
    row.update({f"OOF_{k}": v for k, v in metrics_at(y_train, probs).items()})
    return row


def run_screening(ds) -> None:
    X_train, _, y_train, _ = load_split(ds, create=True)
    save_environment(ds)
    ckpt = CHECKPOINT_DIR / f"{ds.key}_screening.pkl"
    stamp = fingerprint(ds, "screening")
    state = joblib.load(ckpt) if ckpt.exists() else {"stamp": stamp, "done": {}}
    if state["stamp"] != stamp:
        print("Data or code changed since the checkpoint: screening restarts.")
        state = {"stamp": stamp, "done": {}}

    fold_ids = [va for _, va in cv_splitter().split(X_train, y_train)]
    fold_of = np.empty(len(y_train), dtype=int)
    for k, va in enumerate(fold_ids, 1):
        fold_of[va] = k

    cache: dict = {}
    configs = [("Baseline", "None")] + [(m, s) for s in STRATEGIES for m in MODEL_NAMES]
    for n, (name, strategy) in enumerate(configs, 1):
        if (name, strategy) in state["done"]:
            continue
        if name != "Baseline" and strategy == "ClassWeight" and not supports_class_weight(name):
            state["done"][name, strategy] = (
                {"strategy": strategy, "model": name, "status": "Not applicable",
                 "notes": "Estimator has no class-weighting mechanism."}, None)
            continue
        probs, not_converged = np.full(len(y_train), np.nan), 0
        if name == "Baseline":
            for tr, va in cv_splitter().split(X_train, y_train):
                dummy = DummyClassifier(strategy="most_frequent").fit(
                    X_train.iloc[tr], y_train.iloc[tr])
                probs[va] = positive_probability(dummy, X_train.iloc[va])
        else:
            for A, b, B, _, va in fold_matrices(ds, strategy, X_train, y_train, cache):
                model = build_model(name, strategy, b)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ConvergenceWarning)
                    model.fit(A, b)
                not_converged += any(issubclass(w.category, ConvergenceWarning) for w in caught)
                probs[va] = positive_probability(model, B)
        row = _cv_row(name, strategy, probs, y_train, fold_ids)
        row["notes"] = ("Majority-class baseline" if name == "Baseline" else
                        f"ConvergenceWarning in {not_converged}/5 folds" if not_converged else "")
        oof = pd.DataFrame({"row_index": X_train.index, "fold": fold_of, "strategy": strategy,
                            "model": name, "observed_fraud": y_train.values,
                            "oof_probability": probs,
                            "oof_prediction_050": (probs >= 0.5).astype(int)})
        state["done"][name, strategy] = (row, oof)
        joblib.dump(state, ckpt)
        print(f"[{n}/{len(configs)}] {name:12s} {strategy:11s} AP={row['CV_AUC_PR_Mean']:.4f} "
              f"Brier={row['OOF_Brier']:.4f} {row['notes']}", flush=True)

    results = (pd.DataFrame([r for r, _ in state["done"].values()])
               .sort_values(["status", "CV_AUC_PR_Mean"], ascending=[True, False],
                            na_position="last"))
    results.to_csv(ds.table("model_screening_cv.csv"), index=False)
    pd.concat([o for _, o in state["done"].values() if o is not None]).to_csv(
        ds.table("oof_probabilities.csv"), index=False)
    completed = results[(results.status == "Completed") & (results.model != "Baseline")]
    completed.head(10).to_csv(ds.table("top10_screening_models.csv"), index=False)
    print("\nScreening complete. Test set not used.")


# ================================================================ tuning
def _objective(ds, name, strategy, X_train, y_train, cache):
    def objective(trial):
        params = suggest_params(trial, name)
        scores = []
        for step, (A, b, B, c, _) in enumerate(
                fold_matrices(ds, strategy, X_train, y_train, cache), 1):
            with warnings.catch_warnings():
                # Counted and reported at screening; repeated per fold here.
                warnings.simplefilter("ignore", ConvergenceWarning)
                model = build_model(name, strategy, b, params).fit(A, b)
            scores.append(average_precision_score(c, positive_probability(model, B)))
            if step >= 2:
                trial.report(float(np.mean(scores)), step=step)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        return float(np.mean(scores))
    return objective


def _optimise(study, path, objective, target: int):
    """Run until the study holds `target` trials, saving after every trial."""
    missing = target - len(study.trials)
    if missing > 0:
        # Pickling the whole study keeps the sampler state, so an interrupted
        # run resumes with the same trial sequence.
        study.optimize(objective, n_trials=missing,
                       callbacks=[lambda s, t: joblib.dump(s, path)])


def run_tuning(ds) -> None:
    X_train, _, y_train, _ = load_split(ds)
    stamp = fingerprint(ds, "tuning", ds.table("model_screening_cv.csv").read_bytes())
    screening = read_table(ds.table("model_screening_cv.csv"))
    screening = screening[(screening.status == "Completed") & (screening.model != "Baseline")]
    best = (screening.loc[screening.groupby("model").CV_AUC_PR_Mean.idxmax()]
            .sort_values("CV_AUC_PR_Mean", ascending=False))
    if len(best) != len(MODEL_NAMES):
        raise RuntimeError("Screening is incomplete: rerun the modelling script.")
    cache: dict = {}

    def study_path(name, strategy):
        return CHECKPOINT_DIR / f"{ds.key}_study_{name}_{strategy}.pkl"

    def open_study(name, strategy):
        path = study_path(name, strategy)
        if path.exists():
            study = joblib.load(path)
            if study.user_attrs.get("stamp") == stamp:
                return study
        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2))
        study.set_user_attr("stamp", stamp)
        return study

    def record(stage, name, strategy, study, frame):
        tag = f"{ds.key}_stage{stage}_optuna_{name}_{strategy}.csv"
        frame.to_csv(TABLE_DIR / tag, index=False)
        return {"model": name, "strategy": strategy, "params": study.best_params}

    stage1, params1, studies = [], {}, {}
    for n, cand in enumerate(best.itertuples(), 1):
        name, strategy = cand.model, cand.strategy
        study = open_study(name, strategy)
        _optimise(study, study_path(name, strategy),
                  _objective(ds, name, strategy, X_train, y_train, cache), STAGE1_TRIALS)
        # A resumed study may already contain Stage 2 trials: Stage 1 = the first 20.
        first = [t for t in study.trials[:STAGE1_TRIALS]
                 if t.state == optuna.trial.TrialState.COMPLETE]
        top = max(first, key=lambda t: t.value)
        entry = record(1, name, strategy, study, study.trials_dataframe().head(STAGE1_TRIALS))
        entry.update(params=top.params, screening_AUC_PR=float(cand.CV_AUC_PR_Mean),
                     tuned_AUC_PR=float(top.value))
        params1[f"{name}__{strategy}"] = entry
        stage1.append({k: entry[k] for k in
                       ("model", "strategy", "screening_AUC_PR", "tuned_AUC_PR")}
                      | {"n_trials": STAGE1_TRIALS,
                         "pruned_trials": sum(t.state.name == "PRUNED"
                                              for t in study.trials[:STAGE1_TRIALS])})
        studies[name, strategy] = study
        print(f"Stage 1 [{n}/{len(best)}] {name} + {strategy}: {top.value:.4f}", flush=True)

    stage1 = pd.DataFrame(stage1).sort_values("tuned_AUC_PR", ascending=False)
    stage1.to_csv(ds.table("stage1_tuning_results.csv"), index=False)
    ds.table("stage1_best_parameters.json").write_text(json.dumps(params1, indent=2))

    stage2, params2 = [], {}
    for n, cand in enumerate(stage1.head(TOP_K).itertuples(), 1):
        name, strategy = cand.model, cand.strategy
        study = studies[name, strategy]
        # Continue the Stage 1 study: 50 further, non-duplicated trials.
        _optimise(study, study_path(name, strategy),
                  _objective(ds, name, strategy, X_train, y_train, cache),
                  STAGE1_TRIALS + STAGE2_TRIALS)
        entry = record(2, name, strategy, study,
                       study.trials_dataframe().iloc[STAGE1_TRIALS:])
        entry.update(stage1_AUC_PR=float(cand.tuned_AUC_PR),
                     stage2_AUC_PR=float(study.best_value))
        params2[f"{name}__{strategy}"] = entry
        stage2.append({k: entry[k] for k in
                       ("model", "strategy", "stage1_AUC_PR", "stage2_AUC_PR")}
                      | {"n_trials": STAGE2_TRIALS})
        print(f"Stage 2 [{n}/{TOP_K}] {name} + {strategy}: {study.best_value:.4f}", flush=True)

    pd.DataFrame(stage2).sort_values("stage2_AUC_PR", ascending=False).to_csv(
        ds.table("stage2_tuning_results.csv"), index=False)
    ds.table("stage2_best_parameters.json").write_text(json.dumps(params2, indent=2))
    print("\nTuning complete. Test set not used.")


# ================================================================ evaluation
def _calibrated(pipeline):
    return CalibratedClassifierCV(estimator=pipeline, method="sigmoid", cv=5, ensemble=False)


def run_final_evaluation(ds) -> None:
    X_train, X_test, y_train, y_test = load_split(ds)
    save_environment(ds)
    candidates = (read_table(ds.table("stage2_tuning_results.csv"))
                  .sort_values("stage2_AUC_PR", ascending=False).head(TOP_K))
    tuned = json.loads(ds.table("stage2_best_parameters.json").read_text())
    finals, calibrations, tiers, priorities, curves = [], [], [], [], []

    for cand in candidates.itertuples():
        name, strategy = cand.model, cand.strategy
        key = f"{name}__{strategy}"
        print(f"\n{name} + {strategy}", flush=True)
        template = build_pipeline(ds, name, strategy, tuned[key]["params"], y_train)

        # Training-only out-of-fold probabilities. The calibrated ones are nested:
        # each sigmoid is fitted inside the outer training fold.
        oof = {source: cross_val_predict(est, X_train, y_train, cv=cv_splitter(),
                                         method="predict_proba")[:, 1]
               for source, est in (("raw", template), ("calibrated", _calibrated(template)))}
        brier = {s: brier_score_loss(y_train, p) for s, p in oof.items()}
        source = "calibrated" if brier["calibrated"] < brier["raw"] else "raw"
        threshold, threshold_table = find_best_threshold(y_train, oof[source])
        pd.DataFrame({"row_index": X_train.index, "observed_fraud": y_train.values,
                      "raw_oof_probability": oof["raw"],
                      "calibrated_oof_probability": oof["calibrated"],
                      "selected_oof_probability": oof[source],
                      "selected_probability_source": source}).to_csv(
            ds.table(f"{name}_{strategy}_oof_probabilities.csv"), index=False)
        threshold_table.to_csv(
            ds.table(f"{name}_{strategy}_{source}_threshold_analysis.csv"), index=False)

        # Source and threshold are now fixed: fit on all training data, score test.
        models = {"raw": clone(template).fit(X_train, y_train),
                  "calibrated": _calibrated(clone(template)).fit(X_train, y_train)}
        paths = {s: MODEL_DIR / f"{ds.key}_{key}_{s}.pkl" for s in models}
        for s, m in models.items():
            joblib.dump(m, paths[s])
        test = {s: positive_probability(m, X_test) for s, m in models.items()}
        p = test[source]
        test_metrics = {s: metrics_at(y_test, v, threshold) for s, v in test.items()}
        sel = test_metrics[source]
        tier = risk_tier(p)

        order = rank_claims(p)
        claims = pd.DataFrame({
            "row_index": X_test.index, "observed_fraud": y_test.values,
            "raw_fraud_probability": test["raw"],
            "calibrated_fraud_probability": test["calibrated"],
            "selected_probability": p, "probability_source": source,
            "binary_prediction": (p >= threshold).astype(int), "risk_tier": tier}
        ).iloc[order]
        claims.insert(0, "investigation_rank", np.arange(1, len(claims) + 1))
        claims.to_csv(ds.table(f"{key}_test_claim_scores.csv"), index=False)

        for label in ("Low", "Medium", "High"):
            mask = tier == label
            tiers.append({"risk_tier": label, "claims": int(mask.sum()),
                          "fraud_cases": int(y_test[mask].sum()),
                          "observed_fraud_rate": y_test[mask].mean() if mask.any() else np.nan,
                          "mean_predicted_probability": p[mask].mean() if mask.any() else np.nan,
                          "claim_percentage": mask.mean(),
                          "fraud_capture_rate": y_test[mask].sum() / y_test.sum(),
                          "model": name, "strategy": strategy})
        priorities.append(investigation_metrics(y_test, p).assign(model=name, strategy=strategy))

        frac, mean_p = calibration_curve(y_test, p, n_bins=CALIBRATION_BINS,
                                         strategy="quantile")
        pd.DataFrame({"predicted_probability": mean_p, "observed_fraud_rate": frac}).to_csv(
            ds.table(f"{key}_selected_calibration_curve.csv"), index=False)
        curves.append((name, mean_p, frac))

        finals.append({
            "model": name, "strategy": strategy, "training_CV_AUC_PR": cand.stage2_AUC_PR,
            "probability_source": source, "selected_threshold": threshold,
            **{f"test_{k}": v for k, v in sel.items()},
            **confusion_counts(y_test, p, threshold),
            **{f"{s}_test_{k}": test_metrics[s][k] for s in test
               for k in ("AUC_ROC", "AUC_PR", "Brier")},
            "raw_model_file": paths["raw"].name,
            "calibrated_model_file": paths["calibrated"].name})
        calibrations.append({
            "model": name, "strategy": strategy, "selected_probability_source": source,
            "selected_binary_threshold": threshold,
            "training_raw_AUC_PR": average_precision_score(y_train, oof["raw"]),
            "training_calibrated_AUC_PR": average_precision_score(y_train, oof["calibrated"]),
            "training_raw_Brier": brier["raw"],
            "training_calibrated_Brier": brier["calibrated"],
            "training_selected_Brier": brier[source],
            "test_raw_AUC_PR": test_metrics["raw"]["AUC_PR"],
            "test_calibrated_AUC_PR": test_metrics["calibrated"]["AUC_PR"],
            "test_selected_AUC_PR": sel["AUC_PR"],
            "test_raw_Brier": test_metrics["raw"]["Brier"],
            "test_calibrated_Brier": test_metrics["calibrated"]["Brier"],
            "test_selected_Brier": sel["Brier"],
            "test_calibration_Brier_change": (test_metrics["calibrated"]["Brier"]
                                              - test_metrics["raw"]["Brier"])})
        print(f"  source={source} threshold={threshold:.2f} test AP={sel['AUC_PR']:.4f} "
              f"Brier={sel['Brier']:.4f} F1={sel['F1']:.4f}", flush=True)

    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    p0 = positive_probability(dummy, X_test)
    pd.DataFrame([{"model": "Baseline", **{f"test_{k}": v for k, v in
                   metrics_at(y_test, p0).items()},
                   **confusion_counts(y_test, p0, 0.5)}]).to_csv(
        ds.table("baseline_test_results.csv"), index=False)

    pd.DataFrame(finals).sort_values("test_AUC_PR", ascending=False).to_csv(
        ds.table("final_test_results.csv"), index=False)
    pd.DataFrame(calibrations).to_csv(ds.table("calibration_results.csv"), index=False)
    pd.DataFrame(tiers).to_csv(ds.table("risk_tier_summary.csv"), index=False)
    pd.concat(priorities).to_csv(ds.table("investigation_priority.csv"), index=False)

    first = candidates.iloc[0]
    ds.table("primary_model_selection.json").write_text(json.dumps({
        "selection_basis": "Highest Stage 2 training-CV AUC-PR", "model": first.model,
        "strategy": first.strategy, "training_CV_AUC_PR": float(first.stage2_AUC_PR),
        "test_evaluation_used_for_selection": False}, indent=2))

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot([0, 1], [0, 1], "--", color="black", label="Perfect calibration")
    for name, mean_p, frac in curves:
        ax.plot(mean_p, frac, marker="o", label=name)
    ax.set(xlabel="Mean predicted fraud probability", ylabel="Observed fraud rate",
           title=f"{ds.title}: test calibration (selected source, {CALIBRATION_BINS} quantile bins)")
    ax.legend()
    fig.savefig(FIG_DIR / f"{ds.key}_final_calibration_curves.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"\nFinal evaluation complete. Primary (from training CV): "
          f"{first.model} + {first.strategy}")
