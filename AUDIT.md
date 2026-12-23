# Audit and change record

Basis: the ten Angoss scripts and your written description. The dissertation, presentation,
your saved outputs and any Egyptian scripts were not available.

## 1. Map
| Script | Chapter 3 |
|---|---|
| 1 explore/clean | 3.3, 3.5 |
| 2 EDA | 3.4 |
| 3 screening | 3.5–3.8 |
| 4 tuning | 3.8 |
| 5 final evaluation | 3.9 |
| 6 SHAP | 3.10 |

## 2. Already correct and kept
Seed-42 stratified 80:20 split with saved indices; preprocessing fitted per fold; resampling on
training folds only; SMOTENC applied before one-hot encoding with correct categorical indices;
identifiers dropped; no test data in screening or tuning; threshold chosen on training OOF;
primary model fixed from training CV; signed one-hot summation for SHAP.

## 3. Defects fixed
| Defect | Effect | Changes results? |
|---|---|---|
| Tuning and final evaluation never passed `sample_weight` | ClassWeight for AdaBoost, BernoulliNB, MLP was unweighted | Yes, if such a configuration was tuned |
| LightGBM `subsample` had no effect without `subsample_freq` | Dead search dimension | Yes |
| CatBoost `bagging_temperature` had no effect under MVS | Dead search dimension; now Bayesian bootstrap when tuned | Yes |
| Stage 2 reused seed 42 in a new study | Repeated early Stage 1 trials | Yes: Stage 2 now adds 50 trials to the Stage 1 study |
| Final evaluation could build only five model types | Crash if another reached the top five | No |
| 8 calibration bins | Methodology says 10 | Curves only |
| Risk-tier mean probability used the calibrated column | Wrong when raw was selected | Tier table |
| Console printed calibrated test metrics | Wrong when raw was selected | Console only |
| `argsort` ties had arbitrary order | Two orderings of the same claims | Possibly, at tied cut-offs |
| Confusion matrix and test baseline not saved | Missing outputs | Adds outputs |
| Figures 16–19 searched for the wrong file names | No data plotted | Figures |
| Top-10 SHAP figure used the 10 smallest values | Wrong figure | Figure |
| Local SHAP figure cut the largest positive contributions | Wrong figure | Figure |
| SHAP plots labelled columns `x0…`, local cases per dummy column | Original labels lost | Figures and tables |
| Strategy "None" read back as missing | Probability source fell back to a hard-coded value | Reporting |
| SHAP sample and background differed between models | Unfair rank comparison | Yes, SHAP |
| Figure 5b chose the "primary" model by test AP | Contradicts your selection rule | Figure |
| Stacked fraud rates across risk tiers | Meaningless totals | Figure |
| `MonthClaimed` "0" kept as a category | Inconsistent with `DayOfWeekClaimed` | Negligible |
| Unmapped ordinal categories became NaN silently | Now raises an error | No |
| All warnings suppressed; Windows-only paths | Hidden problems | No |

EDA figure file names now follow the numbering in that script's header (02–08).
`boxplot(labels=...)` was replaced for newer Matplotlib. The transformed-column importance and
per-model rank CSVs from File 6 are no longer written.

Efficiency: preprocessed and resampled folds are built once per sampler and reused.

## 4. Decisions for you (not changed)
1. **Calibration.** The code nests sigmoid fitting inside each outer fold, so source selection
   does not reuse the calibrator's own fitting data as your limitation describes. Kept; amend the text.
2. **`authorities_contacted`.** The raw file holds the text "None" (91 rows), which pandas reads as
   missing. It is still its own category in modelling. The missing-data table should probably say so.
3. **`Age = 0`.** 320 Angoss claims, all in the 16–17 band. Possibly a missing-value code.
4. **SMOTENC** interpolates weekend flags, ordinal codes and sine/cosine pairs as continuous values.
   Treating the flags as categorical would be a small change that alters SMOTENC results.
5. **Redundant date features.** Raw month/day categories sit beside their sine/cosine and weekend
   versions, which splits SHAP importance.
6. **BernoulliNB** reduces each standardised numeric to above/below a threshold. This is valid but
   loses information.
7. **KNN** tunes `p`, which is ignored because `metric` is also set. Harmless.

## 5. What was verified
- New cached folds against your original `fit_fold_model`: zero difference on the first fold for
  nine classifiers under all applicable strategies (KNN, Extra Trees, MLP not compared).
- Angoss stages 3–6 and graphs: smoke test on 2,000 claims with 2 trials; evaluation used shrunken
  ensembles to fit the time limit. This tests the code, not the results.
- Tree SHAP on six tree models: reconstruction error at most 0.0053 (Random Forest).
- Egyptian experiment: full run. Its test set has now been evaluated; do not tune against it.

## 6. Remaining limitations
- No full Angoss run. The stand-in for `carclaims.csv` came from `Dataset-2.csv` in the Khalil
  repository; row order and values may not match your file.
- Not run on Windows or your package versions. AdaBoost and MLP class weighting depend on the
  estimator accepting `sample_weight` (MLP does from scikit-learn 1.7).
- AdaBoost is not supported by Tree SHAP and is skipped for Angoss.
- EDA preceded the split; tuning CV scores used for selection are optimistic.
