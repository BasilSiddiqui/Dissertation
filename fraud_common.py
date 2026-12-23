"""Shared definitions for both datasets: paths, schemas, preprocessing,
imbalance strategies, models, search spaces and metrics."""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import platform
import warnings
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC, RandomOverSampler
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.utils.validation import has_fit_parameter
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

# Harmless: LightGBM is fitted and scored on arrays, but warns about feature names.
warnings.filterwarnings("ignore", message="X does not have valid feature names")

RANDOM_STATE = 42
N_SPLITS = 5
TEST_SIZE = 0.20
TARGET = "FraudFound"
SMOKE = os.environ.get("FRAUD_SMOKE") == "1"  # quick plumbing test, separate outputs
STAGE1_TRIALS = 2 if SMOKE else 20
STAGE2_TRIALS = 2 if SMOKE else 50
TOP_K = 5
LOW_MAX, HIGH_MIN = 0.10, 0.50
INVESTIGATION_LEVELS = (0.05, 0.10, 0.20)
CALIBRATION_BINS = 10

MODEL_NAMES = ["LogReg", "LDA", "BernoulliNB", "KNN", "DecisionTree", "RF",
               "ExtraTrees", "AdaBoost", "XGBoost", "LightGBM", "CatBoost", "MLP"]
STRATEGIES = ["None", "ClassWeight", "RandomOver", "SMOTENC", "RandomUnder"]
NATIVE_CLASS_WEIGHT = {"LogReg", "DecisionTree", "RF", "ExtraTrees",
                       "XGBoost", "LightGBM", "CatBoost"}

# ---------------------------------------------------------------- paths
_ORIGINAL_ROOT = Path(r"C:\Users\basil\Desktop\Base\Studies\Undergraduate\Semester 8"
                      r"\F70DB - Statistics Dissertation B")


def _project_root() -> Path:
    if os.environ.get("FRAUD_PROJECT_ROOT"):
        return Path(os.environ["FRAUD_PROJECT_ROOT"])
    return _ORIGINAL_ROOT if _ORIGINAL_ROOT.exists() else Path(__file__).resolve().parent


PROJECT_ROOT = _project_root()
_OUT = PROJECT_ROOT / ("outputs_smoke" if SMOKE else "outputs")
TABLE_DIR, FIG_DIR, MODEL_DIR = _OUT / "tables", _OUT / "figures", _OUT / "models"
CHECKPOINT_DIR = _OUT / "checkpoints"
for _d in (TABLE_DIR, FIG_DIR, MODEL_DIR, CHECKPOINT_DIR, PROJECT_ROOT / "data" / "processed"):
    _d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- datasets
@dataclass(frozen=True)
class DatasetConfig:
    key: str
    title: str
    raw_path: Path
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]
    shap_method: str  # "tree" or "permutation"

    @property
    def features(self) -> list[str]:
        return [*self.numeric, *self.categorical]

    @property
    def clean_path(self) -> Path:
        return PROJECT_ROOT / "data" / "processed" / f"{self.key}_clean.csv"

    def table(self, name: str) -> Path:
        return TABLE_DIR / f"{self.key}_{name}"


ANGOSS = DatasetConfig(
    key="angoss", title="Angoss",
    raw_path=PROJECT_ROOT / "data" / "raw" / "Angoss" / "carclaims.csv",
    numeric=("Age", "WeekOfMonth", "WeekOfMonthClaimed", "Deductible", "DriverRating", "Year",
             "Days_Policy_Accident", "Days_Policy_Claim", "PastNumberOfClaims", "AgeOfVehicle",
             "AgeOfPolicyHolder", "NumberOfSuppliments", "AddressChange_Claim", "NumberOfCars",
             "VehiclePrice", "is_weekend_accident", "is_weekend_claimed", "month_sin",
             "month_cos", "dow_sin", "dow_cos", "month_claimed_sin", "month_claimed_cos",
             "dow_claimed_sin", "dow_claimed_cos"),
    categorical=("Month", "DayOfWeek", "Make", "AccidentArea", "DayOfWeekClaimed",
                 "MonthClaimed", "Sex", "MaritalStatus", "Fault", "PolicyType",
                 "VehicleCategory", "PoliceReportFiled", "WitnessPresent", "AgentType",
                 "BasePolicy"),
    shap_method="tree",
)

EGYPT = DatasetConfig(
    key="egypt", title="Egyptian",
    raw_path=PROJECT_ROOT / "data" / "raw" / "Egypt" / "Dataset-1.csv",
    numeric=("months_as_customer", "age", "policy_deductable", "umbrella_limit",
             "policy_annual_premium", "number_of_vehicles_involved", "bodily_injuries",
             "witnesses", "total_claim_amount", "injury_claim", "property_claim",
             "vehicle_claim"),
    categorical=("insured_sex", "insured_education_level", "insured_occupation",
                 "incident_severity", "incident_type", "collision_type",
                 "authorities_contacted", "property_damage", "police_report_available"),
    shap_method="permutation",
)

DATASETS = {d.key: d for d in (ANGOSS, EGYPT)}


def load_clean(ds: DatasetConfig) -> tuple[pd.DataFrame, pd.Series]:
    if not ds.clean_path.exists():
        raise FileNotFoundError(f"{ds.clean_path} not found. Run {ds.key}_1 first.")
    df = pd.read_csv(ds.clean_path)
    expected = set(ds.features) | {TARGET}
    if set(df.columns) != expected:
        raise ValueError(f"Schema mismatch in {ds.clean_path}: missing "
                         f"{sorted(expected - set(df.columns))}, unexpected "
                         f"{sorted(set(df.columns) - expected)}")
    if not df[TARGET].isin([0, 1]).all():
        raise ValueError("Target must be 0/1 with no missing values.")
    return df.drop(columns=TARGET), df[TARGET].astype(int)


def load_split(ds: DatasetConfig, create: bool = False):
    """Return X_train, X_test, y_train, y_test from the single saved split."""
    X, y = load_clean(ds)
    path = ds.table("train_test_indices.csv")
    train, test = train_test_split(np.asarray(X.index), test_size=TEST_SIZE,
                                   stratify=y, random_state=RANDOM_STATE)
    if path.exists():
        saved = pd.read_csv(path)
        tr = saved.loc[saved.dataset_split == "train", "row_index"].to_numpy()
        te = saved.loc[saved.dataset_split == "test", "row_index"].to_numpy()
        if len(np.intersect1d(tr, te)) or not np.array_equal(np.sort(np.r_[tr, te]), X.index):
            raise ValueError(f"{path} does not partition the current data.")
        if not (np.array_equal(tr, train) and np.array_equal(te, test)):
            warnings.warn(f"{path} differs from a fresh seed-42 split; using the saved one.")
        train, test = tr, te
    elif create:
        pd.DataFrame({"row_index": np.r_[train, test],
                      "dataset_split": ["train"] * len(train) + ["test"] * len(test)}
                     ).to_csv(path, index=False)
    else:
        raise FileNotFoundError(f"{path} not found. Run {ds.key}_3_modelling.py first.")
    return X.loc[train].copy(), X.loc[test].copy(), y.loc[train].copy(), y.loc[test].copy()


def cv_splitter() -> StratifiedKFold:
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)


def fingerprint(ds: DatasetConfig, *extra) -> str:
    """Identifies data + split + code, so stale checkpoints are never reused."""
    h = hashlib.sha256()
    for p in (ds.clean_path, ds.table("train_test_indices.csv"), Path(__file__)):
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    h.update(repr(extra).encode())
    return h.hexdigest()[:16]


def save_environment(ds: DatasetConfig) -> None:
    versions = {}
    for pkg in ("numpy", "pandas", "scikit-learn", "imbalanced-learn", "xgboost",
                "lightgbm", "catboost", "optuna", "shap", "scipy", "matplotlib"):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = "not installed"
    ds.table("environment.json").write_text(json.dumps(
        {"python": platform.python_version(), "platform": platform.platform(),
         "random_state": RANDOM_STATE, "packages": versions}, indent=2))


# ---------------------------------------------------------------- preprocessing
def make_preprocessor(ds: DatasetConfig) -> ColumnTransformer:
    """Impute + scale numerics; impute + integer-code nominals (for SMOTENC)."""
    numeric = SklearnPipeline([("imputer", SimpleImputer(strategy="median")),
                               ("scaler", StandardScaler())])
    categorical = SklearnPipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
        ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))])
    return ColumnTransformer([("numeric", numeric, list(ds.numeric)),
                              ("categorical", categorical, list(ds.categorical))],
                             sparse_threshold=0)


def make_onehot(ds: DatasetConfig) -> ColumnTransformer:
    n, m = len(ds.numeric), len(ds.categorical)
    return ColumnTransformer(
        [("numeric", "passthrough", list(range(n))),
         ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
          list(range(n, n + m)))], sparse_threshold=0)


def make_sampler(ds: DatasetConfig, strategy: str):
    if strategy in ("None", "ClassWeight"):
        return None
    if strategy == "RandomOver":
        return RandomOverSampler(random_state=RANDOM_STATE)
    if strategy == "RandomUnder":
        return RandomUnderSampler(random_state=RANDOM_STATE)
    if strategy == "SMOTENC":
        n, m = len(ds.numeric), len(ds.categorical)
        return SMOTENC(categorical_features=list(range(n, n + m)), k_neighbors=5,
                       random_state=RANDOM_STATE)
    raise ValueError(f"Unknown strategy: {strategy}")


def fold_matrices(ds, strategy, X_train, y_train, cache: dict) -> list:
    """Preprocessed (and resampled) folds. They do not depend on the classifier,
    so each sampler's folds are built once and reused by every model and trial."""
    key = "None" if strategy == "ClassWeight" else strategy
    if key not in cache:
        folds = []
        for tr, va in cv_splitter().split(X_train, y_train):
            pre = make_preprocessor(ds)
            A = pre.fit_transform(X_train.iloc[tr])
            B = pre.transform(X_train.iloc[va])
            b = y_train.iloc[tr].to_numpy()
            sampler = make_sampler(ds, key)
            if sampler is not None:
                A, b = sampler.fit_resample(A, b)
            onehot = make_onehot(ds)
            folds.append((onehot.fit_transform(A), b, onehot.transform(B),
                          y_train.iloc[va].to_numpy(), va))
        cache[key] = folds
    return cache[key]


# ---------------------------------------------------------------- models
class BalancedSampleWeight(ClassifierMixin, BaseEstimator):
    """Class weighting through sample_weight, for estimators without class_weight."""

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator).fit(
            X, y, sample_weight=compute_sample_weight("balanced", y))
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        return self.estimator_.predict(X)


def suggest_params(trial, name: str) -> dict:
    """Search spaces. Returned values are exactly what gets saved to JSON."""
    i, f, c = trial.suggest_int, trial.suggest_float, trial.suggest_categorical
    if name == "LogReg":
        f("C", 0.001, 100, log=True)
    elif name == "LDA":
        c("shrinkage", ["none", "auto"])
    elif name == "BernoulliNB":
        f("alpha", 0.001, 10, log=True); f("binarize", 0, 1.0)
        c("fit_prior", [True, False])
    elif name == "KNN":
        i("n_neighbors", 3, 51, step=2); c("weights", ["uniform", "distance"])
        c("metric", ["euclidean", "manhattan"]); i("p", 1, 2)
    elif name == "DecisionTree":
        c("criterion", ["gini", "entropy", "log_loss"]); i("max_depth", 2, 20)
        i("min_samples_split", 2, 30); i("min_samples_leaf", 1, 15)
        c("max_features", [None, "sqrt", "log2"])
    elif name in ("RF", "ExtraTrees"):
        i("n_estimators", 200, 800, step=100); i("max_depth", 3, 25)
        i("min_samples_split", 2, 20); i("min_samples_leaf", 1, 10)
        c("max_features", ["sqrt", "log2", None])
    elif name == "AdaBoost":
        i("base_tree_depth", 1, 3); i("n_estimators", 50, 500, step=50)
        f("learning_rate", 0.005, 1.0, log=True)
    elif name == "XGBoost":
        i("n_estimators", 100, 800, step=100); i("max_depth", 3, 10)
        f("learning_rate", 0.01, 0.20, log=True); i("min_child_weight", 1, 15)
        f("subsample", 0.6, 1.0); f("colsample_bytree", 0.6, 1.0); f("gamma", 0.0, 5.0)
        f("reg_alpha", 0.0, 5.0); f("reg_lambda", 0.1, 10.0, log=True)
    elif name == "LightGBM":
        i("n_estimators", 100, 800, step=100); i("max_depth", 3, 15)
        f("learning_rate", 0.01, 0.20, log=True); i("num_leaves", 10, 150)
        i("min_child_samples", 5, 100); f("subsample", 0.6, 1.0)
        f("colsample_bytree", 0.6, 1.0); f("reg_alpha", 0.0, 5.0)
        f("reg_lambda", 0.1, 10.0, log=True)
    elif name == "CatBoost":
        i("iterations", 200, 800, step=100); i("depth", 4, 10)
        f("learning_rate", 0.01, 0.20, log=True); f("l2_leaf_reg", 1.0, 20.0, log=True)
        i("border_count", 32, 255); f("bagging_temperature", 0.0, 1.0)
        f("random_strength", 0.0, 2.0)
    elif name == "MLP":
        c("architecture", ["32", "64_32", "128_64", "128_64_32"])
        f("alpha", 1e-6, 1.0, log=True); f("learning_rate_init", 1e-4, 0.05, log=True)
        c("batch_size", [32, 64, 128]); c("activation", ["relu", "tanh"])
    else:
        raise ValueError(f"Unknown model: {name}")
    return dict(trial.params)


def supports_class_weight(name: str) -> bool:
    if name in NATIVE_CLASS_WEIGHT:
        return True
    # Depends on the installed scikit-learn (MLP gained sample_weight in 1.7).
    cls = {"LDA": LinearDiscriminantAnalysis, "KNN": KNeighborsClassifier,
           "BernoulliNB": BernoulliNB, "AdaBoost": AdaBoostClassifier,
           "MLP": MLPClassifier}[name]
    return has_fit_parameter(cls(), "sample_weight")


def build_model(name: str, strategy: str, y_fit, params: dict | None = None):
    """params=None gives the screening defaults; otherwise the saved Optuna params."""
    p = dict(params or {})
    weighted = strategy == "ClassWeight"
    cw = "balanced" if weighted else None
    seed = RANDOM_STATE
    if name == "LogReg":
        model = LogisticRegression(**p, max_iter=3000, class_weight=cw, random_state=seed)
    elif name == "LDA":
        shrink = p.get("shrinkage", "auto")
        model = LinearDiscriminantAnalysis(
            solver="lsqr", shrinkage=None if shrink == "none" else shrink)
    elif name == "BernoulliNB":
        model = BernoulliNB(**{"binarize": 0.0, **p})
    elif name == "KNN":
        model = KNeighborsClassifier(**{"n_neighbors": 15, **p}, n_jobs=-1)
    elif name == "DecisionTree":
        model = DecisionTreeClassifier(**{"max_depth": 10, **p}, class_weight=cw,
                                       random_state=seed)
    elif name in ("RF", "ExtraTrees"):
        cls = RandomForestClassifier if name == "RF" else ExtraTreesClassifier
        model = cls(**{"n_estimators": 200, **p}, class_weight=cw, random_state=seed,
                    n_jobs=-1)
    elif name == "AdaBoost":
        depth = p.pop("base_tree_depth", 1)
        model = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=depth, random_state=seed),
            **{"n_estimators": 150, "learning_rate": 0.05, **p}, random_state=seed)
    elif name == "XGBoost":
        ratio = float((y_fit == 0).sum() / (y_fit == 1).sum()) if weighted else 1.0
        model = XGBClassifier(
            **{"n_estimators": 200, "max_depth": 6, "learning_rate": 0.05, **p},
            scale_pos_weight=ratio, eval_metric="logloss", random_state=seed, n_jobs=-1)
    elif name == "LightGBM":
        if "subsample" in p:
            p["subsample_freq"] = 1  # without this LightGBM ignores subsample
        model = LGBMClassifier(**{"n_estimators": 200, **p}, class_weight=cw,
                               random_state=seed, n_jobs=-1, verbose=-1)
    elif name == "CatBoost":
        if "bagging_temperature" in p:
            p["bootstrap_type"] = "Bayesian"  # otherwise the temperature is ignored
        model = CatBoostClassifier(
            **{"iterations": 200, "depth": 6, "learning_rate": 0.05, **p},
            auto_class_weights="Balanced" if weighted else None, random_seed=seed,
            verbose=0, allow_writing_files=False)
    elif name == "MLP":
        layers = tuple(int(v) for v in p.pop("architecture", "64_32").split("_"))
        model = MLPClassifier(hidden_layer_sizes=layers, **p, max_iter=500,
                              random_state=seed, early_stopping=False)
    else:
        raise ValueError(f"Unknown model: {name}")
    if weighted and name not in NATIVE_CLASS_WEIGHT:
        if not supports_class_weight(name):
            raise ValueError(f"{name} does not support class weighting.")
        model = BalancedSampleWeight(model)
    return model


def build_pipeline(ds, name, strategy, params, y_train) -> Pipeline:
    sampler = make_sampler(ds, strategy)
    return Pipeline([("preprocess", make_preprocessor(ds)),
                     ("sampler", "passthrough" if sampler is None else sampler),
                     ("onehot", make_onehot(ds)),
                     ("model", build_model(name, strategy, y_train, params))])


def positive_probability(model, X) -> np.ndarray:
    column = list(model.classes_).index(1)
    return model.predict_proba(X)[:, column]


# ---------------------------------------------------------------- metrics
def metrics_at(y, p, threshold: float = 0.5) -> dict:
    pred = (p >= threshold).astype(int)
    return {"AUC_PR": average_precision_score(y, p), "AUC_ROC": roc_auc_score(y, p),
            "Brier": brier_score_loss(y, p),
            "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0),
            "F1": f1_score(y, pred, zero_division=0)}


def confusion_counts(y, p, threshold: float) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, (p >= threshold).astype(int), labels=[0, 1]).ravel()
    return {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


def find_best_threshold(y, p) -> tuple[float, pd.DataFrame]:
    """Maximise F1; ties: higher precision, then closer to 0.50."""
    y = np.asarray(y)
    rows = []
    for t in np.round(np.arange(1, 100) / 100, 2):
        pred = (p >= t).astype(int)
        rows.append({"threshold": t,
                     "precision": precision_score(y, pred, zero_division=0),
                     "recall": recall_score(y, pred, zero_division=0),
                     "f1": f1_score(y, pred, zero_division=0)})
    table = pd.DataFrame(rows)
    table["distance_from_050"] = (table.threshold - 0.5).abs()
    table = table.sort_values(["f1", "precision", "distance_from_050"],
                              ascending=[False, False, True])
    return float(table.iloc[0].threshold), table


def rank_claims(p) -> np.ndarray:
    """Highest probability first; ties keep the original test-set order."""
    return np.argsort(-np.asarray(p), kind="stable")


def investigation_metrics(y, p) -> pd.DataFrame:
    y, p = np.asarray(y), np.asarray(p)
    order, base = rank_claims(p), y.mean()
    rows = []
    for q in INVESTIGATION_LEVELS:
        k = max(1, int(np.ceil(round(len(y) * q, 9))))
        hits = int(y[order[:k]].sum())
        cut = p[order[k - 1]]
        rows.append({"investigation_proportion": q, "claims_investigated": k,
                     "fraud_detected": hits, "precision_at_k": hits / k,
                     "fraud_capture_rate": hits / y.sum(),
                     "lift_vs_base_rate": (hits / k) / base,
                     "claims_tied_at_cutoff": int((p == cut).sum())})
    return pd.DataFrame(rows)


def risk_tier(p) -> np.ndarray:
    return np.select([p < LOW_MAX, p < HIGH_MIN], ["Low", "Medium"], default="High")


def read_table(path) -> pd.DataFrame:
    """Keep the strategy literally named 'None' from being read as missing."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])
