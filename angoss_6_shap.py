"""Angoss step 6_shap. Settings and logic live in fraud_shap.py and fraud_common.py."""
from fraud_common import DATASETS
from fraud_shap import run_shap

run_shap(DATASETS["angoss"])
