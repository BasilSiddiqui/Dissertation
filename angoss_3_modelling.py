"""Angoss step 3_modelling. Settings and logic live in fraud_stages.py and fraud_common.py."""
from fraud_common import DATASETS
from fraud_stages import run_screening

run_screening(DATASETS["angoss"])
