"""Angoss step 5_final_eval. Settings and logic live in fraud_stages.py and fraud_common.py."""
from fraud_common import DATASETS
from fraud_stages import run_final_evaluation

run_final_evaluation(DATASETS["angoss"])
