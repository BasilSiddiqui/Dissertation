# Run guide

## Before running
1. **Back up your existing `outputs` folder.** File names are unchanged, so results are overwritten.
2. Put all `.py` files in one folder.
3. Data: `data/raw/Angoss/carclaims.csv` (as before) and `data/raw/Egypt/Dataset-1.csv`.
4. The project root is your original Windows folder if it exists, otherwise the script folder.
   Set `FRAUD_PROJECT_ROOT` to override.

## Install
Your current environment may work. Otherwise, in a fresh virtual environment:

    pip install -r requirements.txt

## Order (for each of `angoss` and `egypt`)

| Step | Script | Then optionally |
|---|---|---|
| 1 | `*_1_explore_data.py` (cleaning) | |
| 2 | `*_2_eda.py` | |
| 3 | `*_3_modelling.py` (screening, creates the split) | `*_3b_graphs.py` |
| 4 | `*_4_tuning.py` | `*_4b_graphs.py` |
| 5 | `*_5_final_eval.py` | `*_5b_graphs.py` |
| 6 | `*_6_shap.py` | `*_6b_graphs.py` |

Shared code: `fraud_common.py`, `fraud_stages.py`, `fraud_shap.py`.

## Behaviour
- Screening, tuning and Permutation SHAP save checkpoints in `outputs/checkpoints`. Rerun the
  same script after an interruption. Evaluation has no checkpoint and restarts.
- A change to the data, split or `fraud_common.py` invalidates screening and tuning checkpoints.
  Delete the checkpoint folder to force a clean run.
- For a quick tuning test set `FRAUD_SMOKE=1` (2 trials, writes to `outputs_smoke`).
  Screening still runs on all the data.
- Saved models (`.pkl`) need the same library versions and the shared `.py` files to load.
