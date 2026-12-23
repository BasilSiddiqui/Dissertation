"""Egyptian step 1: audit and light cleaning. No rows dropped, nothing imputed."""
import pandas as pd

from fraud_common import EGYPT, TABLE_DIR

# Note: pandas reads the literal text "None" (authorities_contacted) as missing.
raw = pd.read_csv(EGYPT.raw_path)
if raw.shape != (1000, 22):
    raise ValueError(f"Unexpected raw shape {raw.shape}; expected (1000, 22).")

target = raw.pop("fraud_reported").map({"Y": 1, "N": 0})
if target.isna().any():
    raise ValueError("Unexpected fraud_reported labels.")
if set(raw.columns) != set(EGYPT.features):
    raise ValueError("Predictor names differ from the expected 21.")

parts = raw[["injury_claim", "property_claim", "vehicle_claim"]].sum(axis=1)
audit = pd.DataFrame({"column": raw.columns, "dtype": raw.dtypes.astype(str).values,
                      "missing_count": raw.isna().sum().values,
                      "missing_pct": raw.isna().mean().values * 100,
                      "unique_values": raw.nunique(dropna=False).values})
audit.to_csv(TABLE_DIR / "egypt_data_quality.csv", index=False)

clean = raw.assign(FraudFound=target.astype(int))
clean.to_csv(EGYPT.clean_path, index=False)

print(audit[audit.missing_count > 0].to_string(index=False))
print(f"\nDuplicate rows: {raw.duplicated().sum()}")
print(f"Fraud: {int(target.sum())} of {len(target)} ({target.mean():.1%})")
print(f"Negative umbrella_limit values (retained): {(raw.umbrella_limit < 0).sum()}")
print(f"total_claim_amount equals its parts in {(parts == raw.total_claim_amount).sum()} rows")
print(f"Saved to {EGYPT.clean_path}")
