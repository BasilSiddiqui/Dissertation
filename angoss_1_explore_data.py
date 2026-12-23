# %% Imports
import pandas as pd
import numpy as np

from fraud_common import ANGOSS, TABLE_DIR

# %% Load raw
angoss = pd.read_csv(ANGOSS.raw_path)
if angoss.shape != (15420, 33):
    raise ValueError(f"Unexpected raw shape {angoss.shape}; expected (15420, 33).")
# %% RAW DATA AUDIT
print("=" * 80)
print("DATASET A — RAW DATA AUDIT")
print("=" * 80)

print(f"\nShape: {angoss.shape}")

print("\nColumn names:")
for i, col in enumerate(angoss.columns, start=1):
    print(f"{i:02d}. {col}")

print("\nData types:")
print(angoss.dtypes)

print("\nMissing values:")
missing_raw = angoss.isna().sum()
print(
    missing_raw[missing_raw > 0]
    .sort_values(ascending=False)
)

print("\nUnique values:")
unique_raw = (
    angoss.nunique(dropna=False)
    .sort_values()
)
print(unique_raw)

print("\nDuplicate rows:")
print(angoss.duplicated().sum())

print("\nFirst 5 rows:")
print(angoss.head())

print("\nNumeric summary:")
print(
    angoss.describe(
        include=[np.number]
    ).T
)

print("\nCategorical summary:")
categorical_cols_raw = angoss.select_dtypes(
    include=["object", "string", "category"]
).columns

print(
    angoss[categorical_cols_raw]
    .describe()
    .T
)
# %% Drop ID columns
angoss = angoss.drop(columns=["PolicyNumber", "RepNumber"])

# %% Encode target
angoss["FraudFound"] = angoss["FraudFound"].map({"Yes": 1, "No": 0})
if angoss["FraudFound"].isna().any():
    raise ValueError("Unexpected FraudFound labels.")
angoss["FraudFound"] = angoss["FraudFound"].astype(int)

# %% FIX KNOWN INVALID VALUE
# The single "0" record has "0" in both claim-date fields.
angoss["MonthClaimed"] = angoss["MonthClaimed"].replace("0", np.nan)
angoss["DayOfWeekClaimed"] = angoss["DayOfWeekClaimed"].replace("0", np.nan)

# %% DATE FEATURE ENGINEERING
weekend_days = ["Saturday", "Sunday"]

angoss["is_weekend_accident"] = angoss["DayOfWeek"].isin(weekend_days).astype(int)
angoss["is_weekend_claimed"]  = angoss["DayOfWeekClaimed"].isin(weekend_days).astype(int)

month_map = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4,
    "May": 5, "Jun": 6, "Jul": 7, "Aug": 8,
    "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12
}
dow_map = {
    "Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3,
    "Friday": 4, "Saturday": 5, "Sunday": 6
}

# Accident month
angoss["month_num"] = angoss["Month"].map(month_map)
angoss["month_sin"] = np.sin(2 * np.pi * angoss["month_num"] / 12)
angoss["month_cos"] = np.cos(2 * np.pi * angoss["month_num"] / 12)

# Accident day of week
angoss["dow_num"] = angoss["DayOfWeek"].map(dow_map)
angoss["dow_sin"] = np.sin(2 * np.pi * angoss["dow_num"] / 7)
angoss["dow_cos"] = np.cos(2 * np.pi * angoss["dow_num"] / 7)

# Claimed month
angoss["month_claimed_num"] = angoss["MonthClaimed"].map(month_map)
angoss["month_claimed_sin"] = np.sin(2 * np.pi * angoss["month_claimed_num"] / 12)
angoss["month_claimed_cos"] = np.cos(2 * np.pi * angoss["month_claimed_num"] / 12)

# Claimed day of week
angoss["dow_claimed_num"] = angoss["DayOfWeekClaimed"].map(dow_map)
angoss["dow_claimed_sin"] = np.sin(2 * np.pi * angoss["dow_claimed_num"] / 7)
angoss["dow_claimed_cos"] = np.cos(2 * np.pi * angoss["dow_claimed_num"] / 7)

# %% ORDINAL ENCODING FOR BINNED FEATURES
angoss_ordinal_maps = {
    "Days:Policy-Accident": {"none": 0, "1 to 7": 1, "8 to 15": 2, "15 to 30": 3, "more than 30": 4},
    "Days:Policy-Claim":    {"none": 0, "8 to 15": 1, "15 to 30": 2, "more than 30": 3},
    "PastNumberOfClaims":   {"none": 0, "1": 1, "2 to 4": 2, "more than 4": 3},
    "AgeOfVehicle":         {"new": 0, "2 years": 1, "3 years": 2, "4 years": 3,
                             "5 years": 4, "6 years": 5, "7 years": 6, "more than 7": 7},
    "AgeOfPolicyHolder":    {"16 to 17": 0, "18 to 20": 1, "21 to 25": 2, "26 to 30": 3,
                             "31 to 35": 4, "36 to 40": 5, "41 to 50": 6,
                             "51 to 65": 7, "over 65": 8},
    "NumberOfSuppliments":  {"none": 0, "1 to 2": 1, "3 to 5": 2, "more than 5": 3},
    "AddressChange-Claim":  {"no change": 0, "under 6 months": 1, "1 year": 2,
                             "2 to 3 years": 3, "4 to 8 years": 4},
    "NumberOfCars":         {"1 vehicle": 0, "2 vehicles": 1, "3 to 4": 2,
                             "5 to 8": 3, "more than 8": 4},
    "VehiclePrice":         {"less than 20,000": 0, "20,000 to 29,000": 1,
                             "30,000 to 39,000": 2, "40,000 to 59,000": 3,
                             "60,000 to 69,000": 4, "more than 69,000": 5},
}
for col, mapping in angoss_ordinal_maps.items():
    unmapped = sorted(set(angoss[col].dropna()) - set(mapping))
    if unmapped:
        raise ValueError(f"{col}: categories without an ordinal code: {unmapped}")
    angoss[col] = angoss[col].map(mapping)

# Reported, not altered: Age = 0 looks like a missing-value code.
print(f"\nRecords with Age = 0: {(angoss['Age'] == 0).sum()}")

# %% CHECK FOR MISSING VALUES
missing_counts = angoss.isna().sum()
missing_counts = missing_counts[missing_counts > 0]

print("\nMissing values:")
print(missing_counts)

# %% DROP INTERMEDIATE NUMERIC HELPERS
angoss = angoss.drop(columns=[
    "month_num", "dow_num", "month_claimed_num", "dow_claimed_num"
])

# %% SANITISE COLUMN NAMES
angoss.columns = (
    angoss.columns
    .str.replace(":", "_", regex=False)
    .str.replace("-", "_", regex=False)
)

# %% Summary
print(f"\nAngoss cleaned shape: {angoss.shape}")
print(f"Angoss fraud rate: {angoss['FraudFound'].mean() * 100:.2f}%")
print("\nDate-derived features added:")
print("  is_weekend_accident")
print("  is_weekend_claimed")
print("  month_sin, month_cos")
print("  dow_sin, dow_cos")
print("  month_claimed_sin, month_claimed_cos")
print("  dow_claimed_sin, dow_claimed_cos")

# %% Save
angoss.to_csv(ANGOSS.clean_path, index=False)

print(f"\nSaved to {ANGOSS.clean_path}")