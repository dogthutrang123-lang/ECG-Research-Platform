import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent

df = pd.read_csv(ROOT / "data" / "ptbxl_database.csv")
print("Total records:", len(df))
print("Missing patient_id:", df["patient_id"].isna().sum())
print("Missing strat_fold:", df["strat_fold"].isna().sum())
print("Available folds:", sorted(df["strat_fold"].dropna().unique()))

train = set(df.loc[df["strat_fold"].between(1, 8), "patient_id"])
val = set(df.loc[df["strat_fold"] == 9, "patient_id"])
test = set(df.loc[df["strat_fold"] == 10, "patient_id"])

print("=== PATIENT-LEVEL LEAKAGE CHECK ===")
print("Train patients:", len(train))
print("Validation patients:", len(val))
print("Test patients:", len(test))

print("Train ∩ Validation:", len(train & val))
print("Train ∩ Test:", len(train & test))
print("Validation ∩ Test:", len(val & test))

if not (train & val or train & test or val & test):
    print("\nPASS: No patient overlap between splits.")
else:
    print("\nWARNING: Patient overlap detected.")
