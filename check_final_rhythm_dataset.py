import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent
df = pd.read_csv(ROOT / "selected_5_rhythm_labels.csv")

labels = ["SR", "AFIB", "STACH", "SARRH", "SBRAD"]

print("\n=== NUMBER OF ECG RECORDS ===")
print(df["strat_fold"].apply(
    lambda x: "Train" if x <= 8
    else "Validation" if x == 9
    else "Test"
).value_counts().to_string())

print("\n=== LABEL CARDINALITY BY SPLIT ===")
df["label_count"] = df[labels].sum(axis=1)
df["split"] = df["strat_fold"].apply(
    lambda x: "Train" if x <= 8
    else "Validation" if x == 9
    else "Test"
)

print(pd.crosstab(df["split"], df["label_count"]).to_string())

print("\n=== FINAL DATASET SUMMARY ===")
print("Total ECG:", len(df))
print("Total patients:", df["patient_id"].nunique())
print("ECG with 1 label:", int((df["label_count"] == 1).sum()))
print("ECG with >=2 labels:", int((df["label_count"] >= 2).sum()))
