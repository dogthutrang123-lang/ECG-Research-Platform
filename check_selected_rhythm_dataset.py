import ast
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent

metadata = pd.read_csv(
    ROOT / "data" / "ptbxl_database.csv"
)

TARGET_LABELS = ["SR", "AFIB", "STACH", "SARRH", "SBRAD"]

def parse_codes(value):
    if pd.isna(value):
        return {}
    return ast.literal_eval(value)

metadata["scp_dict"] = metadata["scp_codes"].apply(parse_codes)

for label in TARGET_LABELS:
    metadata[label] = metadata["scp_dict"].apply(
        lambda codes: int(label in codes)
    )

selected = metadata[
    metadata[TARGET_LABELS].sum(axis=1) > 0
].copy()

selected["label_count"] = selected[TARGET_LABELS].sum(axis=1)

print("\n=== SELECTED 5-LABEL DATASET ===")
print("Total ECG records:", len(selected))

print("\n=== LABEL CARDINALITY ===")
print(selected["label_count"].value_counts().sort_index().to_string())

print("\n=== LABEL COUNTS ===")
print(selected[TARGET_LABELS].sum().to_string())

print("\n=== MULTI-LABEL RECORDS ===")
print("Records with 2 or more labels:",
      int((selected["label_count"] >= 2).sum()))

selected["split"] = selected["strat_fold"].apply(
    lambda x: "Train" if x <= 8
    else "Validation" if x == 9
    else "Test"
)

print("\n=== SPLIT DISTRIBUTION ===")
print(selected.groupby("split")[TARGET_LABELS].sum().to_string())

selected.to_csv(
    ROOT / "selected_5_rhythm_labels.csv",
    index=False
)

print("\nSaved: selected_5_rhythm_labels.csv")
