import ast
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent

metadata = pd.read_csv(ROOT / "data" / "ptbxl_database.csv")
statements = pd.read_csv(
    ROOT / "data" / "scp_statements.csv",
    index_col=0
)

rhythm_codes = statements.index[
    statements["rhythm"] == 1
].tolist()

def parse_codes(value):
    if pd.isna(value):
        return {}
    return ast.literal_eval(value)

metadata["scp_dict"] = metadata["scp_codes"].apply(parse_codes)

def get_rhythm_labels(codes):
    return [code for code in rhythm_codes if code in codes]

metadata["rhythm_labels"] = metadata["scp_dict"].apply(get_rhythm_labels)
metadata["rhythm_count"] = metadata["rhythm_labels"].apply(len)

multi = metadata[metadata["rhythm_count"] >= 2].copy()

print("\n=== MULTI-LABEL ECG RECORDS ===")
print("Total:", len(multi))

for _, row in multi.iterrows():
    print(
        f"ECG ID: {row['ecg_id']} | "
        f"Patient: {row['patient_id']} | "
        f"Labels: {row['rhythm_labels']}"
    )

multi[[
    "ecg_id",
    "patient_id",
    "strat_fold",
    "rhythm_labels",
    "rhythm_count"
]].to_csv(ROOT / "multilabel_records.csv", index=False)

print("\nSaved: multilabel_records.csv")
