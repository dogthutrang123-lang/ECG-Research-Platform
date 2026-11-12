
import ast
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent

metadata = pd.read_csv(
    ROOT / "data" / "ptbxl_database.csv"
)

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

metadata["scp_dict"] = metadata["scp_codes"].apply(
    parse_codes
)

# Đếm số nhãn rhythm trên mỗi ECG
metadata["rhythm_count"] = metadata["scp_dict"].apply(
    lambda codes: sum(
        code in codes for code in rhythm_codes
    )
)

# Phân bố số lượng nhãn
distribution = (
    metadata["rhythm_count"]
    .value_counts()
    .sort_index()
)

print("\n=== RHYTHM LABEL CARDINALITY ===")

for n_labels, count in distribution.items():
    print(
        f"{n_labels} rhythm label(s): "
        f"{count} ECG records"
    )

print("\nTotal ECG:", len(metadata))

print(
    "ECG with at least one rhythm label:",
    int((metadata["rhythm_count"] >= 1).sum())
)

print(
    "ECG with multiple rhythm labels:",
    int((metadata["rhythm_count"] >= 2).sum())
)

print(
    "ECG with no rhythm label:",
    int((metadata["rhythm_count"] == 0).sum())
)

# Lưu kết quả
distribution.to_csv(
    ROOT / "rhythm_cardinality.csv",
    header=["ECG_Count"]
)

print("\nSaved: rhythm_cardinality.csv")
