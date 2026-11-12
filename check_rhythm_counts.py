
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

results = []

for code in rhythm_codes:
    count = metadata["scp_dict"].apply(
        lambda codes: code in codes
    ).sum()

    results.append({
        "Code": code,
        "Description": statements.loc[code, "description"],
        "Record_Count": int(count),
        "Percentage": round(count / len(metadata) * 100, 2)
    })

result_df = pd.DataFrame(results)
result_df = result_df.sort_values(
    "Record_Count", ascending=False
)

print("\n=== RHYTHM LABEL STATISTICS ===")
print(result_df.to_string(index=False))

has_rhythm = metadata["scp_dict"].apply(
    lambda codes: any(c in codes for c in rhythm_codes)
)

print("\nTotal ECG records:", len(metadata))
print("Records with rhythm labels:", int(has_rhythm.sum()))
print("Records without rhythm labels:", int((~has_rhythm).sum()))

result_df.to_csv(
    ROOT / "rhythm_label_statistics.csv",
    index=False
)

print("\nSaved: rhythm_label_statistics.csv")
