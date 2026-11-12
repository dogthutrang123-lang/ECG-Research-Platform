
import ast
import pandas as pd
from pathlib import Path
from itertools import combinations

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

# Tạo ma trận đa nhãn: mỗi ECG là một hàng
Y = pd.DataFrame({
    code: metadata["scp_dict"].apply(
        lambda codes: int(code in codes)
    )
    for code in rhythm_codes
})

# Thống kê các cặp nhãn đồng xuất hiện
pairs = []

for code1, code2 in combinations(rhythm_codes, 2):
    count = int(((Y[code1] == 1) & (Y[code2] == 1)).sum())

    if count > 0:
        pairs.append({
            "Label_1": code1,
            "Label_2": code2,
            "Cooccurrence_Count": count
        })

pair_df = pd.DataFrame(pairs)

if not pair_df.empty:
    pair_df = pair_df.sort_values(
        "Cooccurrence_Count", ascending=False
    )

    print("\n=== TOP RHYTHM LABEL CO-OCCURRENCES ===")
    print(pair_df.head(30).to_string(index=False))
else:
    print("No co-occurring rhythm labels found.")

# Kiểm tra riêng SR với các nhãn còn lại
print("\n=== SR CO-OCCURRENCE ===")

for code in rhythm_codes:
    if code == "SR":
        continue

    count = int(((Y["SR"] == 1) & (Y[code] == 1)).sum())
    print(f"SR + {code}: {count}")

# Lưu kết quả
pair_df.to_csv(
    ROOT / "rhythm_cooccurrence.csv",
    index=False
)

print("\nSaved: rhythm_cooccurrence.csv")
