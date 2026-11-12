import pandas as pd
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent

df = pd.read_csv(ROOT / "multilabel_records.csv")

# Chuẩn hóa danh sách nhãn
df["rhythm_labels"] = df["rhythm_labels"].apply(
    lambda x: tuple(sorted(eval(x)))
)

# Đếm từng tổ hợp nhãn
combination_counts = Counter(df["rhythm_labels"])

print("\n=== RHYTHM LABEL COMBINATIONS ===")

for labels, count in combination_counts.most_common():
    print(f"{labels}: {count} ECG")

print("\nTotal multi-label ECG:", len(df))
print("Number of distinct combinations:", len(combination_counts))

# Lưu thống kê
result = pd.DataFrame([
    {
        "Label_Combination": " + ".join(labels),
        "Record_Count": count
    }
    for labels, count in combination_counts.most_common()
])

result.to_csv(
    ROOT / "rhythm_combination_summary.csv",
    index=False
)

print("\nSaved: rhythm_combination_summary.csv")
