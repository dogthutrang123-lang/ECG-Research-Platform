
import pandas as pd
import numpy as np
import ast
from pathlib import Path

# ==============================
# 1. CONFIGURATION
# ==============================

DATA_DIR = Path("data")
OUTPUT_DIR = DATA_DIR / "processed" / "labels"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DIAGNOSTIC_LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]

RHYTHM_LABELS = [
    "SR", "AFIB", "STACH", "SARRH",
    "SBRAD", "PACE", "SVARR", "BIGU",
    "AFLT", "SVTAC", "PSVT", "TRIGU"
]

# ==============================
# 2. LOAD DATA
# ==============================

db = pd.read_csv(DATA_DIR / "ptbxl_database.csv")
scp = pd.read_csv(DATA_DIR / "scp_statements.csv")

scp = scp.set_index("Unnamed: 0")

# ==============================
# 3. BUILD SCP MAPPING
# ==============================

diagnostic_map = scp[
    (scp["diagnostic"] == 1) &
    (scp["diagnostic_class"].isin(DIAGNOSTIC_LABELS))
]["diagnostic_class"].to_dict()

rhythm_map = scp[
    scp["rhythm"] == 1
].index.tolist()

# ==============================
# 4. PARSE SCP CODES
# ==============================

def parse_codes(value):
    if pd.isna(value):
        return {}

    if isinstance(value, dict):
        return value

    try:
        result = ast.literal_eval(value)
        return result if isinstance(result, dict) else {}
    except (ValueError, SyntaxError):
        return {}

parsed_codes = db["scp_codes"].apply(parse_codes)

# ==============================
# 5. CREATE LABEL MATRICES
# ==============================

Y_diagnostic = np.zeros(
    (len(db), len(DIAGNOSTIC_LABELS)),
    dtype=np.int8
)

Y_rhythm = np.zeros(
    (len(db), len(RHYTHM_LABELS)),
    dtype=np.int8
)

diagnostic_index = {
    label: i for i, label in enumerate(DIAGNOSTIC_LABELS)
}

rhythm_index = {
    label: i for i, label in enumerate(RHYTHM_LABELS)
}

for row_idx, codes in enumerate(parsed_codes):

    for code in codes.keys():

        if code in diagnostic_map:
            label = diagnostic_map[code]
            Y_diagnostic[
                row_idx, diagnostic_index[label]
            ] = 1

        if code in rhythm_index and code in rhythm_map:
            Y_rhythm[
                row_idx, rhythm_index[code]
            ] = 1

# ==============================
# 6. TASK ELIGIBILITY
# ==============================

diagnostic_mask = Y_diagnostic.sum(axis=1) > 0
rhythm_mask = Y_rhythm.sum(axis=1) > 0

metadata_columns = [
    "ecg_id",
    "patient_id",
    "strat_fold",
    "filename_lr",
    "filename_hr"
]

metadata = db[metadata_columns].copy()

# ==============================
# 7. SAVE LABEL DATA
# ==============================

np.savez_compressed(
    OUTPUT_DIR / "ecg_label_matrices.npz",
    Y_diagnostic=Y_diagnostic,
    Y_rhythm=Y_rhythm,
    diagnostic_labels=np.array(DIAGNOSTIC_LABELS),
    rhythm_labels=np.array(RHYTHM_LABELS),
    diagnostic_mask=diagnostic_mask,
    rhythm_mask=rhythm_mask,
    ecg_id=db["ecg_id"].to_numpy(),
    patient_id=db["patient_id"].to_numpy(),
    strat_fold=db["strat_fold"].to_numpy()
)

diagnostic_df = metadata.loc[diagnostic_mask].reset_index(drop=True)
rhythm_df = metadata.loc[rhythm_mask].reset_index(drop=True)

for i, label in enumerate(DIAGNOSTIC_LABELS):
    diagnostic_df[label] = Y_diagnostic[diagnostic_mask, i]

for i, label in enumerate(RHYTHM_LABELS):
    rhythm_df[label] = Y_rhythm[rhythm_mask, i]

diagnostic_df.to_csv(
    OUTPUT_DIR / "diagnostic_labels.csv",
    index=False
)

rhythm_df.to_csv(
    OUTPUT_DIR / "rhythm_labels.csv",
    index=False
)

# ==============================
# 8. REPORT
# ==============================

print("\n========== LABEL MATRIX SUMMARY ==========")

print("Total ECG records:", len(db))

print("\nDiagnostic matrix:", Y_diagnostic.shape)
print("Diagnostic eligible:", diagnostic_mask.sum())
print("Diagnostic excluded:", (~diagnostic_mask).sum())

print("\nRhythm matrix:", Y_rhythm.shape)
print("Rhythm eligible:", rhythm_mask.sum())
print("Rhythm excluded:", (~rhythm_mask).sum())

print("\n========== DIAGNOSTIC COUNTS ==========")

for i, label in enumerate(DIAGNOSTIC_LABELS):
    print(f"{label}: {Y_diagnostic[:, i].sum()}")

print("\n========== RHYTHM COUNTS ==========")

for i, label in enumerate(RHYTHM_LABELS):
    print(f"{label}: {Y_rhythm[:, i].sum()}")

print("\n========== SAVED FILES ==========")

for file in OUTPUT_DIR.iterdir():
    print(file, "-", file.stat().st_size, "bytes")

print("\nLABEL MATRICES SAVED SUCCESSFULLY")

