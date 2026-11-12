"""PTB-XL data utilities for diagnostic and rhythm multi-label tasks."""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb


# Keep the original diagnostic task available for backward compatibility.
DIAGNOSTIC_LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]

# PTB-XL rhythm SCP codes (rhythm == 1 in scp_statements.csv).
RHYTHM_LABELS = [
    "SR", "AFIB", "STACH", "SARRH", "SBRAD", "PACE",
    "SVARR", "BIGU", "AFLT", "SVTAC", "PSVT", "TRIGU",
]

# Backward-compatible alias: existing app/models imports continue to work.
TARGET_LABELS = DIAGNOSTIC_LABELS


def get_labels(mode="diagnostic"):
    """Return the supported label list for a task."""
    mode = str(mode).strip().lower()
    if mode in ("diagnostic", "diagnosis"):
        return DIAGNOSTIC_LABELS.copy()
    if mode == "rhythm":
        return RHYTHM_LABELS.copy()
    raise ValueError("mode phải là 'diagnostic' hoặc 'rhythm'.")


def load_metadata(root):
    """Load PTB-XL metadata and SCP statement definitions."""
    root = Path(root)
    db_path = root / "ptbxl_database.csv"
    scp_path = root / "scp_statements.csv"

    if not db_path.exists():
        raise FileNotFoundError(f"Không tìm thấy: {db_path}")
    if not scp_path.exists():
        raise FileNotFoundError(f"Không tìm thấy: {scp_path}")

    db = pd.read_csv(db_path, index_col="ecg_id")
    scp = pd.read_csv(scp_path, index_col=0)

    required_scp = {"diagnostic", "diagnostic_class", "rhythm"}
    missing_scp = required_scp - set(scp.columns)
    if missing_scp:
        raise ValueError(
            f"scp_statements.csv thiếu các cột cần thiết: {sorted(missing_scp)}"
        )

    required_db = {"scp_codes", "strat_fold", "patient_id"}
    missing_db = required_db - set(db.columns)
    if missing_db:
        raise ValueError(
            f"ptbxl_database.csv thiếu các cột cần thiết: {sorted(missing_db)}"
        )

    return db, scp


def parse_codes(value):
    """Safely parse the SCP-code dictionary stored in the metadata CSV."""
    if isinstance(value, dict):
        return value
    if value is None:
        return {}
    try:
        if pd.isna(value):
            return {}
    except (TypeError, ValueError):
        pass

    try:
        result = ast.literal_eval(value)
        return result if isinstance(result, dict) else {}
    except (ValueError, SyntaxError, TypeError):
        return {}



def build_table(db, scp, mode="diagnostic", labels=None):
    """Build a record table for diagnostic or rhythm classification."""

    mode = str(mode).strip().lower()

    if mode in ("diagnostic", "diagnosis"):
        mode = "diagnostic"
        available_labels = DIAGNOSTIC_LABELS.copy()

        mask = (
            pd.to_numeric(scp["diagnostic"], errors="coerce")
            .fillna(0) == 1
        )

        code_to_label = (
            scp.loc[mask, "diagnostic_class"]
            .dropna()
            .astype(str)
            .to_dict()
        )

    elif mode == "rhythm":
        available_labels = RHYTHM_LABELS.copy()

        mask = (
            pd.to_numeric(scp["rhythm"], errors="coerce")
            .fillna(0) == 1
        )

        code_to_label = {
            str(code): str(code)
            for code in scp.index[mask]
        }

    else:
        raise ValueError("mode phải là diagnostic hoặc rhythm.")

    selected_labels = (
        available_labels
        if labels is None
        else [str(label) for label in labels]
    )

    unknown = set(selected_labels) - set(available_labels)

    if unknown:
        raise ValueError(f"Nhãn không hợp lệ: {sorted(unknown)}")

    rows = []

    for ecg_id, row in db.iterrows():
        present_codes = {
            str(code)
            for code in parse_codes(row.get("scp_codes", {}))
        }

        record_labels = [
            label
            for label in selected_labels
            if any(
                code_to_label.get(code) == label
                for code in present_codes
            )
        ]

        if not record_labels:
            continue

        record = row.to_dict()
        record["ecg_id"] = ecg_id
        record["_labels"] = record_labels
        rows.append(record)

    out = pd.DataFrame(rows)

    if out.empty:
        out = db.iloc[0:0].copy()
        out["ecg_id"] = pd.Series(dtype="int64")
        out["_labels"] = pd.Series(dtype="object")
        out = out.reset_index(drop=True)
    else:
        out = out.reset_index(drop=True)

    out.attrs["labels"] = selected_labels
    out.attrs["mode"] = mode

    return out


def split_table(df):
    """Split using official PTB-XL folds and check patient leakage."""

    folds = pd.to_numeric(df["strat_fold"], errors="coerce")

    if folds.isna().any():
        raise ValueError("Có bản ghi thiếu strat_fold hoặc không hợp lệ.")

    splits = {
        "train": df[folds.between(1, 8)].copy(),
        "val": df[folds == 9].copy(),
        "test": df[folds == 10].copy(),
    }

    if any(len(part) == 0 for part in splits.values()):
        raise ValueError("Một trong các tập Train/Validation/Test bị rỗng.")

    patient_sets = [
        set(part["patient_id"].dropna())
        for part in splits.values()
    ]

    for i in range(len(patient_sets)):
        for j in range(i + 1, len(patient_sets)):
            overlap = patient_sets[i] & patient_sets[j]

            if overlap:
                raise ValueError(
                    f"Patient leakage: {len(overlap)} bệnh nhân."
                )

    return splits


def targets(df, labels):
    """Convert label lists into a multi-hot float32 matrix."""
    return np.asarray(
        [
            [int(label in record_labels) for label in labels]
            for record_labels in df["_labels"]
        ],
        dtype=np.float32,
    )


def read_ecg(row, root, fs=100):
    """Read 12-lead ECG from PTB-XL WFDB records."""
    root = Path(root)

    if fs == 100:
        column = "filename_lr"
    elif fs == 500:
        column = "filename_hr"
    else:
        raise ValueError("Chỉ hỗ trợ fs = 100 Hz hoặc 500 Hz.")

    relative_path = row.get(column)

    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ValueError(f"Không có đường dẫn trong cột {column}.")

    x, fields = wfdb.rdsamp(str(root / relative_path))

    if int(fields["fs"]) != fs:
        raise ValueError(
            f"Tần số lấy mẫu không khớp: yêu cầu {fs}, "
            f"thực tế {fields['fs']}."
        )

    if x.ndim != 2 or x.shape[1] != 12:
        raise ValueError(f"ECG phải có 12 chuyển đạo, shape nhận được: {x.shape}")

    return x.astype(np.float32), fs

