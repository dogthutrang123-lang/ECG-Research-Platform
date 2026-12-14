
"""PTB-XL data utilities for diagnostic and rhythm multi-label tasks."""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb


# ============================================================
# 1. TASK LABELS
# ============================================================

DIAGNOSTIC_LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]

RHYTHM_LABELS = [
    "SR", "AFIB", "STACH", "SARRH",
    "SBRAD", "PACE", "SVARR", "BIGU",
    "AFLT", "SVTAC", "PSVT", "TRIGU",
]

# Backward compatibility
TARGET_LABELS = DIAGNOSTIC_LABELS


def get_labels(mode="diagnostic"):
    """Return supported labels for a classification task."""

    if not isinstance(mode, str):
        raise ValueError("mode must be 'diagnostic' or 'rhythm'.")

    mode = mode.strip().lower()

    if mode in ("diagnostic", "diagnosis"):
        return DIAGNOSTIC_LABELS.copy()

    if mode == "rhythm":
        return RHYTHM_LABELS.copy()

    raise ValueError("mode must be 'diagnostic' or 'rhythm'.")


def _validate_label_list(labels, allowed_labels, name="labels"):
    """Validate a non-empty ordered list of unique labels."""

    if not isinstance(labels, (list, tuple)) or len(labels) == 0:
        raise ValueError(f"{name} must be a non-empty list or tuple.")

    if any(
        not isinstance(label, str) or not label.strip()
        for label in labels
    ):
        raise ValueError(f"{name} contains an invalid label.")

    normalized = [label.strip() for label in labels]

    if len(normalized) != len(set(normalized)):
        raise ValueError(f"{name} contains duplicate labels.")

    unknown = set(normalized) - set(allowed_labels)

    if unknown:
        raise ValueError(
            f"{name} contains unsupported labels: {sorted(unknown)}"
        )

    return normalized


# ============================================================
# 2. LOAD PTB-XL METADATA
# ============================================================

def load_metadata(root):
    """Load and validate PTB-XL metadata and SCP statements."""

    root = Path(root).expanduser()

    db_path = root / "ptbxl_database.csv"
    scp_path = root / "scp_statements.csv"

    if not db_path.is_file():
        raise FileNotFoundError(
            f"PTB-XL metadata not found: {db_path}"
        )

    if not scp_path.is_file():
        raise FileNotFoundError(
            f"SCP statements not found: {scp_path}"
        )

    db = pd.read_csv(db_path, index_col="ecg_id")
    scp = pd.read_csv(scp_path, index_col=0)

    required_db = {
        "scp_codes",
        "strat_fold",
        "patient_id",
        "filename_lr",
        "filename_hr",
    }

    required_scp = {
        "diagnostic",
        "diagnostic_class",
        "rhythm",
    }

    missing_db = required_db - set(db.columns)
    missing_scp = required_scp - set(scp.columns)

    if missing_db:
        raise ValueError(
            f"ptbxl_database.csv is missing columns: "
            f"{sorted(missing_db)}"
        )

    if missing_scp:
        raise ValueError(
            f"scp_statements.csv is missing columns: "
            f"{sorted(missing_scp)}"
        )

    if db.empty:
        raise ValueError("ptbxl_database.csv is empty.")

    if scp.empty:
        raise ValueError("scp_statements.csv is empty.")

    if db.index.hasnans:
        raise ValueError("ecg_id contains missing values.")

    if db.index.has_duplicates:
        raise ValueError("ecg_id contains duplicate values.")

    if db["patient_id"].isna().any():
        raise ValueError("patient_id contains missing values.")

    patient_ids = db["patient_id"].astype(str).str.strip()

    if patient_ids.eq("").any():
        raise ValueError("patient_id contains empty values.")

    folds = pd.to_numeric(
        db["strat_fold"],
        errors="coerce"
    )

    if folds.isna().any():
        raise ValueError(
            "strat_fold contains missing or invalid values."
        )

    if not folds.isin(range(1, 11)).all():
        raise ValueError(
            "strat_fold must contain integer values from 1 to 10."
        )

    db["strat_fold"] = folds.astype(int)
    db["patient_id"] = patient_ids

    # Normalize SCP code index
    scp.index = scp.index.astype(str).str.strip()

    if (scp.index == "").any():
        raise ValueError(
            "scp_statements.csv contains empty SCP codes."
        )

    if scp.index.has_duplicates:
        raise ValueError(
            "scp_statements.csv contains duplicate SCP codes."
        )

    return db, scp


# ============================================================
# 3. PARSE SCP CODES
# ============================================================

def parse_codes(value):
    """Safely parse SCP-code dictionary from PTB-XL metadata."""

    if value is None:
        return {}

    if isinstance(value, dict):
        result = value

    else:
        if not isinstance(value, str):
            try:
                if pd.isna(value):
                    return {}
            except (TypeError, ValueError):
                pass

            raise ValueError(
                "scp_codes must be a dictionary or a string "
                f"representation of a dictionary; received "
                f"{type(value).__name__}."
            )

        try:
            result = ast.literal_eval(value)

        except (ValueError, SyntaxError, TypeError) as exc:
            raise ValueError(
                f"Cannot parse scp_codes value: {value!r}"
            ) from exc

    if not isinstance(result, dict):
        raise ValueError(
            "Parsed scp_codes value is not a dictionary."
        )

    normalized = {}

    for code, score in result.items():

        if not isinstance(code, str) or not code.strip():
            raise ValueError(
                "scp_codes contains an invalid SCP code."
            )

        code = code.strip()

        try:
            score = float(score)

        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid score for SCP code {code!r}: {score!r}"
            ) from exc

        if not np.isfinite(score):
            raise ValueError(
                f"Non-finite score for SCP code {code!r}."
            )

        normalized[code] = score

    return normalized


# ============================================================
# 4. BUILD DIAGNOSTIC / RHYTHM TABLE
# ============================================================

def build_table(db, scp, mode="diagnostic", labels=None):
    """Build a record table for one classification task."""

    if not isinstance(mode, str):
        raise ValueError(
            "mode must be 'diagnostic' or 'rhythm'."
        )

    mode = mode.strip().lower()

    if mode in ("diagnostic", "diagnosis"):

        mode = "diagnostic"

        available_labels = DIAGNOSTIC_LABELS

        required_scp_columns = {
            "diagnostic",
            "diagnostic_class",
        }

        missing = required_scp_columns - set(scp.columns)

        if missing:
            raise ValueError(
                f"SCP table is missing columns: {sorted(missing)}"
            )

        diagnostic_flags = pd.to_numeric(
            scp["diagnostic"],
            errors="coerce"
        ).fillna(0)

        diagnostic_mask = diagnostic_flags.eq(1)

        code_to_label = {}

        for code, diagnostic_class in scp.loc[
            diagnostic_mask, "diagnostic_class"
        ].items():

            if pd.isna(diagnostic_class):
                continue

            code_to_label[str(code).strip()] = str(
                diagnostic_class
            ).strip()

    elif mode == "rhythm":

        mode = "rhythm"

        if "rhythm" not in scp.columns:
            raise ValueError(
                "SCP table is missing the rhythm column."
            )

        rhythm_flags = pd.to_numeric(
            scp["rhythm"],
            errors="coerce"
        ).fillna(0)

        rhythm_mask = rhythm_flags.eq(1)

        code_to_label = {
            str(code).strip(): str(code).strip()
            for code in scp.index[rhythm_mask]
        }

        available_labels = RHYTHM_LABELS

    else:
        raise ValueError(
            "mode must be 'diagnostic' or 'rhythm'."
        )

    if not isinstance(db, pd.DataFrame) or not isinstance(
        scp, pd.DataFrame
    ):
        raise TypeError(
            "db and scp must be pandas DataFrames."
        )

    required_db_columns = {
        "scp_codes",
        "strat_fold",
        "patient_id",
    }

    missing_db = required_db_columns - set(db.columns)

    if missing_db:
        raise ValueError(
            f"Database table is missing columns: "
            f"{sorted(missing_db)}"
        )

    if labels is None:
        selected_labels = list(available_labels)

    else:
        selected_labels = _validate_label_list(
            labels,
            available_labels,
            name="selected labels"
        )

    selected_set = set(selected_labels)

    rows = []

    for ecg_id, row in db.iterrows():

        present_codes = set(
            parse_codes(row["scp_codes"]).keys()
        )

        record_labels = sorted(
            {
                code_to_label[code]
                for code in present_codes
                if code in code_to_label
                and code_to_label[code] in selected_set
            },
            key=selected_labels.index
        )

        # Exclude records without selected target labels
        if not record_labels:
            continue

        record = row.to_dict()

        record["ecg_id"] = ecg_id
        record["_labels"] = record_labels

        rows.append(record)

    if rows:

        out = pd.DataFrame(rows).reset_index(drop=True)

    else:

        out = db.iloc[0:0].copy()

        out["ecg_id"] = pd.Series(
            dtype=db.index.dtype
        )

        out["_labels"] = pd.Series(
            dtype="object"
        )

        out = out.reset_index(drop=True)

    out.attrs["labels"] = selected_labels.copy()
    out.attrs["mode"] = mode

    return out


# ============================================================
# 5. MULTI-LABEL TARGET MATRIX
# ============================================================

def targets(df, labels):
    """Convert task-specific labels into a multi-hot matrix."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "df must be a pandas DataFrame."
        )

    if "_labels" not in df.columns:
        raise ValueError(
            "DataFrame is missing the _labels column."
        )

    diagnostic_set = set(DIAGNOSTIC_LABELS)
    rhythm_set = set(RHYTHM_LABELS)

    if not isinstance(labels, (list, tuple)) or len(labels) == 0:
        raise ValueError(
            "labels must be a non-empty list or tuple."
        )

    if any(
        not isinstance(label, str) or not label.strip()
        for label in labels
    ):
        raise ValueError(
            "labels contains invalid values."
        )

    labels = [label.strip() for label in labels]

    if len(labels) != len(set(labels)):
        raise ValueError(
            "labels contains duplicate values."
        )

    selected = set(labels)

    if selected.issubset(diagnostic_set):

        task = "diagnostic"
        allowed = diagnostic_set

    elif selected.issubset(rhythm_set):

        task = "rhythm"
        allowed = rhythm_set

    else:

        raise ValueError(
            "labels must belong exclusively to Diagnostic "
            "or Rhythm mode. Mixing task labels is not allowed."
        )

    # Validate DataFrame task metadata when available
    frame_mode = df.attrs.get("mode")

    if frame_mode is not None:

        normalized_mode = str(frame_mode).strip().lower()

        if normalized_mode == "diagnosis":
            normalized_mode = "diagnostic"

        if normalized_mode != task:
            raise ValueError(
                f"DataFrame mode is {normalized_mode!r}, "
                f"but labels select {task!r} mode."
            )

    result = np.zeros(
        (len(df), len(labels)),
        dtype=np.float32
    )

    label_to_index = {
        label: index
        for index, label in enumerate(labels)
    }

    for row_index, record_labels in enumerate(df["_labels"]):

        if not isinstance(
            record_labels,
            (list, tuple, set)
        ):
            raise ValueError(
                f"_labels at row {row_index} must be "
                "a list, tuple, or set."
            )

        if len(record_labels) == 0:
            raise ValueError(
                f"_labels is empty at row {row_index}."
            )

        if any(
            not isinstance(label, str) or not label.strip()
            for label in record_labels
        ):
            raise ValueError(
                f"_labels contains an invalid value at row {row_index}."
            )

        record_label_set = {
            label.strip()
            for label in record_labels
        }

        unknown = record_label_set - (
            diagnostic_set | rhythm_set
        )

        if unknown:
            raise ValueError(
                f"Unknown labels at row {row_index}: "
                f"{sorted(unknown)}"
            )

        wrong_task = record_label_set - allowed

        if wrong_task:
            raise ValueError(
                f"Mixed task labels at row {row_index}: "
                f"{sorted(wrong_task)} are not part of {task} mode."
            )

        for label in record_label_set:

            target_index = label_to_index.get(label)

            if target_index is not None:
                result[row_index, target_index] = 1.0

    if not np.isfinite(result).all():
        raise ValueError(
            "Target matrix contains NaN or Inf."
        )

    return result


# ============================================================
# 6. READ AND VALIDATE ECG
# ============================================================

def read_ecg(row, root, fs=100):
    """Read and validate one 12-lead PTB-XL WFDB record."""

    if isinstance(fs, (bool, np.bool_)) or not isinstance(
        fs, (int, np.integer)
    ):
        raise ValueError(
            "Sampling frequency must be an integer."
        )

    fs = int(fs)

    if fs not in (100, 500):
        raise ValueError(
            "Only fs=100 Hz or fs=500 Hz is supported."
        )

    root = Path(root).expanduser()

    column = (
        "filename_lr"
        if fs == 100
        else "filename_hr"
    )

    relative_path = row.get(column)

    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ValueError(
            f"Missing or invalid path in column {column}."
        )

    relative = Path(relative_path.strip())

    if relative.is_absolute():
        raise ValueError(
            "ECG record path must be relative to dataset root."
        )

    record_path = (root / relative).resolve()
    root_resolved = root.resolve()

    # Prevent paths from escaping the dataset directory
    try:
        record_path.relative_to(root_resolved)

    except ValueError as exc:
        raise ValueError(
            f"ECG record path escapes dataset root: {relative_path}"
        ) from exc

    header_path = record_path.with_suffix(".hea")

    if not header_path.is_file():
        raise FileNotFoundError(
            f"WFDB header file not found: {header_path}"
        )

    x, fields = wfdb.rdsamp(str(record_path))

    if not isinstance(fields, dict):
        raise ValueError(
            "Invalid WFDB metadata."
        )

    try:
        actual_fs = float(fields.get("fs", -1))

    except (TypeError, ValueError) as exc:
        raise ValueError(
            "WFDB sampling frequency is invalid."
        ) from exc

    if not np.isfinite(actual_fs) or not np.isclose(actual_fs, fs):
        raise ValueError(
            f"Sampling frequency mismatch: expected {fs} Hz, "
            f"received {actual_fs} Hz."
        )

    expected_leads = [
        "I", "II", "III", "AVR", "AVL", "AVF",
        "V1", "V2", "V3", "V4", "V5", "V6",
    ]

    actual_leads = [
        str(name).strip().upper()
        for name in fields.get("sig_name", [])
    ]

    if actual_leads != expected_leads:
        raise ValueError(
            f"Incorrect lead order. Expected {expected_leads}; "
            f"received {actual_leads}."
        )

    x = np.asarray(x, dtype=np.float32)

    if x.ndim != 2 or x.shape[1] != len(expected_leads):
        raise ValueError(
            f"Invalid ECG shape {x.shape}; expected (samples, 12)."
        )

    if x.shape[0] < 20:
        raise ValueError(
            "ECG signal is too short."
        )

    if not np.isfinite(x).all():
        raise ValueError(
            "ECG contains NaN or Inf."
        )

    return x, fs


# ============================================================
# 7. OFFICIAL PTB-XL PATIENT-LEVEL SPLIT
# ============================================================

def split_table(df):
    """Split PTB-XL records using official strat_fold.

    Train: folds 1-8
    Validation: fold 9
    Test: fold 10

    Each patient must belong to exactly one fold.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "df must be a pandas DataFrame."
        )

    required = {
        "strat_fold",
        "patient_id",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"DataFrame is missing required columns: "
            f"{sorted(missing)}"
        )

    if df.empty:
        raise ValueError(
            "Input DataFrame is empty."
        )

    out = df.copy()

    if out["patient_id"].isna().any():
        raise ValueError(
            "patient_id contains missing values."
        )

    out["patient_id"] = (
        out["patient_id"]
        .astype(str)
        .str.strip()
    )

    if out["patient_id"].eq("").any():
        raise ValueError(
            "patient_id contains empty values."
        )

    folds = pd.to_numeric(
        out["strat_fold"],
        errors="coerce"
    )

    if folds.isna().any():
        raise ValueError(
            "strat_fold contains missing or invalid values."
        )

    if not folds.isin(range(1, 11)).all():
        raise ValueError(
            "strat_fold must be an integer from 1 to 10."
        )

    out["strat_fold"] = folds.astype(int)

    # Check each patient belongs to only one fold
    patient_fold_counts = (
        out.groupby("patient_id")["strat_fold"]
        .nunique()
    )

    if patient_fold_counts.gt(1).any():

        offending = (
            patient_fold_counts[
                patient_fold_counts.gt(1)
            ].index[:10]
        )

        raise ValueError(
            "Data leakage: patient_id appears in multiple folds. "
            f"Examples: {list(offending)}"
        )

    # Official PTB-XL split
    train = out[
        out["strat_fold"].between(1, 8)
    ].copy()

    val = out[
        out["strat_fold"].eq(9)
    ].copy()

    test = out[
        out["strat_fold"].eq(10)
    ].copy()

    if train.empty or val.empty or test.empty:
        raise ValueError(
            "Train, validation, or test partition is empty."
        )

    # Patient-level leakage check
    train_patients = set(train["patient_id"])
    val_patients = set(val["patient_id"])
    test_patients = set(test["patient_id"])

    if train_patients & val_patients:
        raise ValueError(
            "Patient overlap detected between train and validation."
        )

    if train_patients & test_patients:
        raise ValueError(
            "Patient overlap detected between train and test."
        )

    if val_patients & test_patients:
        raise ValueError(
            "Patient overlap detected between validation and test."
        )

    result = {
        "train": train.reset_index(drop=True),
        "val": val.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }

    # Preserve task metadata
    for partition in result.values():
        partition.attrs.update(df.attrs)

    return result
