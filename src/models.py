"""Training utilities for multi-label 12-lead ECG classification.

The official patient-level split is provided by src.data.split_table:
folds 1-8 train, fold 9 validation, fold 10 test.

IMPORTANT: preprocessing settings are stored in every model artifact. The
inference module must apply the same filtering settings before prediction.
"""

from __future__ import annotations

import os
import json
import hashlib
import pickle
import random
import time
import uuid
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from .data import split_table, targets, read_ecg
from .features import extract_features
from .metrics import thresholds_from_val, evaluate
from .signal import filter_ecg

ART = Path(__file__).resolve().parent.parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

# ============================================================
# DISK CACHE FOR PREPROCESSED ECG
# ============================================================

CACHE_DIR = Path(__file__).resolve().parent.parent / "ecg_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)



def _cache_key(row, root, fs, filter_config):
    """Create a versioned cache key for each ECG and preprocessing setup."""

    if isinstance(fs, (bool, np.bool_)) or not isinstance(
        fs, (int, np.integer)
    ):
        raise ValueError("Sampling frequency must be an integer.")

    fs = int(fs)

    if fs not in (100, 500):
        raise ValueError("Only fs=100 or fs=500 is supported.")

    column = "filename_lr" if fs == 100 else "filename_hr"
    relative_path = row.get(column)

    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ValueError(f"Invalid ECG path in {column}.")

    config_text = json.dumps(
        filter_config,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False
    )

    identity = {
        "cache_version": "ecg_preprocessing_v2",
        "root": str(Path(root).resolve()),
        "record": relative_path,
        "sampling_rate": fs,
        "filter_config": config_text,
    }

    identity_text = json.dumps(
        identity,
        sort_keys=True,
        ensure_ascii=False
    )

    return hashlib.sha256(
        identity_text.encode("utf-8")
    ).hexdigest()


def _load_or_create_cached_ecg(row, root, fs, filter_config):
    """Load filtered ECG from disk or preprocess and cache it once."""

    # 1. Generate cache key
    key = _cache_key(row, root, fs, filter_config)
    cache_path = CACHE_DIR / f"{key}.npy"

    # 2. Try loading existing cache
    if cache_path.exists():
        try:
            x = np.load(cache_path, allow_pickle=False)

            if (
                x.ndim == 2
                and x.shape[0] > 0
                and x.shape[1] == 12
                and np.isfinite(x).all()
            ):
                return x.astype(np.float32, copy=False)

        except (OSError, ValueError):
            pass

    # 3. Read original ECG
    x, _ = read_ecg(row, root, fs)

    # 4. Apply preprocessing
    x = preprocess_ecg(x, fs, filter_config)
    x = np.asarray(x, dtype=np.float32)

    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != 12:
        raise ValueError(f"Invalid preprocessed ECG shape: {x.shape}")

    if not np.isfinite(x).all():
        raise ValueError("Preprocessed ECG contains NaN or Inf.")

    # 5. Create cache directory if necessary
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # 6. Save cache atomically
    temporary_path = cache_path.with_suffix(".tmp.npy")

    np.save(temporary_path, x, allow_pickle=False)

    os.replace(temporary_path, cache_path)

    return x


RANDOM_SEED = 42
torch.set_num_threads(4)
torch.set_num_interop_threads(1)


LEAD_NAMES = [
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6"
]
# ============================================================
# FEATURE SCHEMA
# ============================================================

# V1: Original feature set - 111 features
FEATURE_NAMES_PER_LEAD_V1 = [
    "mean",
    "std",
    "minimum",
    "maximum",
    "rms",
    "iqr",
    "power_0_5_5hz",
    "power_5_15hz",
    "power_15_40hz",
]

# V2: Reduced feature set - 99 features
# RMS removed because it is almost perfectly correlated with STD
FEATURE_NAMES_PER_LEAD_V2 = [
    "mean",
    "std",
    "minimum",
    "maximum",
    "iqr",
    "power_0_5_5hz",
    "power_5_15hz",
    "power_15_40hz",
]

RHYTHM_FEATURE_NAMES = [
    "r_peak_count_lead_II",
    "rr_mean_lead_II",
    "rr_std_lead_II",
]

FEATURE_VERSION_V1 = "ecg_12lead_9features_plus_rhythm_v3"
FEATURE_VERSION_V2 = "ecg_12lead_8features_plus_rhythm_v1"

# V1 remains the default for backward compatibility
FEATURE_NAMES_PER_LEAD = FEATURE_NAMES_PER_LEAD_V1
FEATURE_VERSION = FEATURE_VERSION_V1

N_FEATURES = (
    len(LEAD_NAMES) * len(FEATURE_NAMES_PER_LEAD)
    + len(RHYTHM_FEATURE_NAMES)
)


# ============================================================
# FEATURE SCHEMA VALIDATION
# ============================================================

def validate_feature_schema(feature_version=FEATURE_VERSION_V1):

    if feature_version == FEATURE_VERSION_V1:
        feature_names_per_lead = FEATURE_NAMES_PER_LEAD_V1

    elif feature_version == FEATURE_VERSION_V2:
        feature_names_per_lead = FEATURE_NAMES_PER_LEAD_V2

    else:
        raise ValueError(
            f"Unsupported feature version: {feature_version}"
        )

    expected_features = (
        len(LEAD_NAMES) * len(feature_names_per_lead)
        + len(RHYTHM_FEATURE_NAMES)
    )

    feature_names = [
        f"{lead}_{feature}"
        for lead in LEAD_NAMES
        for feature in feature_names_per_lead
    ] + RHYTHM_FEATURE_NAMES

    if len(feature_names) != expected_features:
        raise ValueError(
            f"Feature count mismatch: "
            f"expected {expected_features}, "
            f"received {len(feature_names)}."
        )

    if len(set(feature_names)) != len(feature_names):
        raise ValueError("Duplicate feature names detected.")

    return feature_names


# Backward-compatible validation
def _validate_feature_schema():
    feature_names = validate_feature_schema(FEATURE_VERSION_V1)

    if len(feature_names) != N_FEATURES:
        raise ValueError(
            f"Feature name count mismatch: "
            f"expected {N_FEATURES}, received {len(feature_names)}."
        )

    return feature_names


FILTER_CONFIG = {
    "enabled": True,
    "low_hz": 0.5,
    "high_hz": 45.0,
    "notch_hz_by_fs": {
        "100": None,
        "500": 50.0
    },
    "zero_phase": True
}
POS_WEIGHT_MIN = 1.0
POS_WEIGHT_MAX = 20.0


def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _validate_labels(labels) -> list[str]:
    labels = list(labels) if labels is not None else []
    if not labels or any(not isinstance(x, str) or not x.strip() for x in labels):
        raise ValueError("labels must be a non-empty list of non-empty strings")
    if len(set(labels)) != len(labels):
        raise ValueError("labels must be unique")
    return labels


def _validate_task_mode(task_mode):
    """Validate optional task mode supplied by the application."""
    if task_mode is None:
        return None
    if not isinstance(task_mode, str):
        raise ValueError("task_mode must be 'diagnostic', 'rhythm' or None.")
    task_mode = task_mode.strip().lower()
    if task_mode not in ("diagnostic", "rhythm"):
        raise ValueError("task_mode must be 'diagnostic' or 'rhythm'.")
    return task_mode


def _validate_common(df, root, labels, fs) -> list[str]:
    """Validate common inputs before model training."""

    # 1. Validate labels
    labels = _validate_labels(labels)

    # 2. Validate dataframe
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Input dataframe is empty or invalid.")

    # 3. Validate sampling frequency
    try:
        fs_value = float(fs)
    except (TypeError, ValueError):
        raise ValueError("Sampling frequency must be numeric.")

    if not np.isfinite(fs_value) or fs_value not in (100, 500):
        raise ValueError("Sampling frequency must be 100 Hz or 500 Hz.")

    fs = int(fs_value)

    # 4. Validate dataset root
    if root is None:
        raise ValueError("Dataset root must be provided.")

    root = Path(root)

    if not root.exists() or not root.is_dir():
        raise ValueError(f"Dataset root does not exist or is not a directory: {root}")

    # 5. Validate required columns
    required = {
        "patient_id",
        "strat_fold",
        "_labels",
        "filename_lr" if fs == 100 else "filename_hr",
    }

    missing = required.difference(df.columns)

    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    # 6. Validate patient IDs
    if df["patient_id"].isna().any():
        raise ValueError("patient_id contains missing values.")

    patient_ids = df["patient_id"].astype(str).str.strip()

    if (patient_ids == "").any():
        raise ValueError("patient_id contains empty values.")

    # 7. Validate ECG record paths
    path_column = "filename_lr" if fs == 100 else "filename_hr"

    if df[path_column].isna().any():
        raise ValueError(f"{path_column} contains missing values.")

    if (
        not df[path_column]
        .map(lambda value: isinstance(value, str) and bool(value.strip()))
        .all()
    ):
        raise ValueError(f"{path_column} contains invalid record paths.")

    return labels


def preprocess_ecg(x, fs: int, config: dict | None = None) -> np.ndarray:
    """Apply validated ECG preprocessing to a (samples, 12) signal."""

    if isinstance(fs, (bool, np.bool_)) or not isinstance(
        fs, (int, np.integer)
    ):
        raise ValueError("Sampling frequency must be an integer.")

    fs = int(fs)

    if fs not in (100, 500):
        raise ValueError(f"Unsupported sampling frequency: {fs} Hz.")

    cfg = FILTER_CONFIG.copy() if config is None else config

    if not isinstance(cfg, dict):
        raise ValueError("Filter configuration must be a dictionary.")

    x = np.asarray(x, dtype=np.float32)

    if x.ndim != 2 or x.shape[1] != len(LEAD_NAMES):
        raise ValueError(
            f"Expected ECG shape (samples, {len(LEAD_NAMES)}), got {x.shape}."
        )

    if x.shape[0] < 20:
        raise ValueError("ECG signal is too short.")

    if not np.isfinite(x).all():
        raise ValueError("ECG contains NaN or Inf.")

    if not isinstance(cfg.get("enabled", True), (bool, np.bool_)):
        raise ValueError("Filter enabled must be boolean.")

    if not cfg.get("enabled", True):
        return x.copy()

    nyquist = fs / 2.0

    try:
        low = float(cfg["low_hz"])
        requested_high = float(cfg["high_hz"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Invalid bandpass configuration.") from exc

    if not np.isfinite([low, requested_high]).all():
        raise ValueError("Bandpass frequencies must be finite.")

    high = min(requested_high, nyquist - 0.1)

    if low <= 0 or high <= low:
        raise ValueError(
            f"Invalid bandpass settings for fs={fs}: {low}-{high} Hz."
        )

    notch_map = cfg.get("notch_hz_by_fs", {})

    if not isinstance(notch_map, dict):
        raise ValueError("notch_hz_by_fs must be a dictionary.")

    notch = notch_map.get(str(fs))

    if notch is not None:
        notch = float(notch)

        if not np.isfinite(notch) or notch <= 0 or notch >= nyquist:
            raise ValueError(
                f"Invalid notch frequency {notch} Hz for fs={fs}."
            )

    filtered = filter_ecg(x, fs, low, high, notch)
    filtered = np.asarray(filtered, dtype=np.float32)

    if filtered.shape != x.shape:
        raise ValueError(
            f"Filtering changed ECG shape from {x.shape} to {filtered.shape}."
        )

    if not np.isfinite(filtered).all():
        raise ValueError("Filtered ECG contains NaN or Inf.")

    return filtered


def _target_matrix(frame: pd.DataFrame, labels: list[str]) -> np.ndarray:
    y = np.asarray(targets(frame, labels), dtype=np.float32)
    if y.shape != (len(frame), len(labels)):
        raise ValueError(
            f"Invalid target shape {y.shape}; expected {(len(frame), len(labels))}"
        )
    if not np.isfinite(y).all() or not np.isin(y, [0.0, 1.0]).all():
        raise ValueError("Targets must be finite binary values")
    return y


def _select_train_subset(
    frame: pd.DataFrame, labels: list[str], limit: int | None, seed: int = RANDOM_SEED
) -> pd.DataFrame:
    """
    Deterministic rarity-first multi-label subset selection.

    Train: only selects records from the supplied training dataframe.
    Validation and Test are not modified.

    Rare positive labels are prioritized first.
    Remaining capacity is filled using deterministic random sampling.
    """

    # 1. Validate input dataframe
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Training dataframe is empty or invalid.")

    # 2. Validate labels and target matrix
    y = _target_matrix(frame, labels)

    # 3. Validate limit
    if limit is not None:
        if isinstance(limit, (bool, np.bool_)) or not isinstance(
            limit, (int, np.integer)
        ):
            raise ValueError("limit must be a positive integer, zero or None.")

        limit = int(limit)

        if limit < 0:
            raise ValueError("limit must be zero, None or a positive integer.")

    # 4. Validate random seed
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer.")

    seed = int(seed)

    # 5. Use all training records when no effective limit is specified
    if limit is None or limit == 0 or limit >= len(frame):
        return frame.copy().reset_index(drop=True)

    rng = np.random.default_rng(seed)

    chosen = []
    remaining = set(range(len(frame)))

    # 6. Count positive samples for each label
    positives = y.sum(axis=0)

    # Prioritize labels with fewer positive samples
    label_order = np.argsort(np.where(positives > 0, positives, np.inf), kind="stable")

    # 7. Greedily cover rare positive labels
    while len(chosen) < limit:

        uncovered = [
            j
            for j in label_order
            if positives[j] > 0 and not any(y[i, j] == 1 for i in chosen)
        ]

        if not uncovered or not remaining:
            break

        weights = np.zeros(len(labels), dtype=np.float64)

        for j in uncovered:
            weights[j] = 1.0 / float(positives[j])

        candidates = np.array(sorted(remaining), dtype=int)

        scores = y[candidates] @ weights

        best_score = float(scores.max())

        if best_score <= 0:
            break

        best_candidates = candidates[np.isclose(scores, best_score)]

        pick = int(rng.choice(best_candidates))

        chosen.append(pick)
        remaining.remove(pick)

    # 8. Fill remaining capacity deterministically
    capacity = limit - len(chosen)

    if capacity > 0 and remaining:
        rest = np.array(sorted(remaining), dtype=int)

        fill = rng.choice(rest, size=min(capacity, len(rest)), replace=False)

        chosen.extend(int(i) for i in fill)

    # 9. Build selected training subset
    subset = frame.iloc[chosen].copy().reset_index(drop=True)

    # 10. Validate selected subset
    if len(subset) != min(limit, len(frame)):
        raise RuntimeError("Selected training subset has an unexpected size.")

    if len(chosen) != len(set(chosen)):
        raise RuntimeError("Duplicate records detected in selected training subset.")

    # 11. Warn if some available labels are not represented
    y_sub = _target_matrix(subset, labels)

    missing_labels = [
        labels[j]
        for j in range(len(labels))
        if y_sub[:, j].sum() == 0 and positives[j] > 0
    ]

    if missing_labels:
        warnings.warn(
            "The requested train limit is too small to include "
            "positive samples for: " + ", ".join(missing_labels),
            RuntimeWarning,
        )

    return subset


def _select_eval_subset(frame, labels, limit, seed=RANDOM_SEED):
    """Select exactly limit records with both classes for every label."""

    if limit is None or limit == 0 or limit >= len(frame):
        return frame.copy().reset_index(drop=True)

    limit = int(limit)

    if limit < 1:
        raise ValueError("Evaluation limit must be positive")

    y = _target_matrix(frame, labels).astype(np.int8)
    rng = np.random.default_rng(seed)

    if y.shape != (len(frame), len(labels)):
        raise ValueError("Invalid evaluation target matrix")

    # Verify both classes exist in the original partition.
    for j, label in enumerate(labels):
        if len(np.unique(y[:, j])) < 2:
            raise ValueError(f"Full partition lacks both classes for {label}")

    selected = []
    remaining = set(range(len(frame)))
    covered = np.zeros((2, len(labels)), dtype=bool)

    # Cover positive and negative examples for every label.
    while not covered.all() and len(selected) < limit:
        candidates = np.fromiter(remaining, dtype=int)
        scores = np.zeros(len(candidates), dtype=np.int32)

        for k, idx in enumerate(candidates):
            for j in range(len(labels)):
                cls = int(y[idx, j])
                if not covered[cls, j]:
                    scores[k] += 1

        best_score = scores.max()

        if best_score == 0:
            break

        best_candidates = candidates[scores == best_score]
        pick = int(rng.choice(best_candidates))

        selected.append(pick)
        remaining.remove(pick)

        for j in range(len(labels)):
            covered[int(y[pick, j]), j] = True

    if not covered.all():
        raise ValueError("Evaluation limit is too small to cover all label classes")

    # Fill remaining capacity to exactly limit records.
    capacity = limit - len(selected)

    if capacity > 0:
        rest = np.fromiter(remaining, dtype=int)
        fill = rng.choice(rest, size=capacity, replace=False)
        selected.extend(int(i) for i in fill)

    return frame.iloc[selected].copy().reset_index(drop=True)


def _split_data(df: pd.DataFrame, labels: list[str], limit: int | None):
    """
    Split according to official PTB-XL strat_fold.

    Train: folds 1-8
    Validation: fold 9
    Test: fold 10

    Only training data can be limited.
    Validation and Test always retain all records.
    """

    # 1. Split using official PTB-XL folds
    split = split_table(df)

    required = {"train", "val", "test"}

    if not required.issubset(split):
        raise ValueError("split_table must return train, val and test.")

    train_full = split["train"].copy().reset_index(drop=True)
    val = split["val"].copy().reset_index(drop=True)
    test = split["test"].copy().reset_index(drop=True)

    if train_full.empty or val.empty or test.empty:
        raise ValueError("Train, validation and test must be non-empty.")

    # 2. Validate patient-level separation
    patient_sets = [
        set(part["patient_id"].astype(str)) for part in (train_full, val, test)
    ]

    if (
        patient_sets[0] & patient_sets[1]
        or patient_sets[0] & patient_sets[2]
        or patient_sets[1] & patient_sets[2]
    ):
        raise ValueError("Patient leakage detected.")

    # 3. Validate training limit
    if limit is not None:
        if isinstance(limit, (bool, np.bool_)) or not isinstance(
            limit, (int, np.integer)
        ):
            raise ValueError("limit must be an integer, zero or None.")

        limit = int(limit)

        if limit < 0:
            raise ValueError("limit must be positive, zero or None.")

    # 4. Select training records only
    if limit is None or limit == 0:
        train = train_full.copy()
    else:
        train = _select_train_subset(train_full, labels, limit)

    if train.empty:
        raise ValueError("Selected training dataset is empty.")

    # 5. Validate that validation and test remain unchanged
    if len(val) != len(split["val"]):
        raise ValueError("Validation records were unexpectedly changed.")

    if len(test) != len(split["test"]):
        raise ValueError("Test records were unexpectedly changed.")

    return train, val, test, train_full


def _split_summary(train, val, test, train_full) -> dict:
    return {
        "split_policy": "PTB-XL strat_fold: 1-8 train, 9 validation, 10 test; patient-level",
        "train_records_used": int(len(train)),
        "train_records_available": int(len(train_full)),
        "validation_records": int(len(val)),
        "test_records": int(len(test)),
        "train_patients_used": int(train["patient_id"].nunique()),
        "validation_patients": int(val["patient_id"].nunique()),
        "test_patients": int(test["patient_id"].nunique()),
    }


def _label_counts(y: np.ndarray, labels: list[str]) -> dict:
    return {
        label: {
            "positive": int(y[:, j].sum()),
            "negative": int(len(y) - y[:, j].sum()),
        }
        for j, label in enumerate(labels)
    }


def _new_experiment_folder(prefix: str) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    folder = ART / f"{prefix}_{stamp}_{uuid.uuid4().hex[:6]}"
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def _json_safe(value):
    """Convert NumPy and Python values into JSON-safe objects."""

    # 1. Handle dictionaries
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}

    # 2. Handle lists and tuples
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]

    # 3. Handle NumPy arrays
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())

    # 4. Handle NumPy scalar values
    if isinstance(value, np.generic):
        return _json_safe(value.item())

    # 5. Handle Python floating-point values
    if isinstance(value, float):
        return value if np.isfinite(value) else None

    # 6. Keep JSON-compatible primitive values
    if value is None or isinstance(value, (str, int, bool)):
        return value

    return value


class Net(nn.Module):
    """Baseline 1D CNN for 12-lead multi-label ECG classification."""

    def __init__(self, n_labels: int):
        super().__init__()
        if n_labels < 1:
            raise ValueError("CNN requires at least one output label")
        self.body = nn.Sequential(
            nn.Conv1d(12, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, n_labels),
        )

    def forward(self, x):
        if x.ndim != 3 or x.shape[1] != 12:
            raise ValueError(
                f"CNN input must have shape (batch, 12, samples), got {tuple(x.shape)}"
            )
        return self.body(x)


def stats(frame, root, fs, filter_config=None):
    """Calculate per-lead mean and standard deviation from training data."""

    if frame is None or frame.empty:
        raise ValueError("Training dataframe is empty.")

    total = np.zeros(12, dtype=np.float64)
    total_sq = np.zeros(12, dtype=np.float64)
    count = 0

    for _, row in frame.iterrows():
        x = _load_or_create_cached_ecg(row, root, fs, filter_config)

        x = np.asarray(x, dtype=np.float64)

        if x.ndim != 2 or x.shape[1] != 12:
            raise ValueError(f"ECG phải có shape (samples, 12), nhận được {x.shape}.")

        if x.shape[0] == 0 or not np.isfinite(x).all():
            raise ValueError("ECG chứa dữ liệu rỗng, NaN hoặc Inf.")

        total += np.sum(x, axis=0)
        total_sq += np.sum(x**2, axis=0)
        count += x.shape[0]

    if count == 0:
        raise ValueError("Không có mẫu ECG để tính Mean và Std.")

    mean = total / count

    variance = total_sq / count - mean**2
    variance = np.maximum(variance, 1e-8)

    std = np.sqrt(variance)

    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("Mean hoặc Std chứa NaN hoặc Inf.")

    if np.any(std <= 0):
        raise ValueError("Standard deviation phải lớn hơn 0.")

    return (mean.astype(np.float32), std.astype(np.float32))


class DS(Dataset):
    def __init__(self, df, root, labels, fs, st, filter_config=None):
        self.df = df.reset_index(drop=True)
        self.root = root
        self.labels = list(labels)
        self.fs = int(fs)
        self.mean = np.asarray(st[0], dtype=np.float32)
        self.std = np.asarray(st[1], dtype=np.float32)
        self.filter_config = filter_config or FILTER_CONFIG

        if self.df.empty:
            raise ValueError("ECG Dataset is empty")

        if self.mean.shape != (12,) or self.std.shape != (12,):
            raise ValueError("Normalization mean/std must each contain 12 values")

        if (
            not np.isfinite(self.mean).all()
            or not np.isfinite(self.std).all()
            or np.any(self.std <= 0)
        ):
            raise ValueError("Normalization statistics must be finite and std positive")

        self.y = _target_matrix(self.df, self.labels)

        if self.y.shape != (len(self.df), len(self.labels)):
            raise ValueError("Target matrix has invalid shape")

    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, index):
        row = self.df.iloc[index]

        # 1. Load filtered ECG
        x = _load_or_create_cached_ecg(
            row,
            self.root,
            self.fs,
            self.filter_config
        )

        # 2. Normalize using training statistics
        x = np.asarray(x, dtype=np.float32)
        x = (x - self.mean) / self.std

        # 3. Validate normalized ECG
        if not np.isfinite(x).all():
            raise ValueError(
                f"Normalized ECG contains NaN or Inf at index {index}."
            )

        # 4. Convert shape (samples, 12) to (12, samples)
        x = np.ascontiguousarray(x.T, dtype=np.float32)
        x = torch.from_numpy(x)

        # 5. Convert multi-label target to tensor
        y = torch.from_numpy(
            self.y[index].astype(np.float32)
        )

        return x, y



def predict_net(model, dl, device):
    model.eval()
    probabilities, targets_list = [], []
    with torch.no_grad():
        for x, y in dl:
            logits = model(x.to(device))
            probs = torch.sigmoid(logits)
            probabilities.append(probs.cpu().numpy())
            targets_list.append(y.cpu().numpy())
    if not probabilities:
        raise ValueError("Prediction DataLoader is empty")
    y_true = np.vstack(targets_list)
    y_prob = np.vstack(probabilities)
    if y_true.shape != y_prob.shape or not np.isfinite(y_prob).all():
        raise ValueError("Invalid prediction arrays")
    if np.any((y_prob < 0) | (y_prob > 1)):
        raise ValueError("Predicted probabilities must be in [0, 1]")
    return y_true, y_prob


def _make_pos_weight(y_train: np.ndarray, labels: list[str]) -> torch.Tensor:
    positives = y_train.sum(axis=0).astype(np.float64)
    negatives = len(y_train) - positives
    weights = np.ones(len(labels), dtype=np.float32)
    for j, label in enumerate(labels):
        if positives[j] == 0:
            warnings.warn(
                f"Label {label} has no positive examples in training; CNN cannot learn this label.",
                RuntimeWarning,
            )
            weights[j] = 1.0
        else:
            raw = negatives[j] / positives[j]
            weights[j] = float(np.clip(raw, POS_WEIGHT_MIN, POS_WEIGHT_MAX))
    return torch.tensor(weights, dtype=torch.float32)


def validate_inputs(y_true, y_score):
    """
    Validate ground-truth labels and predicted probabilities
    before saving evaluation results.
    """
    y_true = np.asarray(y_true, dtype=np.float32)
    y_score = np.asarray(y_score, dtype=np.float32)

    if y_true.ndim != 2 or y_score.ndim != 2:
        raise ValueError(
            "y_true and y_score must be 2D arrays."
        )

    if y_true.shape != y_score.shape:
        raise ValueError(
            f"Shape mismatch: y_true={y_true.shape}, "
            f"y_score={y_score.shape}"
        )

    if y_true.shape[0] == 0 or y_true.shape[1] == 0:
        raise ValueError("Evaluation arrays must not be empty.")

    if not np.isfinite(y_true).all():
        raise ValueError("y_true contains NaN or Inf.")

    if not np.isfinite(y_score).all():
        raise ValueError("y_score contains NaN or Inf.")

    if not np.isin(y_true, [0.0, 1.0]).all():
        raise ValueError("y_true must contain only 0 and 1.")

    if np.any(y_score < 0.0) or np.any(y_score > 1.0):
        raise ValueError(
            "Predicted probabilities must be between 0 and 1."
        )

    return y_true, y_score

def _save_common(folder, per, summary, y_test, p_test, metadata):
    """Validate and save common experiment evaluation artifacts."""

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    # 1. Validate prediction arrays
    y_test, p_test = validate_inputs(y_test, p_test)

    # 2. Validate per-label metrics
    if not isinstance(per, pd.DataFrame) or per.empty:
        raise ValueError("Per-label metrics must be a non-empty DataFrame.")

    if "label" not in per.columns:
        raise ValueError("Per-label metrics thiếu cột label.")

    if len(per) != y_test.shape[1]:
        raise ValueError("Số nhãn trong metrics không khớp số cột predictions.")

    if per["label"].isna().any() or per["label"].duplicated().any():
        raise ValueError("Danh sách nhãn trong metrics không hợp lệ.")

    # 3. Validate metadata
    if not isinstance(summary, dict):
        raise ValueError("Summary must be a dictionary.")

    if not isinstance(metadata, dict):
        raise ValueError("Metadata must be a dictionary.")

    # 4. Save summary metrics
    (folder / "metrics.json").write_text(
        json.dumps(_json_safe(summary), indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 5. Save per-label metrics
    per.to_csv(folder / "per_label_metrics.csv", index=False)

    # 6. Save test predictions
    np.savez_compressed(
        folder / "test_predictions.npz",
        y_true=y_test,
        probabilities=p_test,
        labels=np.asarray(per["label"].astype(str).tolist(), dtype=str),
    )

    # 7. Save experiment metadata
    (folder / "experiment_metadata.json").write_text(
        json.dumps(_json_safe(metadata), indent=2, ensure_ascii=False), encoding="utf-8"
    )



def train_cnn(
    df, root, labels, fs,
    limit=None, epochs=20, batch=32,
    task_mode=None
):
    """
    Train 1D CNN for multi-label ECG classification.

    Data protocol:
        Train: official PTB-XL folds 1-8
        Validation: official fold 9
        Test: official fold 10

    Normalization statistics are fitted on training data only.
    Thresholds are selected using validation data only.
    Test data is used only for final evaluation.
    """

    # =========================================================
    # 1. VALIDATE INPUTS
    # =========================================================

    labels = _validate_common(df, root, labels, fs)
    task_mode = _validate_task_mode(task_mode)

    if isinstance(fs, bool):
        raise ValueError("fs must be 100 or 500 Hz")

    fs = int(fs)

    if fs not in (100, 500):
        raise ValueError("fs must be 100 or 500 Hz")

    def validate_positive_integer(value, name):
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be a positive integer")

        try:
            converted = int(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(
                f"{name} must be a positive integer"
            ) from None

        if converted < 1:
            raise ValueError(f"{name} must be a positive integer")

        if isinstance(value, (float, np.floating)):
            if not np.isfinite(value) or not float(value).is_integer():
                raise ValueError(
                    f"{name} must be a positive integer"
                )

        if isinstance(value, str):
            if not value.strip() or str(converted) != value.strip():
                raise ValueError(
                    f"{name} must be a positive integer"
                )

        return converted

    epochs = validate_positive_integer(epochs, "epochs")
    batch = validate_positive_integer(batch, "batch")

    # =========================================================
    # 2. REPRODUCIBILITY
    # =========================================================

    set_seed(RANDOM_SEED)

    # =========================================================
    # 3. OFFICIAL PATIENT-LEVEL DATA SPLIT
    # =========================================================

    train, val, test, train_full = _split_data(
        df,
        labels,
        limit
    )

    if train.empty or val.empty or test.empty:
        raise ValueError(
            "Train, validation and test sets must not be empty"
        )

    y_train = _target_matrix(train, labels)
    y_val = _target_matrix(val, labels)
    y_test = _target_matrix(test, labels)

    # =========================================================
    # 4. NORMALIZATION: TRAIN DATA ONLY
    # =========================================================

    st = stats(
        train,
        root,
        fs,
        FILTER_CONFIG
    )

    # =========================================================
    # 5. CREATE DATASETS AND DATALOADERS
    # =========================================================

    train_dataset = DS(
        train,
        root,
        labels,
        fs,
        st,
        FILTER_CONFIG
    )

    val_dataset = DS(
        val,
        root,
        labels,
        fs,
        st,
        FILTER_CONFIG
    )

    test_dataset = DS(
        test,
        root,
        labels,
        fs,
        st,
        FILTER_CONFIG
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch,
        shuffle=False,
        num_workers=0
    )

    # =========================================================
    # 6. INITIALIZE CNN MODEL
    # =========================================================

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = Net(n_labels=len(labels)).to(device)

    pos_weight = _make_pos_weight(
        y_train,
        labels
    ).to(device)

    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
        min_lr=1e-6
    )

    # =========================================================
    # 7. TRAINING CONFIGURATION
    # =========================================================

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0

    wait = 0
    early_stopping_patience = 5

    history = []

    # =========================================================
    # 8. TRAINING LOOP
    # =========================================================

    for epoch in range(epochs):

        # -----------------------------------------------------
        # 8.1 TRAINING
        # -----------------------------------------------------

        model.train()

        train_loss_sum = 0.0
        train_sample_count = 0

        for x, y in train_loader:

            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)

            logits = model(x)

            loss = loss_fn(logits, y)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite training loss at epoch {epoch + 1}"
                )

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            current_batch_size = x.size(0)

            train_loss_sum += (
                loss.item() * current_batch_size
            )

            train_sample_count += current_batch_size

        if train_sample_count == 0:
            raise RuntimeError("Training loader is empty")

        train_loss = (
            train_loss_sum / train_sample_count
        )

        # -----------------------------------------------------
        # 8.2 VALIDATION
        # -----------------------------------------------------

        model.eval()

        val_loss_sum = 0.0
        val_sample_count = 0

        with torch.no_grad():

            for x, y in val_loader:

                x = x.to(device)
                y = y.to(device)

                logits = model(x)

                loss = loss_fn(logits, y)

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite validation loss at epoch {epoch + 1}"
                    )

                current_batch_size = x.size(0)

                val_loss_sum += (
                    loss.item() * current_batch_size
                )

                val_sample_count += current_batch_size

        if val_sample_count == 0:
            raise RuntimeError("Validation loader is empty")

        val_loss = (
            val_loss_sum / val_sample_count
        )

        if not np.isfinite(train_loss) or not np.isfinite(val_loss):
            raise RuntimeError(
                "Training or validation loss became non-finite"
            )

        # -----------------------------------------------------
        # 8.3 LEARNING RATE SCHEDULER
        # -----------------------------------------------------

        scheduler.step(val_loss)

        current_lr = float(
            optimizer.param_groups[0]["lr"]
        )

        # -----------------------------------------------------
        # 8.4 SAVE TRAINING HISTORY
        # -----------------------------------------------------

        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "learning_rate": current_lr
            }
        )

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {train_loss:.6f} "
            f"Val Loss: {val_loss:.6f} "
            f"LR: {current_lr:.8f}"
        )

        # -----------------------------------------------------
        # 8.5 EARLY STOPPING AND BEST CHECKPOINT
        # -----------------------------------------------------

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_epoch = epoch + 1

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

            wait = 0

        else:

            wait += 1

            if wait >= early_stopping_patience:

                print(
                    f"Early stopping at epoch {epoch + 1}"
                )

                break

    # =========================================================
    # 9. RESTORE BEST MODEL
    # =========================================================

    if best_state is None:
        raise RuntimeError(
            "CNN training did not produce a valid checkpoint"
        )

    model.load_state_dict(best_state)
    model.eval()

    print(
        f"Best epoch: {best_epoch}, "
        f"Best validation loss: {best_val_loss:.6f}"
    )

    # =========================================================
    # 10. VALIDATION PREDICTION
    # =========================================================

    y_val_true, p_val = predict_net(
        model,
        val_loader,
        device
    )

    # =========================================================
    # 11. SELECT THRESHOLDS USING VALIDATION ONLY
    # =========================================================

    thresholds = thresholds_from_val(
        y_val_true,
        p_val,
        labels
    )

    thresholds = np.asarray(
        thresholds,
        dtype=np.float32
    )

    if thresholds.shape != (len(labels),):
        raise ValueError(
            "Threshold count does not match the number of labels"
        )

    if not np.isfinite(thresholds).all():
        raise ValueError("Thresholds contain non-finite values")

    if np.any((thresholds < 0) | (thresholds > 1)):
        raise ValueError("Thresholds must be between 0 and 1")

    # =========================================================
    # 12. FINAL TEST PREDICTION
    # =========================================================

    y_test_true, p_test = predict_net(
        model,
        test_loader,
        device
    )

    # =========================================================
    # 13. FINAL TEST EVALUATION
    # =========================================================

    per, summary = evaluate(
        y_test_true,
        p_test,
        thresholds,
        labels
    )

    # =========================================================
    # 14. CREATE EXPERIMENT FOLDER
    # =========================================================

    folder = _new_experiment_folder("cnn1d")

    # =========================================================
    # 15. SAVE MODEL CHECKPOINT
    # =========================================================

    model.cpu()

    torch.save(
        {
            "state_dict": model.state_dict(),
            "labels": labels,
            "fs": fs,
            "mean": st[0],
            "std": st[1],
            "thresholds": thresholds,
            "random_seed": RANDOM_SEED,
            "best_epoch": best_epoch,
            "best_val_loss": float(best_val_loss),
            "filter_config": FILTER_CONFIG,
            "model_type": "cnn1d",
            "task_mode": task_mode,
            "requested_train_limit": limit,
        },
        folder / "model.pt"
    )

    # =========================================================
    # 16. SAVE TRAINING HISTORY
    # =========================================================

    (folder / "training_history.json").write_text(
        json.dumps(
            _json_safe(history),
            indent=2
        ),
        encoding="utf-8"
    )

    # =========================================================
    # 17. SAVE EXPERIMENT METADATA
    # =========================================================

    metadata = {
        "model_type": "cnn1d",
        "task_mode": task_mode,
        "requested_train_limit": limit,
        "labels": labels,
        "sampling_rate_hz": fs,
        "random_seed": RANDOM_SEED,

        "filter_config": FILTER_CONFIG,

        "normalization": (
            "Per-lead mean/std fitted on filtered training records only"
        ),

        "loss_function": "BCEWithLogitsLoss",
        "optimizer": "Adam",
        "initial_learning_rate": 1e-3,

        "scheduler": {
            "type": "ReduceLROnPlateau",
            "mode": "min",
            "factor": 0.5,
            "patience": 2,
            "min_lr": 1e-6
        },

        "early_stopping": {
            "monitor": "validation_loss",
            "patience": early_stopping_patience
        },

        "gradient_clipping_max_norm": 1.0,

        "batch_size": batch,
        "requested_epochs": epochs,
        "completed_epochs": len(history),

        "pos_weight": {
            label: float(pos_weight.detach().cpu().numpy()[j])
            for j, label in enumerate(labels)
        },

        "pos_weight_cap": [
            POS_WEIGHT_MIN,
            POS_WEIGHT_MAX
        ],

        "threshold_selection": "validation_set_only",

        "thresholds": {
            label: float(thresholds[j])
            for j, label in enumerate(labels)
        },

        "best_epoch": best_epoch,
        "best_validation_loss": float(best_val_loss),

        "label_counts_train": _label_counts(
            y_train,
            labels
        ),

        "label_counts_validation": _label_counts(
            y_val,
            labels
        ),

        "label_counts_test": _label_counts(
            y_test,
            labels
        ),

        **_split_summary(
            train,
            val,
            test,
            train_full
        )
    }

    # =========================================================
    # 18. SAVE METRICS AND METADATA
    # =========================================================

    _save_common(
        folder,
        per,
        summary,
        y_test_true,
        p_test,
        metadata
    )

    print("\nCNN TRAINING COMPLETED")
    print("Experiment folder:", folder)
    print("Model type: CNN 1D")
    print("Number of labels:", len(labels))
    print("Sampling rate:", fs, "Hz")
    print("Best epoch:", best_epoch)

    return folder







def _extract_feature_matrix(
    frame,
    root,
    fs,
    filter_config,
    feature_version=FEATURE_VERSION
):
    """Extract and validate ECG feature matrix for V1 or V2."""

    if frame is None or frame.empty:
        raise ValueError("Cannot extract features from an empty partition.")

    if feature_version not in (FEATURE_VERSION_V1, FEATURE_VERSION_V2):
        raise ValueError(f"Unsupported feature version: {feature_version}")

    feature_names = validate_feature_schema(feature_version)
    n_features = len(feature_names)

    feature_mode = (
        "v1" if feature_version == FEATURE_VERSION_V1 else "v2"
    )

    rows = []

    for index, (_, row) in enumerate(frame.iterrows()):

        
        # Load preprocessed ECG from existing disk cache
        x = _load_or_create_cached_ecg(
            row,
            root,
            fs,
            filter_config
        )

        x = np.asarray(x, dtype=np.float32)

        if x.ndim != 2 or x.shape[1] != len(LEAD_NAMES):
            raise ValueError(
                f"Record {index}: invalid cached ECG shape {x.shape}."
            )

        if not np.isfinite(x).all():
            raise ValueError(
                f"Record {index}: cached ECG contains NaN or Inf."
            )


        if not np.isfinite(x).all():
            raise ValueError(
                f"Record {index}: preprocessed ECG contains NaN or Inf."
            )

        feat = np.asarray(
            extract_features(
                x,
                fs,
                feature_version=feature_mode
            ),
            dtype=np.float32
        ).reshape(-1)

        if feat.shape != (n_features,):
            raise ValueError(
                f"Record {index}: expected {n_features} features, "
                f"received {feat.shape}."
            )

        if not np.isfinite(feat).all():
            raise ValueError(
                f"Record {index}: features contain NaN or Inf."
            )

        rows.append(feat)

    feature_matrix = np.stack(rows).astype(
        np.float32,
        copy=False
    )

    expected_shape = (len(frame), n_features)

    if feature_matrix.shape != expected_shape:
        raise ValueError(
            f"Invalid feature matrix shape: expected {expected_shape}, "
            f"received {feature_matrix.shape}."
        )

    if not np.isfinite(feature_matrix).all():
        raise ValueError("Feature matrix contains NaN or Inf.")

    return feature_matrix


def _fit_rf_label(x_train, y_train, seed):
    """Train one binary Random Forest classifier for one ECG label."""

    x_train = np.asarray(x_train, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int32).reshape(-1)

    if x_train.ndim != 2:
        raise ValueError(
            f"x_train must be 2D, received {x_train.shape}."
        )

    if len(x_train) != len(y_train):
        raise ValueError(
            "Number of training samples and labels does not match."
        )

    if len(y_train) == 0:
        raise ValueError("Training data is empty.")

    if not np.isin(y_train, [0, 1]).all():
        raise ValueError("Binary labels must contain only 0 and 1.")

    if not np.isfinite(x_train).all():
        raise ValueError("Training features contain NaN or Inf.")

    unique, counts = np.unique(y_train, return_counts=True)
    class_counts = dict(zip(unique.tolist(), counts.tolist()))

    n_positive = class_counts.get(1, 0)
    n_negative = class_counts.get(0, 0)

    print(
        f"Positive samples: {n_positive}, "
        f"Negative samples: {n_negative}"
    )

    if len(unique) == 1:
        estimator = make_pipeline(
            SimpleImputer(strategy="median"),
            DummyClassifier(
                strategy="constant",
                constant=int(unique[0])
            )
        )

        estimator.fit(x_train, y_train)

        return estimator, "constant_single_class"

    estimator = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            n_jobs=2,
            random_state=seed,
            min_samples_leaf=2
        )
    )

    estimator.fit(x_train, y_train)

    return estimator, "random_forest"




def train_rf(
    df,
    root,
    labels,
    fs,
    limit=None,
    feature_version=FEATURE_VERSION,
    task_mode=None
):
    """
    Train multi-label Random Forest for 12-lead ECG classification.

    Official PTB-XL split:
        Train      : folds 1-8
        Validation : fold 9
        Test       : fold 10

    Only the training partition can be limited.

    Thresholds are optimized on Validation only.
    Test is used only for final evaluation.

    Supported feature versions:
        V1: 111 features
        V2: 99 features
    """

    # ========================================================
    # 1. VALIDATE INPUTS
    # ========================================================

    labels = _validate_common(df, root, labels, fs)
    task_mode = _validate_task_mode(task_mode)

    fs = int(fs)

    if feature_version not in (
        FEATURE_VERSION_V1,
        FEATURE_VERSION_V2
    ):
        raise ValueError(
            f"Unsupported feature version: {feature_version}"
        )

    feature_names = validate_feature_schema(feature_version)
    n_features = len(feature_names)

    if len(feature_names) != len(set(feature_names)):
        raise ValueError("Duplicate feature names detected.")

    set_seed(RANDOM_SEED)

    print("\n" + "=" * 60)
    print("RANDOM FOREST TRAINING")
    print("=" * 60)
    print(f"Sampling frequency : {fs} Hz")
    print(f"Feature version    : {feature_version}")
    print(f"Number of features: {n_features}")
    print(f"Number of labels  : {len(labels)}")
    print(f"Training limit    : {limit}")

    # ========================================================
    # 2. SPLIT DATA
    # ========================================================

    train, val, test, train_full = _split_data(
        df=df,
        labels=labels,
        limit=limit
    )

    if train.empty or val.empty or test.empty:
        raise ValueError(
            "Train, Validation and Test must all be non-empty."
        )

    # Verify patient-level separation again.
    patient_train = set(train["patient_id"].astype(str))
    patient_val = set(val["patient_id"].astype(str))
    patient_test = set(test["patient_id"].astype(str))

    if patient_train & patient_val:
        raise ValueError("Patient leakage detected: Train and Validation.")

    if patient_train & patient_test:
        raise ValueError("Patient leakage detected: Train and Test.")

    if patient_val & patient_test:
        raise ValueError("Patient leakage detected: Validation and Test.")

    print("\nDataset split:")
    print(f"Train      : {len(train)} / {len(train_full)} records")
    print(f"Validation : {len(val)} records")
    print(f"Test       : {len(test)} records")

    # ========================================================
    # 3. BUILD TARGET MATRICES
    # ========================================================

    y_train = _target_matrix(train, labels).astype(np.int32)
    y_val = _target_matrix(val, labels).astype(np.int32)
    y_test = _target_matrix(test, labels).astype(np.int32)

    expected_train_y = (len(train), len(labels))
    expected_val_y = (len(val), len(labels))
    expected_test_y = (len(test), len(labels))

    if y_train.shape != expected_train_y:
        raise ValueError("Invalid training target matrix shape.")

    if y_val.shape != expected_val_y:
        raise ValueError("Invalid validation target matrix shape.")

    if y_test.shape != expected_test_y:
        raise ValueError("Invalid test target matrix shape.")

    # ========================================================
    # 4. EXTRACT FEATURES
    # ========================================================

    print("\nExtracting training features...")

    x_train = _extract_feature_matrix(
        train,
        root,
        fs,
        FILTER_CONFIG,
        feature_version
    )

    print("Extracting validation features...")

    x_val = _extract_feature_matrix(
        val,
        root,
        fs,
        FILTER_CONFIG,
        feature_version
    )

    # Validate feature matrices.
    expected_train_x = (len(train), n_features)
    expected_val_x = (len(val), n_features)

    if x_train.shape != expected_train_x:
        raise ValueError(
            f"Training feature shape mismatch: "
            f"expected {expected_train_x}, got {x_train.shape}."
        )

    if x_val.shape != expected_val_x:
        raise ValueError(
            f"Validation feature shape mismatch: "
            f"expected {expected_val_x}, got {x_val.shape}."
        )

    if not np.isfinite(x_train).all():
        raise ValueError("Training features contain NaN or Inf.")

    if not np.isfinite(x_val).all():
        raise ValueError("Validation features contain NaN or Inf.")

    # ========================================================
    # 5. TRAIN ONE CLASSIFIER PER LABEL
    # ========================================================

    models = []
    model_kinds = []

    print("\nTraining classifiers:")

    for j, label in enumerate(labels):

        y_label = y_train[:, j]

        positive_count = int(np.sum(y_label == 1))
        negative_count = int(np.sum(y_label == 0))

        print(
            f"{label}: "
            f"positive={positive_count}, "
            f"negative={negative_count}"
        )

        estimator, kind = _fit_rf_label(
            x_train=x_train,
            y_train=y_label,
            seed=RANDOM_SEED + j
        )

        models.append(estimator)
        model_kinds.append(kind)

        if kind == "constant_single_class":
            warnings.warn(
                f"Label '{label}' contains only one class in "
                "the training subset. A constant classifier "
                "is used; this label cannot be learned reliably.",
                RuntimeWarning
            )

    if len(models) != len(labels):
        raise RuntimeError(
            "Number of trained classifiers does not match labels."
        )

    # ========================================================
    # 6. PREDICTION PROBABILITY FUNCTION
    # ========================================================

    def predict_probabilities(features):

        features = np.asarray(features, dtype=np.float32)

        if features.ndim != 2:
            raise ValueError(
                "Input features must be a 2D matrix."
            )

        if features.shape[1] != n_features:
            raise ValueError(
                f"Expected {n_features} features, "
                f"received {features.shape[1]}."
            )

        if not np.isfinite(features).all():
            raise ValueError(
                "Input features contain NaN or Inf."
            )

        probability_columns = []

        for label, estimator in zip(labels, models):

            if not hasattr(estimator, "predict_proba"):
                raise ValueError(
                    f"Classifier for '{label}' "
                    "does not support predict_proba."
                )

            # The final Pipeline step is the classifier.
            classifier = estimator[-1]

            if not hasattr(classifier, "classes_"):
                raise ValueError(
                    f"Classifier for '{label}' is not fitted."
                )

            classes = list(classifier.classes_)

            probabilities = np.asarray(
                estimator.predict_proba(features),
                dtype=np.float64
            )

            if probabilities.shape != (len(features), len(classes)):
                raise ValueError(
                    f"Invalid probability shape for label '{label}'."
                )

            if not np.isfinite(probabilities).all():
                raise ValueError(
                    f"Non-finite probabilities for label '{label}'."
                )

            if np.any(probabilities < 0) or np.any(probabilities > 1):
                raise ValueError(
                    f"Probabilities outside [0, 1] for label '{label}'."
                )

            # Extract probability of the positive class.
            if 1 in classes:
                positive_index = classes.index(1)
                positive_probability = probabilities[:, positive_index]
            else:
                # This occurs when the training data contains
                # only negative examples for this label.
                positive_probability = np.zeros(
                    len(features),
                    dtype=np.float64
                )

            probability_columns.append(positive_probability)

        result = np.column_stack(
            probability_columns
        ).astype(np.float32)

        expected_shape = (len(features), len(labels))

        if result.shape != expected_shape:
            raise ValueError(
                f"Probability matrix shape mismatch: "
                f"expected {expected_shape}, got {result.shape}."
            )

        if not np.isfinite(result).all():
            raise ValueError(
                "Probability matrix contains NaN or Inf."
            )

        if np.any((result < 0) | (result > 1)):
            raise ValueError(
                "Predicted probabilities must be in [0, 1]."
            )

        return result

    # ========================================================
    # 7. VALIDATION PREDICTION
    # ========================================================

    print("\nPredicting Validation probabilities...")

    p_val = predict_probabilities(x_val)

    if p_val.shape != y_val.shape:
        raise ValueError(
            "Validation prediction shape does not match targets."
        )

    # ========================================================
    # 8. OPTIMIZE THRESHOLDS ON VALIDATION ONLY
    # ========================================================

    print("\nOptimizing thresholds on Validation set...")

    thresholds = thresholds_from_val(
        y=y_val,
        p=p_val,
        labels=labels,
        min_positive=5,
        min_negative=5
    )

    thresholds = np.asarray(
        thresholds,
        dtype=np.float32
    )

    if thresholds.shape != (len(labels),):
        raise ValueError(
            "Threshold count does not match labels."
        )

    if not np.isfinite(thresholds).all():
        raise ValueError(
            "Thresholds contain NaN or Inf."
        )

    if np.any((thresholds < 0) | (thresholds > 1)):
        raise ValueError(
            "Thresholds must be between 0 and 1."
        )

    print("\nSelected thresholds:")

    for label, threshold in zip(labels, thresholds):
        print(f"{label}: {threshold:.3f}")

    # ========================================================
    # 9. EXTRACT TEST FEATURES
    # ========================================================

    # Thresholds are already fixed before accessing Test labels
    # for evaluation. Test data is never used for optimization.

    print("\nExtracting Test features...")

    x_test = _extract_feature_matrix(
        test,
        root,
        fs,
        FILTER_CONFIG,
        feature_version
    )

    expected_test_x = (len(test), n_features)

    if x_test.shape != expected_test_x:
        raise ValueError(
            f"Test feature shape mismatch: "
            f"expected {expected_test_x}, got {x_test.shape}."
        )

    if not np.isfinite(x_test).all():
        raise ValueError(
            "Test features contain NaN or Inf."
        )

    # ========================================================
    # 10. FINAL TEST PREDICTION
    # ========================================================

    print("\nPredicting Test probabilities...")

    p_test = predict_probabilities(x_test)

    if p_test.shape != y_test.shape:
        raise ValueError(
            "Test prediction shape does not match targets."
        )

    # ========================================================
    # 11. EVALUATE TEST SET
    # ========================================================

    print("\nEvaluating Test set...")

    per, summary = evaluate(
        y=y_test,
        p=p_test,
        ts=thresholds,
        labels=labels
    )

    if len(per) != len(labels):
        raise RuntimeError(
            "Per-label evaluation count does not match labels."
        )

    # ========================================================
    # 12. CALCULATE FEATURE IMPORTANCE
    # ========================================================

    rf_importances = []

    for estimator, kind in zip(models, model_kinds):

        if kind != "random_forest":
            continue

        classifier = estimator[-1]

        if not hasattr(classifier, "feature_importances_"):
            raise ValueError(
                "Random Forest estimator lacks feature_importances_."
            )

        importance = np.asarray(
            classifier.feature_importances_,
            dtype=np.float64
        )

        if importance.shape != (n_features,):
            raise ValueError(
                "Feature importance dimension does not match schema."
            )

        if not np.isfinite(importance).all():
            raise ValueError(
                "Feature importance contains NaN or Inf."
            )

        rf_importances.append(importance)

    # ========================================================
    # 13. CREATE EXPERIMENT DIRECTORY
    # ========================================================

    folder = _new_experiment_folder("random_forest")

    # ========================================================
    # 14. SAVE MODEL ARTIFACT
    # ========================================================

    rf_artifact = {
        "models": models,
        "model_kinds": model_kinds,
        "labels": list(labels),
        "fs": int(fs),
        "thresholds": thresholds,
        "random_seed": RANDOM_SEED,
        "n_features": int(n_features),
        "feature_names": list(feature_names),
        "feature_version": feature_version,
        "lead_names": list(LEAD_NAMES),
        "filter_config": dict(FILTER_CONFIG),
        "model_type": "random_forest",
        "task_mode": task_mode,
        "requested_train_limit": limit,
    }

    model_path = folder / "model.pkl"
    temporary_model_path = folder / "model.tmp.pkl"

    with open(temporary_model_path, "wb") as f:
        pickle.dump(
            rf_artifact,
            f,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    os.replace(temporary_model_path, model_path)

    # ========================================================
    # 15. SAVE FEATURE IMPORTANCE
    # ========================================================

    if rf_importances:

        mean_importance = np.mean(
            np.vstack(rf_importances),
            axis=0
        )

        importance_df = pd.DataFrame({
            "feature": feature_names,
            "importance": mean_importance
        })

        importance_df = importance_df.sort_values(
            "importance",
            ascending=False
        ).reset_index(drop=True)

        importance_df.to_csv(
            folder / "feature_importance.csv",
            index=False
        )

    else:
        warnings.warn(
            "No genuine Random Forest estimator was available "
            "for feature importance calculation.",
            RuntimeWarning
        )

    # ========================================================
    # 16. BUILD EXPERIMENT METADATA
    # ========================================================

    metadata = {
        "model_type": "random_forest",
        "task_mode": task_mode,
        "requested_train_limit": limit,
        "labels": list(labels),

        "sampling_rate_hz": int(fs),

        "random_seed": RANDOM_SEED,

        "filter_config": dict(FILTER_CONFIG),

        "feature_version": feature_version,
        "feature_names": list(feature_names),
        "n_features": int(n_features),

        "model_kind_by_label": {
            label: kind
            for label, kind in zip(labels, model_kinds)
        },

        "thresholds": {
            label: float(threshold)
            for label, threshold in zip(labels, thresholds)
        },

        "threshold_selection": (
            "Per-label F1 optimization on Validation set only"
        ),

        "test_evaluation": (
            "Final evaluation after validation threshold selection"
        ),

        "feature_importance_method": (
            "Mean feature importance across genuine "
            "Random Forest estimators"
        ),

        "label_counts_train": _label_counts(
            y_train,
            labels
        ),

        "label_counts_validation": _label_counts(
            y_val,
            labels
        ),

        "label_counts_test": _label_counts(
            y_test,
            labels
        ),

        **_split_summary(
            train,
            val,
            test,
            train_full
        )
    }

    # ========================================================
    # 17. SAVE EVALUATION RESULTS
    # ========================================================

    _save_common(
        folder=folder,
        per=per,
        summary=summary,
        y_test=y_test,
        p_test=p_test,
        metadata=metadata
    )

    # ========================================================
    # 18. TRAINING SUMMARY
    # ========================================================

    print("\n" + "=" * 60)
    print("RANDOM FOREST TRAINING COMPLETED")
    print("=" * 60)

    print(f"Experiment folder : {folder}")
    print(f"Feature version   : {feature_version}")
    print(f"Number of features: {n_features}")
    print(f"Number of labels  : {len(labels)}")
    print(f"Train records     : {len(train)}")
    print(f"Validation records: {len(val)}")
    print(f"Test records      : {len(test)}")

    print("\nTest metrics:")
    print(f"Macro F1 : {summary['macro_f1']:.4f}")
    print(f"Micro F1 : {summary['micro_f1']:.4f}")
    print(f"Hamming Loss: {summary['hamming_loss']:.4f}")

    return folder


def save_metrics(folder, per, summary, y, p):
    """
    Backward-compatible helper for saving evaluation metrics.
    """

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    y, p = validate_inputs(y, p)

    if not isinstance(per, pd.DataFrame) or per.empty:
        raise ValueError(
            "Per-label metrics must be a non-empty DataFrame."
        )

    if not isinstance(summary, dict):
        raise ValueError(
            "Summary must be a dictionary."
        )

    per.to_csv(
        folder / "per_label_metrics.csv",
        index=False
    )

    (folder / "metrics.json").write_text(
        json.dumps(
            _json_safe(summary),
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    np.savez_compressed(
        folder / "test_predictions.npz",
        y_true=y,
        probabilities=p
    )



def save_metrics(folder, per, summary, y, p):
    """Backward-compatible helper retained for existing app imports."""
    folder = Path(folder)
    (folder / "metrics.json").write_text(
        json.dumps(_json_safe(summary), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    per.to_csv(folder / "per_label_metrics.csv", index=False)
    np.savez_compressed(folder / "test_predictions.npz", y_true=y, probabilities=p)
