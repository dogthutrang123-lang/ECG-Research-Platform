
import pickle
from pathlib import Path

import numpy as np
import torch

from .models import (
    Net,
    preprocess_ecg,
    FEATURE_VERSION_V1,
    FEATURE_VERSION_V2,
    validate_feature_schema,
)
from .features import extract_features


# ============================================================
# 1. LOAD AND VALIDATE MODEL
# ============================================================

def load_model(folder):
    """
    Load and validate a trained CNN1D or Random Forest artifact.
    Supports:
        - CNN1D
        - Random Forest V1: 111 features
        - Random Forest V2: 99 features
    """

    folder = Path(folder)

    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(
            f"Model directory does not exist: {folder}"
        )

    cnn_path = folder / "model.pt"
    rf_path = folder / "model.pkl"

    if cnn_path.exists() and rf_path.exists():
        raise ValueError(
            "Model directory contains both CNN and RF artifacts."
        )

    # --------------------------------------------------------
    # Load CNN
    # --------------------------------------------------------

    if cnn_path.exists():

        try:
            a = torch.load(
                cnn_path,
                map_location="cpu",
                weights_only=False
            )
        except Exception as exc:
            raise ValueError(
                f"Cannot load CNN artifact: {exc}"
            ) from exc

        if not isinstance(a, dict):
            raise ValueError("CNN artifact is invalid.")

        if a.get("model_type") != "cnn1d":
            raise ValueError("Unexpected CNN model_type.")

        required = {
            "state_dict",
            "labels",
            "fs",
            "mean",
            "std",
            "thresholds",
            "filter_config",
        }

        missing = required - set(a.keys())

        if missing:
            raise ValueError(
                f"CNN artifact is missing: {sorted(missing)}"
            )

        labels = a["labels"]

        if not isinstance(labels, (list, tuple)) or not labels:
            raise ValueError("Invalid CNN labels.")

        model = Net(len(labels))

        try:
            model.load_state_dict(
                a["state_dict"],
                strict=True
            )
        except Exception as exc:
            raise ValueError(
                f"CNN state_dict is incompatible: {exc}"
            ) from exc

        model.eval()

        a["model"] = model
        a["kind"] = "cnn"

    # --------------------------------------------------------
    # Load Random Forest
    # --------------------------------------------------------

    elif rf_path.exists():

        try:
            with open(rf_path, "rb") as f:
                a = pickle.load(f)
        except Exception as exc:
            raise ValueError(
                f"Cannot load Random Forest artifact: {exc}"
            ) from exc

        if not isinstance(a, dict):
            raise ValueError("Random Forest artifact is invalid.")

        if a.get("model_type") != "random_forest":
            raise ValueError(
                "Unexpected Random Forest model_type."
            )

        a["kind"] = "rf"

    else:
        raise FileNotFoundError(
            "Cannot find model.pt or model.pkl."
        )

    # ========================================================
    # 2. VALIDATE LABELS
    # ========================================================

    labels = a.get("labels")

    if not isinstance(labels, (list, tuple)) or len(labels) == 0:
        raise ValueError("Model labels are invalid.")

    if any(
        not isinstance(label, str) or not label.strip()
        for label in labels
    ):
        raise ValueError("Model labels contain invalid values.")

    if len(set(labels)) != len(labels):
        raise ValueError("Model labels contain duplicates.")

    a["labels"] = list(labels)

    # ========================================================
    # 3. VALIDATE SAMPLING FREQUENCY
    # ========================================================

    try:
        fs_value = float(a.get("fs"))
    except (TypeError, ValueError):
        raise ValueError(
            "Invalid model sampling frequency."
        ) from None

    if (
        not np.isfinite(fs_value)
        or fs_value not in (100.0, 500.0)
    ):
        raise ValueError(
            "Model sampling frequency must be 100 or 500 Hz."
        )

    a["fs"] = int(fs_value)

    # ========================================================
    # 4. VALIDATE THRESHOLDS
    # ========================================================

    try:
        thresholds = np.asarray(
            a.get("thresholds"),
            dtype=np.float32
        )
    except (TypeError, ValueError):
        raise ValueError(
            "Invalid model thresholds."
        ) from None

    if thresholds.shape != (len(labels),):
        raise ValueError(
            "Threshold count does not match model labels."
        )

    if not np.isfinite(thresholds).all():
        raise ValueError(
            "Thresholds contain NaN or Inf."
        )

    if np.any((thresholds < 0) | (thresholds > 1)):
        raise ValueError(
            "Thresholds must be in [0, 1]."
        )

    a["thresholds"] = thresholds

    # ========================================================
    # 5. VALIDATE FILTER CONFIGURATION
    # ========================================================

    filter_config = a.get("filter_config")

    if not isinstance(filter_config, dict):
        raise ValueError(
            "Model artifact is missing a valid filter_config."
        )

    # Backward compatibility
    if "zero_phase" not in filter_config:
        filter_config["zero_phase"] = True

    required_filter_keys = {
        "enabled",
        "low_hz",
        "high_hz",
        "notch_hz_by_fs",
        "zero_phase",
    }

    missing_filter = required_filter_keys - set(filter_config)

    if missing_filter:
        raise ValueError(
            f"Filter configuration is missing: "
            f"{sorted(missing_filter)}"
        )

    if not isinstance(filter_config["enabled"], bool):
        raise ValueError("Invalid filter enabled setting.")

    if not isinstance(filter_config["zero_phase"], bool):
        raise ValueError("Invalid zero_phase setting.")

    if not isinstance(filter_config["notch_hz_by_fs"], dict):
        raise ValueError("Invalid notch filter configuration.")

    # ========================================================
    # 6. VALIDATE CNN COMPONENTS
    # ========================================================

    if a["kind"] == "cnn":

        mean = np.asarray(a["mean"], dtype=np.float32)
        std = np.asarray(a["std"], dtype=np.float32)

        if mean.shape != (12,) or std.shape != (12,):
            raise ValueError(
                "CNN mean and std must each contain 12 values."
            )

        if (
            not np.isfinite(mean).all()
            or not np.isfinite(std).all()
        ):
            raise ValueError(
                "CNN normalization statistics contain NaN or Inf."
            )

        if np.any(std <= 0):
            raise ValueError(
                "CNN standard deviation must be positive."
            )

        a["mean"] = mean
        a["std"] = std

    # ========================================================
    # 7. VALIDATE RANDOM FOREST COMPONENTS
    # ========================================================

    elif a["kind"] == "rf":

        required_rf = {
            "models",
            "model_kinds",
            "n_features",
            "feature_version",
            "feature_names",
            "lead_names",
        }

        missing = required_rf - set(a.keys())

        if missing:
            raise ValueError(
                f"Random Forest artifact is missing: {sorted(missing)}"
            )

        feature_version = a["feature_version"]

        if feature_version not in (
            FEATURE_VERSION_V1,
            FEATURE_VERSION_V2,
        ):
            raise ValueError(
                f"Unsupported Random Forest feature version: "
                f"{feature_version}"
            )

        expected_feature_names = validate_feature_schema(
            feature_version
        )

        expected_features = len(expected_feature_names)

        if int(a["n_features"]) != expected_features:
            raise ValueError(
                f"Feature count mismatch: expected "
                f"{expected_features}, received {a['n_features']}."
            )

        if list(a["feature_names"]) != expected_feature_names:
            raise ValueError(
                "Random Forest feature names do not match "
                "the selected feature schema."
            )

        if len(a["models"]) != len(labels):
            raise ValueError(
                "Number of RF models does not match labels."
            )

        if len(a["model_kinds"]) != len(labels):
            raise ValueError(
                "Number of model_kinds does not match labels."
            )

        if len(a["lead_names"]) != 12:
            raise ValueError(
                "RF artifact must contain 12 lead names."
            )

        for estimator, kind in zip(
            a["models"],
            a["model_kinds"]
        ):

            if kind not in (
                "random_forest",
                "constant_single_class",
            ):
                raise ValueError(
                    f"Unsupported RF estimator kind: {kind}"
                )

            if not hasattr(estimator, "predict_proba"):
                raise ValueError(
                    "RF estimator does not support predict_proba."
                )

            if not hasattr(estimator[-1], "classes_"):
                raise ValueError(
                    "RF estimator is not fitted."
                )

            if kind == "random_forest" and not hasattr(
                estimator[-1],
                "feature_importances_"
            ):
                raise ValueError(
                    "Random Forest estimator lacks feature importances."
                )

    return a


# ============================================================
# 2. PREDICT ECG
# ============================================================

def predict(x, fs, a):
    """
    Predict multi-label ECG abnormalities using CNN1D or RF.

    Input:
        x: ECG signal, shape (n_samples, 12)
        fs: Sampling frequency (100 or 500 Hz)
        a: Loaded model artifact

    Output:
        List of dictionaries containing:
            Label
            Probability
            Threshold
            Predicted
    """

    # ========================================================
    # 1. VALIDATE MODEL ARTIFACT
    # ========================================================

    if not isinstance(a, dict):
        raise ValueError(
            "Model artifact must be a dictionary."
        )

    required_keys = {
        "kind",
        "fs",
        "labels",
        "thresholds",
        "filter_config",
    }

    missing = required_keys - set(a.keys())

    if missing:
        raise ValueError(
            f"Model artifact is missing keys: {sorted(missing)}"
        )

    if a["kind"] not in ("cnn", "rf"):
        raise ValueError(
            f"Unsupported model type: {a['kind']}"
        )

    labels = a["labels"]

    if (
        not isinstance(labels, (list, tuple))
        or len(labels) == 0
        or any(
            not isinstance(label, str) or not label.strip()
            for label in labels
        )
    ):
        raise ValueError("Model labels are invalid.")

    if len(labels) != len(set(labels)):
        raise ValueError(
            "Model contains duplicate labels."
        )

    # Validate model sampling frequency
    try:
        model_fs_value = float(a["fs"])
    except (TypeError, ValueError):
        raise ValueError(
            "Invalid sampling frequency in model artifact."
        ) from None

    if (
        not np.isfinite(model_fs_value)
        or model_fs_value not in (100.0, 500.0)
    ):
        raise ValueError(
            "Model sampling frequency must be 100 or 500 Hz."
        )

    model_fs = int(model_fs_value)

    # ========================================================
    # 2. VALIDATE ECG INPUT
    # ========================================================

    try:
        x = np.asarray(x, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "ECG input must contain numeric values."
        ) from exc

    if x.ndim != 2 or x.shape[1] != 12:
        raise ValueError(
            f"ECG must have shape (samples, 12), received {x.shape}."
        )

    if x.shape[0] < 20:
        raise ValueError(
            "ECG signal is too short."
        )

    if not np.isfinite(x).all():
        raise ValueError(
            "ECG contains NaN or Inf."
        )

    original_shape = x.shape

    # Validate input sampling frequency
    try:
        fs_value = float(fs)
    except (TypeError, ValueError):
        raise ValueError(
            "Invalid input sampling frequency."
        ) from None

    if (
        not np.isfinite(fs_value)
        or fs_value not in (100.0, 500.0)
    ):
        raise ValueError(
            "Input sampling frequency must be exactly 100 or 500 Hz."
        )

    input_fs = int(fs_value)

    if input_fs != model_fs:
        raise ValueError(
            f"Model requires {model_fs} Hz, "
            f"but input ECG uses {input_fs} Hz."
        )

    # ========================================================
    # 3. PREPROCESSING
    # ========================================================

    filter_config = a["filter_config"]

    x = preprocess_ecg(
        x,
        input_fs,
        filter_config
    )

    x = np.asarray(x, dtype=np.float32)

    if x.shape != original_shape:
        raise ValueError(
            f"Preprocessing changed ECG shape: "
            f"{original_shape} -> {x.shape}."
        )

    if not np.isfinite(x).all():
        raise ValueError(
            "ECG contains NaN or Inf after preprocessing."
        )

    # ========================================================
    # 4. CNN 1D PREDICTION
    # ========================================================

    if a["kind"] == "cnn":

        required_cnn = {
            "mean",
            "std",
            "model",
        }

        missing = required_cnn - set(a.keys())

        if missing:
            raise ValueError(
                f"CNN artifact is missing: {sorted(missing)}"
            )

        mean = np.asarray(a["mean"], dtype=np.float32)
        std = np.asarray(a["std"], dtype=np.float32)

        if mean.shape != (12,) or std.shape != (12,):
            raise ValueError(
                "CNN normalization statistics must contain 12 values."
            )

        if (
            not np.isfinite(mean).all()
            or not np.isfinite(std).all()
            or np.any(std <= 0)
        ):
            raise ValueError(
                "Invalid CNN normalization statistics."
            )

        # Normalize using training-set statistics
        z = (x - mean) / std

        # CNN input shape: (batch, channels, samples)
        z = np.ascontiguousarray(
            z.T[None, :, :],
            dtype=np.float32
        )

        model = a["model"]
        model.eval()

        device = next(model.parameters()).device

        with torch.no_grad():
            logits = model(
                torch.from_numpy(z).to(device)
            )

            probabilities = torch.sigmoid(logits)
            p = probabilities.detach().cpu().numpy()[0]

        p = np.asarray(p, dtype=np.float32)

    # ========================================================
    # 5. RANDOM FOREST PREDICTION
    # ========================================================

    elif a["kind"] == "rf":

        required_rf = {
            "models",
            "n_features",
            "feature_version",
            "feature_names",
        }

        missing = required_rf - set(a.keys())

        if missing:
            raise ValueError(
                f"Random Forest artifact is missing: {sorted(missing)}"
            )

        feature_version = a["feature_version"]

        # Map artifact version to extract_features version
        if feature_version == FEATURE_VERSION_V1:
            extraction_version = "v1"

        elif feature_version == FEATURE_VERSION_V2:
            extraction_version = "v2"

        else:
            raise ValueError(
                f"Unsupported feature version: {feature_version}"
            )

        # Validate feature schema
        expected_feature_names = validate_feature_schema(
            feature_version
        )

        expected_features = len(expected_feature_names)

        if int(a["n_features"]) != expected_features:
            raise ValueError(
                f"Model expects {a['n_features']} features, "
                f"but schema provides {expected_features}."
            )

        if list(a["feature_names"]) != expected_feature_names:
            raise ValueError(
                "Model feature names do not match feature schema."
            )

        # Extract features using the same version as training
        z = np.asarray(
            extract_features(
                x,
                input_fs,
                feature_version=extraction_version
            ),
            dtype=np.float32
        ).reshape(1, -1)

        if z.shape != (1, expected_features):
            raise ValueError(
                f"Expected {expected_features} features, "
                f"received {z.shape[1]}."
            )

        if not np.isfinite(z).all():
            raise ValueError(
                "Extracted ECG features contain NaN or Inf."
            )

        models = a["models"]

        if len(models) != len(labels):
            raise ValueError(
                "Number of Random Forest models does not match labels."
            )

        probabilities = []

        for estimator in models:

            if not hasattr(estimator, "predict_proba"):
                raise ValueError(
                    "Random Forest estimator does not support predict_proba."
                )

            classifier = estimator[-1]

            if not hasattr(classifier, "classes_"):
                raise ValueError(
                    "Classifier is missing fitted classes."
                )

            classes = list(classifier.classes_)

            q = np.asarray(
                estimator.predict_proba(z),
                dtype=np.float64
            )

            if q.shape != (1, len(classes)):
                raise ValueError(
                    "Invalid probability shape from Random Forest."
                )

            if not np.isfinite(q).all():
                raise ValueError(
                    "Random Forest produced NaN or Inf probabilities."
                )

            if 1 in classes:
                positive_prob = float(
                    q[0, classes.index(1)]
                )
            else:
                positive_prob = 0.0

            probabilities.append(positive_prob)

        p = np.asarray(
            probabilities,
            dtype=np.float32
        )

    # ========================================================
    # 6. VALIDATE PREDICTION PROBABILITIES
    # ========================================================

    p = np.asarray(p, dtype=np.float32)

    if p.shape != (len(labels),):
        raise ValueError(
            f"Prediction shape mismatch: "
            f"expected {(len(labels),)}, "
            f"received {p.shape}."
        )

    if not np.isfinite(p).all():
        raise ValueError(
            "Predicted probabilities contain NaN or Inf."
        )

    if np.any((p < 0) | (p > 1)):
        raise ValueError(
            "Predicted probabilities must be in [0, 1]."
        )

    # ========================================================
    # 7. VALIDATE CLASSIFICATION THRESHOLDS
    # ========================================================

    thresholds = np.asarray(
        a["thresholds"],
        dtype=np.float32
    )

    if thresholds.shape != (len(labels),):
        raise ValueError(
            "Threshold count does not match the number of labels."
        )

    if not np.isfinite(thresholds).all():
        raise ValueError(
            "Thresholds contain NaN or Inf."
        )

    if np.any((thresholds < 0) | (thresholds > 1)):
        raise ValueError(
            "Thresholds must be in [0, 1]."
        )

    # ========================================================
    # 8. MULTI-LABEL CLASSIFICATION
    # ========================================================

    results = []

    for label, probability, threshold in zip(
        labels,
        p,
        thresholds
    ):

        predicted = bool(probability >= threshold)

        results.append({
            "Label": label,
            "Probability": float(probability),
            "Threshold": float(threshold),
            "Predicted": predicted,
        })

    return results
