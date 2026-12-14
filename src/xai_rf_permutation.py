
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import f1_score

from src.data import (
    load_metadata,
    build_table,
    targets,
)

from src.models import (
    _split_data,
    _extract_feature_matrix,
)

from src.predict import load_model


# ============================================================
# 1. LABEL CONFIGURATION
# ============================================================

DIAGNOSTIC_LABELS = [
    "NORM", "MI", "STTC", "CD", "HYP"
]

RHYTHM_LABELS = [
    "SR", "AFIB", "STACH", "SARRH", "SBRAD", "PACE",
    "SVARR", "BIGU", "AFLT", "SVTAC", "PSVT", "TRIGU"
]


def _detect_task(labels):
    """Detect Diagnostic or Rhythm task."""

    labels = list(labels)

    if labels == DIAGNOSTIC_LABELS:
        return "diagnostic"

    if labels == RHYTHM_LABELS:
        return "rhythm"

    raise ValueError(
        f"Unsupported model labels: {labels}"
    )


# ============================================================
# 2. RF PREDICTION
# ============================================================

def _predict_rf_probabilities(X, artifact):
    """
    Reproduce RF probability calculation used by prediction pipeline.
    """

    probabilities = []

    for estimator in artifact["models"]:

        classifier = estimator[-1]
        classes = list(classifier.classes_)

        q = np.asarray(
            estimator.predict_proba(X),
            dtype=np.float64
        )

        if 1 in classes:
            positive = q[:, classes.index(1)]
        else:
            positive = np.zeros(
                len(X),
                dtype=np.float64
            )

        probabilities.append(positive)

    return np.column_stack(
        probabilities
    ).astype(np.float32)


# ============================================================
# 3. EVALUATION METRICS
# ============================================================

def _macro_f1(y_true, probabilities, thresholds):

    predictions = (
        probabilities >= thresholds.reshape(1, -1)
    ).astype(np.int32)

    return float(
        f1_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0
        )
    )


def _per_label_f1(y_true, probabilities, thresholds):

    predictions = (
        probabilities >= thresholds.reshape(1, -1)
    ).astype(np.int32)

    return f1_score(
        y_true,
        predictions,
        average=None,
        zero_division=0
    )


# ============================================================
# 4. RECONSTRUCT TEST DATA
# ============================================================

def build_rf_test_matrix(model_folder, data_root):

    """
    Reconstruct the official Test dataset.

    Supports:
        Diagnostic: 5 labels
        Rhythm: 12 labels

    Uses the same RF feature extraction pipeline as training.
    """

    artifact = load_model(model_folder)

    # 4.1 Check model type
    if artifact.get("kind") != "rf":
        raise ValueError(
            "Selected model is not Random Forest."
        )

    # 4.2 Detect task
    labels = list(artifact["labels"])

    task_mode = _detect_task(labels)

    print("\nTask mode:", task_mode)
    print("Number of labels:", len(labels))
    print("Labels:", labels)

    # 4.3 Check feature version
    feature_version = artifact["feature_version"]

    supported_versions = {
        "v1",
        "ecg_12lead_9features_plus_rhythm_v3"
    }

    if feature_version not in supported_versions:
        raise ValueError(
            f"Unsupported RF feature version: {feature_version}"
        )

    fs = int(artifact["fs"])
    filter_config = artifact["filter_config"]
    expected_features = int(artifact["n_features"])

    if expected_features != 111:
        raise ValueError(
            f"Expected 111 V1 features, received {expected_features}."
        )

    # 4.4 Load metadata
    db, scp = load_metadata(str(data_root))

    # 4.5 Build table according to task
    table = build_table(
        db,
        scp,
        mode=task_mode,
        labels=labels
    )

    if len(table) == 0:
        raise ValueError(
            f"No records found for task: {task_mode}"
        )

    # 4.6 Official split
    _, _, test_df, _ = _split_data(
        table,
        labels,
        limit=0
    )

    test_df = test_df.reset_index(drop=True)

    if len(test_df) == 0:
        raise ValueError("Test dataset is empty.")

    # 4.7 Ground-truth labels
    y_test = targets(
        test_df,
        labels
    )

    # 4.8 Extract features using the training pipeline
    print("\nExtracting Test features...")

    X_test = _extract_feature_matrix(
        test_df,
        data_root,
        fs,
        filter_config,
        feature_version
    )

    X_test = np.asarray(
        X_test,
        dtype=np.float32
    )

    # 4.9 Validate dimensions
    if X_test.shape != (
        len(test_df),
        expected_features
    ):
        raise ValueError(
            f"Invalid X_test shape: {X_test.shape}"
        )

    if y_test.shape != (
        len(test_df),
        len(labels)
    ):
        raise ValueError(
            f"Invalid y_test shape: {y_test.shape}"
        )

    if not np.isfinite(X_test).all():
        raise ValueError(
            "X_test contains NaN or infinite values."
        )

    if not np.isfinite(y_test).all():
        raise ValueError(
            "y_test contains NaN or infinite values."
        )

    feature_names = list(
        artifact["feature_names"]
    )

    if len(feature_names) != expected_features:
        raise ValueError(
            "Feature names do not match model feature count."
        )

    print("\nReconstructed data:")
    print("X_test:", X_test.shape)
    print("y_test:", y_test.shape)
    print("Test records:", len(test_df))
    print("Features:", len(feature_names))

    return X_test, y_test, artifact, test_df


# ============================================================
# 5. ANALYZE PERMUTATION IMPORTANCE
# ============================================================

def analyze_permutation_importance(
    model_folder,
    data_root=None,
    repeats=5,
    random_state=42
):

    """
    Calculate RF Permutation Importance.

    Metrics:
        - Overall Macro F1 decrease
        - Per-label F1 decrease

    Outputs:
        - rf_permutation_importance.csv
        - rf_permutation_per_label.csv
        - rf_permutation_top20.png
    """

    # --------------------------------------------------------
    # 5.1 Resolve paths
    # --------------------------------------------------------

    project_root = Path(__file__).resolve().parents[1]

    if data_root is None:
        data_root = project_root / "data"
    else:
        data_root = Path(data_root)

        if not data_root.is_absolute():
            data_root = project_root / data_root

    model_folder = Path(model_folder)

    if not model_folder.is_absolute():
        model_folder = project_root / model_folder

    if not model_folder.exists():
        raise FileNotFoundError(
            f"Model folder does not exist: {model_folder}"
        )

    if repeats < 2:
        raise ValueError(
            "repeats must be at least 2."
        )

    print(
        "\n========== RF PERMUTATION IMPORTANCE =========="
    )

    print("Model:", model_folder)
    print("Data:", data_root)

    # --------------------------------------------------------
    # 5.2 Reconstruct Test data
    # --------------------------------------------------------

    X_test, y_test, artifact, test_df = (
        build_rf_test_matrix(
            model_folder,
            data_root
        )
    )

    labels = list(artifact["labels"])
    task_mode = _detect_task(labels)

    thresholds = np.asarray(
        artifact["thresholds"],
        dtype=np.float32
    )

    feature_names = list(
        artifact["feature_names"]
    )

    if thresholds.shape != (len(labels),):
        raise ValueError(
            "Threshold count does not match label count."
        )

    # --------------------------------------------------------
    # 5.3 Load saved predictions
    # --------------------------------------------------------

    prediction_path = (
        model_folder / "test_predictions.npz"
    )

    if not prediction_path.exists():
        raise FileNotFoundError(
            f"Missing saved predictions: {prediction_path}"
        )

    with np.load(
        prediction_path,
        allow_pickle=False
    ) as saved:

        required_keys = {
            "y_true",
            "probabilities",
            "labels"
        }

        if not required_keys.issubset(saved.files):
            raise ValueError(
                "test_predictions.npz is missing required arrays."
            )

        saved_y = np.asarray(
            saved["y_true"]
        )

        saved_probabilities = np.asarray(
            saved["probabilities"],
            dtype=np.float32
        )

        saved_labels = (
            saved["labels"].astype(str).tolist()
        )

    # --------------------------------------------------------
    # 5.4 Verify labels and ground truth
    # --------------------------------------------------------

    if saved_labels != labels:
        raise ValueError(
            "Saved labels do not match model labels."
        )

    if not np.array_equal(y_test, saved_y):
        raise ValueError(
            "Reconstructed y_test does not match saved y_true. "
            "Permutation Importance stopped."
        )

    # --------------------------------------------------------
    # 5.5 Verify reconstructed probabilities
    # --------------------------------------------------------

    print("\nVerifying reconstructed predictions...")

    baseline_probabilities = (
        _predict_rf_probabilities(
            X_test,
            artifact
        )
    )

    if (
        baseline_probabilities.shape
        != saved_probabilities.shape
    ):
        raise ValueError(
            "Reconstructed probability shape differs "
            "from saved predictions."
        )

    max_probability_error = float(
        np.max(
            np.abs(
                baseline_probabilities
                - saved_probabilities
            )
        )
    )

    print(
        "Maximum probability difference:",
        max_probability_error
    )

    if not np.allclose(
        baseline_probabilities,
        saved_probabilities,
        rtol=1e-5,
        atol=1e-6
    ):
        raise ValueError(
            "Reconstructed probabilities do not match "
            "saved predictions. Permutation Importance stopped."
        )

    print("Prediction verification: PASSED")

    # --------------------------------------------------------
    # 5.6 Baseline performance
    # --------------------------------------------------------

    baseline_macro = _macro_f1(
        y_test,
        baseline_probabilities,
        thresholds
    )

    baseline_per_label = _per_label_f1(
        y_test,
        baseline_probabilities,
        thresholds
    )

    print("\nBaseline Macro F1:", baseline_macro)

    print("\nBaseline F1 by label:")

    for label, score in zip(
        labels,
        baseline_per_label
    ):
        print(f"{label}: {score:.6f}")

    # --------------------------------------------------------
    # 5.7 Permutation Importance
    # --------------------------------------------------------

    print("\nCalculating Permutation Importance...")

    rng = np.random.default_rng(random_state)

    importance_results = []

    n_features = X_test.shape[1]

    for feature_index, feature_name in enumerate(feature_names):

        macro_drops = []
        label_drops = []

        for repeat in range(repeats):

            X_permuted = X_test.copy()

            permutation = rng.permutation(
                len(X_test)
            )

            X_permuted[:, feature_index] = (
                X_test[permutation, feature_index]
            )

            permuted_probabilities = (
                _predict_rf_probabilities(
                    X_permuted,
                    artifact
                )
            )

            permuted_macro = _macro_f1(
                y_test,
                permuted_probabilities,
                thresholds
            )

            permuted_per_label = _per_label_f1(
                y_test,
                permuted_probabilities,
                thresholds
            )

            macro_drops.append(
                baseline_macro - permuted_macro
            )

            label_drops.append(
                baseline_per_label - permuted_per_label
            )

        macro_drops = np.asarray(
            macro_drops,
            dtype=np.float64
        )

        label_drops = np.asarray(
            label_drops,
            dtype=np.float64
        )

        result = {
            "feature": feature_name,
            "importance_mean": float(
                np.mean(macro_drops)
            ),
            "importance_std": float(
                np.std(macro_drops, ddof=1)
            ),
        }

        for label_index, label in enumerate(labels):

            result[f"delta_f1_{label}"] = float(
                np.mean(
                    label_drops[:, label_index]
                )
            )

        importance_results.append(result)

        if (feature_index + 1) % 10 == 0:
            print(
                f"Processed {feature_index + 1}/{n_features} "
                f"features"
            )

    # --------------------------------------------------------
    # 5.8 Create results DataFrame
    # --------------------------------------------------------

    results_df = pd.DataFrame(
        importance_results
    )

    results_df = results_df.sort_values(
        "importance_mean",
        ascending=False
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # 5.9 Output directory
    # --------------------------------------------------------

    output_dir = model_folder / "xai"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 5.10 Save overall CSV
    # --------------------------------------------------------

    csv_path = (
        output_dir / "rf_permutation_importance.csv"
    )

    results_df.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 5.11 Plot Top 20
    # --------------------------------------------------------

    top = results_df.head(20).sort_values(
        "importance_mean",
        ascending=True
    )

    plt.figure(figsize=(11, 8))

    plt.barh(
        top["feature"],
        top["importance_mean"],
        xerr=top["importance_std"]
    )

    plt.axvline(0, linewidth=1)

    plt.xlabel("Decrease in Macro F1")
    plt.ylabel("ECG Feature")

    plt.title(
        f"RF {task_mode.capitalize()} V1 - "
        "Permutation Importance"
    )

    plt.tight_layout()

    chart_path = (
        output_dir / "rf_permutation_top20.png"
    )

    plt.savefig(
        chart_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # 5.12 Save per-label CSV
    # --------------------------------------------------------

    per_label_results = []

    for label in labels:

        column = f"delta_f1_{label}"

        label_df = results_df[
            ["feature", column]
        ].copy()

        label_df = label_df.rename(
            columns={
                column: "importance_mean"
            }
        )

        label_df["label"] = label

        label_df = label_df.sort_values(
            "importance_mean",
            ascending=False
        )

        per_label_results.append(label_df)

    per_label_df = pd.concat(
        per_label_results,
        ignore_index=True
    )

    per_label_path = (
        output_dir / "rf_permutation_per_label.csv"
    )

    per_label_df.to_csv(
        per_label_path,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 5.13 Final summary
    # --------------------------------------------------------

    print("\n========== RESULTS ==========")

    print("Task:", task_mode)
    print("Labels:", len(labels))
    print("Test records:", len(test_df))
    print("Features:", n_features)
    print("Repeats:", repeats)

    print("Baseline Macro F1:", baseline_macro)

    print("\nTop 20 important features:")

    print(
        results_df[
            [
                "feature",
                "importance_mean",
                "importance_std"
            ]
        ].head(20).to_string(index=False)
    )

    print("\nSaved files:")

    print(csv_path)
    print(chart_path)
    print(per_label_path)

    print("\nRF Permutation Importance completed.")

    return results_df
