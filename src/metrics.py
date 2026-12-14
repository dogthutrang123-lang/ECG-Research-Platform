
import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
    hamming_loss,
    confusion_matrix,
)


# ============================================================
# 1. INPUT VALIDATION
# ============================================================


def validate_inputs(y_true, y_prob, labels=None):
    """Validate multi-label ground truth and predicted probabilities."""

    # 1. Convert inputs to numeric arrays
    try:
        y_true = np.asarray(y_true, dtype=np.float64)
        y_prob = np.asarray(y_prob, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "y_true and y_prob must contain numeric values."
        ) from exc

    # 2. Validate dimensions
    if y_true.ndim != 2 or y_prob.ndim != 2:
        raise ValueError("Inputs must be 2D arrays.")

    if y_true.shape != y_prob.shape:
        raise ValueError(
            f"Shape mismatch: {y_true.shape} != {y_prob.shape}"
        )

    if y_true.shape[0] == 0 or y_true.shape[1] == 0:
        raise ValueError("Input arrays must not be empty.")

    # 3. Validate labels
    if labels is not None:
        if not isinstance(labels, (list, tuple)) or not labels:
            raise ValueError("Labels must be a non-empty list or tuple.")

        if any(
            not isinstance(label, str) or not label.strip()
            for label in labels
        ):
            raise ValueError("Labels must contain valid non-empty strings.")

        if len(labels) != y_true.shape[1]:
            raise ValueError("Number of labels does not match columns.")

        if len(set(labels)) != len(labels):
            raise ValueError("Labels must be unique.")

    # 4. Validate finite values
    if not np.isfinite(y_true).all():
        raise ValueError("y_true contains NaN or Inf.")

    if not np.isfinite(y_prob).all():
        raise ValueError("y_prob contains NaN or Inf.")

    # 5. Validate binary ground truth
    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("y_true must contain only 0 and 1.")

    # 6. Validate predicted probabilities
    if np.any((y_prob < 0) | (y_prob > 1)):
        raise ValueError("y_prob must be between 0 and 1.")

    return y_true.astype(np.int32), y_prob.astype(np.float64)



# ============================================================
# 2. THRESHOLD OPTIMIZATION
# ============================================================

def thresholds_from_val(
    y,
    p,
    labels=None,
    min_positive=5,
    min_negative=5,
):

    y, p = validate_inputs(y, p, labels)

    if min_positive < 1 or min_negative < 1:
        raise ValueError("Minimum support must be positive.")

    thresholds = []

    for i in range(y.shape[1]):

        positive_count = int(y[:, i].sum())
        negative_count = int(len(y) - positive_count)

        # Avoid unstable optimization for rare labels.
        if (
            positive_count < min_positive
            or negative_count < min_negative
        ):
            thresholds.append(0.5)
            continue

        best_threshold = 0.5
        best_f1 = -1.0

        for threshold in np.arange(0.10, 0.91, 0.05):

            pred = (p[:, i] >= threshold).astype(int)

            tp = np.sum((pred == 1) & (y[:, i] == 1))
            fp = np.sum((pred == 1) & (y[:, i] == 0))
            fn = np.sum((pred == 0) & (y[:, i] == 1))

            denominator = 2 * tp + fp + fn
            f1 = 2 * tp / denominator if denominator > 0 else 0.0

            if f1 > best_f1:
                best_f1 = f1
                best_threshold = float(threshold)

        thresholds.append(best_threshold)

    return thresholds


# ============================================================
# 3. PER-LABEL EVALUATION
# ============================================================

def evaluate(y, p, ts, labels):

    y, p = validate_inputs(y, p, labels)

    ts = np.asarray(ts, dtype=float)

    if ts.shape != (y.shape[1],):
        raise ValueError("Threshold count does not match labels.")

    if not np.isfinite(ts).all():
        raise ValueError("Thresholds contain NaN or Inf.")

    if np.any((ts < 0) | (ts > 1)):
        raise ValueError("Thresholds must be between 0 and 1.")

    pred = (p >= ts[None, :]).astype(int)

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y,
            pred,
            average=None,
            zero_division=0,
        )
    )

    rows = []

    for i, label in enumerate(labels):

        tn, fp, fn, tp = confusion_matrix(
            y[:, i],
            pred[:, i],
            labels=[0, 1],
        ).ravel()

        positive_count = int(y[:, i].sum())
        negative_count = int(len(y) - positive_count)

        auc = (
            float(roc_auc_score(y[:, i], p[:, i]))
            if positive_count > 0 and negative_count > 0
            else np.nan
        )

        ap = (
            float(average_precision_score(y[:, i], p[:, i]))
            if positive_count > 0 and negative_count > 0
            else np.nan
        )

        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        rows.append({
            "label": label,
            "n_positive": positive_count,
            "n_negative": negative_count,
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "specificity": float(specificity),
            "auroc": auc,
            "auprc": ap,
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
            "threshold": float(ts[i]),
        })

    results_df = pd.DataFrame(rows)


    # ========================================================
    # 4. OVERALL CLASSIFICATION METRICS
    # ========================================================

    macro = precision_recall_fscore_support(
        y, pred, average="macro", zero_division=0
    )

    micro = precision_recall_fscore_support(
        y, pred, average="micro", zero_division=0
    )

    weighted = precision_recall_fscore_support(
        y, pred, average="weighted", zero_division=0
    )


    # ========================================================
    # 5. OVERALL RANKING METRICS
    # ========================================================

    valid_auroc = results_df["auroc"].dropna()
    valid_auprc = results_df["auprc"].dropna()

    macro_auroc = (
        float(valid_auroc.mean())
        if len(valid_auroc) > 0
        else None
    )

    macro_auprc = (
        float(valid_auprc.mean())
        if len(valid_auprc) > 0
        else None
    )

    summary = {

        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),

        "micro_precision": float(micro[0]),
        "micro_recall": float(micro[1]),
        "micro_f1": float(micro[2]),

        "weighted_precision": float(weighted[0]),
        "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),

        "macro_auroc": macro_auroc,
        "macro_auroc_valid_labels": int(len(valid_auroc)),

        "macro_auprc": macro_auprc,
        "macro_auprc_valid_labels": int(len(valid_auprc)),

        "hamming_loss": float(hamming_loss(y, pred)),
    }

    return results_df, summary


