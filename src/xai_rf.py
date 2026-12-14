from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_feature_importance(model_folder):
    """
    Load and validate global Random Forest feature importance.
    """

    model_folder = Path(model_folder)
    csv_path = model_folder / "feature_importance.csv"

    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Feature importance file not found: {csv_path}"
        )

    df = pd.read_csv(csv_path)

    required_columns = {"feature", "importance"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "CSV must contain feature and importance columns."
        )

    df = df[["feature", "importance"]].copy()

    if df.empty:
        raise ValueError("Feature importance is empty.")

    if df["feature"].isna().any():
        raise ValueError("Feature names contain missing values.")

    if df["feature"].duplicated().any():
        raise ValueError("Duplicate feature names detected.")

    df["importance"] = pd.to_numeric(
        df["importance"],
        errors="coerce",
    )

    if not np.isfinite(df["importance"]).all():
        raise ValueError("Importance contains NaN or Inf.")

    if (df["importance"] < 0).any():
        raise ValueError("Importance cannot be negative.")

    total = df["importance"].sum()

    if not np.isclose(total, 1.0, atol=1e-5):
        raise ValueError(
            f"Importance sum should be approximately 1, got {total}"
        )

    df = df.sort_values(
        "importance",
        ascending=False,
    ).reset_index(drop=True)

    return df


def classify_feature(feature):
    """
    Group features by their naming pattern.
    """

    if "_power_" in feature:
        return "Frequency Power"

    if any(
        item in feature
        for item in [
            "_mean", "_std", "_median",
            "_minimum", "_maximum",
            "_iqr", "_skew", "_kurtosis",
        ]
    ):
        return "Statistical"

    return "Other"


def analyze_feature_importance(
    model_folder,
    output_dir=None,
    top_n=20,
):
    """
    Analyze global RF feature importance and save plots.
    """

    model_folder = Path(model_folder)

    if output_dir is None:
        output_dir = model_folder / "xai"

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_feature_importance(model_folder)

    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
        raise ValueError("top_n must be a positive integer.")

    df["feature_group"] = df["feature"].apply(
        classify_feature
    )

    # Save complete ranking
    csv_output = output_dir / "rf_feature_importance_ranked.csv"

    df.to_csv(
        csv_output,
        index=False,
    )

    # Top N features
    top = df.head(top_n).sort_values(
        "importance",
        ascending=True,
    )

    fig, ax = plt.subplots(figsize=(11, 8))

    ax.barh(
        top["feature"],
        top["importance"],
    )

    ax.set_title(
        f"Random Forest - Top {min(top_n, len(df))} Features"
    )

    ax.set_xlabel("Feature Importance")
    ax.set_ylabel("ECG Features")

    fig.tight_layout()

    top_output = output_dir / "rf_top_features.png"

    fig.savefig(
        top_output,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    # Importance grouped by feature type
    grouped = (
        df.groupby("feature_group")["importance"]
        .sum()
        .sort_values(ascending=False)
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        grouped.index,
        grouped.values,
    )

    ax.set_title("Random Forest - Importance by Feature Group")
    ax.set_ylabel("Total Importance")
    ax.set_xlabel("Feature Group")

    fig.tight_layout()

    group_output = output_dir / "rf_feature_groups.png"

    fig.savefig(
        group_output,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    return {
        "features": df,
        "top_features": top,
        "group_importance": grouped,
        "csv_path": csv_output,
        "top_plot": top_output,
        "group_plot": group_output,
    }
