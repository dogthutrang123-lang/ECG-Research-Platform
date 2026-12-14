
from pathlib import Path
import sys

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import matplotlib.pyplot as plt

from src.data import (
    load_metadata,
    build_table,
    read_ecg,
    RHYTHM_LABELS
)

from src.signal import filter_ecg


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "reports"

ECG_ID = 1

# Choose 100 or 500 Hz
FS = 100

LOW_HZ = 0.5
HIGH_HZ = 45.0
FILTER_ORDER = 4

LEAD_NAMES = [
    "I", "II", "III",
    "aVR", "aVL", "aVF",
    "V1", "V2", "V3",
    "V4", "V5", "V6"
]


# ==================================================
# 2. LOAD ECG DATA
# ==================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("ECG FILTER VISUALIZATION")
    print("=" * 60)

    db, scp = load_metadata(ROOT)

    df = build_table(
        db,
        scp,
        mode="rhythm",
        labels=RHYTHM_LABELS
    )

    selected = df[df["ecg_id"] == ECG_ID]

    if selected.empty:
        raise ValueError(
            f"ECG ID {ECG_ID} not found in Rhythm dataset"
        )

    row = selected.iloc[0]

    print("ECG ID:", ECG_ID)
    print("Fold:", row["strat_fold"])
    print("Sampling rate:", FS, "Hz")

    # Read original signal
    x, actual_fs = read_ecg(
        row,
        ROOT,
        fs=FS
    )

    # Filter signal
    notch = None if FS == 100 else 50.0

    y = filter_ecg(
        x,
        fs=FS,
        low=LOW_HZ,
        high=HIGH_HZ,
        notch=notch,
        order=FILTER_ORDER
    )

    # Validate
    if not np.isfinite(x).all():
        raise ValueError("Original signal contains NaN or Inf")

    if not np.isfinite(y).all():
        raise ValueError("Filtered signal contains NaN or Inf")

    if x.shape != y.shape:
        raise ValueError("Signal shape changed after filtering")

    # Time axis
    time = np.arange(x.shape[0]) / actual_fs

    print("Original shape:", x.shape)
    print("Filtered shape:", y.shape)
    print("Duration:", len(time) / FS, "seconds")
    print("Original standard deviation:", float(x.std()))
    print("Filtered standard deviation:", float(y.std()))

    # ==================================================
    # 3. PLOT ORIGINAL AND FILTERED ECG
    # ==================================================

    fig, axes = plt.subplots(
        nrows=12,
        ncols=2,
        figsize=(16, 24),
        sharex=True
    )

    fig.suptitle(
        f"PTB-XL ECG ID {ECG_ID} - {FS} Hz\n"
        "Original vs Filtered Signal",
        fontsize=17,
        fontweight="bold"
    )

    for i in range(12):

        # Original signal
        axes[i, 0].plot(
            time,
            x[:, i],
            linewidth=0.7
        )

        axes[i, 0].set_ylabel(
            LEAD_NAMES[i],
            rotation=0,
            labelpad=25
        )

        axes[i, 0].grid(
            True,
            alpha=0.3
        )

        # Filtered signal
        axes[i, 1].plot(
            time,
            y[:, i],
            linewidth=0.7
        )

        axes[i, 1].set_ylabel(
            LEAD_NAMES[i],
            rotation=0,
            labelpad=25
        )

        axes[i, 1].grid(
            True,
            alpha=0.3
        )

    axes[0, 0].set_title(
        "Original ECG",
        fontsize=13
    )

    axes[0, 1].set_title(
        "Filtered ECG (0.5-45 Hz)",
        fontsize=13
    )

    axes[-1, 0].set_xlabel("Time (seconds)")
    axes[-1, 1].set_xlabel("Time (seconds)")

    for ax in axes.flat:
        ax.set_xlim(0, time[-1])

    plt.tight_layout(
        rect=[0, 0, 1, 0.98]
    )

    # Save figure
    output_file = (
        OUTPUT_DIR /
        f"ECG_{ECG_ID}_comparison_{FS}Hz.png"
    )

    plt.savefig(
        output_file,
        dpi=200,
        bbox_inches="tight"
    )

    print("\nImage saved at:")
    print(output_file)

    plt.show()


if __name__ == "__main__":
    main()
