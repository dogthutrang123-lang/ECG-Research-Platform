
from pathlib import Path
import sys

# Add project root to Python module search path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.data import load_metadata, build_table, read_ecg, RHYTHM_LABELS
from src.signal import filter_ecg


ROOT = Path("data")
OUTPUT_DIR = Path("reports")
OUTPUT_FILE = OUTPUT_DIR / "ecg_batch_validation.csv"

SAMPLES_PER_FOLD = 20
SAMPLING_RATES = [100, 500]
RANDOM_STATE = 42


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("PTB-XL ECG BATCH VALIDATION")
    print("=" * 60)

    db, scp = load_metadata(ROOT)

    df = build_table(
        db,
        scp,
        mode="rhythm",
        labels=RHYTHM_LABELS
    )

    print("Total ECG records:", len(df))

    selected_parts = []

    for fold in range(1, 11):

        fold_df = df[df["strat_fold"] == fold]

        if fold_df.empty:
            print("WARNING: Empty fold", fold)
            continue

        selected = fold_df.sample(
            n=min(SAMPLES_PER_FOLD, len(fold_df)),
            random_state=RANDOM_STATE
        )

        selected_parts.append(selected)

        print(
            f"Fold {fold}: {len(selected)} ECG records selected"
        )

    if not selected_parts:
        raise RuntimeError("No ECG records selected")

    sample_df = pd.concat(selected_parts)

    results = []

    total_tests = len(sample_df) * len(SAMPLING_RATES)
    test_number = 0

    for _, row in sample_df.iterrows():

        for fs in SAMPLING_RATES:

            test_number += 1

            result = {
                "ecg_id": row["ecg_id"],
                "fold": int(row["strat_fold"]),
                "fs": fs,
                "status": "FAILED",
                "error": "",
                "samples": None,
                "leads": None,
                "duration_seconds": None,
                "filtered_std": None
            }

            try:

                x, actual_fs = read_ecg(
                    row,
                    ROOT,
                    fs=fs
                )

                notch = None if fs == 100 else 50.0

                y = filter_ecg(
                    x,
                    fs=fs,
                    low=0.5,
                    high=45.0,
                    notch=notch,
                    order=4
                )

                if actual_fs != fs:
                    raise ValueError("Incorrect sampling rate")

                if x.shape[1] != 12:
                    raise ValueError("ECG does not have 12 leads")

                if x.shape != y.shape:
                    raise ValueError("Signal shape changed after filtering")

                if not np.isfinite(x).all():
                    raise ValueError("Original ECG contains NaN or Inf")

                if not np.isfinite(y).all():
                    raise ValueError("Filtered ECG contains NaN or Inf")

                duration = x.shape[0] / fs

                if not np.isclose(duration, 10.0):
                    raise ValueError(
                        f"Unexpected duration: {duration}"
                    )

                result.update({
                    "status": "PASSED",
                    "samples": x.shape[0],
                    "leads": x.shape[1],
                    "duration_seconds": duration,
                    "filtered_std": float(y.std())
                })

            except Exception as exc:

                result["error"] = str(exc)

            results.append(result)

            print(
                f"[{test_number}/{total_tests}] "
                f"ECG {row['ecg_id']} | "
                f"Fold {row['strat_fold']} | "
                f"{fs} Hz | "
                f"{result['status']}"
            )

    result_df = pd.DataFrame(results)

    result_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)

    summary = (
        result_df
        .groupby(["fold", "fs", "status"])
        .size()
        .unstack(fill_value=0)
    )

    print(summary.to_string())

    passed = (result_df["status"] == "PASSED").sum()
    failed = (result_df["status"] == "FAILED").sum()

    print("\nTotal tests:", len(result_df))
    print("Passed:", passed)
    print("Failed:", failed)

    if len(result_df) > 0:
        print(
            "Success rate:",
            f"{passed / len(result_df) * 100:.2f}%"
        )

    if failed > 0:
        print("\nFAILED RECORDS:")
        print(
            result_df.loc[
                result_df["status"] == "FAILED",
                ["ecg_id", "fold", "fs", "error"]
            ].to_string(index=False)
        )

    print("\nReport saved at:", OUTPUT_FILE.resolve())
    print("VALIDATION FINISHED")


if __name__ == "__main__":
    main()
