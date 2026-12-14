
import numpy as np
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt


def filter_ecg(
    x,
    fs,
    low=0.5,
    high=45.0,
    notch=None,
    order=4,
    notch_q=30.0,
):
    """
    Filter 12-lead ECG using:
    - Butterworth bandpass filter (0.5-45 Hz)
    - Zero-phase SOS filtering
    - Optional power-line notch filtering

    Supported sampling rates: 100 Hz and 500 Hz.
    Input/output shape: (n_samples, 12).
    """

    # 1. Validate sampling frequency
    if isinstance(fs, (bool, np.bool_)):
        raise TypeError("fs must be numeric, not boolean.")

    if not isinstance(fs, (int, float, np.integer, np.floating)):
        raise TypeError("fs must be numeric.")

    if not np.isfinite(fs) or fs not in (100, 500):
        raise ValueError("fs must be exactly 100 or 500 Hz.")

    fs = float(fs)
    nyquist = fs / 2.0

    # 2. Validate filter parameters
    if not np.isfinite(low) or not np.isfinite(high):
        raise ValueError("Cutoff frequencies must be finite.")

    if not (0 < low < high < nyquist):
        raise ValueError(
            f"Require 0 < low < high < Nyquist ({nyquist:g} Hz)."
        )

    if isinstance(order, (bool, np.bool_)) or not isinstance(
        order, (int, np.integer)
    ) or order < 1:
        raise ValueError("order must be a positive integer.")

    if notch is not None:
        if not np.isfinite(notch):
            raise ValueError("Notch frequency must be finite.")

        if not (0 < notch < nyquist):
            raise ValueError(
                f"Notch frequency must be below Nyquist ({nyquist:g} Hz)."
            )

        if not np.isfinite(notch_q) or notch_q <= 0:
            raise ValueError("notch_q must be positive and finite.")

        # 50 Hz notch is only supported at 500 Hz in this project.
        if np.isclose(notch, 50.0) and fs != 500.0:
            raise ValueError("50 Hz notch is only allowed at fs=500 Hz.")

    # 3. Validate ECG input
    try:
        x = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("ECG must contain numeric values.") from exc

    if x.ndim != 2 or x.shape[1] != 12:
        raise ValueError(
            f"ECG must have shape (n_samples, 12), received {x.shape}."
        )

    if x.shape[0] < 2:
        raise ValueError("ECG signal is too short.")

    if not np.isfinite(x).all():
        raise ValueError("ECG contains NaN or Inf.")

    original_shape = x.shape

    # 4. Butterworth bandpass filter
    sos = butter(
        order,
        [low, high],
        btype="bandpass",
        fs=fs,
        output="sos",
    )

    try:
        y = sosfiltfilt(sos, x, axis=0)
    except ValueError as exc:
        raise ValueError(
            "ECG is too short for zero-phase bandpass filtering."
        ) from exc

    # 5. Optional notch filter
    if notch is not None:
        b, a = iirnotch(notch, Q=notch_q, fs=fs)

        try:
            y = filtfilt(b, a, y, axis=0)
        except ValueError as exc:
            raise ValueError(
                "ECG is too short for zero-phase notch filtering."
            ) from exc

    # 6. Validate output
    if y.shape != original_shape:
        raise RuntimeError("Filtering unexpectedly changed ECG shape.")

    if not np.isfinite(y).all():
        raise ValueError("Filtered ECG contains NaN or Inf.")

    return y.astype(np.float32)
