
import warnings

import numpy as np
import neurokit2 as nk

from scipy.signal import welch
from scipy.integrate import trapezoid


# ============================================================
# ECG FEATURE CONFIGURATION
# ============================================================

LEAD_NAMES = [
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6"
]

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

N_FEATURES_V1 = (
    len(LEAD_NAMES) * len(FEATURE_NAMES_PER_LEAD_V1)
    + len(RHYTHM_FEATURE_NAMES)
)

N_FEATURES_V2 = (
    len(LEAD_NAMES) * len(FEATURE_NAMES_PER_LEAD_V2)
    + len(RHYTHM_FEATURE_NAMES)
)

FREQUENCY_BANDS = [
    (0.5, 5.0),
    (5.0, 15.0),
    (15.0, 40.0),
]


# ============================================================
# FEATURE NAME GENERATION
# ============================================================

def get_feature_names(feature_version="v1"):
    """
    Return feature names in exactly the same order
    as extract_features().
    """

    if feature_version == "v1":
        per_lead_names = FEATURE_NAMES_PER_LEAD_V1

    elif feature_version == "v2":
        per_lead_names = FEATURE_NAMES_PER_LEAD_V2

    else:
        raise ValueError(
            f"Unsupported feature version: {feature_version}"
        )

    names = []

    for lead in LEAD_NAMES:
        for feature in per_lead_names:
            names.append(f"{lead}_{feature}")

    names.extend(RHYTHM_FEATURE_NAMES)

    expected = (
        N_FEATURES_V1
        if feature_version == "v1"
        else N_FEATURES_V2
    )

    if len(names) != expected:
        raise RuntimeError(
            f"Feature name count mismatch: "
            f"expected {expected}, received {len(names)}."
        )

    if len(set(names)) != len(names):
        raise RuntimeError("Duplicate feature names detected.")

    return names


# ============================================================
# INPUT VALIDATION
# ============================================================

def _validate_ecg_input(x, fs):

    if not np.isscalar(fs):
        raise ValueError(
            "Sampling frequency must be scalar."
        )

    try:
        fs_float = float(fs)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "Invalid sampling frequency."
        ) from exc

    if not np.isfinite(fs_float) or fs_float not in (100.0, 500.0):
        raise ValueError(
            "Sampling frequency must be 100 Hz or 500 Hz."
        )

    fs = int(fs_float)

    try:
        x = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "ECG cannot be converted to a numeric array."
        ) from exc

    if x.ndim != 2:
        raise ValueError(
            f"ECG must be 2D, received shape {x.shape}."
        )

    if x.shape[1] != 12:
        raise ValueError(
            f"ECG must contain 12 leads, received {x.shape[1]}."
        )

    if x.shape[0] < 2 * fs:
        raise ValueError(
            "ECG recording must contain at least 2 seconds."
        )

    if not np.isfinite(x).all():
        raise ValueError(
            "ECG contains NaN or Inf."
        )

    return x, fs


# ============================================================
# STATISTICAL FEATURES
# ============================================================

def _extract_statistical_features(sig, feature_version):

    mean_value = float(np.mean(sig))
    std_value = float(np.std(sig))
    minimum = float(np.min(sig))
    maximum = float(np.max(sig))

    iqr = float(
        np.percentile(sig, 75)
        - np.percentile(sig, 25)
    )

    if feature_version == "v1":

        rms = float(
            np.sqrt(np.mean(np.square(sig)))
        )

        return [
            mean_value,
            std_value,
            minimum,
            maximum,
            rms,
            iqr,
        ]

    return [
        mean_value,
        std_value,
        minimum,
        maximum,
        iqr,
    ]


# ============================================================
# FREQUENCY-DOMAIN FEATURES
# ============================================================

def _extract_frequency_features(sig, fs):

    nyquist = fs / 2.0

    nperseg = min(
        len(sig),
        max(256, 2 * fs)
    )

    frequencies, psd = welch(
        sig,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        detrend="constant",
        scaling="density",
    )

    band_powers = []

    for low, high in FREQUENCY_BANDS:

        band_low = max(0.0, low)
        band_high = min(high, nyquist)

        if band_high <= band_low:
            band_powers.append(0.0)
            continue

        mask = (
            (frequencies >= band_low)
            & (frequencies <= band_high)
        )

        freq_points = np.concatenate([
            [band_low],
            frequencies[mask],
            [band_high],
        ])

        freq_points = np.unique(freq_points)

        if len(freq_points) < 2:
            band_powers.append(0.0)
            continue

        power_values = np.interp(
            freq_points,
            frequencies,
            psd,
        )

        power = float(
            trapezoid(
                power_values,
                freq_points,
            )
        )

        band_powers.append(max(power, 0.0))

    return band_powers


# ============================================================
# RHYTHM FEATURES
# ============================================================

def _extract_rhythm_features(lead_ii, fs):

    try:

        _, info = nk.ecg_peaks(
            lead_ii,
            sampling_rate=fs,
            method="neurokit",
        )

        peaks = np.asarray(
            info["ECG_R_Peaks"],
            dtype=np.float64,
        )

        if peaks.ndim != 1:
            raise ValueError(
                "R-peak array must be one-dimensional."
            )

        if not np.isfinite(peaks).all():
            raise ValueError(
                "R-peak array contains invalid values."
            )

        if not np.equal(peaks, np.floor(peaks)).all():
            raise ValueError(
                "R-peak positions must be integers."
            )

        peaks = peaks.astype(np.int64)

        if len(peaks) > 0:

            if np.any(peaks < 0) or np.any(peaks >= len(lead_ii)):
                raise ValueError(
                    "R-peak position is outside ECG range."
                )

            if np.any(np.diff(peaks) <= 0):
                raise ValueError(
                    "R-peaks must be strictly increasing."
                )

        rr = (
            np.diff(peaks).astype(np.float64) / fs
        )

        r_peak_count = float(len(peaks))

        rr_mean = (
            float(np.mean(rr))
            if len(rr) > 0
            else 0.0
        )

        rr_std = (
            float(np.std(rr))
            if len(rr) > 0
            else 0.0
        )

        return [
            r_peak_count,
            rr_mean,
            rr_std,
        ]

    except Exception as exc:

        warnings.warn(
            "NeuroKit2 could not reliably extract R-peaks. "
            "Rhythm features are set to zero for this record. "
            f"Reason: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )

        return [
            0.0,
            0.0,
            0.0,
        ]


# ============================================================
# MAIN FEATURE EXTRACTION
# ============================================================

def extract_features(x, fs, feature_version="v1"):
    """
    Extract handcrafted ECG features.

    V1:
        111 features.
        9 features per lead x 12 leads + 3 rhythm features.

    V2:
        99 features.
        8 features per lead x 12 leads + 3 rhythm features.

    Input ECG must already be preprocessed.

    Input shape:
        (samples, 12)

    Output:
        float32 feature vector.
    """

    # --------------------------------------------------------
    # 1. Validate feature version
    # --------------------------------------------------------

    if feature_version not in ("v1", "v2"):
        raise ValueError(
            f"Unsupported feature version: {feature_version}"
        )

    # --------------------------------------------------------
    # 2. Validate ECG input
    # --------------------------------------------------------

    x, fs = _validate_ecg_input(x, fs)

    # --------------------------------------------------------
    # 3. Extract features from 12 leads
    # --------------------------------------------------------

    features = []

    for lead_index in range(12):

        sig = x[:, lead_index]

        statistical_features = (
            _extract_statistical_features(
                sig,
                feature_version,
            )
        )

        frequency_features = (
            _extract_frequency_features(
                sig,
                fs,
            )
        )

        features.extend(statistical_features)
        features.extend(frequency_features)

    # --------------------------------------------------------
    # 4. Extract rhythm features from Lead II
    # --------------------------------------------------------

    lead_ii = x[:, 1]

    rhythm_features = _extract_rhythm_features(
        lead_ii,
        fs,
    )

    features.extend(rhythm_features)

    # --------------------------------------------------------
    # 5. Convert to float32
    # --------------------------------------------------------

    result = np.asarray(
        features,
        dtype=np.float32,
    )

    expected_features = (
        N_FEATURES_V1
        if feature_version == "v1"
        else N_FEATURES_V2
    )

    # --------------------------------------------------------
    # 6. Validate feature vector
    # --------------------------------------------------------

    if result.shape != (expected_features,):
        raise ValueError(
            f"Expected {expected_features} features, "
            f"received {result.shape}."
        )

    if not np.isfinite(result).all():
        raise ValueError(
            "Extracted features contain NaN or Inf."
        )

    return result
