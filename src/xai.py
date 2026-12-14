import numpy as np
import torch

from .models import preprocess_ecg


def integrated_gradients(
    x,
    artifact,
    target_label,
    steps=64,
):
    """
    Explain one CNN prediction using Integrated Gradients.

    Parameters
    ----------
    x : np.ndarray
        Raw ECG signal with shape (samples, 12).

    artifact : dict
        Loaded CNN artifact returned by load_model().

    target_label : str
        Label to explain, e.g. NORM or AFIB.

    steps : int
        Number of integration intervals.

    Returns
    -------
    dict
        Attribution, probabilities, lead importance,
        time importance and completeness information.
    """

    # 1. Validate model
    if not isinstance(artifact, dict):
        raise ValueError("Artifact must be a dictionary.")

    if artifact.get("kind") != "cnn":
        raise ValueError(
            "Integrated Gradients currently supports CNN only."
        )

    required = {
        "model",
        "labels",
        "fs",
        "mean",
        "std",
        "thresholds",
        "filter_config",
    }

    missing = required - set(artifact)

    if missing:
        raise ValueError(
            f"CNN artifact is missing: {sorted(missing)}"
        )

    labels = artifact["labels"]

    if target_label not in labels:
        raise ValueError(
            f"Unknown label {target_label}. Available: {labels}"
        )

    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 2:
        raise ValueError("steps must be an integer >= 2.")

    target_index = labels.index(target_label)

    model = artifact["model"]
    model.eval()

    device = next(model.parameters()).device

    # 2. Validate raw ECG
    x = np.asarray(x, dtype=np.float32)

    if x.ndim != 2 or x.shape[1] != 12:
        raise ValueError(
            f"Expected ECG shape (samples, 12), got {x.shape}."
        )

    if x.shape[0] < 20 or not np.isfinite(x).all():
        raise ValueError("Invalid ECG signal.")

    # 3. Apply the same preprocessing as inference
    filtered = preprocess_ecg(
        x,
        int(artifact["fs"]),
        artifact["filter_config"],
    )

    filtered = np.asarray(filtered, dtype=np.float32)

    mean = np.asarray(artifact["mean"], dtype=np.float32)
    std = np.asarray(artifact["std"], dtype=np.float32)

    if mean.shape != (12,) or std.shape != (12,):
        raise ValueError("Invalid CNN normalization statistics.")

    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("Invalid normalization statistics.")

    if np.any(std <= 0):
        raise ValueError("Standard deviation must be positive.")

    # 4. Normalize using training-set statistics
    normalized = (filtered - mean) / std

    # CNN input: (1, 12, samples)
    input_tensor = torch.from_numpy(
        np.ascontiguousarray(normalized.T[None, :, :])
    ).to(device)

    # Baseline zero in normalized space
    baseline = torch.zeros_like(input_tensor)

    # 5. Integrated Gradients
    total_gradients = torch.zeros_like(input_tensor)

    for i in range(steps + 1):

        alpha = i / steps

        interpolated = (
            baseline + alpha * (input_tensor - baseline)
        ).detach().requires_grad_(True)

        logits = model(interpolated)

        if logits.ndim != 2 or logits.shape[1] != len(labels):
            raise ValueError("Unexpected CNN output shape.")

        target_logit = logits[0, target_index]

        gradient = torch.autograd.grad(
            outputs=target_logit,
            inputs=interpolated,
            retain_graph=False,
            create_graph=False,
        )[0]

        weight = 0.5 if i == 0 or i == steps else 1.0

        total_gradients += weight * gradient.detach()

    average_gradients = total_gradients / steps

    attribution = (
        (input_tensor - baseline) * average_gradients
    )

    # 6. Calculate prediction and completeness
    with torch.no_grad():
        input_logits = model(input_tensor)
        baseline_logits = model(baseline)

        probabilities = torch.sigmoid(input_logits)[0]

        probability = float(
            probabilities[target_index].cpu().item()
        )

        threshold = float(
            artifact["thresholds"][target_index]
        )

        input_logit = float(
            input_logits[0, target_index].cpu().item()
        )

        baseline_logit = float(
            baseline_logits[0, target_index].cpu().item()
        )

    attribution_np = attribution[0].cpu().numpy()

    attribution_sum = float(attribution_np.sum())

    logit_difference = input_logit - baseline_logit

    completeness_delta = abs(
        logit_difference - attribution_sum
    )

    # 7. Importance by lead
    lead_importance = np.mean(
        np.abs(attribution_np),
        axis=1,
    )

    lead_names = [
        "I", "II", "III", "aVR", "aVL", "aVF",
        "V1", "V2", "V3", "V4", "V5", "V6",
    ]

    lead_importance_dict = {
        name: float(value)
        for name, value in zip(
            lead_names,
            lead_importance,
        )
    }

    # 8. Importance over time
    time_importance = np.mean(
        np.abs(attribution_np),
        axis=0,
    )

    return {
        "label": target_label,
        "probability": probability,
        "threshold": threshold,
        "predicted": probability >= threshold,
        "attributions": attribution_np,
        "lead_importance": lead_importance_dict,
        "time_importance": time_importance,
        "logit_difference": logit_difference,
        "attribution_sum": attribution_sum,
        "completeness_delta": completeness_delta,
        "steps": steps,
        "sampling_frequency": int(artifact["fs"]),
    }
