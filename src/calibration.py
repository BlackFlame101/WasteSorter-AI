"""Temperature scaling and confidence-based abstention."""
import math

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax

from .statistical_evaluation import evaluate


def probabilities(logits, temperature=1.):
    logits = np.asarray(logits, dtype=np.float64)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    if logits.shape[-1:] != (5,) or not np.isfinite(logits).all():
        raise ValueError("Expected five finite logits")
    return softmax(logits / temperature, axis=-1)


def fit_temperature(logits, labels):
    logits = np.asarray(logits, dtype=np.float64)
    if logits.shape != (len(labels), 5) or not len(labels) or not np.isfinite(logits).all():
        raise ValueError("Invalid calibration observations")
    logits = logits - logits.max(axis=1, keepdims=True)
    correct = logits[np.arange(len(labels)), labels]

    def nll(scale):
        return float(np.mean(logsumexp(logits * scale, axis=1) - correct * scale))

    result = minimize_scalar(nll, bounds=(.001, 100.), method="bounded", options={"xatol": 1e-11})
    if not result.success:
        raise RuntimeError("Temperature optimization failed")
    return 1 / min((1., float(result.x), .001, 100.), key=nll)


def metrics(predictions, temperature):
    original = predictions.logits
    scaled = original / temperature
    if not np.array_equal(original.argmax(axis=1), scaled.argmax(axis=1)):
        raise ValueError("Temperature changed argmax")
    from dataclasses import replace
    before, matrix, _ = evaluate(predictions)
    after, calibrated_matrix, bins = evaluate(replace(predictions, logits=scaled))
    if (not np.array_equal(matrix, calibrated_matrix)
            or any(before[key][0] != after[key][0] for key in ("accuracy", "macro_f1"))):
        raise ValueError("Temperature changed classification statistics")
    return {**{key: float(after[key][0]) for key in ("accuracy", "macro_f1", "nll", "ece", "brier")},
            "reliability": {key: value[0].tolist() for key, value in zip(
                ("count", "confidence_sum", "correct"), bins, strict=True)}}


def threshold_for(correct_scores):
    """Highest feasible inclusive threshold, including all ties on its boundary."""
    scores = np.asarray(correct_scores, dtype=np.float64)
    if scores.ndim != 1 or not len(scores) or not np.all((0 <= scores) & (scores <= 1)):
        raise ValueError("Threshold requires correctly classified supported scores in [0, 1]")
    required = (95 * len(scores) + 99) // 100
    return float(np.partition(scores, len(scores) - required)[len(scores) - required])


def rate(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def rejection(labels, predictions, scores, unknown, threshold):
    correct = labels == predictions
    accepted = scores >= threshold
    unknown_accepted = unknown >= threshold
    matrix = np.bincount(labels[accepted] * 5 + predictions[accepted], minlength=25).reshape(5, 5)
    denominators = matrix.sum(axis=0) + matrix.sum(axis=1)
    macro = np.mean(np.divide(2 * matrix.diagonal(), denominators,
                              out=np.zeros(5), where=denominators != 0))
    return {"supported_count": len(labels), "unknown_count": len(unknown),
            "correct_count": int(correct.sum()), "accepted_correct_count": int((correct & accepted).sum()),
            "correct_retention": rate((correct & accepted).sum(), correct.sum()),
            "supported_coverage": rate(accepted.sum(), len(labels)),
            "supported_rejection": rate((~accepted).sum(), len(labels)),
            "accepted_accuracy": rate((correct & accepted).sum(), accepted.sum()),
            "accepted_macro_f1": float(macro) if accepted.any() else None,
            "incorrect_rejection": rate((~correct & ~accepted).sum(), (~correct).sum()),
            "unknown_rejection": rate((~unknown_accepted).sum(), len(unknown)),
            "unknown_false_acceptance": rate(unknown_accepted.sum(), len(unknown))}
