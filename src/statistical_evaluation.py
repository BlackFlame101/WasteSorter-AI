"""Statistics for aligned, labeled, multiclass prediction exports."""
from dataclasses import dataclass

import numpy as np

from .manifest_dataset import CLASS_NAMES

CLASS_COUNT = len(CLASS_NAMES)
ECE_BINS = 15
BOOTSTRAP_SEED = 612027
RESAMPLES = 2000


@dataclass(frozen=True)
class Predictions:
    image_ids: tuple[str, ...]
    labels: np.ndarray
    logits: np.ndarray


def align_predictions(rows, expected_labels):
    """Align by ID and fail on duplicates, coverage, label or score mismatch."""
    by_id = {row["image_id"]: row for row in rows}
    if not by_id or len(rows) != len(by_id) or by_id.keys() != expected_labels.keys():
        raise ValueError("Duplicate or mismatched prediction image IDs")
    image_ids = tuple(sorted(expected_labels))
    ordered = [by_id[image_id] for image_id in image_ids]
    labels = np.asarray([row["label"] for row in ordered])
    logits = np.asarray([row["logits"] for row in ordered], dtype=np.float64)
    if (labels.dtype.kind not in "iu"
            or not np.array_equal(labels, [expected_labels[key] for key in image_ids])
            or np.any((labels < 0) | (labels >= CLASS_COUNT))):
        raise ValueError("Prediction labels disagree with evaluation metadata")
    if logits.shape != (len(image_ids), CLASS_COUNT) or not np.isfinite(logits).all():
        raise ValueError("Invalid prediction logits")
    if not np.array_equal(logits.argmax(axis=1), [row["prediction"] for row in ordered]):
        raise ValueError("Exported predictions disagree with logits")
    return Predictions(image_ids, labels, logits)


def bootstrap_weights(units, *, resamples=RESAMPLES, seed=BOOTSTRAP_SEED):
    """Draw as many units as observed, retaining all images in a drawn unit."""
    if not len(units) or resamples < 1:
        raise ValueError("Bootstrap needs evaluation units and positive resamples")
    unique, membership = np.unique(units, return_inverse=True)
    probabilities = np.full(len(unique), 1 / len(unique))
    draws = np.random.default_rng(seed).multinomial(len(unique), probabilities, size=resamples)
    return draws[:, membership].astype(np.float64)


def divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float),
                     where=denominator != 0)


def evaluate(predictions, weights=None):
    """Evaluate each row of image multiplicities, or the unweighted point estimate."""
    logits, labels = predictions.logits, predictions.labels
    if weights is None:
        weights = np.ones((1, len(labels)))
    if (weights.ndim != 2 or weights.shape[1] != len(labels)
            or not np.isfinite(weights).all() or np.any(weights < 0)
            or np.any(weights.sum(axis=1) <= 0)):
        raise ValueError("Invalid evaluation weights")

    indices = np.arange(len(labels))
    predicted = logits.argmax(axis=1)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    total = exponentials.sum(axis=1)
    probabilities = exponentials / total[:, None]
    confidence = probabilities[indices, predicted]
    correct = predicted == labels
    bins = np.minimum((confidence * ECE_BINS).astype(int), ECE_BINS - 1)
    nll = np.log(total) - shifted[indices, labels]
    brier = ((probabilities - np.eye(CLASS_COUNT)[labels]) ** 2).sum(axis=1)

    pair_indicators = np.eye(CLASS_COUNT ** 2)[labels * CLASS_COUNT + predicted]
    bin_indicators = np.eye(ECE_BINS)[bins]
    contributions = np.column_stack((pair_indicators, nll, brier, bin_indicators,
                                     bin_indicators * confidence[:, None],
                                     bin_indicators * correct[:, None]))
    sufficient = weights @ contributions
    counts = CLASS_COUNT ** 2
    confusion = sufficient[:, :counts].reshape(-1, CLASS_COUNT, CLASS_COUNT)
    support = confusion.sum(axis=2)
    sizes = support.sum(axis=1)
    predicted_totals = confusion.sum(axis=1)
    tp = np.diagonal(confusion, axis1=1, axis2=2)
    f1 = divide(2 * tp, support + predicted_totals)
    bin_counts, confidence_sums, correct_sums = np.split(sufficient[:, counts + 2:], 3, axis=1)
    metrics = {
        "accuracy": tp.sum(axis=1) / sizes,
        "macro_f1": f1.mean(axis=1),
        "weighted_f1": (f1 * support).sum(axis=1) / sizes,
        "nll": sufficient[:, counts] / sizes,
        "brier": sufficient[:, counts + 1] / sizes,
        "ece": np.abs(correct_sums - confidence_sums).sum(axis=1) / sizes,
    }
    for name, scores in (("precision", divide(tp, predicted_totals)),
                         ("recall", divide(tp, support)), ("f1", f1)):
        metrics.update({f"{label}_{name}": scores[:, index]
                        for index, label in enumerate(CLASS_NAMES)})
    return metrics, confusion, (bin_counts, confidence_sums, correct_sums)


def seed_summary(point, draws):
    """Rows are fixed training seeds and columns are common evaluation draws."""
    point, draws = np.asarray(point), np.asarray(draws)
    if point.ndim != 1 or draws.ndim != 2 or draws.shape[0] != len(point) or len(point) == 0:
        raise ValueError("Expected one point estimate and aligned draw series per seed")
    return {
        "mean": float(point.mean()),
        "sample_sd": float(point.std(ddof=1)) if len(point) > 1 else None,
        "ci95": interval(draws.mean(axis=0)),
    }


def interval(draws):
    return np.quantile(draws, (0.025, 0.975)).tolist()
