"""Dataset-level classification metrics and configurable cross-entropy."""

from collections import Counter

import torch
from torch import nn

from .manifest_dataset import CLASS_NAMES


def make_loss(name: str, training_labels, device, *, smoothing: float = 0.1) -> nn.CrossEntropyLoss:
    if name == "cross_entropy":
        return nn.CrossEntropyLoss()
    if name == "label_smoothing":
        if not 0 < smoothing < 1:
            raise ValueError("Label smoothing must be between zero and one.")
        return nn.CrossEntropyLoss(label_smoothing=smoothing)
    if name == "weighted_cross_entropy":
        counts = Counter(training_labels)
        if set(counts) != set(range(len(CLASS_NAMES))):
            raise ValueError("Weighted cross-entropy requires every class in the training selection.")
        weights = torch.tensor([sum(counts.values()) / (len(CLASS_NAMES) * counts[i])
                                for i in range(len(CLASS_NAMES))], dtype=torch.float32, device=device)
        return nn.CrossEntropyLoss(weight=weights)
    raise ValueError(f"Unknown loss: {name}")


class EpochMetrics:
    def __init__(self):
        classes = len(CLASS_NAMES)
        self.confusion = torch.zeros((classes, classes), dtype=torch.int64)
        self.loss_sum = 0.0
        self.denominator = 0.0

    def add(self, labels, logits, mean_loss: float, denominator: float) -> None:
        classes = len(CLASS_NAMES)
        pairs = labels.detach().cpu() * classes + logits.detach().argmax(1).cpu()
        self.confusion += torch.bincount(pairs, minlength=classes**2).reshape(classes, classes)
        self.loss_sum += mean_loss * denominator
        self.denominator += denominator

    def result(self) -> dict:
        matrix = self.confusion
        support = matrix.sum(1)
        predicted = matrix.sum(0)
        true_positive = matrix.diag().to(torch.float64)
        precision = true_positive / predicted.clamp(min=1)
        recall = true_positive / support.clamp(min=1)
        f1 = 2 * true_positive / (support + predicted).clamp(min=1)
        count = int(support.sum())
        if not count:
            raise ValueError("Cannot compute metrics for an empty epoch.")
        return {
            "samples": count, "loss": self.loss_sum / self.denominator,
            "accuracy": float(true_positive.sum() / count), "macro_f1": float(f1.mean()),
            "weighted_f1": float((f1 * support).sum() / count),
            "per_class": {name: {"precision": float(precision[i]), "recall": float(recall[i]),
                                 "f1": float(f1[i]), "support": int(support[i])}
                          for i, name in enumerate(CLASS_NAMES)},
            "confusion_matrix": matrix.tolist(),
        }
