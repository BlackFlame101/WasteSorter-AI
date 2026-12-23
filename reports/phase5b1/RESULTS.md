# Phase 5B.1 loss comparison

**L0 selected** with 0.7164 mean validation macro F1.

| Loss | Best epoch | TrashNet accuracy | TrashNet macro F1 | RealWaste accuracy | RealWaste macro F1 | Mean macro F1 | Gap | Seconds | Peak MiB | AMP skips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L0 | 8 | 0.9248 | 0.9249 | 0.5324 | 0.5078 | 0.7164 | +0.4171 | 382.2 | 379.0 | 0 |
| L1 | 8 | 0.9136 | 0.9146 | 0.5243 | 0.5026 | 0.7086 | +0.4121 | 384.3 | 361.2 | 0 |
| L2 | 7 | 0.9164 | 0.9158 | 0.5243 | 0.4891 | 0.7024 | +0.4267 | 350.3 | 379.5 | 0 |

Gap is TrashNet minus RealWaste macro F1. Seconds exclude checkpoint I/O.

## Validation loss and calibration diagnostics

| Loss | Domain | Configured objective | Common CE / NLL | ECE | Brier |
| --- | --- | ---: | ---: | ---: | ---: |
| L0 | trashnet | 0.2105 | 0.2105 | 0.0425 | 0.1140 |
| L0 | realwaste | 1.3795 | 1.3795 | 0.1659 | 0.6520 |
| L1 | trashnet | 0.2279 | 0.2214 | 0.0285 | 0.1197 |
| L1 | realwaste | 1.3961 | 1.4211 | 0.1812 | 0.6627 |
| L2 | trashnet | 0.6009 | 0.3448 | 0.1279 | 0.1519 |
| L2 | realwaste | 1.3491 | 1.2517 | 0.0496 | 0.6226 |

ECE uses 15 equal-width confidence bins. Multiclass Brier sums squared errors across classes then averages across examples. These are descriptive diagnostics.

## Comparison against standard cross-entropy

- L1: -0.78 pp mean macro F1 (TrashNet -1.03 pp, RealWaste -0.52 pp).
- L2: -1.39 pp mean macro F1 (TrashNet -0.92 pp, RealWaste -1.87 pp).

The fixed selection rule chose the highest equal-weight validation score. This is single-seed exploratory evidence. See metrics.json for per-class precision, recall, F1 and confusion counts.

L0 reuses the exact Phase 2B P2 run phase5a-72c7de3237ae4f5a93f1a5d85d3d6a10 and its epoch-8 checkpoint.
