# Phase 2B experimental results

**P2 selected.** Lineage P1, P2 scored 0.7164 by equal-weight mean validation macro F1.

| Variant | Best epoch | Train CE | TrashNet CE | TrashNet accuracy | TrashNet macro F1 | RealWaste CE | RealWaste accuracy | RealWaste macro F1 | Score | Gap | Seconds | Peak MiB | AMP skips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P0 | 10 | 0.0371 | 0.1660 | 0.9443 | 0.9439 | 1.8123 | 0.4660 | 0.4489 | 0.6964 | +0.4950 | 397.5 | 361.2 | 0 |
| P1 | 12 | 0.0292 | 0.2094 | 0.9387 | 0.9381 | 1.6300 | 0.5049 | 0.4713 | 0.7047 | +0.4668 | 422.8 | 379.5 | 0 |
| P2 | 8 | 0.1284 | 0.2105 | 0.9248 | 0.9249 | 1.3795 | 0.5324 | 0.5078 | 0.7164 | +0.4171 | 382.2 | 379.0 | 0 |
| P3 | 9 | 0.1249 | 0.2125 | 0.9192 | 0.9186 | 1.3186 | 0.5421 | 0.5129 | 0.7158 | +0.4057 | 474.9 | 397.3 | 1 |
| P4 | 7 | 0.2145 | 0.2729 | 0.9053 | 0.9043 | 1.2842 | 0.5631 | 0.5241 | 0.7142 | +0.3802 | 412.6 | 412.7 | 0 |
| P5 | 8 | 0.1275 | 0.2319 | 0.9359 | 0.9353 | 1.3829 | 0.5016 | 0.4764 | 0.7059 | +0.4589 | 519.8 | 431.5 | 0 |

Seconds sum completed training and validation work, excluding checkpoint I/O. Gap is TrashNet minus RealWaste macro F1. Weighted F1, all per-class scores and confusion counts are in metrics.json.

## Effect of each change

- P1 versus P0 changed mean macro F1 by +0.0083 (TrashNet -0.0058, RealWaste +0.0224).
- P2 versus P1 changed mean macro F1 by +0.0117 (TrashNet -0.0132, RealWaste +0.0365).
- P3 versus P2 changed mean macro F1 by -0.0006 (TrashNet -0.0063, RealWaste +0.0051).
- P4 versus P3 changed mean macro F1 by -0.0016 (TrashNet -0.0143, RealWaste +0.0112).
- P5 versus P2 changed mean macro F1 by -0.0105 (TrashNet +0.0104, RealWaste -0.0314).

The validation error grid shows the first misclassification per true class and domain for the selected checkpoint. It contains 10 examples. Both validation domains influenced selection. This is single-seed exploratory evidence about target-validation-informed generalization.

All six runs completed and the frozen artifact hashes matched. See selected_preprocessing.json for the exact settings, configuration fingerprint and selected checkpoint.
