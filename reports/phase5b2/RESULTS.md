# Phase 5B.2 search results

| Model / slot | LR | Best / completed epoch | TrashNet accuracy | TrashNet F1 | RealWaste accuracy | RealWaste F1 | Mean F1 | Gap | Seconds | Peak MiB | AMP skips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| waste_cnn-H1 | 0.0005 | 8 / 13 | 0.6936 | 0.6817 | 0.2702 | 0.2243 | 0.4530 | +0.4574 | 389.4 | 708.7 | 0 |
| waste_cnn-H2 | 0.001 | 16 / 21 | 0.7214 | 0.7189 | 0.2913 | 0.2137 | 0.4663 | +0.5052 | 609.0 | 708.7 | 0 |
| waste_cnn-H3 | 0.002 | 28 / 30 | 0.7549 | 0.7487 | 0.3058 | 0.2600 | 0.5044 | +0.4887 | 656.0 | 708.7 | 0 |
| mobilenet_v3_small_pretrained-H1 | 5e-05 | 21 / 26 | 0.9136 | 0.9142 | 0.5453 | 0.5180 | 0.7161 | +0.3961 | 522.5 | 365.8 | 1 |
| mobilenet_v3_small_pretrained-H2 | 0.0001 | 8 / 13 | 0.9248 | 0.9249 | 0.5324 | 0.5078 | 0.7164 | +0.4171 | 382.2 | 379.0 | 0 |
| mobilenet_v3_small_pretrained-H3 | 0.0002 | 5 / 10 | 0.9304 | 0.9298 | 0.5550 | 0.5241 | 0.7270 | +0.4058 | 202.5 | 377.5 | 0 |
| mobilenet_v3_large_pretrained-H1 | 5e-05 | 5 / 10 | 0.9220 | 0.9203 | 0.6084 | 0.5702 | 0.7452 | +0.3501 | 219.6 | 858.4 | 0 |
| mobilenet_v3_large_pretrained-H2 | 0.0001 | 4 / 9 | 0.9053 | 0.9049 | 0.6181 | 0.5833 | 0.7441 | +0.3216 | 212.5 | 907.6 | 0 |
| mobilenet_v3_large_pretrained-H3 | 0.0002 | 4 / 9 | 0.9192 | 0.9180 | 0.6246 | 0.5870 | 0.7525 | +0.3310 | 253.5 | 833.5 | 0 |
| efficientnet_b0_pretrained-H1 | 5e-05 | 8 / 13 | 0.9387 | 0.9396 | 0.5793 | 0.5552 | 0.7474 | +0.3844 | 328.6 | 1554.6 | 0 |
| efficientnet_b0_pretrained-H2 | 0.0001 | 6 / 11 | 0.9471 | 0.9484 | 0.5696 | 0.5429 | 0.7456 | +0.4055 | 272.5 | 1600.9 | 0 |
| efficientnet_b0_pretrained-H3 | 0.0002 | 6 / 11 | 0.9499 | 0.9507 | 0.5825 | 0.5551 | 0.7529 | +0.3955 | 275.1 | 1554.3 | 0 |
| mobilenet_v3_small_scratch-H1 | 5e-05 | 1 / 6 | 0.2006 | 0.0668 | 0.2977 | 0.0918 | 0.0793 | -0.0249 | 130.3 | 452.8 | 0 |
| mobilenet_v3_small_scratch-H2 | 0.0001 | 1 / 6 | 0.2006 | 0.0668 | 0.2977 | 0.0918 | 0.0793 | -0.0249 | 128.5 | 473.8 | 0 |
| mobilenet_v3_small_scratch-H3 | 0.0002 | 1 / 6 | 0.2006 | 0.0668 | 0.2977 | 0.0918 | 0.0793 | -0.0249 | 127.6 | 381.8 | 0 |

The gap is TrashNet minus RealWaste macro F1. Times exclude checkpoint I/O.

## Configuration selected per model

- waste_cnn: H3 scored 0.5044. The grid spanned 5.14 percentage points for this model.
- mobilenet_v3_small_pretrained: H3 scored 0.7270. The grid spanned 1.08 percentage points for this model.
- mobilenet_v3_large_pretrained: H3 scored 0.7525. The grid spanned 0.84 percentage points for this model.
- efficientnet_b0_pretrained: H3 scored 0.7529. The grid spanned 0.73 percentage points for this model.
- mobilenet_v3_small_scratch: H1 scored 0.0793. The grid spanned 0.00 percentage points for this model.

## MobileNetV3-Small at matched rates

| Slot | Pretrained minus scratch mean F1 (pp) | Pretrained epochs | Scratch epochs |
| --- | ---: | ---: | ---: |
| H1 | +63.68 | 26 | 6 |
| H2 | +63.71 | 13 | 6 |
| H3 | +64.77 | 10 | 6 |

MobileNetV3-Small initialization comparisons should use matched learning-rate slots. The respective best configurations may use different rates, and validation-based stopping can yield different realized update counts even at matched settings. These seed-42 validation results support per-model configuration selection.

Per-class metrics and confusion counts are in metrics.json. The reference P2/L0 run was reused for the exactly equivalent pretrained MobileNetV3-Small center-rate slot.
