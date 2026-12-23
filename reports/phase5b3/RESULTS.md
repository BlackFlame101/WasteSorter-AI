# Phase 5B.3 architecture evaluation

## Seed results

| Model | TN Acc | TN F1 | TN wF1 | RW Acc | RW F1 | RW wF1 | Mean F1 | Gap | Best epoch | Epochs | Updates | Seconds | Peak MiB | AMP skips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| waste_cnn-42 (reused) | 0.7549 | 0.7487 | 0.7500 | 0.3058 | 0.2600 | 0.2713 | 0.5044 | 0.4887 | 28.0000 | 30.0000 | 1590.0000 | 656.0304 | 708.6689 | 0.0000 |
| waste_cnn-123 | 0.6713 | 0.6644 | 0.6625 | 0.2460 | 0.1706 | 0.1918 | 0.4175 | 0.4938 | 7.0000 | 12.0000 | 636.0000 | 369.4728 | 708.6689 | 0.0000 |
| waste_cnn-2027 | 0.7326 | 0.7267 | 0.7281 | 0.3528 | 0.2599 | 0.2785 | 0.4933 | 0.4669 | 13.0000 | 18.0000 | 954.0000 | 542.5924 | 708.6689 | 0.0000 |
| mobilenet_v3_small_pretrained-42 (reused) | 0.9304 | 0.9298 | 0.9304 | 0.5550 | 0.5241 | 0.5504 | 0.7270 | 0.4058 | 5.0000 | 10.0000 | 530.0000 | 202.4765 | 377.4902 | 0.0000 |
| mobilenet_v3_small_pretrained-123 | 0.9164 | 0.9173 | 0.9165 | 0.5631 | 0.5230 | 0.5516 | 0.7201 | 0.3942 | 4.0000 | 9.0000 | 477.0000 | 272.3305 | 359.4658 | 0.0000 |
| mobilenet_v3_small_pretrained-2027 | 0.9164 | 0.9155 | 0.9166 | 0.5243 | 0.4918 | 0.5161 | 0.7037 | 0.4237 | 6.0000 | 11.0000 | 583.0000 | 330.5605 | 377.7637 | 0.0000 |
| mobilenet_v3_large_pretrained-42 (reused) | 0.9192 | 0.9180 | 0.9191 | 0.6246 | 0.5870 | 0.6088 | 0.7525 | 0.3310 | 4.0000 | 9.0000 | 477.0000 | 253.5162 | 833.5044 | 0.0000 |
| mobilenet_v3_large_pretrained-123 | 0.9499 | 0.9492 | 0.9497 | 0.5906 | 0.5692 | 0.5830 | 0.7592 | 0.3800 | 7.0000 | 12.0000 | 636.0000 | 374.3563 | 858.3208 | 0.0000 |
| mobilenet_v3_large_pretrained-2027 | 0.9415 | 0.9426 | 0.9414 | 0.5631 | 0.5247 | 0.5566 | 0.7336 | 0.4179 | 5.0000 | 10.0000 | 530.0000 | 312.8106 | 907.0024 | 0.0000 |
| efficientnet_b0_pretrained-42 (reused) | 0.9499 | 0.9507 | 0.9500 | 0.5825 | 0.5551 | 0.5787 | 0.7529 | 0.3955 | 6.0000 | 11.0000 | 583.0000 | 275.0622 | 1554.3394 | 0.0000 |
| efficientnet_b0_pretrained-123 | 0.9443 | 0.9450 | 0.9441 | 0.5858 | 0.5609 | 0.5853 | 0.7529 | 0.3840 | 8.0000 | 13.0000 | 689.0000 | 413.3521 | 1556.0376 | 0.0000 |
| efficientnet_b0_pretrained-2027 | 0.9582 | 0.9588 | 0.9582 | 0.5097 | 0.4924 | 0.5179 | 0.7256 | 0.4664 | 4.0000 | 9.0000 | 477.0000 | 273.6505 | 1600.4019 | 0.0000 |
| mobilenet_v3_small_scratch-42 (reused) | 0.2006 | 0.0668 | 0.0670 | 0.2977 | 0.0918 | 0.1366 | 0.0793 | -0.0249 | 1.0000 | 6.0000 | 318.0000 | 130.3292 | 452.8271 | 0.0000 |
| mobilenet_v3_small_scratch-123 | 0.2089 | 0.0691 | 0.0722 | 0.1359 | 0.0479 | 0.0325 | 0.0585 | 0.0213 | 1.0000 | 6.0000 | 318.0000 | 189.1334 | 361.1670 | 0.0000 |
| mobilenet_v3_small_scratch-2027 | 0.2089 | 0.0691 | 0.0722 | 0.1359 | 0.0479 | 0.0325 | 0.0585 | 0.0213 | 1.0000 | 6.0000 | 318.0000 | 177.9182 | 378.8828 | 0.0000 |

## Mean ± sample standard deviation

| Model | TN Acc | TN F1 | TN wF1 | RW Acc | RW F1 | RW wF1 | Mean F1 | Gap | Best epoch | Epochs | Updates | Seconds | Peak MiB | AMP skips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| waste_cnn | 0.7196 ± 0.0433 | 0.7133 ± 0.0437 | 0.7136 ± 0.0455 | 0.3015 ± 0.0535 | 0.2302 ± 0.0516 | 0.2472 ± 0.0481 | 0.4717 ± 0.0473 | 0.4831 ± 0.0143 | 16.0000 ± 10.8167 | 20.0000 ± 9.1652 | 1060.0000 ± 485.7530 | 522.6985 ± 144.3109 | 708.6689 ± 0.0000 | 0.0000 ± 0.0000 |
| mobilenet_v3_small_pretrained | 0.9211 ± 0.0080 | 0.9209 ± 0.0078 | 0.9212 ± 0.0080 | 0.5475 ± 0.0205 | 0.5130 ± 0.0183 | 0.5394 ± 0.0202 | 0.7169 ± 0.0120 | 0.4079 ± 0.0149 | 5.0000 ± 1.0000 | 10.0000 ± 1.0000 | 530.0000 ± 53.0000 | 268.4558 ± 64.1299 | 371.5732 ± 10.4862 | 0.0000 ± 0.0000 |
| mobilenet_v3_large_pretrained | 0.9369 ± 0.0158 | 0.9366 ± 0.0165 | 0.9367 ± 0.0158 | 0.5928 ± 0.0308 | 0.5603 ± 0.0321 | 0.5828 ± 0.0261 | 0.7484 ± 0.0133 | 0.3763 ± 0.0436 | 5.3333 ± 1.5275 | 10.3333 ± 1.5275 | 547.6667 ± 80.9588 | 313.5611 ± 60.4235 | 866.2759 ± 37.3892 | 0.0000 ± 0.0000 |
| efficientnet_b0_pretrained | 0.9508 ± 0.0070 | 0.9515 ± 0.0070 | 0.9508 ± 0.0071 | 0.5593 ± 0.0430 | 0.5362 ± 0.0380 | 0.5606 ± 0.0372 | 0.7438 ± 0.0158 | 0.4153 ± 0.0446 | 6.0000 ± 2.0000 | 11.0000 ± 2.0000 | 583.0000 ± 106.0000 | 320.6883 ± 80.2523 | 1570.2596 ± 26.1178 | 0.0000 ± 0.0000 |
| mobilenet_v3_small_scratch | 0.2061 ± 0.0048 | 0.0684 ± 0.0013 | 0.0705 ± 0.0030 | 0.1899 ± 0.0934 | 0.0625 ± 0.0253 | 0.0672 ± 0.0601 | 0.0654 ± 0.0120 | 0.0059 ± 0.0267 | 1.0000 ± 0.0000 | 6.0000 ± 0.0000 | 318.0000 ± 0.0000 | 165.7936 ± 31.2208 | 397.6257 ± 48.6196 | 0.0000 ± 0.0000 |

efficientnet_b0_pretrained has the highest mean TrashNet validation macro F1. mobilenet_v3_large_pretrained has the highest mean RealWaste validation macro F1.

Gap is TrashNet minus RealWaste macro F1. Per-class precision, recall, F1, and support for each seed, their means and sample SDs, and checkpoint references are in metrics.json.

## Matched-rate initialization control from Phase 5B.2

| LR | Pretrained mean F1 | Scratch mean F1 | Pretrained epochs | Scratch epochs |
| ---: | ---: | ---: | ---: | ---: |
| 5e-05 | 0.7161 | 0.0793 | 26 | 6 |
| 0.0001 | 0.7164 | 0.0793 | 13 | 6 |
| 0.0002 | 0.7270 | 0.0793 | 10 | 6 |

The matched-rate search used seed 42 and a common maximum budget. Early stopping produced different realized update counts. The multi-seed table uses independently selected rates for each architecture.

Seed 42 participated in hyperparameter selection. All scores are development validation estimates. The three-seed standard deviations describe seed variation. The mean differences alone do not establish statistical significance. No final architecture is selected here.
