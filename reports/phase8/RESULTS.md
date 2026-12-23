# Phase 8 FP32 real-time benchmark

Measured on one local host for a hypothetical conveyor classification budget. Timings apply to this machine and configuration. They do not estimate embedded-device performance, webcam FPS or deployed conveyor throughput.

Seed-42 checkpoint latency is paired with existing three-seed validation macro F1. Every configuration was timed separately. Shapes and compute estimates can match even when measured latency differs.

Three repetitions each contribute 300 observations after 50 excluded warmups. Table statistics pool the 900 observations. Repeat-level p95 values are also reported. CPU thread settings are separate conditions. Targets use the pooled end-to-end p95 including equality.

Decode uses cached encoded bytes. End-to-end timing is measured directly and includes decode, P2, input transfer to CUDA when applicable, inference, and softmax plus host-visible class and confidence. It excludes disk I/O, capture, queueing and model startup. Reported sequential throughput is 1,000 divided by mean milliseconds. Stage throughput is a reciprocal cost, not whole-pipeline throughput.

## Targets and validation performance

| Code | Configuration | TrashNet F1 | RealWaste F1 | Primary p95 | Primary target | Secondary p95 | Secondary target | CUDA p95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WC | WasteCNN, original | 0.7133 | 0.2302 | 38.702 ms | PASS | 72.356 ms | FAIL | 15.788 ms |
| MS | MobileNetV3-Small pretrained, original | 0.9209 | 0.5130 | 25.637 ms | PASS | 22.172 ms | PASS | 23.483 ms |
| ML | MobileNetV3-Large pretrained, original | 0.9366 | 0.5603 | 36.639 ms | PASS | 36.977 ms | PASS | 24.709 ms |
| EB | EfficientNet-B0 pretrained, original | 0.9515 | 0.5362 | 51.242 ms | PASS | 70.019 ms | FAIL | 29.159 ms |
| SC | MobileNetV3-Small scratch, original | 0.0684 | 0.0625 | 25.553 ms | PASS | 22.163 ms | PASS | 22.942 ms |
| WC-C | WasteCNN, control | 0.7516 | 0.2124 | 37.637 ms | PASS | 70.589 ms | FAIL | 15.471 ms |
| WC-10 | WasteCNN, 10% | 0.6781 | 0.3088 | 37.900 ms | PASS | 76.872 ms | FAIL | 17.105 ms |
| WC-25 | WasteCNN, 25% | 0.6681 | 0.3146 | 37.482 ms | PASS | 74.234 ms | FAIL | 8.681 ms |
| WC-50 | WasteCNN, 50% | 0.6696 | 0.3162 | 23.986 ms | PASS | 48.806 ms | PASS | 7.662 ms |
| ML-C | MobileNetV3-Large pretrained, control | 0.9436 | 0.5487 | 23.415 ms | PASS | 25.756 ms | PASS | 16.480 ms |
| ML-10 | MobileNetV3-Large pretrained, 10% | 0.9396 | 0.7359 | 23.193 ms | PASS | 24.902 ms | PASS | 15.547 ms |
| ML-25 | MobileNetV3-Large pretrained, 25% | 0.9429 | 0.7741 | 23.282 ms | PASS | 28.962 ms | PASS | 17.918 ms |
| ML-50 | MobileNetV3-Large pretrained, 50% | 0.9407 | 0.7733 | 25.360 ms | PASS | 29.451 ms | PASS | 17.827 ms |

## Primary CPU (4 host intra-op threads)

| Code | Stage | Mean ms | Median ms | p95 ms | Sample SD ms | Images/s |
| --- | --- | --- | --- | --- | --- | --- |
| WC | Decode + P2 | 6.587 | 5.623 | 10.736 | 2.490 | 151.814 |
| WC | Inference | 25.079 | 26.042 | 28.778 | 3.914 | 39.874 |
| WC | Postprocess | 0.104 | 0.104 | 0.142 | 0.025 | 9656.580 |
| WC | End to end | 31.745 | 32.178 | 38.702 | 5.682 | 31.501 |
| MS | Decode + P2 | 6.539 | 5.825 | 10.003 | 2.277 | 152.937 |
| MS | Inference | 14.806 | 14.636 | 16.583 | 4.841 | 67.540 |
| MS | Postprocess | 0.106 | 0.106 | 0.142 | 0.027 | 9396.033 |
| MS | End to end | 21.154 | 20.848 | 25.637 | 2.739 | 47.272 |
| ML | Decode + P2 | 6.592 | 5.842 | 9.798 | 2.586 | 151.696 |
| ML | Inference | 25.260 | 25.327 | 27.456 | 1.599 | 39.588 |
| ML | Postprocess | 0.105 | 0.105 | 0.146 | 0.023 | 9491.779 |
| ML | End to end | 31.977 | 31.716 | 36.639 | 2.767 | 31.272 |
| EB | Decode + P2 | 6.416 | 5.814 | 9.640 | 2.171 | 155.849 |
| EB | Inference | 39.784 | 39.764 | 42.815 | 2.268 | 25.136 |
| EB | Postprocess | 0.105 | 0.104 | 0.142 | 0.032 | 9523.245 |
| EB | End to end | 46.292 | 45.869 | 51.242 | 3.699 | 21.602 |
| SC | Decode + P2 | 6.270 | 5.403 | 9.779 | 2.173 | 159.488 |
| SC | Inference | 14.697 | 14.750 | 16.570 | 1.549 | 68.039 |
| SC | Postprocess | 0.104 | 0.105 | 0.141 | 0.022 | 9575.466 |
| SC | End to end | 21.031 | 20.711 | 25.553 | 2.721 | 47.549 |
| WC-C | Decode + P2 | 6.453 | 5.650 | 9.938 | 2.265 | 154.973 |
| WC-C | Inference | 25.808 | 25.759 | 28.296 | 3.734 | 38.748 |
| WC-C | Postprocess | 0.109 | 0.106 | 0.158 | 0.029 | 9211.138 |
| WC-C | End to end | 32.403 | 31.996 | 37.637 | 3.269 | 30.862 |
| WC-10 | Decode + P2 | 6.507 | 5.832 | 9.969 | 2.290 | 153.682 |
| WC-10 | Inference | 25.809 | 25.929 | 28.201 | 2.416 | 38.746 |
| WC-10 | Postprocess | 0.107 | 0.106 | 0.145 | 0.029 | 9341.953 |
| WC-10 | End to end | 32.417 | 31.999 | 37.900 | 3.731 | 30.848 |
| WC-25 | Decode + P2 | 6.524 | 5.917 | 9.940 | 2.264 | 153.285 |
| WC-25 | Inference | 25.880 | 25.929 | 28.117 | 1.766 | 38.640 |
| WC-25 | Postprocess | 0.106 | 0.105 | 0.142 | 0.025 | 9442.276 |
| WC-25 | End to end | 32.607 | 32.051 | 37.482 | 3.617 | 30.668 |
| WC-50 | Decode + P2 | 4.167 | 4.271 | 6.341 | 1.542 | 239.981 |
| WC-50 | Inference | 15.596 | 15.918 | 18.091 | 2.783 | 64.117 |
| WC-50 | Postprocess | 0.076 | 0.074 | 0.103 | 0.014 | 13230.508 |
| WC-50 | End to end | 19.914 | 19.448 | 23.986 | 3.722 | 50.215 |
| ML-C | Decode + P2 | 4.003 | 4.152 | 5.982 | 1.319 | 249.829 |
| ML-C | Inference | 15.495 | 15.470 | 18.345 | 1.667 | 64.536 |
| ML-C | Postprocess | 0.074 | 0.073 | 0.090 | 0.028 | 13593.565 |
| ML-C | End to end | 19.522 | 19.347 | 23.415 | 2.187 | 51.224 |
| ML-10 | Decode + P2 | 4.032 | 3.847 | 6.096 | 1.379 | 248.006 |
| ML-10 | Inference | 15.699 | 15.718 | 18.043 | 1.499 | 63.699 |
| ML-10 | Postprocess | 0.072 | 0.073 | 0.090 | 0.014 | 13831.726 |
| ML-10 | End to end | 19.816 | 19.697 | 23.193 | 2.089 | 50.464 |
| ML-25 | Decode + P2 | 4.024 | 3.804 | 6.109 | 1.388 | 248.493 |
| ML-25 | Inference | 15.651 | 15.666 | 17.932 | 2.067 | 63.893 |
| ML-25 | Postprocess | 0.073 | 0.073 | 0.094 | 0.012 | 13690.691 |
| ML-25 | End to end | 19.795 | 19.525 | 23.282 | 2.270 | 50.517 |
| ML-50 | Decode + P2 | 4.200 | 4.087 | 6.245 | 1.375 | 238.102 |
| ML-50 | Inference | 17.071 | 16.941 | 19.945 | 2.963 | 58.579 |
| ML-50 | Postprocess | 0.076 | 0.074 | 0.101 | 0.015 | 13090.833 |
| ML-50 | End to end | 21.277 | 20.943 | 25.360 | 2.456 | 46.998 |

| Code | End-to-end p95 by repetition (ms) |
| --- | --- |
| WC | 39.458, 38.753, 38.260 |
| MS | 26.492, 25.195, 24.813 |
| ML | 36.900, 36.007, 36.519 |
| EB | 51.295, 50.701, 51.523 |
| SC | 26.284, 25.323, 25.149 |
| WC-C | 38.072, 37.531, 37.314 |
| WC-10 | 38.353, 37.399, 37.643 |
| WC-25 | 37.541, 37.926, 36.925 |
| WC-50 | 23.605, 22.955, 32.567 |
| ML-C | 23.887, 22.873, 22.314 |
| ML-10 | 23.019, 23.213, 23.013 |
| ML-25 | 23.466, 23.704, 22.824 |
| ML-50 | 25.961, 25.115, 24.919 |

## Secondary CPU (1 host intra-op threads)

| Code | Stage | Mean ms | Median ms | p95 ms | Sample SD ms | Images/s |
| --- | --- | --- | --- | --- | --- | --- |
| WC | Decode + P2 | 5.696 | 5.589 | 8.767 | 1.970 | 175.565 |
| WC | Inference | 53.176 | 52.163 | 65.624 | 6.454 | 18.805 |
| WC | Postprocess | 0.093 | 0.090 | 0.140 | 0.027 | 10748.104 |
| WC | End to end | 59.044 | 58.271 | 72.356 | 7.876 | 16.937 |
| MS | Decode + P2 | 5.609 | 5.569 | 8.470 | 1.893 | 178.298 |
| MS | Inference | 12.016 | 11.706 | 15.127 | 2.818 | 83.221 |
| MS | Postprocess | 0.093 | 0.090 | 0.138 | 0.033 | 10700.248 |
| MS | End to end | 17.658 | 17.406 | 22.172 | 2.747 | 56.633 |
| ML | Decode + P2 | 5.710 | 5.717 | 8.491 | 1.806 | 175.118 |
| ML | Inference | 24.588 | 24.118 | 29.974 | 2.334 | 40.670 |
| ML | Postprocess | 0.095 | 0.090 | 0.138 | 0.031 | 10561.843 |
| ML | End to end | 30.627 | 30.071 | 36.977 | 4.138 | 32.650 |
| EB | Decode + P2 | 5.691 | 5.706 | 8.885 | 1.975 | 175.728 |
| EB | Inference | 49.445 | 47.739 | 62.602 | 5.765 | 20.224 |
| EB | Postprocess | 0.093 | 0.089 | 0.143 | 0.029 | 10760.749 |
| EB | End to end | 55.376 | 53.666 | 70.019 | 6.592 | 18.058 |
| SC | Decode + P2 | 5.594 | 5.529 | 8.579 | 1.884 | 178.752 |
| SC | Inference | 11.983 | 11.707 | 15.083 | 1.437 | 83.454 |
| SC | Postprocess | 0.093 | 0.089 | 0.141 | 0.033 | 10758.549 |
| SC | End to end | 17.859 | 17.720 | 22.163 | 3.181 | 55.995 |
| WC-C | Decode + P2 | 5.666 | 5.609 | 8.516 | 2.053 | 176.487 |
| WC-C | Inference | 53.643 | 52.754 | 63.103 | 5.611 | 18.642 |
| WC-C | Postprocess | 0.094 | 0.090 | 0.143 | 0.039 | 10603.967 |
| WC-C | End to end | 59.281 | 58.573 | 70.589 | 6.005 | 16.869 |
| WC-10 | Decode + P2 | 5.784 | 5.724 | 9.049 | 2.033 | 172.888 |
| WC-10 | Inference | 55.339 | 53.516 | 68.524 | 7.573 | 18.070 |
| WC-10 | Postprocess | 0.098 | 0.093 | 0.152 | 0.034 | 10180.558 |
| WC-10 | End to end | 61.249 | 60.142 | 76.872 | 7.988 | 16.327 |
| WC-25 | Decode + P2 | 4.981 | 4.805 | 8.473 | 1.943 | 200.758 |
| WC-25 | Inference | 46.808 | 44.803 | 66.260 | 10.251 | 21.364 |
| WC-25 | Postprocess | 0.086 | 0.079 | 0.131 | 0.039 | 11570.086 |
| WC-25 | End to end | 51.858 | 49.095 | 74.234 | 11.539 | 19.283 |
| WC-50 | Decode + P2 | 4.075 | 4.210 | 6.250 | 1.372 | 245.393 |
| WC-50 | Inference | 37.795 | 37.326 | 43.226 | 2.925 | 26.459 |
| WC-50 | Postprocess | 0.072 | 0.065 | 0.098 | 0.026 | 13794.668 |
| WC-50 | End to end | 42.052 | 41.885 | 48.806 | 4.475 | 23.780 |
| ML-C | Decode + P2 | 4.079 | 4.185 | 6.288 | 1.336 | 245.144 |
| ML-C | Inference | 17.473 | 17.109 | 20.397 | 1.524 | 57.232 |
| ML-C | Postprocess | 0.072 | 0.065 | 0.097 | 0.016 | 13923.526 |
| ML-C | End to end | 21.658 | 21.435 | 25.756 | 2.795 | 46.172 |
| ML-10 | Decode + P2 | 4.049 | 4.106 | 6.137 | 1.352 | 246.948 |
| ML-10 | Inference | 17.426 | 17.108 | 20.164 | 1.310 | 57.386 |
| ML-10 | Postprocess | 0.071 | 0.064 | 0.096 | 0.017 | 14081.158 |
| ML-10 | End to end | 21.497 | 21.346 | 24.902 | 1.968 | 46.519 |
| ML-25 | Decode + P2 | 4.145 | 4.399 | 6.409 | 1.499 | 241.253 |
| ML-25 | Inference | 18.432 | 17.158 | 23.328 | 4.737 | 54.252 |
| ML-25 | Postprocess | 0.077 | 0.065 | 0.109 | 0.047 | 13045.747 |
| ML-25 | End to end | 22.745 | 21.604 | 28.962 | 5.493 | 43.966 |
| ML-50 | Decode + P2 | 4.525 | 4.640 | 6.869 | 1.518 | 220.982 |
| ML-50 | Inference | 19.569 | 19.199 | 23.533 | 2.124 | 51.100 |
| ML-50 | Postprocess | 0.078 | 0.073 | 0.104 | 0.039 | 12794.050 |
| ML-50 | End to end | 24.381 | 24.049 | 29.451 | 3.022 | 41.015 |

| Code | End-to-end p95 by repetition (ms) |
| --- | --- |
| WC | 71.554, 72.008, 73.957 |
| MS | 22.618, 20.872, 23.469 |
| ML | 36.307, 36.344, 38.323 |
| EB | 71.887, 63.621, 70.513 |
| SC | 23.934, 21.486, 21.513 |
| WC-C | 66.918, 68.295, 74.100 |
| WC-10 | 76.178, 75.740, 77.317 |
| WC-25 | 76.809, 77.592, 50.383 |
| WC-50 | 48.881, 49.382, 48.301 |
| ML-C | 25.575, 25.536, 25.834 |
| ML-10 | 25.210, 24.679, 24.512 |
| ML-25 | 25.600, 26.705, 48.286 |
| ML-50 | 27.547, 30.303, 30.296 |

## CUDA (4 host intra-op threads)

| Code | Stage | Mean ms | Median ms | p95 ms | Sample SD ms | Images/s |
| --- | --- | --- | --- | --- | --- | --- |
| WC | Decode + P2 | 6.318 | 5.732 | 9.790 | 2.256 | 158.286 |
| WC | Inference | 3.323 | 2.428 | 5.938 | 1.855 | 300.893 |
| WC | Postprocess | 0.514 | 0.401 | 1.062 | 0.274 | 1945.641 |
| WC | End to end | 10.421 | 10.496 | 15.788 | 3.297 | 95.961 |
| MS | Decode + P2 | 6.777 | 6.044 | 10.411 | 2.591 | 147.554 |
| MS | Inference | 11.677 | 11.725 | 13.288 | 1.192 | 85.636 |
| MS | Postprocess | 0.414 | 0.418 | 0.544 | 0.074 | 2413.517 |
| MS | End to end | 19.252 | 18.877 | 23.483 | 2.872 | 51.944 |
| ML | Decode + P2 | 6.482 | 5.878 | 9.804 | 2.207 | 154.269 |
| ML | Inference | 13.409 | 13.422 | 15.162 | 1.232 | 74.577 |
| ML | Postprocess | 0.396 | 0.393 | 0.505 | 0.073 | 2527.775 |
| ML | End to end | 20.774 | 20.373 | 24.709 | 3.348 | 48.137 |
| EB | Decode + P2 | 6.509 | 5.699 | 9.989 | 2.288 | 153.638 |
| EB | Inference | 17.523 | 17.531 | 19.759 | 1.704 | 57.066 |
| EB | Postprocess | 0.397 | 0.394 | 0.514 | 0.073 | 2521.433 |
| EB | End to end | 24.698 | 24.531 | 29.159 | 3.681 | 40.490 |
| SC | Decode + P2 | 6.410 | 5.751 | 9.780 | 2.341 | 156.014 |
| SC | Inference | 11.771 | 11.824 | 13.545 | 1.126 | 84.955 |
| SC | Postprocess | 0.416 | 0.419 | 0.544 | 0.079 | 2403.455 |
| SC | End to end | 18.999 | 18.693 | 22.942 | 3.036 | 52.635 |
| WC-C | Decode + P2 | 6.415 | 5.527 | 9.765 | 3.030 | 155.891 |
| WC-C | Inference | 3.191 | 2.164 | 5.960 | 1.797 | 313.333 |
| WC-C | Postprocess | 0.493 | 0.390 | 1.049 | 0.248 | 2030.290 |
| WC-C | End to end | 10.178 | 10.417 | 15.471 | 2.994 | 98.250 |
| WC-10 | Decode + P2 | 6.938 | 6.234 | 10.762 | 2.433 | 144.142 |
| WC-10 | Inference | 3.711 | 2.820 | 6.370 | 2.359 | 269.502 |
| WC-10 | Postprocess | 0.569 | 0.449 | 1.121 | 0.329 | 1756.029 |
| WC-10 | End to end | 11.415 | 11.146 | 17.105 | 3.765 | 87.604 |
| WC-25 | Decode + P2 | 4.052 | 4.211 | 6.286 | 1.706 | 246.778 |
| WC-25 | Inference | 1.393 | 1.194 | 2.587 | 0.567 | 718.127 |
| WC-25 | Postprocess | 0.268 | 0.243 | 0.412 | 0.090 | 3725.897 |
| WC-25 | End to end | 5.917 | 6.023 | 8.681 | 2.032 | 169.007 |
| WC-50 | Decode + P2 | 3.819 | 3.744 | 5.837 | 1.393 | 261.883 |
| WC-50 | Inference | 1.237 | 1.119 | 2.001 | 0.335 | 808.679 |
| WC-50 | Postprocess | 0.246 | 0.235 | 0.319 | 0.053 | 4062.213 |
| WC-50 | End to end | 5.456 | 5.481 | 7.662 | 1.467 | 183.270 |
| ML-C | Decode + P2 | 4.082 | 4.180 | 6.185 | 1.424 | 244.973 |
| ML-C | Inference | 8.745 | 8.482 | 10.846 | 1.070 | 114.349 |
| ML-C | Postprocess | 0.258 | 0.250 | 0.333 | 0.058 | 3874.884 |
| ML-C | End to end | 13.246 | 13.197 | 16.480 | 1.917 | 75.497 |
| ML-10 | Decode + P2 | 3.925 | 3.852 | 5.807 | 1.328 | 254.780 |
| ML-10 | Inference | 8.539 | 8.339 | 10.270 | 0.948 | 117.107 |
| ML-10 | Postprocess | 0.251 | 0.242 | 0.328 | 0.051 | 3984.660 |
| ML-10 | End to end | 12.859 | 12.962 | 15.547 | 1.728 | 77.769 |
| ML-25 | Decode + P2 | 4.211 | 4.097 | 6.330 | 1.428 | 237.486 |
| ML-25 | Inference | 9.580 | 9.390 | 11.816 | 1.234 | 104.385 |
| ML-25 | Postprocess | 0.289 | 0.273 | 0.382 | 0.127 | 3457.174 |
| ML-25 | End to end | 14.317 | 14.162 | 17.918 | 2.202 | 69.847 |
| ML-50 | Decode + P2 | 4.309 | 4.214 | 6.553 | 1.532 | 232.070 |
| ML-50 | Inference | 9.397 | 9.226 | 11.675 | 1.230 | 106.420 |
| ML-50 | Postprocess | 0.282 | 0.271 | 0.381 | 0.052 | 3544.218 |
| ML-50 | End to end | 14.217 | 14.189 | 17.827 | 2.146 | 70.336 |

| Code | End-to-end p95 by repetition (ms) |
| --- | --- |
| WC | 12.168, 14.019, 17.414 |
| MS | 22.551, 23.864, 23.730 |
| ML | 24.639, 24.533, 24.927 |
| EB | 28.605, 29.324, 29.399 |
| SC | 21.836, 23.327, 23.488 |
| WC-C | 12.109, 13.045, 16.464 |
| WC-10 | 12.948, 16.372, 18.083 |
| WC-25 | 7.944, 7.935, 9.727 |
| WC-50 | 7.537, 7.619, 7.795 |
| ML-C | 14.950, 16.334, 17.394 |
| ML-10 | 14.969, 15.636, 15.737 |
| ML-25 | 17.732, 17.919, 18.107 |
| ML-50 | 17.105, 18.080, 18.004 |

## Storage and memory

Weights-only files contain the FP32 state dictionary, including buffers. The full checkpoint adds training state. CPU values are the sampled process working-set highs after warmup within each scenario. They include Python, libraries, cached images and earlier runtime allocations in the same candidate worker. The OS process-lifetime peak and pre-load working set are retained in each raw result. CUDA peaks represent PyTorch allocator bytes, including resident model weights, with allocated and reserved reported separately. CUDA driver context memory is outside these counters.

| Code | Params M | MACs M | Weights MiB | Training checkpoint MiB | CPU 4T RSS MiB | CPU 1T RSS MiB | CUDA host RSS MiB | CUDA allocated MiB | CUDA reserved MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WC | 0.390 | 736.986 | 1.501 | 4.575 | 571.5 | 573.9 | 983.9 | 22.4 | 44.0 |
| MS | 1.523 | 55.492 | 5.937 | 17.723 | 563.4 | 567.6 | 1005.7 | 25.6 | 40.0 |
| ML | 4.208 | 215.316 | 16.250 | 48.548 | 594.1 | 599.5 | 1094.8 | 40.3 | 58.0 |
| EB | 4.014 | 384.541 | 15.597 | 46.448 | 594.1 | 600.7 | 1084.2 | 34.2 | 58.0 |
| SC | 1.523 | 55.492 | 5.937 | 17.717 | 562.6 | 566.9 | 1005.7 | 25.6 | 40.0 |
| WC-C | 0.390 | 736.986 | 1.501 | 4.663 | 571.7 | 574.1 | 983.5 | 22.4 | 44.0 |
| WC-10 | 0.390 | 736.986 | 1.501 | 4.638 | 571.4 | 573.7 | 983.8 | 22.4 | 44.0 |
| WC-25 | 0.390 | 736.986 | 1.501 | 4.657 | 571.2 | 573.8 | 512.6 | 22.4 | 44.0 |
| WC-50 | 0.390 | 736.986 | 1.501 | 4.683 | 571.4 | 573.8 | 983.1 | 22.4 | 44.0 |
| ML-C | 4.208 | 215.316 | 16.250 | 48.673 | 593.8 | 600.0 | 1094.1 | 40.3 | 58.0 |
| ML-10 | 4.208 | 215.316 | 16.250 | 48.647 | 593.8 | 599.5 | 1092.9 | 40.3 | 58.0 |
| ML-25 | 4.208 | 215.316 | 16.250 | 48.667 | 594.0 | 599.6 | 1086.6 | 40.3 | 58.0 |
| ML-50 | 4.208 | 215.316 | 16.250 | 48.693 | 593.9 | 599.4 | 1093.5 | 40.3 | 58.0 |

## Interpretation

- **Primary CPU** fastest observed original p95 was MobileNetV3-Small scratch, original at 25.553 ms. The fewest parameters belonged to WasteCNN, original (38.702 ms), and the fewest MACs to MobileNetV3-Small pretrained, original (25.637 ms). The highest-MAC original was WasteCNN, original (38.702 ms).
- **Secondary CPU** fastest observed original p95 was MobileNetV3-Small scratch, original at 22.163 ms. The fewest parameters belonged to WasteCNN, original (72.356 ms), and the fewest MACs to MobileNetV3-Small pretrained, original (22.172 ms). The highest-MAC original was WasteCNN, original (72.356 ms).
- **CUDA** fastest observed original p95 was WasteCNN, original at 15.788 ms. The fewest parameters belonged to WasteCNN, original (15.788 ms), and the fewest MACs to MobileNetV3-Small pretrained, original (23.483 ms). The highest-MAC original was WasteCNN, original (15.788 ms).

MAC counts describe Conv2d and Linear dot products. Kernel implementation, memory traffic, decode and host or device overhead also contribute to latency. Similar configurations can rank differently under timing variation.

## Preliminary Pareto fronts

A point is dominated when another configuration is at least as good on every included objective and strictly better on at least one. Fronts use observed end-to-end p95, RealWaste validation macro F1, and, where listed, weights-only bytes. Small measured differences can change membership. Phase 9 will apply the frozen deployment selection rule.

| Scenario | Accuracy and latency | Accuracy, latency and size |
| --- | --- | --- |
| Primary CPU | ML-10, ML-25 | MS, EB, WC-50, ML-10, ML-25 |
| Secondary CPU | MS, SC, ML-10, ML-25 | MS, EB, SC, WC-50, ML-10, ML-25 |
| CUDA | WC-50, ML-10, ML-25, ML-50 | MS, EB, WC-50, ML-10, ML-25, ML-50 |

Plots are in this report directory. Raw repetitions are in each candidate's benchmark.json. Reproduction and timing definitions are in docs/PHASE8.md.
