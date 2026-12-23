# Phase 9 deployment model selection

The candidate table uses existing development validation metrics. F1 is mean ± sample training-seed SD with the 95% bootstrap interval for evaluation-sample uncertainty. Latency uses the accepted seed-42 checkpoint measured with the local FP32 Phase 8 protocol.

## Complete candidate table

| Code | Configuration | RealWaste F1 | TrashNet F1 | CPU primary p95 ms | Primary | CPU 1T p95 ms | Secondary | CUDA p95 ms | Weights MiB | Parameters | MACs | Adaptation fraction | Pareto status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WC | WasteCNN, original | 0.2302 ± 0.0516 [0.2062, 0.2526] | 0.7133 ± 0.0437 [0.6737, 0.7483] | 38.702 | PASS | 72.356 | FAIL | 15.788 | 1.501 | 390181 | 736986368 | Original | Dominated |
| MS | MobileNetV3-Small pretrained, original | 0.5130 ± 0.0183 [0.4734, 0.5484] | 0.9209 ± 0.0078 [0.8985, 0.9427] | 25.637 | PASS | 22.172 | PASS | 23.483 | 5.937 | 1522981 | 55491520 | Original | Non-dominated |
| ML | MobileNetV3-Large pretrained, original | 0.5603 ± 0.0321 [0.5229, 0.5941] | 0.9366 ± 0.0165 [0.9156, 0.9561] | 36.639 | PASS | 36.977 | PASS | 24.709 | 16.250 | 4208437 | 215316160 | Original | Dominated |
| EB | EfficientNet-B0 pretrained, original | 0.5362 ± 0.0380 [0.4992, 0.5672] | 0.9515 ± 0.0070 [0.9331, 0.9686] | 51.242 | PASS | 70.019 | FAIL | 29.159 | 15.597 | 4013953 | 384541152 | Original | Non-dominated |
| SC | MobileNetV3-Small scratch, original | 0.0625 ± 0.0253 [0.0567, 0.0680] | 0.0684 ± 0.0013 [0.0607, 0.0758] | 25.553 | PASS | 22.163 | PASS | 22.942 | 5.937 | 1522981 | 55491520 | Original | Dominated |
| WC-C | WasteCNN, control | 0.2124 ± 0.0303 [0.1876, 0.2353] | 0.7516 ± 0.0398 [0.7101, 0.7885] | 37.637 | PASS | 70.589 | FAIL | 15.471 | 1.501 | 390181 | 736986368 | 0 | Dominated |
| WC-10 | WasteCNN, 10% | 0.3088 ± 0.0311 [0.2810, 0.3364] | 0.6781 ± 0.0321 [0.6314, 0.7184] | 37.900 | PASS | 76.872 | FAIL | 17.105 | 1.501 | 390181 | 736986368 | 0.1 | Dominated |
| WC-25 | WasteCNN, 25% | 0.3146 ± 0.0334 [0.2870, 0.3412] | 0.6681 ± 0.0295 [0.6223, 0.7090] | 37.482 | PASS | 74.234 | FAIL | 8.681 | 1.501 | 390181 | 736986368 | 0.25 | Dominated |
| WC-50 | WasteCNN, 50% | 0.3162 ± 0.0235 [0.2877, 0.3434] | 0.6696 ± 0.0420 [0.6243, 0.7093] | 23.986 | PASS | 48.806 | PASS | 7.662 | 1.501 | 390181 | 736986368 | 0.5 | Non-dominated |
| ML-C | MobileNetV3-Large pretrained, control | 0.5487 ± 0.0231 [0.5130, 0.5815] | 0.9436 ± 0.0039 [0.9234, 0.9630] | 23.415 | PASS | 25.756 | PASS | 16.480 | 16.250 | 4208437 | 215316160 | 0 | Dominated |
| ML-10 | MobileNetV3-Large pretrained, 10% | 0.7359 ± 0.0249 [0.7039, 0.7657] | 0.9396 ± 0.0071 [0.9173, 0.9598] | 23.193 | PASS | 24.902 | PASS | 15.547 | 16.250 | 4208437 | 215316160 | 0.1 | Non-dominated |
| ML-25 | MobileNetV3-Large pretrained, 25% | 0.7741 ± 0.0307 [0.7447, 0.8036] | 0.9429 ± 0.0067 [0.9227, 0.9615] | 23.282 | PASS | 28.962 | PASS | 17.918 | 16.250 | 4208437 | 215316160 | 0.25 | Non-dominated |
| ML-50 | MobileNetV3-Large pretrained, 50% | 0.7733 ± 0.0314 [0.7439, 0.8012] | 0.9407 ± 0.0023 [0.9193, 0.9599] | 25.360 | PASS | 29.451 | PASS | 17.827 | 16.250 | 4208437 | 215316160 | 0.5 | Dominated |

## V3 execution trace

1. Applied the 100 ms primary p95 ceiling. Excluded: None.
2. Ranked eligible configurations by three-seed RealWaste F1: ML-25, ML-50, ML-10, ML, ML-C, EB, MS, WC-50, WC-25, WC-10, WC, WC-C, SC.
3. The best RealWaste mean was 0.774058. The 0.01 margin retained every candidate at or above 0.764058.
4. Ordered the accuracy shortlist by increasing primary p95: ML-25, ML-50. Fastest p95: 23.282 ms.
5. The 5% storage-tiebreak pool uses a cutoff of 24.446 ms: ML-25. The selected configuration is **MobileNetV3-Large pretrained, 25%**.

The one-percentage-point margin denotes engineering eligibility. It does not establish statistical equivalence. The selected model meets the hypothetical primary latency requirement and leads under the frozen accuracy and latency rule. These local results do not estimate performance on an embedded device or an independent final test.

## Pareto frontier

The frontier maximizes RealWaste validation F1 and minimizes both primary p95 and exact exported bytes. A dominator is at least as good in all three objectives and strictly better on at least one.

Non-dominated: MS, EB, WC-50, ML-10, ML-25.
Dominated: WC, ML, SC, WC-C, WC-10, WC-25, ML-C, ML-50.

| Dominated configuration | Dominating configurations |
| --- | --- |
| WC | WC-10, WC-25, WC-50 |
| ML | ML-10, ML-25, ML-50 |
| SC | WC-50 |
| WC-C | WC-25, WC-50 |
| WC-10 | WC-25, WC-50 |
| WC-25 | WC-50 |
| ML-C | ML-10, ML-25 |
| ML-50 | ML-25 |

## Selected seed-42 deployment artifact

| Domain | Selected checkpoint macro F1 | Three-seed macro F1 |
| --- | --- | --- |
| realwaste | 0.809281 | 0.7741 ± 0.0307 [0.7447, 0.8036] |
| trashnet | 0.937976 | 0.9429 ± 0.0067 [0.9227, 0.9615] |

The weights-only file is 17,038,863 bytes. CPU and CUDA each checked five raw FP32 logits on 350 supported validation photographs with atol=1e-06, rtol=1e-05 and identical top-1 classes. The exported CPU primary p95 was 41.177 ms from 900 measured observations.

The deployment manifest records the selected checkpoint and fingerprints. The Phase 12 manifest freezes all 39 best checkpoints by reference and SHA-256. Commands and timing definitions are in docs/PHASE9.md.
