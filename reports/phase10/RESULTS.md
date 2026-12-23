# Phase 10 calibration, unknown rejection and Grad-CAM

This development study uses the original WasteCNN seed-42 checkpoint and the selected MobileNetV3-Large seed-42 checkpoint with 25% RealWaste adaptation. C0 uses T=1. C1 fits on TrashNet supported validation and C2 on RealWaste supported validation. All threshold optimization uses validation predictions. Same-domain fitted results and all rejection rates are development estimates. Phase 10 recomputes validation logits in FP32, while checkpoint-selection metrics came from AMP validation. Use C0 from this run as the reference for calibration comparisons.

Deployment uses **C2**, temperature **1.34574132296** and threshold **0.49878698543175803**. Accept at confidence greater than or equal to the threshold.

## Calibration

| Model | Configuration | Domain | Temperature | NLL | ECE | Brier | Accuracy | Macro F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| waste_cnn | C0 | trashnet | 1.00000 | 0.7054 | 0.0598 | 0.3539 | 0.7549 | 0.7487 |
| waste_cnn | C0 | realwaste | 1.00000 | 5.5209 | 0.5629 | 1.2308 | 0.3058 | 0.2599 |
| waste_cnn | C1 | trashnet | 1.24786 | 0.6901 | 0.0516 | 0.3524 | 0.7549 | 0.7487 |
| waste_cnn | C1 | realwaste | 1.24786 | 4.5003 | 0.5311 | 1.1935 | 0.3058 | 0.2599 |
| waste_cnn | C2 | trashnet | 25.40936 | 1.4695 | 0.5201 | 0.7410 | 0.7549 | 0.7487 |
| waste_cnn | C2 | realwaste | 25.40936 | 1.5933 | 0.0569 | 0.7928 | 0.3058 | 0.2599 |
| deployment | C0 | trashnet | 1.00000 | 0.1853 | 0.0248 | 0.0981 | 0.9359 | 0.9353 |
| deployment | C0 | realwaste | 1.00000 | 0.6027 | 0.0669 | 0.2954 | 0.8188 | 0.8111 |
| deployment | C1 | trashnet | 1.15819 | 0.1824 | 0.0199 | 0.0968 | 0.9359 | 0.9353 |
| deployment | C1 | realwaste | 1.15819 | 0.5822 | 0.0575 | 0.2935 | 0.8188 | 0.8111 |
| deployment | C2 | trashnet | 1.34574 | 0.1857 | 0.0313 | 0.0968 | 0.9359 | 0.9353 |
| deployment | C2 | realwaste | 1.34574 | 0.5753 | 0.0601 | 0.2940 | 0.8188 | 0.8111 |

## Rejection

Every checkpoint/configuration has one shared threshold maximizing pooled validation unknown rejection under the pooled 95% correct retention constraint. Domain rates can fall below the pooled target. The category table keeps ambiguous examples separate from confirmed unsupported examples.

| Model | Config | Domain | Threshold | Correct retention | Supported coverage | Supported rejection | Accepted accuracy | Accepted macro F1 | Incorrect rejection | Unknown rejection | Unknown false acceptance | Below 30% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| waste_cnn | C0 | pooled | 0.500294512797 | 95.00% | 93.55% | 6.45% | 47.81% | 48.43% | 7.74% | 3.71% | 96.29% | Yes |
| waste_cnn | C0 | trashnet | 0.500294512797 | 94.46% | 90.81% | 9.19% | 78.53% | 77.36% | 20.45% | 41.46% | 58.54% | No |
| waste_cnn | C0 | realwaste | 0.500294512797 | 95.77% | 95.15% | 4.85% | 30.78% | 26.14% | 5.13% | 0.60% | 99.40% | Yes |
| waste_cnn | C1 | pooled | 0.460972456451 | 95.00% | 93.76% | 6.24% | 47.71% | 48.35% | 7.35% | 4.08% | 95.92% | Yes |
| waste_cnn | C1 | trashnet | 0.460972456451 | 94.10% | 90.53% | 9.47% | 78.46% | 77.32% | 20.45% | 46.34% | 53.66% | No |
| waste_cnn | C1 | realwaste | 0.460972456451 | 96.30% | 95.63% | 4.37% | 30.80% | 26.22% | 4.66% | 0.60% | 99.40% | Yes |
| waste_cnn | C2 | pooled | 0.214245529187 | 95.00% | 94.06% | 5.94% | 47.55% | 48.37% | 6.77% | 3.53% | 96.47% | Yes |
| waste_cnn | C2 | trashnet | 0.214245529187 | 94.46% | 90.25% | 9.75% | 79.01% | 77.95% | 22.73% | 43.90% | 56.10% | No |
| waste_cnn | C2 | realwaste | 0.214245529187 | 95.77% | 96.28% | 3.72% | 30.42% | 25.62% | 3.50% | 0.20% | 99.80% | Yes |
| deployment | C0 | pooled | 0.553874359458 | 95.01% | 92.73% | 7.27% | 88.30% | 88.35% | 21.48% | 21.89% | 78.11% | Yes |
| deployment | C0 | trashnet | 0.553874359458 | 98.21% | 96.66% | 3.34% | 95.10% | 94.98% | 26.09% | 26.83% | 73.17% | Yes |
| deployment | C0 | realwaste | 0.553874359458 | 92.89% | 90.45% | 9.55% | 84.08% | 83.45% | 20.54% | 21.49% | 78.51% | Yes |
| deployment | C1 | pooled | 0.522346085713 | 95.01% | 92.84% | 7.16% | 88.20% | 88.27% | 20.74% | 22.08% | 77.92% | Yes |
| deployment | C1 | trashnet | 0.522346085713 | 98.21% | 96.66% | 3.34% | 95.10% | 94.98% | 26.09% | 26.83% | 73.17% | Yes |
| deployment | C1 | realwaste | 0.522346085713 | 92.89% | 90.61% | 9.39% | 83.93% | 83.32% | 19.64% | 21.69% | 78.31% | Yes |
| deployment | C2 | pooled | 0.498786985432 | 95.01% | 92.43% | 7.57% | 88.59% | 88.67% | 23.70% | 24.68% | 75.32% | Yes |
| deployment | C2 | trashnet | 0.498786985432 | 98.81% | 97.21% | 2.79% | 95.13% | 95.03% | 26.09% | 29.27% | 70.73% | Yes |
| deployment | C2 | realwaste | 0.498786985432 | 92.49% | 89.64% | 10.36% | 84.48% | 83.92% | 23.21% | 24.30% | 75.70% | Yes |

| Model | Config | Domain | Category | Images | Rejected |
| --- | --- | --- | --- | --- | --- |
| waste_cnn | C0 | trashnet | ambiguous / trash | 41 | 41.46% |
| waste_cnn | C0 | realwaste | ambiguous / Miscellaneous Trash | 149 | 0.67% |
| waste_cnn | C0 | realwaste | unsupported / Food Organics | 123 | 0.81% |
| waste_cnn | C0 | realwaste | unsupported / Textile Trash | 95 | 0.00% |
| waste_cnn | C0 | realwaste | unsupported / Vegetation | 131 | 0.76% |
| waste_cnn | C1 | trashnet | ambiguous / trash | 41 | 46.34% |
| waste_cnn | C1 | realwaste | ambiguous / Miscellaneous Trash | 149 | 0.67% |
| waste_cnn | C1 | realwaste | unsupported / Food Organics | 123 | 0.81% |
| waste_cnn | C1 | realwaste | unsupported / Textile Trash | 95 | 0.00% |
| waste_cnn | C1 | realwaste | unsupported / Vegetation | 131 | 0.76% |
| waste_cnn | C2 | trashnet | ambiguous / trash | 41 | 43.90% |
| waste_cnn | C2 | realwaste | ambiguous / Miscellaneous Trash | 149 | 0.00% |
| waste_cnn | C2 | realwaste | unsupported / Food Organics | 123 | 0.00% |
| waste_cnn | C2 | realwaste | unsupported / Textile Trash | 95 | 0.00% |
| waste_cnn | C2 | realwaste | unsupported / Vegetation | 131 | 0.76% |
| deployment | C0 | trashnet | ambiguous / trash | 41 | 26.83% |
| deployment | C0 | realwaste | ambiguous / Miscellaneous Trash | 149 | 24.16% |
| deployment | C0 | realwaste | unsupported / Food Organics | 123 | 17.89% |
| deployment | C0 | realwaste | unsupported / Textile Trash | 95 | 14.74% |
| deployment | C0 | realwaste | unsupported / Vegetation | 131 | 26.72% |
| deployment | C1 | trashnet | ambiguous / trash | 41 | 26.83% |
| deployment | C1 | realwaste | ambiguous / Miscellaneous Trash | 149 | 21.48% |
| deployment | C1 | realwaste | unsupported / Food Organics | 123 | 18.70% |
| deployment | C1 | realwaste | unsupported / Textile Trash | 95 | 16.84% |
| deployment | C1 | realwaste | unsupported / Vegetation | 131 | 28.24% |
| deployment | C2 | trashnet | ambiguous / trash | 41 | 29.27% |
| deployment | C2 | realwaste | ambiguous / Miscellaneous Trash | 149 | 25.50% |
| deployment | C2 | realwaste | unsupported / Food Organics | 123 | 21.95% |
| deployment | C2 | realwaste | unsupported / Textile Trash | 95 | 16.84% |
| deployment | C2 | realwaste | unsupported / Vegetation | 131 | 30.53% |

## Grad-CAM validation examples

WasteCNN uses its last spatial convolution (block4.conv). MobileNetV3-Large uses the last feature projection convolution (features.16.0). Both retain spatial coordinates before global pooling. Maps target the predicted class unless a class index is supplied. The deterministic examples include high-confidence correct and incorrect inputs, the lowest-confidence correct input, and the highest-confidence input from each available unknown kind. A zero or nonfinite map is clearly flagged and produces an unaltered image. Bright overlays indicate positive gradient-weighted activation. Confident errors and unsupported images can also have strong highlights, so these maps provide qualitative evidence only.

| Model | Domain | Example | Source label | Prediction | Confidence | Accepted | Map | Overlay |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| waste_cnn | trashnet | correct | cardboard | cardboard | 29.58% | True | ok | [View](gradcam/waste_cnn-trashnet-correct.jpg) |
| waste_cnn | trashnet | difficult | plastic | plastic | 20.67% | False | ok | [View](gradcam/waste_cnn-trashnet-difficult.jpg) |
| waste_cnn | trashnet | incorrect | plastic | paper | 27.44% | True | ok | [View](gradcam/waste_cnn-trashnet-incorrect.jpg) |
| waste_cnn | trashnet | ambiguous | trash | paper | 26.78% | True | ok | [View](gradcam/waste_cnn-trashnet-ambiguous.jpg) |
| waste_cnn | realwaste | correct | Plastic | plastic | 30.73% | True | ok | [View](gradcam/waste_cnn-realwaste-correct.jpg) |
| waste_cnn | realwaste | difficult | Cardboard | cardboard | 20.86% | False | ok | [View](gradcam/waste_cnn-realwaste-difficult.jpg) |
| waste_cnn | realwaste | incorrect | Plastic | paper | 34.54% | True | ok | [View](gradcam/waste_cnn-realwaste-incorrect.jpg) |
| waste_cnn | realwaste | unsupported | Vegetation | paper | 38.42% | True | ok | [View](gradcam/waste_cnn-realwaste-unsupported.jpg) |
| waste_cnn | realwaste | ambiguous | Miscellaneous Trash | paper | 37.81% | True | ok | [View](gradcam/waste_cnn-realwaste-ambiguous.jpg) |
| deployment | trashnet | correct | glass | glass | 100.00% | True | ok | [View](gradcam/deployment-trashnet-correct.jpg) |
| deployment | trashnet | difficult | paper | paper | 39.19% | False | ok | [View](gradcam/deployment-trashnet-difficult.jpg) |
| deployment | trashnet | incorrect | plastic | glass | 99.56% | True | ok | [View](gradcam/deployment-trashnet-incorrect.jpg) |
| deployment | trashnet | ambiguous | trash | plastic | 99.06% | True | ok | [View](gradcam/deployment-trashnet-ambiguous.jpg) |
| deployment | realwaste | correct | Cardboard | cardboard | 99.99% | True | ok | [View](gradcam/deployment-realwaste-correct.jpg) |
| deployment | realwaste | difficult | Plastic | plastic | 26.57% | False | ok | [View](gradcam/deployment-realwaste-difficult.jpg) |
| deployment | realwaste | incorrect | Glass | plastic | 99.43% | True | ok | [View](gradcam/deployment-realwaste-incorrect.jpg) |
| deployment | realwaste | unsupported | Textile Trash | metal | 98.66% | True | ok | [View](gradcam/deployment-realwaste-unsupported.jpg) |
| deployment | realwaste | ambiguous | Miscellaneous Trash | plastic | 97.02% | True | ok | [View](gradcam/deployment-realwaste-ambiguous.jpg) |

## CPU latency

Mean paired calibration/rejection path overhead was -0.133 ms. The raw path returns top class and score. The calibrated path also returns the deployment response including both probability vectors and the acceptance decision. Grad-CAM uses a separate sample and includes the complete request with gradients, map reprojection and overlay.

| Path | Observations | Mean ms | Median ms | p95 ms |
| --- | --- | --- | --- | --- |
| uncalibrated | 900 | 32.773 | 32.256 | 37.700 |
| calibrated | 900 | 32.640 | 32.341 | 37.617 |
| gradcam_end_to_end | 30 | 93.555 | 93.392 | 104.210 |

Phase 8 and Phase 9 latency were separate runs (23.28 ms and 41.18 ms p95). Their difference does not establish an export penalty. Confidence rejection was fit on known validation pools. These measurements do not establish reliable open-set recognition on new sources.
