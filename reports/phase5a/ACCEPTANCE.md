# Phase 5A acceptance

**PASS.** The shared engine trained all five model configurations in bounded diagnostics. Phase 2B and full scientific training remain pending.

## Real-data smoke runs

Each row used a balanced TrashNet training subset and separate five-image TrashNet and RealWaste validation subsets. These scores are debugging measurements and were excluded from the architecture comparison.

| Model | Device | Loss | Epochs | Updates | Final train loss | TrashNet macro F1 | RealWaste macro F1 | CUDA peak allocation (MiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| waste_cnn | CPU FP32 | cross_entropy | 3 | 3 | 1.0218 | 0.067 | 0.067 | — |
| mobilenet_v3_small_pretrained | CUDA AMP | cross_entropy | 1 | 1 | 1.5742 | 0.400 | 0.133 | 116.5 |
| mobilenet_v3_small_scratch | CUDA AMP | cross_entropy | 1 | 1 | 1.6289 | 0.067 | 0.067 | 116.5 |
| mobilenet_v3_large_pretrained | CUDA AMP | weighted_cross_entropy | 2 | 2 | 1.5125 | 0.100 | 0.267 | 115.2 |
| efficientnet_b0_pretrained | CUDA AMP | label_smoothing | 1 | 1 | 1.5582 | 0.300 | 0.100 | 313.1 |

The CUDA smoke runs loaded authentic official ImageNet weights for the three pretrained IDs. The first trial exposed gradient-scaler overflow at the default initial scale. The engine now logs skipped steps and holds the scheduler on zero-update epochs. The reported CUDA diagnostics use an explicit initial scale of 1,024 and verified successful optimizer calls. Synthetic inputs also exercised CPU fallback when AMP was requested.

## Recovery and run tracking

- The CPU recovery test paused after epoch 1 and resumed through epoch 3. The model, optimizer, scheduler, scaler, RNG states and metric history matched the uninterrupted run exactly.
- StepLR produced backbone learning rates of 0.001, 0.0005 and 0.00025. A separate plateau scheduler regression checked a tied monitor score.
- Best and latest checkpoints were separate. The frozen MobileNetV3-Large early-stopping probe used zero learning rate to keep validation constant and stopped after two epochs with patience one.
- A separate CUDA transfer attempt updated the classifier while the backbone was frozen, paused, then resumed in a full-network stage and updated the backbone.
- Simulated CUDA OOM and keyboard interruption were recorded as failed and interrupted. The changed-configuration resume was rejected and recorded as failed. The OOM test verified handling and did not allocate until the device ran out of memory.
- All diagnostic attempts were registered separately in the append-only ledger. Checkpoints and metric histories are linked in the machine-readable verification artifact.

## Regression and integrity

- Phase 0 protocol verification passed. All 36 regression tests passed, including the six Phase 5A tests. The first regression attempt hit a transient Windows rename error in the existing Phase 1 archive fixture. All tests passed on a clean rerun.
- Final-test access remains guarded. The diagnostic runner selected only permitted training and validation data.
- The frozen manifest record SHA-256 is `388e0dd858d29e880c6eddc09c0126553ed2d08ec704e5ba44b2939260a3b24f` and all recorded artifact hashes match. The image manifest SHA-256 is `d8ef96ebd7fc10dfc7b2b2c5282efae94ab78abe02108e458ed25b4bae010350`.

See verification.json for attempt IDs and metrics references, and docs/PHASE5A.md for the architecture and reproduction commands.
