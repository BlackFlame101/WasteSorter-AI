# Phase 4 acceptance

**Partial.** The model factory, transfer stages, architecture inspection, CPU/CUDA architecture diagnostics, checkpoint reconstruction and regressions passed. Authentic ImageNet weight loading and the corresponding device checks remain blocked. The official download host failed DNS resolution for each of the three pinned checkpoints. The normal pretrained factory raises on missing or invalid files. Only the explicit diagnostic command ran the affected architectures with random weights.

## Architecture comparison at batch one and 224 × 224

| Model | Total / fully trainable | Frozen backbone | Trainable classifier when frozen | FP32 parameters (MiB) | MACs | FLOPs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WasteCNN V1 | 390,181 | — | — | 1.488 | 736,986,368 | 1,473,972,736 |
| MobileNetV3-Small, ImageNet variant | 1,522,981 | 927,008 | 595,973 | 5.810 | 55,491,520 | 110,983,040 |
| MobileNetV3-Large, ImageNet variant | 4,208,437 | 2,971,952 | 1,236,485 | 16.054 | 215,316,160 | 430,632,320 |
| EfficientNet-B0, ImageNet variant | 4,013,953 | 4,007,548 | 6,405 | 15.312 | 384,541,152 | 769,082,304 |
| MobileNetV3-Small, scratch | 1,522,981 | 927,008 | 595,973 | 5.810 | 55,491,520 | 110,983,040 |

The two MobileNetV3-Small configurations have identical state keys, shapes, classifier layout and parameter totals. The scratch model performed full-network updates. Compute uses the Phase 3 convention of Conv2d and Linear dot products only, with two FLOPs per MAC. Parameter storage excludes buffers, checkpoints and runtime activations. Architecture counts are independent of the missing weight files.

## Verification

- All five architectures passed CPU and CUDA forwards at batch sizes 1 and 32 and resolutions 128, 160, and 224. The three scheduled ImageNet models used explicitly labeled random architecture diagnostics.
- The verifier checked finite logits, cross-entropy and gradients, changed trainable parameters, unchanged frozen backbone weights and BatchNorm buffers, active train-mode dropout, deterministic evaluation, and checkpoint reconstruction without a weight download.
- Seven Phase 4 tests and all 23 previous regression tests passed. The Phase 0 protocol check passed.
- The frozen checksum record matched its pre-run SHA-256, `388e0dd858d29e880c6eddc09c0126553ed2d08ec704e5ba44b2939260a3b24f`. Only two permitted TrashNet training photos were decoded, with P0 preprocessing.
- Training-like checks were recorded as debugging in the local ledger. An initial diagnostic exposed an in-place dropout probe error. The probe now compares to an unmodified tensor, and the rerun completed on both devices.

See `verification.json` for per-model run IDs, exact settings, complete leaf-layer inspection, device checks, and download errors. The exact weight enums, manual acquisition commands, transfer-learning examples and reproduction commands are in `docs/PHASE4.md`.

To complete acceptance, run the strict verifier with the three official checkpoints. Phase 5A remains pending.
