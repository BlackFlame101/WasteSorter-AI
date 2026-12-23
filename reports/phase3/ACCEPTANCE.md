# Phase 3 acceptance

**PASS.** WasteCNN V1 and its CPU/CUDA checks are complete. The V3 configuration and frozen split checksums verified.

The specified architecture has **390,181** trainable and total parameters. The proposed count of 389,477 differs by 704. The layer definitions match the brief, and the sum of convolution, affine BatchNorm and linear parameters matches PyTorch.

## Architecture

```mermaid
flowchart TD
  Input["RGB input · B × 3 × 224 × 224"] --> B1["Block 1 · 32 × 112 × 112"]
  B1 --> B2["Block 2 · 64 × 56 × 56"]
  B2 --> B3["Block 3 · 128 × 28 × 28"]
  B3 --> B4["Block 4 · 256 × 14 × 14"]
  B4 --> Gap["Global average pooling · 256 × 1 × 1"]
  Gap --> Head["Flatten, dropout 0.3, linear · B × 5 logits"]
```

Each block applies Conv2d, BatchNorm2d, ReLU and MaxPool2d in that order.

## Layer inspection at batch one

| Layer | Input | Output | Trainable / total | MACs |
| --- | --- | --- | ---: | ---: |
| features.block1.conv | 1 × 3 × 224 × 224 | 1 × 32 × 224 × 224 | 864 / 864 | 43,352,064 |
| features.block1.bn | 1 × 32 × 224 × 224 | 1 × 32 × 224 × 224 | 64 / 64 | 0 |
| features.block1.relu | 1 × 32 × 224 × 224 | 1 × 32 × 224 × 224 | 0 / 0 | 0 |
| features.block1.pool | 1 × 32 × 224 × 224 | 1 × 32 × 112 × 112 | 0 / 0 | 0 |
| features.block2.conv | 1 × 32 × 112 × 112 | 1 × 64 × 112 × 112 | 18,432 / 18,432 | 231,211,008 |
| features.block2.bn | 1 × 64 × 112 × 112 | 1 × 64 × 112 × 112 | 128 / 128 | 0 |
| features.block2.relu | 1 × 64 × 112 × 112 | 1 × 64 × 112 × 112 | 0 / 0 | 0 |
| features.block2.pool | 1 × 64 × 112 × 112 | 1 × 64 × 56 × 56 | 0 / 0 | 0 |
| features.block3.conv | 1 × 64 × 56 × 56 | 1 × 128 × 56 × 56 | 73,728 / 73,728 | 231,211,008 |
| features.block3.bn | 1 × 128 × 56 × 56 | 1 × 128 × 56 × 56 | 256 / 256 | 0 |
| features.block3.relu | 1 × 128 × 56 × 56 | 1 × 128 × 56 × 56 | 0 / 0 | 0 |
| features.block3.pool | 1 × 128 × 56 × 56 | 1 × 128 × 28 × 28 | 0 / 0 | 0 |
| features.block4.conv | 1 × 128 × 28 × 28 | 1 × 256 × 28 × 28 | 294,912 / 294,912 | 231,211,008 |
| features.block4.bn | 1 × 256 × 28 × 28 | 1 × 256 × 28 × 28 | 512 / 512 | 0 |
| features.block4.relu | 1 × 256 × 28 × 28 | 1 × 256 × 28 × 28 | 0 / 0 | 0 |
| features.block4.pool | 1 × 256 × 28 × 28 | 1 × 256 × 14 × 14 | 0 / 0 | 0 |
| head.gap | 1 × 256 × 14 × 14 | 1 × 256 × 1 × 1 | 0 / 0 | 0 |
| head.flatten | 1 × 256 × 1 × 1 | 1 × 256 | 0 / 0 | 0 |
| head.dropout | 1 × 256 | 1 × 256 | 0 / 0 | 0 |
| head.linear | 1 × 256 | 1 × 5 | 1,285 / 1,285 | 1,280 |

FP32 parameter storage is 1,560,724 bytes (1.488 MiB). Model buffers use 3,872 bytes. Batch-one estimated compute is 736,986,368 MACs and 1,473,972,736 FLOPs. See docs/PHASE3.md for the counting convention and runtime memory distinction.

## Device verification

| Device | Synthetic CE loss | TrashNet train CE loss | Logits | State-dict checkpoint bytes |
| --- | ---: | ---: | --- | ---: |
| CPU | 2.7478 | 1.7557 | (2, 5) | 1,572,565 |
| CUDA | 2.9344 | 1.1950 | (2, 5) | 1,572,885 |

Both device runs verified finite logits, loss and gradients, changed convolution weights after AdamW, checked train/eval dropout and BatchNorm, and reproduced outputs exactly after a checkpoint round-trip.

## Tiny-subset debugging run

- Run ID: `phase3-debug-d0503a8290bf47f2810a33b75a1a593b` in the existing experiment ledger.
- Subset: 20 TrashNet training images, 4 per class. Seed 42, P0, no random image augmentation, AdamW and standard cross-entropy.
- Accuracy: 20.0% before optimization, 95.0% (19/20) after 27 optimizer steps. The 95% target was met.
- Evaluation-mode cross-entropy on the same subset: 5.5443 initially and 0.2428 at the end.
- Debugging checkpoint: 1,575,637 bytes. Exact image IDs, settings and metrics are in `phase3-debug-d0503a8290bf47f2810a33b75a1a593b/` alongside the learning curve.

The curve measures training-subset fit only. The ledger excludes this run from final architecture comparisons.

## Regression and integrity

- Phase 0 protocol verification and all 23 regression tests passed.
- Frozen image manifest SHA-256: `d8ef96ebd7fc10dfc7b2b2c5282efae94ab78abe02108e458ed25b4bae010350`.
- Phase 1 checksum record SHA-256: `388e0dd858d29e880c6eddc09c0126553ed2d08ec704e5ba44b2939260a3b24f`.
- Only permitted TrashNet training photos were decoded. Phase 4 remains pending.

Reproduction commands and the educational walkthrough are in docs/PHASE3.md.
