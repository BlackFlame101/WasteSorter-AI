# Phase 2A acceptance

**PASS.** Frozen dataset loading, the six configurable preprocessing variants, development comparisons, and real-data CPU/CUDA loading are verified. Phase 2B model-based comparisons remain pending.

| Check | Result |
| --- | --- |
| Phase 0 protocol | PASS |
| Phase 1 regression tests | 7 passed |
| Phase 2A tests | 11 passed, including Windows worker spawning, independent seeded augmentation and final-test access protection |
| Frozen artifacts | All five recorded output hashes verified before and after the real-data run. The Phase 1 checksum record matched its pre-implementation SHA-256. |
| Visual comparisons | Same five TrashNet training photographs, one per supported class |
| CPU/CUDA verification | Five batches of 32 real TrashNet training samples per device and worker setting. Float32 RGB tensors of shape (32, 3, 224, 224), finite values, and integer labels. CUDA verified pinned source batches and device transfer. |
| Scope | Development image access only. No training, model inference, pretrained-weight downloads, or preprocessing ranking. |

## Windows loading measurements

| Device | Workers | First batch (s) | Five batches (s) | Images/s after first batch | Parent peak RSS (MiB) | CUDA peak allocation (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 0 | 0.56 | 2.50 | 71.6 | 478.0 | — |
| CPU | 2 | 28.23 | 29.11 | 161.4 | 478.0 | — |
| CUDA | 0 | 0.70 | 2.55 | 75.3 | 522.8 | 50.5 |
| CUDA | 2 | 32.03 | 34.80 | 47.2 | 539.1 | 50.5 |

Parent peak RSS is a cumulative process high-water mark and excludes worker processes. CUDA allocation measures tensors and verification operations in this run. Measurements characterize a short Windows run, including spawning and image checks, so longer runs can differ. The configuration keeps batch size 32 and zero workers as defaults. The normalized first-batch pixel range was about −2.118 to 2.640. Means ranged from 0.580 to 0.605 across worker settings.

## Integrity and artifacts

- Phase 1 checksum record SHA-256: `388e0dd858d29e880c6eddc09c0126553ed2d08ec704e5ba44b2939260a3b24f`
- Frozen image manifest SHA-256: `d8ef96ebd7fc10dfc7b2b2c5282efae94ab78abe02108e458ed25b4bae010350`
- Frozen split assignments SHA-256: `d53d4e137614056b539483fad72aa4d0116b4bed2176c0f775394bd736348e26`

See `preprocessing_grid.png` for same-source comparisons and `loader_measurements.json` for exact timings, shapes, checksum values and source image IDs. Variant justifications and exact reproduction commands are in `docs/PHASE2A.md`.
