# Phase 1 acceptance

**PASS for public datasets.** Both freeze runs reproduced the frozen outputs. Personal capture is pending and does not block Phase 1.

## Integrity and review

| Dataset | Images audited | Valid | Excluded | Corrupt |
| --- | ---: | ---: | ---: | ---: |
| realwaste | 4752 | 4752 | 0 | 0 |
| trashnet | 2527 | 2521 | 6 | 0 |

Published image counts matched every class. The review resolved all 111 candidates, with 76 unrelated, 30 visually inferred same-object pairs and five precautionary links. No additional photograph duplicates were confirmed. The cross-dataset candidate was unrelated.

The audit found 3 byte-identical groups across 6 images. The final grouping contains 33 multi-image split groups and 0 cross-dataset groups. Five precautionary links put 6 envelope/paper images in one split (train) while preserving 6 separate identity components. The four distinct-envelope judgments remained separate at the identity level.

| Dataset | Exclusion reason | Images |
| --- | --- | ---: |
| trashnet | Conflicting labels in confirmed group | 6 |

## Class distributions and frozen assignments

### realwaste

| Class | Observed | Valid | adaptation | test | unknown_test | unknown_validation | validation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cardboard | 461 | 461 | 231 | 138 | 0 | 0 | 92 |
| food organics | 411 | 411 | 0 | 0 | 288 | 123 | 0 |
| glass | 420 | 420 | 210 | 126 | 0 | 0 | 84 |
| metal | 790 | 790 | 395 | 237 | 0 | 0 | 158 |
| miscellaneous trash | 495 | 495 | 0 | 0 | 346 | 149 | 0 |
| paper | 500 | 500 | 250 | 150 | 0 | 0 | 100 |
| plastic | 921 | 921 | 461 | 276 | 0 | 0 | 184 |
| textile trash | 318 | 318 | 0 | 0 | 223 | 95 | 0 |
| vegetation | 436 | 436 | 0 | 0 | 305 | 131 | 0 |
| **Total** | 4752 | 4752 | 1547 | 927 | 1162 | 498 | 618 |

### trashnet

| Class | Observed | Valid | test | train | unknown_test | unknown_validation | validation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cardboard | 403 | 403 | 60 | 282 | 0 | 0 | 61 |
| glass | 501 | 498 | 75 | 348 | 0 | 0 | 75 |
| metal | 410 | 409 | 61 | 286 | 0 | 0 | 62 |
| paper | 594 | 594 | 89 | 416 | 0 | 0 | 89 |
| plastic | 482 | 480 | 72 | 336 | 0 | 0 | 72 |
| trash | 137 | 137 | 0 | 0 | 96 | 41 | 0 |
| **Total** | 2527 | 2521 | 357 | 1668 | 96 | 41 | 359 |

## Nested RealWaste adaptation subsets

| Fraction | Images | Groups |
| --- | ---: | ---: |
| 10% | 154 | 153 |
| 25% | 386 | 384 |
| 50% | 772 | 769 |

Every subset is contained in the next and in the RealWaste adaptation split. Frozen CSV verification found no overlap by image ID, SHA-256, object ID or split group across retained split or dataset boundaries. Exclusions have no split assignment.

## SHA-256 checksums

| Artifact | SHA-256 |
| --- | --- |
| realwaste archive | `1ede08b32358ee62065bcc1c8cb47a2ece04e8dff5b1fb53342bb8750895b2f3` |
| trashnet archive | `0bf472790f8b20e5c950d5b5012a9d38af0d3392efd65f8ce171334fc16b07c2` |
| adaptation_subsets.json | `23bbbdb7ce52effdade22d4efdfe1ecfdd88f975f54a593f77f99b78e9191c72` |
| duplicate_groups.json | `bfff0caaebf9885e849638ab8a34c9d19e20361c0126999d8d9cf0d86049bbd6` |
| images.csv | `d8ef96ebd7fc10dfc7b2b2c5282efae94ab78abe02108e458ed25b4bae010350` |
| sources.json | `d36a52524ad515c58c1190e535afd2187da70e32dd777a68e9e78992cc192a4e` |
| splits.csv | `d53d4e137614056b539483fad72aa4d0116b4bed2176c0f775394bd736348e26` |

## Regression results

- Seven Phase 1 tests passed, including the precautionary-group regression.
- Phase 0 protocol, dependency compatibility and CPU/CUDA preflight passed.
- Both freeze runs verified identical output checksums. Git ignore checks passed for local data, reports, tests and review files.

The full machine-readable audit and representative grids are alongside this report. No Phase 2 work was started.
