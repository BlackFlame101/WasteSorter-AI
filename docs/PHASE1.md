# Phase 1 dataset acquisition and audit

This workflow uses the existing project Python 3.11 environment and frozen V3 configuration. Run the commands from the project root in PowerShell.

## Acquire the original datasets

```powershell
.\.venv\Scripts\python.exe -m src.acquire_datasets
```

If the terminal cannot reach the hosts, save the two official ZIPs into `data/archives/` under the names below, then run `python -m src.acquire_datasets --offline` using the project interpreter. Keep the ZIPs intact. The command checks each ZIP and records its computed SHA-256, timestamps, source, and extracted image count. For a manually supplied ZIP, the registration time is known and the download time is unknown.

| Dataset | Official download | Attribution and license | Published images |
| --- | --- | --- | ---: |
| TrashNet | [dataset-resized.zip](https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip) | [Gary Thung and Mindy Yang, MIT repository license](https://github.com/garythung/trashnet) | 2,527 |
| RealWaste | [realwaste.zip](https://archive.ics.uci.edu/static/public/908/realwaste.zip) | [Sam Single, Saeid Iranmanesh and Raad Raad, CC BY 4.0](https://archive.ics.uci.edu/dataset/908/realwaste) | 4,752 |

TrashNet uses a white posterboard and sunlight or indoor lighting. RealWaste was photographed in a landfill and retains environmental context. The representative grids help assess how much background, lighting and framing vary within the two data sources. Their official size and class counts are reference values until compared against the decoded local archives. [TrashNet documentation](https://github.com/garythung/trashnet) · [RealWaste paper](https://doi.org/10.3390/info14120633)

## Audit and resolve duplicate candidates

```powershell
.\.venv\Scripts\python.exe -m src.acquire_datasets --offline
if ($LASTEXITCODE -ne 0) { throw 'Dataset acquisition failed' }
.\.venv\Scripts\python.exe -m src.phase1 audit
if ($LASTEXITCODE -ne 0) { throw 'Dataset audit failed' }
```

Inspect `reports/phase1/audit_pre_freeze.json` and `image_integrity.csv`. Review unexpected files, corrupt sources, class counts, example filenames and EXIF presence. Sequential filenames and EXIF image IDs alone cannot establish that different photos show the same physical item. If you can verify a public object ID from credible metadata or manual evidence, enter every related path in `local/public_object_ids.csv` with columns `relative_path,sha256,object_id,evidence`. The IDs are scoped to their source dataset.

SHA-256 identifies byte-identical images across both datasets. For other images the pipeline compares a 64-bit grayscale difference hash with Hamming distance at most 4, then checks an EXIF-oriented 32×32 RGB thumbnail at a mean absolute error of at most 18 on the 0–255 pixel scale. Those thresholds identify candidates for manual review. Cropped images, different angles and drastic lighting changes can still be missed.

If `reports/phase1/duplicate_candidates.csv` contains undecided pairs, copy it to `local/duplicate_review.csv`. Open each pair using its two project-relative paths, then fill the `decision` column:

- `duplicate` for the same photograph, including re-encoded copies.
- `same_object` for different photographs with convincing evidence of the same physical object.
- `unrelated` if the pair does not meet either criterion.

For a reviewed precautionary link, keep the CSV decision as `same_object` and mark the corresponding row in `local/duplicate_review_notes.csv` with `PRECAUTIONARY GROUP ONLY:` at the start of `review_note`. The pipeline uses the link for split assignment and records the separate identity components in `duplicate_groups.json`.

Keep the image ID and SHA-256 columns intact so decisions apply to the specific bytes that were reviewed. The freeze requires a decision for every current candidate. Groups are transitive. Within a dataset, confirmed same-label groups stay together and conflicting-label groups are excluded. Confirmed groups spanning public datasets are excluded from both domains to preserve independent evaluation. Exact and related files remain intact under `data/raw`.

## Freeze and verify

```powershell
.\.venv\Scripts\python.exe -m src.phase1 freeze
if ($LASTEXITCODE -ne 0) { throw 'Dataset freeze failed' }
.\.venv\Scripts\python.exe -m src.phase1 freeze
if ($LASTEXITCODE -ne 0) { throw 'Frozen manifest did not reproduce' }
.\.venv\Scripts\python.exe -m src.check_protocol
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_phase1.py -v
```

`data/manifests/` contains the frozen public `images.csv`, `splits.csv`, `duplicate_groups.json`, `adaptation_subsets.json`, `sources.json` and `phase1_checksums.json`. Splits stratify by dataset and original category with seed 42. Intact groups take priority over exact percentages. RealWaste adaptation subsets are nested by a common per-class group ordering. When a small class or large group limits the attainable fraction, the report shows the actual counts.

`reports/phase1/audit_frozen.json` records before/after distributions, actual splits, adaptation counts, checksums and leakage validation. The image grids use only TrashNet training and RealWaste validation photos. Use the checksum record as the public freeze marker. To revise assignments, preserve the previous artifacts and document the reason, evidence and new hashes in a separate project snapshot. A rerun will reject changed frozen artifacts.

## Capture and register personal test photos

Put at least 20 supported photos per class under `data/raw/personal/{cardboard,glass,metal,paper,plastic}/`, aiming for 30 per class. Use distinct objects, vary distance, lighting, backgrounds and viewing angles, and keep stable object IDs across repeated shots. Name photos like `plastic_obj001_01.jpg` and `plastic_obj001_02.jpg` for the same physical item. Missing or unrecognizable IDs stay blank. Optionally collect 30–50 additional photos under `unsupported/{food,vegetation,textile,miscellaneous}/`. Miscellaneous photos are labeled ambiguous.

```powershell
.\.venv\Scripts\python.exe -m src.phase1 register-personal
```

If the registration reports near duplicates, review `reports/phase1/personal_duplicate_candidates.csv` as above and save decisions in `local/personal_duplicate_review.csv`. Registration compares to the verified public manifest, excludes confirmed public overlaps from personal evaluation, and writes `data/manifests/personal_images.csv` separately. Supported photos get `test` and unsupported or ambiguous photos get `unknown_test`. Personal data is reserved for independent final evaluation.

