# Phase 2A preprocessing and dataset infrastructure

FrozenData verifies the Phase 1 output checksums and class config, then reconciles the manifest with the split table. Its dataset factory selects one domain, split and label kind. Supported batches contain `image`, integer `label` and manifest `metadata`. Unsupported and ambiguous loaders are requested separately and return `image` and `metadata`. The loader checks each selected source image against its manifest hash before decoding. A missing, modified or unreadable sample raises an error with its image ID and path.

Final test and unknown test require explicit `allow_final_test=True`. Personal photos use the separately registered checksum and permit test modes only. Development runs use the existing TrashNet train and validation, RealWaste adaptation and validation, and public unknown validation assignments. Adaptation fractions are the frozen image ID lists, addressed as `"0.1"`, `"0.25"` and `"0.5"`.

## Transform configuration

| Variant | Pipeline |
| --- | --- |
| P0 | Direct bilinear resize to 224 × 224, tensor conversion and ImageNet normalization |
| P1 | Aspect-ratio-preserving bilinear resize and centered padding to 224 × 224, tensor conversion and normalization |
| P2 | P0 or P1 plus training-only crop, rotation and horizontal flip |
| P3 | P2 plus training-only brightness, contrast and saturation jitter |
| P4 | P3 plus training-only erasing after normalization |
| P5 | A selected P0–P4 lineage plus deterministic luminance CLAHE before resize and augmentation |

Bilinear antialiased downsampling reduces aliasing and is consistent with typical torchvision classification transforms. Centered letterbox uses RGB (124, 116, 104), the rounded ImageNet mean in 8-bit pixels, so padding is close to zero after normalization. Training geometry crops 85–100% of each side using a shared scale, rotates within ±15°, and flips horizontally with probability 0.5. These ranges vary position and orientation while retaining most of the frame. Brightness and contrast vary by ±20%, and saturation by ±15%, to perturb lighting and color cues moderately. Erasing masks 2–10% of image area with probability 0.25 and aspect ratio 0.5–2.0. Its normalized zero fill corresponds to the channel means. CLAHE uses an 8×8 tile grid and clip limit 2.0 on LAB luminance to limit local contrast amplification while keeping chroma channels. RGB normalization uses ImageNet mean (0.485, 0.456, 0.406) and standard deviation (0.229, 0.224, 0.225), preserving compatibility with the planned pretrained models.

For a given lineage, train and evaluation share its resize, normalization, and CLAHE settings. Crop, rotation, flip, jitter and erasing are active in training mode only. Select the lineage explicitly to avoid assuming a Phase 2B winner.

```python
from src.manifest_dataset import FrozenData, make_loader

data = FrozenData()
lineage = ("P1", "P2", "P3")
train = data.dataset("trashnet", "train", training=True, lineage=lineage)
validation = data.dataset("trashnet", "validation", lineage=lineage)
train_loader = make_loader(train, batch_size=32, workers=0, seed=42, device="cuda")
validation_loader = make_loader(validation, batch_size=32, workers=0, seed=42)
```

The loader shuffles in training mode and preserves the manifest order in evaluation mode. The sampler and each worker receive deterministic seeds. With zero workers, each loader has its own transform RNG. Reproduce runs with the same seed, worker count and iteration order. Pinning is enabled when CUDA is requested and available. Batch size 32 and zero workers are the initial defaults. Run loader entry points under a main guard when using Windows multiprocessing.

## Reproduction

Run from the project root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m src.check_protocol
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.phase2a --workers 0 2 --batches 5
```

The local comparison grid shows original, direct resize, letterbox, isolated crop, rotation and flip, jitter, erasing, and CLAHE for the same five TrashNet training photos. The rotation and flip are deliberately demonstrated together and erasing is forced for the illustration. The loader measurements report the P4 example lineage with P1 as its resize parent. Timings cover real decoding, hash verification and preprocessing, and the CUDA case also includes host-to-device transfers. Parent process peak memory excludes worker memory and is cumulative within the command. This short smoke run characterizes loading behavior. Model comparisons are scheduled for Phase 2B.

## Changed files

- `configs/preprocessing.yaml` defines the variants and defaults.
- `src/preprocessing.py` resolves variant ancestry and applies transforms.
- `src/manifest_dataset.py` verifies and selects frozen data and builds loaders.
- `src/phase2a.py` generates the image grid and measures real-data loading.
- `tests/test_phase2a.py` covers data access, transforms, reproducibility and Windows spawning.
- `reports/phase2a/` contains the grid, measurements and acceptance report.
