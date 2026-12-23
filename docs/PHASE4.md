# Phase 4 · Model factory and transfer learning

The factory supports the five V3 mandatory model IDs. Every output uses the frozen order cardboard, glass, metal, paper, plastic and returns five raw logits for cross-entropy. WasteCNN keeps its Phase 3 architecture. The torchvision models retain their classifier sequences and replace only the final linear layer. Optional dropout overrides are limited to the torchvision classifiers.

| Factory ID | Explicit initialization | Official weight file |
| --- | --- | --- |
| `waste_cnn` | Random | — |
| `mobilenet_v3_small_pretrained` | `MobileNet_V3_Small_Weights.IMAGENET1K_V1` | `mobilenet_v3_small-047dcff4.pth` |
| `mobilenet_v3_large_pretrained` | `MobileNet_V3_Large_Weights.IMAGENET1K_V2` | `mobilenet_v3_large-5c1a4163.pth` |
| `efficientnet_b0_pretrained` | `EfficientNet_B0_Weights.IMAGENET1K_V1` | `efficientnet_b0_rwightman-7f5810bc.pth` |
| `mobilenet_v3_small_scratch` | Random | — |

The environment uses torchvision 0.22.1+cu128. The factory uses the explicit enum URLs and verifies the cache against the SHA-256 prefix published in each filename. A successful build records the full digest and strictly loads the official state dictionary before replacing the output layer. The verification command compares every backbone tensor to the source checkpoint. An absent file or an invalid hash raises an exception. [MobileNetV3-Small](https://docs.pytorch.org/vision/0.22/models/generated/torchvision.models.mobilenet_v3_small.html) · [MobileNetV3-Large](https://docs.pytorch.org/vision/0.22/models/generated/torchvision.models.mobilenet_v3_large.html) · [EfficientNet-B0](https://docs.pytorch.org/vision/0.22/models/generated/torchvision.models.efficientnet_b0.html)

## Training stages

```python
import torch
from src.model_factory import build_model, optimizer_groups

model = build_model("mobilenet_v3_small_pretrained").to(device)
model.set_backbone_trainable(False)
model.train()
optimizer = torch.optim.AdamW(
    optimizer_groups(model, backbone_lr=1e-4, classifier_lr=1e-3)
)
```

Freezing the backbone makes it a feature extractor. Its BatchNorm stays in evaluation mode even when the model enters training mode. Classifier dropout and classifier gradients stay active. For fine-tuning, call `model.set_backbone_trainable(True)` and construct fresh optimizer groups so both components are included. This starts a new optimizer unless the later training infrastructure explicitly carries state across stages. The learning rates above illustrate separate group rates. For the controlled pretrained-vs-scratch comparison, use the same training stages, optimization budget and preprocessing across both models and vary initialization. Full-network training is available from the start for both models.

A state dictionary saved with `checkpoint_payload(model)` carries the model ID, dropout override, initialization provenance and frozen stage. Load it with `torch.load(path, map_location="cpu", weights_only=True)` and pass it to `restore_model`. Reconstruction loads the complete checkpoint state independently of the weight cache. Call `.eval()` for deterministic inference.

## Architecture concepts

Standard convolution learns a spatial filter across all input channels for every output channel. Depthwise separable convolution first applies a spatial filter independently to each channel, then uses a 1 × 1 pointwise convolution to combine channels. This reduces dot products for many layer shapes. A MobileNetV3 inverted residual block expands a narrow input into a wider internal representation, uses depthwise spatial filtering and projects back to a narrow output. When shape and stride permit it adds a shortcut. Squeeze-and-excitation uses spatial averages to produce channel-wise gates. MobileNetV3-Small uses fewer and narrower blocks than Large. Their different capacities and operation mixes motivate the later controlled comparison.

EfficientNet-B0 uses MBConv blocks built around expansion, depthwise filtering, squeeze-and-excitation and projection. The EfficientNet family scales depth, width and resolution together from the B0 baseline. Training from scratch starts from random weights. Transfer learning uses learned ImageNet features, followed by feature extraction or fine-tuning on the waste dataset. The matching random MobileNetV3-Small isolates the effect of its starting weights. Inference latency also depends on activation sizes, implementation of individual operators, memory traffic and hardware.

## Compute accounting and reproduction

The Phase 3 inspector counts Conv2d and Linear dot products at 224 × 224, including grouped and depthwise convolutions. One MAC is two FLOPs. Bias additions, BatchNorm, pooling, nonlinearities, dropout, stochastic depth, residual adds, squeeze-and-excitation gate multiplication and data movement are outside the estimate. Convolution layers inside squeeze-and-excitation are counted. Parameter bytes exclude buffers, serialization metadata and runtime activations.

Run in PowerShell from the project root.

```powershell
.\.venv\Scripts\python.exe -m src.check_protocol
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -u -m src.phase4 --download
```

If downloads must be acquired separately, use a network-connected PowerShell session. Keep the exact file names.

```powershell
New-Item -ItemType Directory -Force local/torch-weights | Out-Null
Invoke-WebRequest 'https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth' -OutFile 'local/torch-weights/mobilenet_v3_small-047dcff4.pth'
Invoke-WebRequest 'https://download.pytorch.org/models/mobilenet_v3_large-5c1a4163.pth' -OutFile 'local/torch-weights/mobilenet_v3_large-5c1a4163.pth'
Invoke-WebRequest 'https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth' -OutFile 'local/torch-weights/efficientnet_b0_rwightman-7f5810bc.pth'
.\.venv\Scripts\python.exe -u -m src.phase4
```

For offline architecture diagnostics, optionally pass `--allow-missing-weights`. This labels missing pretrained runs as `architecture_only_random` in the ledger and report and does not change factory behavior. The verifier uses synthetic forwards and P0 TrashNet training batches, performs a few disposable gradient updates, and saves round-trip checkpoints only in temporary workspaces. Ledger entries are debugging only.

## Changed files

- `src/model_factory.py` provides model construction, official weight verification, training stages, parameter groups and checkpoint reconstruction.
- `src/phase4.py` runs inspection and CPU/CUDA verification and logs debugging runs.
- `tests/test_phase4.py` covers construction, weight ingestion, frozen modes, optimizer groups, reconstruction and data safeguards.
- `reports/phase4/` contains the local verification data and acceptance report.
