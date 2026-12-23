# Phase 5A · Shared training and recovery

```mermaid
flowchart TD
  Config["YAML configuration"] --> Checks["Frozen data and model factory"]
  Checks --> Train["AdamW training epoch"]
  Train --> Validate["TrashNet and RealWaste validation"]
  Validate --> Select["Monitor macro F1 and update scheduler"]
  Select --> Snapshots["Atomic latest and best checkpoints"]
  Select --> Results["History, curves and ledger"]
  Snapshots --> Recover["Resume next completed epoch boundary"]
  Recover --> Train
```

The same loop handles every mandatory model. The training loader shuffles even when augmentation is disabled. Validation uses deterministic preprocessing and separate loaders for the two domains. Their confusion matrices aggregate over all selected samples before computing accuracy, macro F1, weighted F1 and per-class scores. Classes with no true or predicted examples have zero precision, recall and F1 where undefined. Macro F1 averages the same five fixed classes. Cross-entropy receives raw logits. Class weighting uses `N / (5 × class_count)` from the actual training selection, and the epoch loss uses the sum of target weights as its denominator. Label smoothing uses its own configurable factor.

AdamW supports frozen and full-network stages. A stage change creates a new optimizer and scheduler using the stage's group rates, while retaining model weights and the AMP scaler. The frozen backbone stays in evaluation mode. The default batch size and worker count are 32 and zero. CUDA can use FP16 autocast with a gradient scaler, and CPU uses FP32. A skipped AMP update is counted and reported. The scheduler holds its rate if an epoch had no successful updates. CUDA allocation peaks include the training and validation work for the current attempt. An OOM ends and logs the attempt without changing batch size, precision or any other setting.

## Validation and checkpoints

Select `monitor: trashnet` or `monitor: realwaste` among the validation loaders. The first score becomes best, and only a strictly greater macro F1 replaces it. Equal scores count toward patience. The default patience is five epochs. StepLR advances after an epoch with updates. ReduceLROnPlateau uses that epoch's monitored macro F1 in max mode. Keep validation monitor and optimization budget matched when comparing the random and pretrained MobileNetV3-Small configurations.

An attempt gets its own directory under `experiments/phase5a/`. Each completed epoch writes `latest.pt` atomically. Improved epochs also create an immutable `best-epoch-NNN.pt`. The latest snapshot points at the selected best, which can belong to a previous attempt. Keep those linked files available when resuming. A checkpoint contains model parameters and buffers, optimizer, scheduler and scaler states, completed epoch, stage, best score, patience counter, history, model/preprocessing config, class ordering, dataset checksums and run IDs. It also captures Python, NumPy, Torch CPU and selected CUDA RNG state, plus the loader generators and local transform RNGs. Training resumes at the next epoch boundary. Resuming creates a new ledger entry linked to its source attempt and original run. Resumed model construction loads the complete state dictionary without consulting the pretrained cache. The loader rejects changes to the resolved configuration, device or frozen dataset record.

With the same software, hardware and configuration, `strict_determinism: true` requests PyTorch deterministic algorithms. Some CUDA kernels can reject this setting. Device-specific numerical equality is only claimed where tested. The verified exact-resume case used CPU, shuffle, dropout and StepLR.

## Launch commands

Run these in PowerShell from the project root. The sample configuration is a bounded debug run.

```powershell
.\.venv\Scripts\python.exe -u -m src.train configs/training_debug.yaml
.\.venv\Scripts\python.exe -u -m src.train configs/training_debug.yaml --stop-after 1
.\.venv\Scripts\python.exe -u -m src.train configs/training_debug.yaml --resume '<paused latest.pt path>'
.\.venv\Scripts\python.exe -u -m src.verify_phase5a
.\.venv\Scripts\python.exe -m src.check_protocol
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

For a later authorized experiment, use the same YAML keys. Set `category` to `preprocessing`, `hyperparameter_search` or `final`, choose a predefined model ID and matching initialization, then set the seed, lineage, loss and schedule explicitly. Omit `samples_per_class` to use a complete allowed split. Use separate configurations for different seeds. The engine recognizes the later domain-adaptation category and supports the frozen RealWaste adaptation selection and subset fraction for debugging. Scientific mixed-domain training requires the later sampler and source-checkpoint stage, which are deferred. Final-test access stays blocked.

## Changed files

- `src/train.py` handles configuration, stages, epochs, validation, progress and the ledger.
- `src/training_metrics.py` implements losses and dataset-level metrics.
- `src/training_checkpoint.py` implements atomic writes and RNG recovery.
- `src/manifest_dataset.py` separates the loader's training-mode shuffle from the augmentation switch.
- `configs/training_debug.yaml` is a runnable bounded configuration with both validation domains.
- `src/verify_phase5a.py` exercises the five configurations, CPU/CUDA, AMP, synthetic inputs, recovery and failure logging.
- `tests/test_phase5a.py` covers metrics, loss definitions, atomicity, RNG state, stage scheduling and split gates.
- `reports/phase5a/` holds the acceptance and verification outputs. Per-attempt settings, learning curves, metrics and checkpoints stay in `experiments/phase5a/`.
