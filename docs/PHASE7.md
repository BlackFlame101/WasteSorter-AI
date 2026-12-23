# Phase 7 domain adaptation

Phase 7 follows the frozen V3 split and selection rules. The original models are WasteCNN V1 and pretrained MobileNetV3-Large, which had the highest mean RealWaste validation macro F1 among pretrained models before latency filtering. The six parent checkpoints are the selected Phase 5B.3 checkpoints for seeds 42, 123 and 2027. Frozen P2 is the P1 → P2 lineage and L0 is standard cross-entropy.

## Fixed schedule

V3 specifies matching the optimization budget, with no numeric adaptation rate or update count. This phase freezes full-network AdamW at 0.0001 for both parameter groups, using the V3 fine-tuning default and the original weight decay. The rate is lower than the original selected rates for both architectures. Three 25-update epochs with batches of 32 give exactly 75 successful updates and three validation opportunities. This short budget limits drift from the original checkpoints while giving the largest target condition at least one full pass through its 772 photographs. All four conditions use identical settings per architecture, except the data mixture. There is no learning-rate decay or early stopping.

Every run restores only the original model state. AdamW and AMP scaler state start fresh. Maximize the equal-weight mean of TrashNet and RealWaste validation macro F1 across the three scheduled evaluations, choosing the earliest checkpoint on exact ties. A resume restores the adaptation attempt's optimizer, scaler, model, RNG and completed epoch, and never uses another condition's checkpoint. After a stop, any work since the last atomic epoch checkpoint is replayed. Scientific elapsed times and exposures describe the retained epoch history.

## Sampling and verification

The continued-training control draws 32 TrashNet training samples per batch. Adaptation draws 16 TrashNet training plus 16 RealWaste adaptation samples per batch. Each domain is sampled by seeded shuffled passes across its eligible photographs, then cycled as needed. A photograph can recur across passes and across the boundary between two passes. Sampling order continues across epochs and is independent of validation. The target sample pool is exactly 154, 386 or 772 photos. Each mixed run draws 1,200 photos per domain, while each control draws 2,400 source photos. The reallocation of source draws in mixed conditions is part of the fixed-budget comparison.

Actual batch IDs, labels, class distributions and roles are checked against the deterministic plan. Counts distinguish successful-update exposures and extra AMP forwards from retried batches. CUDA AMP retries skipped optimizer steps on the same batch with restored model buffers and CUDA RNG and a reduced scale. Repeated overflow or nonfinite loss stops the run. Validation uses the same fixed supported TrashNet and RealWaste validation splits. The Phase 6 statistics use paired image or group resamples, conditional on the observed seeds, with the same unadjusted 95% percentile interval convention.

## Run or resume locally

From the project root in PowerShell.

```powershell
$env:PYTHONIOENCODING = 'utf-8'
$env:MPLCONFIGDIR = Join-Path $PWD 'local/matplotlib'
.\.venv\Scripts\python.exe -u -m src.phase7 --verify-only
.\.venv\Scripts\python.exe -u -m src.phase7
```

The second command runs the gates automatically if needed. Rerun it after the previous runner has exited to recover an interrupted slot and reuse completed slots. Completed slots are checked against the ledger and checkpoint evidence. A failed slot stops the sequence for diagnosis. All run artifacts are local under `experiments/phase7`; reports and verification logs are under `reports/phase7`. The acceptance report stays pending until the entire matrix, prediction exports, statistics and plots have passed validation.
