# Phase 5B.3 multi-seed architecture evaluation

From the project root in PowerShell:

```powershell
$env:PYTHONIOENCODING = 'utf-8'
$env:MPLCONFIGDIR = Join-Path $PWD 'local/matplotlib'
.\.venv\Scripts\python.exe -u -m src.phase5b3 --diagnostic-only
.\.venv\Scripts\python.exe -u -m src.phase5b3
```

The diagnostic-only command verifies the frozen selections, audits the three scratch checkpoints and records one bounded CUDA AMP batch if the audit is absent. The full command runs the same gate before training. After an interruption, rerun the full command once the previous runner has stopped. It reuses ledger-verified completed slots and recovers at an epoch boundary. The five seed-42 slots preserve the original configuration hashes. Seeds 123 and 2027 start independently with the same training settings as each model's frozen selection.

Reports and predictions are under `reports/phase5b3/`. Per-image exports use validation images only and include the frozen class order and checkpoint references. Sample standard deviations describe variation across the three seeds. Seed 42 also informed hyperparameter selection.
