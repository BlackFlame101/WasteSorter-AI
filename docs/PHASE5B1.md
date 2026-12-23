# Phase 5B.1 loss-function comparison

Run from the project root in PowerShell.

```powershell
$env:PYTHONIOENCODING = 'utf-8'
.\.venv\Scripts\python.exe -u -m src.phase5b1
```

The runner checks the frozen Phase 2B P2 artifact, official weights and dataset, then writes the fixed loss comparison plan. It reuses the original L0 only when the checkpoint, ledger and full resolved configuration match. L1 and L2 initialize independently from the same ImageNet checkpoint and seed. L1 uses inverse-frequency balanced weights computed using TrashNet training counts. L2 uses smoothing of 0.1. Mean TrashNet and RealWaste validation macro F1 selects checkpoints and the loss, with exact ties resolved by earliest epoch and then loss order.

The same command reuses completed attempts and resumes an interrupted attempt from its latest whole-epoch checkpoint. A genuine training failure stops progression. Results, per-class metrics, calibration diagnostics, learning curves, confusion matrices, the acceptance report and the frozen loss are written under `reports/phase5b1/`. Both validation domains are evaluated at each best checkpoint. The unweighted validation cross-entropy is also the hard-label NLL. Calibration metrics are descriptive. Phase 5B.2 requires separate authorization.
