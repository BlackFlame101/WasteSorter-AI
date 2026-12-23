# Phase 2B · Preprocessing comparison

Run from the WasteSorter project root in PowerShell.

```powershell
$env:PYTHONIOENCODING = 'utf-8'
.\.venv\Scripts\python.exe -u -m src.phase2b
```

The runner holds an exclusive phase lock and launches one variant at a time. A completed variant is recovered from its ledger entry when the command is rerun. After an interruption, the same command resumes the affected variant from its latest completed epoch when that checkpoint exists. A failed attempt stops the matrix and requires investigation. A resumed attempt receives a new ledger ID and preserves the previous files. Each new variant initializes independently from the official pretrained checkpoint and seed 42.

Before P0, the runner records the rules and fixed configuration in `reports/phase2b/frozen_plan.json`. It uses the equal-weight mean of TrashNet and RealWaste validation macro F1 for each best checkpoint, early stopping, resize selection, CLAHE parent selection and final preprocessing selection. A tie keeps the earlier epoch or variant. Fine-tuning runs the full network at a constant 0.0001 for both parameter groups. The default CUDA AMP policy starts at scale 1024, records skipped optimizer steps and does not modify batch size, learning rate or training schedules. Up to 30 epochs run with patience 5, batch size 32 and zero workers.

Training uses all 1,668 frozen TrashNet training images. Each epoch evaluates all 359 TrashNet and 618 RealWaste validation images. The report analyzes those validation domains only. RealWaste validation informs model selection, so the result concerns target-validation-informed generalization.

| Variant | Lineage |
| --- | --- |
| P0 | Direct resize |
| P1 | Letterbox |
| P2 | Winner of P0/P1, then geometry |
| P3 | P2, then color jitter |
| P4 | P3, then random erasing |
| P5 | Winner of P0–P4, then deterministic CLAHE |

During a run, inspect the console for epoch progress and ETA or inspect an active run's `experiments/phase5a/<run_id>/history.json`. Completed variant summaries appear in `reports/phase2b/runs.json`. After all runs finish, the runner verifies configuration fingerprints and data integrity, writes the comparison and exact selected preprocessing files, generates charts and validation error examples, and runs the Phase 0 and regression checks.

The full report is `reports/phase2b/RESULTS.md` and the check status is in `reports/phase2b/ACCEPTANCE.md`. The selected preprocessing is a single-seed exploratory decision for subsequent comparisons. Phase 5B requires separate authorization.
