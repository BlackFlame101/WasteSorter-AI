# Phase 5B.2 hyperparameter search

Run from the project root in PowerShell.

```powershell
$env:PYTHONIOENCODING = 'utf-8'
.\.venv\Scripts\python.exe -u -m src.phase5b2 --plan-only
.\.venv\Scripts\python.exe -u -m src.phase5b2
```

The plan freezes all fifteen configurations and checksums before training. WasteCNN uses half, one, and two times its scratch learning-rate default of 0.001. The torchvision models use the corresponding grid around the fine-tuning rate of 0.0001, including the scratch MobileNetV3-Small control to match the pretrained MobileNetV3-Small schedule. Each run uses the same rate for the backbone and classifier, constant AdamW rates, and the same maximum budget of 30 epochs with patience five. Early stopping may yield different realized budgets. The exact P2/L0 run fills the pretrained Small center-rate slot after configuration, provenance, and ledger verification.

The runner trains one configuration at a time, keeps completed slots, and resumes interrupted training at the latest complete epoch. Reissue the same command once the previous runner stops. A failed attempt stops the matrix. The selection score is the equal-weight mean of the two validation macro F1 scores. Exact ties favor the earlier checkpoint epoch and then the lower learning rate within each model.

Frozen plan, running summaries, final per-class metrics, charts, per-model configuration selections and acceptance checks are under `reports/phase5b2/`. Single-seed results inform configuration selection for each model. The multi-seed phase is separate.
