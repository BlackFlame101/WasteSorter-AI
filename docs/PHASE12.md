# Phase 12 independent final evaluation

From the project root, run the explicitly authorized evaluation:

```powershell
$env:PYTHONIOENCODING = 'utf-8'
.\.venv\Scripts\python.exe -u -m src.phase12 --authorize-final-test
```

The command verifies hashes and freezes the matrix before decoding any test image. It resumes completed prediction exports, then checks their matrix identity and image alignment. Public supported results cover 39 frozen checkpoints plus the byte-verified deployment artifact. C0, C1 and C2 use accepted Phase 10 parameters for the original seed-42 WasteCNN and deployed seed-42 MobileNetV3-Large. No test predictions enter training, calibration, or checkpoint selection.

The report uses 2,000 paired percentile resamples, sharing resample weights across checkpoints and seeds in a domain. Confirmed dependency components are kept together. Domain-gap draws independently resample the two domains. Checkpoint inference uses FP32 and the frozen P2 transform. The deployment seed is reported separately from three-seed averages.

Results, aligned predictions, diagnostics and acceptance are under reports/phase12. The optional personal branch requires the Phase 1 registration and at least 100 supported photographs with all five classes represented. Personal capture conditions should be documented by the collector. An unavailable personal dataset remains pending.
