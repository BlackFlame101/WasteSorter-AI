# Phase 10 calibration and Grad-CAM

From the project root in PowerShell:

```powershell
$env:PYTHONIOENCODING = 'utf-8'
$env:MPLCONFIGDIR = Join-Path $PWD 'local/matplotlib'
.\.venv\Scripts\python.exe -u -m src.phase10
```

Use the original TrashNet-trained WasteCNN seed 42 as the V3 custom-model baseline and the exact Phase 9 MobileNetV3-Large 25% adaptation seed-42 deployment artifact. Each model gets its own C0, C1 and C2 configurations. Optimize unweighted NLL over inverse temperature in [0.001, 100], with T=1 also eligible. Calibration uses stable FP64 softmax. Choose the deployment configuration by lowest RealWaste supported validation NLL, resolving exact ties C0 then C1 then C2. This choice produces a development estimate.

Use one confidence threshold per checkpoint/configuration. Pool the two public validation domains by image count. The largest inclusive feasible threshold maximizes unknown rejection and retains ceil(95% × pooled correctly classified supported examples). A tie at the boundary retains every tied input. The negative-result cutoff is 30% unknown rejection. Domain/label-kind breakdowns keep ambiguous trash separate from clearly unsupported materials. Coverage-versus-risk curves evaluate supported predictions and keep tied scores together. Reliability diagrams use the Phase 6 bins and metrics.

Temperature and threshold are applied in `src/calibrated_inference.py`. Use `Inference.from_local(manifest_path, policy_path, device="cpu")` and pass encoded image bytes to `classify`. The loader sets CUDA FP32 flags to match calibration, including disabling TF32. The response returns raw logits, uncalibrated and calibrated probabilities, top class, confidence, an acceptance flag and provenance metadata. Request `explain=True` with an optional 0–4 `target` for an overlay. Grad-CAM hooks the final spatial convolution, uses gradients of the chosen raw logit, removes the hook in a finally block, interpolates to the 224-pixel canvas, crops letterbox padding and restores EXIF-corrected original geometry.

Calibrated CPU timing starts at cached encoded bytes and ends with a host response. Each ordinary timing path uses three repeats, each with 50 warmups and 300 observations. Measurement order alternates between the two paths per image. Optional Grad-CAM timing uses 5 warmups and 30 observations, including overlay creation. The calibrated ordinary path is held to the 100 ms primary CPU p95 limit.

Outputs are in `reports/phase10/`, including calibration policy, validation logits, full metrics, plots, example overlays, latency, checks and acceptance. Run Phase 0 and regressions independently with `python -m src.check_protocol` and `python -m unittest discover -s tests -v` from the project virtual environment.
