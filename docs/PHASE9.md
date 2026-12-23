# Phase 9 deployment model selection

Run from the project root in PowerShell on the accepted Phase 8 benchmark host.

```powershell
$env:PYTHONIOENCODING = 'utf-8'
$env:MPLCONFIGDIR = Join-Path $PWD 'local/matplotlib'
.\.venv\Scripts\python.exe -u -m src.phase9
```

The runner reconstructs the frozen Phase 8 plan, verifies all 13 benchmark results against their raw timing vectors and stored weights hashes, and verifies the 39 accepted best checkpoints against their ledger entries, configuration hashes, original parent references and prediction-export hashes. The configuration with the highest eligible three-seed RealWaste mean sets the inclusive one-percentage-point shortlist. Among candidates within 5% of its fastest primary p95, prefer the smallest weights-only file. Equal storage retains the faster candidate. If storage and latency are exactly tied, the runner stops because V3 does not specify a further discriminator.

V3 does not specify a deployment seed. The accepted benchmark seed 42 is retained. Deployment weights are copied byte-for-byte from the verified Phase 8 weights-only artifact. The local loader restores the architecture without consulting the pretrained-weight cache and loads the state dictionary strictly. The manifest retains architecture and preprocessing settings, class order and SHA-256 fingerprints. Relative checkpoint paths are resolved from the repository root.

The original and exported models run in FP32 evaluation and inference mode on each device against all 350 Phase 8 photographs. Compare five raw logits per image using atol 1e-6 and rtol 1e-5, require exact top-1 agreement, and verify deterministic P2 preprocessing. This compares source and export within each device. Repeat the primary batch-one CPU latency measurement with 50 excluded warmups and 300 measured images in each of three repeats. The elapsed interval includes decode, P2, inference and host-visible class and confidence, with encoded bytes preloaded. The softmax used for latency measurement does not introduce calibration or rejection into the weights-only artifact.

The results are development validation estimates. See `reports/phase9/RESULTS.md`, `selection_candidates.json`, `selection_trace.json`, `pareto-frontier.png`, `deployment_verification.json` and `ACCEPTANCE.md`. The accepted freezes are `deployment_manifest.json` and `phase12_checkpoints.json`. The latter pins the 15 original and 24 continued or adapted checkpoints by path and hash without opening final-test or personal images. A rerun rechecks the inputs, remeasures export latency and refuses to replace a conflicting freeze.

Run the tests independently with:

```powershell
.\.venv\Scripts\python.exe -m src.check_protocol
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
