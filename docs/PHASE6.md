# Phase 6 statistical evaluation

Run from the project root in PowerShell.

```powershell
$env:PYTHONIOENCODING = 'utf-8'
.\.venv\Scripts\python.exe -u -m src.phase6
```

The runner checks the frozen V3 protocol, dataset metadata checksums, Phase 5B.3 acceptance, completed ledger events, configuration and checkpoint references. It aligns all 15 exports with the allowed validation manifests by image ID, verifies their labels and logits, and compares the recalculated confusion matrices and classification scores to the checkpoints. It does not decode source photographs, perform inference or train models. The CLI has no split override. It writes only to the Phase 6 reports directory and the local Matplotlib cache. The protocol check and regression suite also run as part of acceptance.

## Metrics

Label order is cardboard, glass, metal, paper, plastic. Confusion rows are true labels and columns are predicted labels. Predictions use first-index argmax for ties, matching the exports. Accuracy is the correct fraction. Precision and recall use predicted and true class totals respectively. F1 is twice true positives divided by the sum of the predicted and true class totals. A zero denominator yields zero. Macro F1 equally weights all five classes, including absent classes. Weighted F1 weights by true support.

Stable softmax uses the exported logits without fitting. NLL averages the natural-log loss of the true class. Multiclass Brier averages the sum of squared probability errors across all classes, without dividing by five. Top-label ECE uses 15 left-closed, right-open, equal-width confidence bins, with the last bin including 1. Empty bins contribute zero. Reliability plots show each seed individually. Marker sizes reflect within-seed bin counts.

## Resampling

Use 2,000 unstratified percentile draws (2.5th and 97.5th percentiles). TrashNet uses RNG seed 612027 and RealWaste uses 612028. Draw the observed number of units with replacement. Each drawn group contributes every member, and group sizes can vary. Within each domain the same draw multiplicities are used across checkpoints, training seeds and compared models. Compute each seed's metric independently within each draw, then average over the three fixed seeds. Differences are first minus second, computed within the same draw. The domain gap uses independently resampled domains with matched training seeds. The sample SD is computed on the original seed estimates with one degree of freedom removed.

Confirmed duplicate or identity components are resampling units. Rows without reliable dependency information are singleton images. The precautionary sensitivity analysis additionally groups split-only links when those links join distinct validation components. Neither visual similarity nor filename proximity establishes physical identity. Public identity records are incomplete, so undetected dependence can make the intervals too narrow. Grouping uncertain links can also change the effective number of units.

Intervals describe evaluation-sample variability conditional on these checkpoints and seeds. Seed standard deviations describe a different source of variability. The paired intervals are exploratory, nominal intervals without multiple-comparison adjustment. The validation estimates are affected by development selection and do not imply independent final-test performance.

## Reuse

The functions in `src/statistical_evaluation.py` consume aligned image IDs, labels and logits without reading or authorizing a split. Later phases can supply their own authorized prediction exports and manifest-derived unit IDs. Align each model and seed to the same expected IDs, generate a single weight matrix per domain and apply it to each checkpoint. Keep phase-specific access and provenance checks in the calling workflow.

## Outputs

See `reports/phase6/RESULTS.md` for tables, `statistics.json` for full metrics and intervals, `forest-*.png` and `reliability-*.png` for plots, `ACCEPTANCE.md` for the verification result, and `phase_0.log` and `regression_suite.log` for test output.

Run only the new tests or rerun the checks independently with the following commands.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_phase6.py -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.check_protocol
```
