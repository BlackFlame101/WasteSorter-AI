# WasteSort AI experimental protocol V3

## Dataset design

Class IDs 0–4 map to cardboard, glass, metal, paper and plastic. Preserve original labels in the manifest. Audit counts, corruption, duplicates and reliable physical-object IDs before assigning splits. Keep reliable object groups and duplicate images together. Stratify by class where possible and record deviations from target proportions caused by group sizes.

| Dataset | Development | Independent test |
| --- | --- | --- |
| TrashNet supported classes | 70% train, 15% validation | 15% |
| RealWaste supported classes | 50% adaptation pool, 20% validation | 30% |
| Personal supported photographs | None | 100% |
| Public unknown and ambiguous categories | 30% threshold validation | 70% unknown test |
| Personal unsupported photographs | None | 100% unknown test |

Use seed 42 for splitting. Keep RealWaste adaptation, validation and test disjoint. Report clearly unsupported food organics, vegetation and textile separately from RealWaste miscellaneous trash and TrashNet trash, which may contain supported materials. Target 150 personal supported photos at approximately 30 per class, with a minimum of 100. Prefer distinct physical items and record IDs for repeat shots. All personal photos are reserved for independent testing. They are excluded from training, preprocessing selection, checkpoint selection, calibration and threshold tuning.

## Training and generalization

Train WasteCNN and MobileNetV3-Small from random initialization, and MobileNetV3-Small, MobileNetV3-Large and EfficientNet-B0 from ImageNet weights. ShuffleNetV2 is optional. Compare random WasteCNN with random MobileNetV3-Small to study architecture and compare the two MobileNetV3-Small initializations to study pretraining. Match preprocessing, splits and training budgets in these comparisons. Disclose differences in optimization schedules.

| Stage | Seeds | Runs |
| --- | --- | --- |
| Six preprocessing and augmentation configurations, using standard cross-entropy and pretrained MobileNetV3-Small | 42 | 6 |
| Standard cross-entropy, class-weighted cross-entropy and label smoothing, using the chosen preprocessing and reference model | 42 | 3 |
| Three hyperparameter configurations per mandatory model, using the chosen loss and preprocessing | 42 | 15 |
| Final selected training configurations | 42, 123, 2027 | 15 |
| Three adaptation fractions for WasteCNN and the selected pretrained model | 42, 123, 2027 | 18 |
| Matched-budget TrashNet-only continued-training controls | 42, 123, 2027 | 6 |
| Total planned | | 63 |

Freeze each exploration choice before the next stage. Reuse runs only when complete configurations match. Record every training attempt, including debugging, failures and interruptions. Training defaults are in `configs/training.yaml`.

G1 measures TrashNet in-domain performance. G2 measures cross-domain performance from TrashNet training with RealWaste validation used for selection. G3 measures the effect of augmentation on that cross-domain performance. G4–G6 use 10%, 25% and 50% of the RealWaste adaptation pool. G7 uses the independent personal photos.

For adaptation select the pretrained architecture with the highest mean RealWaste validation macro F1 across the three seeds before applying deployment latency constraints. Use reproducible, stratified nested subsets from the adaptation pool and preserve known object groups. Restart each adaptation run from its corresponding original TrashNet checkpoint. Sample equally from TrashNet training and the RealWaste subset under a fixed optimization budget. Use the same budget for TrashNet-only continuation. Compare adaptation configurations by mean validation macro F1 over the same three seeds and evaluate both domains to quantify gains and forgetting.

## Benchmark and deployment selection

The primary scenario is batch-one single-item conveyor classification at CPU p95 ≤100 ms. Use four CPU threads, or the available lower count if necessary. The single-thread study uses a stretch target of 50 ms and is reported separately. Use 50 warmups, 300 measurements and three repeats. Keep CPU model, physical and logical cores, GPU, RAM, software versions and inference settings private. Also report CPU/GPU benchmarking and webcam processed FPS, stability and end-to-end latency when those experiments are run.

Exclude models exceeding the primary latency limit. Find the highest mean RealWaste validation macro F1 across three seeds and shortlist candidates within 0.01 absolute macro F1. Prefer lower p95. Among candidates within 5% of the fastest shortlisted p95, prefer the smaller model file. The F1 margin is an engineering tolerance. Freeze the deployment model and all final configurations before independent testing. Report if no candidate meets the deployment target.

## Statistics, calibration and rejection

Report mean and standard deviation across training seeds and 95% bootstrap intervals using 2,000 resamples for test-sample uncertainty. Use paired bootstrap differences for shortlisted models, resampling the same test units for each model. Use object groups as resampling units when reliable IDs exist and image-level resampling otherwise. Report possible image dependence when identities are unavailable. Avoid pooling repeated predictions across seeds as independent observations. Use McNemar as a secondary comparison where its assumptions are appropriate.

For WasteCNN and the selected pretrained model, compare uncalibrated confidence (C0), temperature scaling on TrashNet validation (C1) and temperature scaling on RealWaste validation (C2). Measure each configuration on the frozen TrashNet, RealWaste and personal supported test sets. Select the rejection threshold on validation data only. Retain at least 95% of correctly classified supported validation examples while maximizing unknown rejection. Keep the threshold fixed during independent testing. Report unknown rejection below 30% as a negative result and retain the 95% target. Report ECE, Brier score, negative log-likelihood, unknown rejection, supported rejection and accuracy among accepted predictions. Report unknown results separately by category type.

## Limitations and phase boundaries

TrashNet is small and may lack reliable object IDs. RealWaste represents one collection environment and its validation data informs selection. The personal test is limited in size. The classifier assumes a dominant item. Softmax confidence and Grad-CAM have interpretability limits. CPU timing is hardware-specific and the conveyor target describes a hypothetical installation. Single-thread results alone provide no Raspberry Pi performance evidence.

Phase 0 freezes the protocol with a timestamped local commit and annotated UTC tag. Phase 1 audits and splits data. Phases 2–5 cover preprocessing, WasteCNN, the other architectures and training. Phases 6–10 cover statistics, adaptation, benchmarking, selection, calibration and Grad-CAM. Phases 11–13 cover Streamlit, independent testing and the academic deliverables. Optional cuts, in order, are ShuffleNetV2, ONNX/INT8, 128/160-pixel studies, UI enhancements and extended Grad-CAM.
