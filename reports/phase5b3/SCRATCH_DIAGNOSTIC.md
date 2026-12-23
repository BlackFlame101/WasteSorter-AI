# Scratch MobileNetV3-Small diagnostic

| Slot | Train accuracy first → last | Train loss first → last | Updates | AMP skips | TrashNet predictions | RealWaste predictions |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| mobilenet_v3_small_scratch-H1 | 0.283 → 0.526 | 1.547 → 1.140 | 318 | 0 | [0, 0, 0, 0, 359] | [0, 0, 0, 0, 618] |
| mobilenet_v3_small_scratch-H2 | 0.283 → 0.626 | 1.529 → 0.999 | 318 | 0 | [0, 0, 0, 0, 359] | [0, 0, 0, 0, 618] |
| mobilenet_v3_small_scratch-H3 | 0.318 → 0.652 | 1.480 → 0.915 | 318 | 0 | [0, 0, 0, 0, 359] | [0, 0, 0, 0, 618] |

Class order is cardboard, glass, metal, paper, plastic. Counts are from the epoch-1 checkpoints. The JSON includes confusion matrices, per-epoch rates, stopping counters and initialization metadata.

All three selected checkpoints exhibit prediction collapse. Training history and checkpoint state verify full-network updates at the configured rates. BatchNorm counters agree with the recorded training batches.

A seed-42 one-batch CUDA AMP replay from fresh random weights was logged as `phase5b3-debug-e441eb266a4746b897b67e908aff325b`. All 34 BatchNorm counters advanced during training and stayed fixed during evaluation.

| Parameter group | Unscaled gradient L2 | Largest absolute update |
| --- | ---: | ---: |
| backbone | 0.431383 | 5.00083e-05 |
| classifier | 0.698798 | 5.00008e-05 |

The checked training mechanisms showed no implementation defect. The results apply to the matched low rates and patience-five stopping schedule. The audit does not isolate the effect of either setting. Original search results and frozen settings were preserved.
