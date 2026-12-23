# Phase 3 WasteCNN V1

WasteCNN maps RGB images to five raw scores, ordered cardboard, glass, metal, paper, plastic. In each convolution, learned 3 × 3 filters slide across height and width. A filter forms a weighted sum over the local patch and all input channels, producing one output channel. Stride one and padding one preserve spatial dimensions inside each block.

Batch normalization standardizes each output channel from mini-batch statistics in training and learns an affine scale and offset. At evaluation it uses running statistics. ReLU sets negative values to zero and introduces nonlinearity. Max pooling takes the largest value within each 2 × 2 region and halves height and width. The four stages increase channels from 32 to 256 while reducing spatial resolution, allowing more feature types at coarser locations.

Global average pooling turns each final feature map into a single mean. This reduces the classifier input to 256 values. Dropout zeroes activations randomly with probability 0.3 and rescales retained activations during training. Evaluation disables dropout. The linear layer outputs raw logits, which cross-entropy combines with a numerically stable log-softmax internally. Forward propagation transforms images into logits and computes loss. Backpropagation uses the chain rule to compute parameter gradients, and AdamW applies the updates.

Convolution weights use Kaiming normal fan-in initialization for ReLU. BatchNorm scale and offset start at one and zero. The linear layer uses Xavier uniform weights and zero bias. No pretrained weights are used.

## Parameter count and compute

| Part | Calculation | Trainable parameters |
| --- | --- | ---: |
| Block 1 | 3 × 32 × 9 + 2 × 32 | 928 |
| Block 2 | 32 × 64 × 9 + 2 × 64 | 18,560 |
| Block 3 | 64 × 128 × 9 + 2 × 128 | 73,984 |
| Block 4 | 128 × 256 × 9 + 2 × 256 | 295,424 |
| Linear | 256 × 5 + 5 | 1,285 |
| Total | | 390,181 |

Convolutions have no bias because affine BatchNorm follows each one. FP32 parameters use 1,560,724 bytes, approximately 1.488 MiB. BatchNorm running statistics are buffers. Checkpoints include tensors, buffers and serialization metadata. Runtime memory also includes activations, gradients, optimizer state and temporary allocations.

The inspector counts convolution and linear dot products. A Conv2d MAC count is the number of output elements times input channels per group times kernel area. A Linear MAC count is the number of output elements times input features. One MAC counts as two FLOPs. This excludes bias additions, BatchNorm, activation, pooling, dropout and memory operations. At batch one and 224 × 224 the estimate is 736,986,368 MACs, or 1,473,972,736 FLOPs. Filters are reused across many locations: moderate parameter storage can still incur substantial compute and memory traffic. No inference latency claim follows from the estimate.

## Reproduction

Run from the project root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m src.check_protocol
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -u -m src.phase3
```

The last command creates a new debugging ledger entry, local checkpoint and run-specific output directory. The seed-42 subset contains four frozen TrashNet training images per class. P0 is used with random augmentation disabled. The run makes one full-subset AdamW update per epoch, stops at the first evaluation-mode accuracy of at least 95% or after 60 epochs, and saves loss and accuracy from the same subset. The seed fixes sample selection and initialization. Numeric results can vary across hardware and backend versions. This check measures the model's ability to fit a tiny fixed subset and is excluded from final architecture comparisons.

## Changed files

- `src/waste_cnn.py` defines WasteCNN V1.
- `src/model_inspection.py` reports per-layer shapes, parameters, buffers and compute.
- `src/phase3.py` runs device verification and the logged debugging experiment.
- `tests/test_phase3.py` tests the architecture, critical training behavior, supported input sizes and dataset guards.
- `reports/phase3/` contains the acceptance report, architecture diagram, inspection, verification and debugging curves. The checkpoint is in `checkpoints/` and the run record is in the existing experiment ledger.
