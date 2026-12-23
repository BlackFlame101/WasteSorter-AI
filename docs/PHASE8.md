# Phase 8 real-time benchmarking

## Frozen matrix

Benchmark the five Phase 5B.3 originals and all eight Phase 7 variants, including the two continued TrashNet controls. Take each configuration's accepted best seed-42 snapshot for all timings, chosen by the prior phase's checkpoint policy. Do not choose among the three seeds using accuracy or latency. Pair deployment measurements with three-seed development validation scores. Measure all configurations separately, even when some share the same factory architecture.

Use 350 distinct supported validation photographs, selected with a fixed RNG seed of 842027. Each of the 10 domain/class combinations contributes five warmup and 30 measured photographs. The same shuffled order is used for every repetition and all configurations and devices. Verify the hashes of encoded image bytes before measuring. No training, unknown or final-test photos are loaded.

## Timings

Use batch-one FP32, 224 × 224, the frozen P2 evaluation path, model.eval() and torch.inference_mode(). The primary CPU setting uses four intra-op threads or the process-affinity limit if lower. The secondary setting uses one. CUDA uses the primary host thread count. Set one inter-op thread and one OpenCV thread. CUDA TF32 and cuDNN autotuning are disabled. Record hardware and dependency versions privately.

Each of three repetitions runs 50 warmups and 300 measured iterations. Run configurations in separate worker processes, under the same host, and execute CPU-primary, CPU-secondary and CUDA sequentially within each worker. Warmup calls use the same operations as measured calls and are omitted from latency summaries. At each image, run the end-to-end classification and independently time a second stage-by-stage pass. Use monotonic wall-clock timings with CUDA synchronization immediately before and after device-dependent operations.

| Timing | Boundary |
| --- | --- |
| Decode + P2 | From preloaded encoded bytes through PIL decode, EXIF/RGB conversion, deterministic P2 resize and normalized CPU tensor |
| Inference | Model forward from a ready device-resident tensor through synchronized completion |
| Postprocess | Softmax, top class and score, including host copy and conversion |
| End to end | Direct measurement from encoded bytes to host class and score, including any input device transfer |

Disk I/O, hash verification, model load, camera capture, queueing and application UI are outside timing. Isolated percentiles are not added. Pool the 900 measurements for mean, median, p95, sample SD and reciprocal mean throughput. Preserve raw timing vectors and repeat-level p95 values. Apply the primary 100 ms and secondary 50 ms limits to the respective pooled CPU end-to-end p95 values, with equality passing.

## Resources and interpretation

Use Windows working-set counters sampled after warmup and after measured iterations outside the timed sections. The sampled maximum is not a transient allocation high-water mark. The OS-recorded process-lifetime high-water mark is also retained. Host working set includes cached inputs and library memory, and the later scenarios can retain allocations from earlier scenarios within the same process. CUDA allocated and reserved allocator peaks reset before each repetition and include the resident model. They exclude memory outside PyTorch's allocator.

Serialize each CPU FP32 state dictionary separately, without optimizer, scheduler or training history. Measure both weights-only and accepted training-checkpoint size. MACs count Conv2d and Linear computations at batch one. Preliminary Pareto tables use observed p95, three-seed RealWaste validation F1, and optionally file size. Small latency differences are sensitive to timing variation. This is a local laptop measurement for a hypothetical conveyor budget. Test-set performance and Phase 9 selection are outside scope.

## Reproduction

From the project root on the same machine, in PowerShell:

```powershell
$env:PYTHONIOENCODING = 'utf-8'
$env:MPLCONFIGDIR = Join-Path $PWD 'local/matplotlib'
.\.venv\Scripts\python.exe -u -m src.phase8 --plan-only
.\.venv\Scripts\python.exe -u -m src.phase8
```

The execution command can be rerun after interruption. It verifies and reuses complete candidate outputs from the same frozen plan and host. An interrupted candidate repeats from the beginning of its three scenarios. For an independent measurement, move the complete Phase 8 output directory to a new local archive location before starting a new run. The runner executes the Phase 0 protocol and complete regression suite before marking acceptance.

Optional standalone checks:

```powershell
.\.venv\Scripts\python.exe -m src.check_protocol
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_phase8.py -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
