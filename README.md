# WasteSorter AI

WasteSorter AI classifies waste images into cardboard, glass, metal, paper and plastic. The Windows app supports webcam capture, model comparison and Grad-CAM explanations.

## Run the demo

[Download the demo ZIP](https://github.com/BlackFlame101/WasteSorter-AI/archive/refs/heads/demo.zip) with all 13 model configurations and sample images. Extract it, install Python 3.11 x64 with the Windows launcher, run `Setup.bat` once with internet access, then run `Start-WasteSorter.bat`. See [the setup guide](WasteSorter-Setup.md) for details. GitHub names the extracted directory `WasteSorter-AI-demo`.

## Research and training

The main branch contains the development app, training pipeline, tests, [phase documentation](docs/), [results](reports/), [report](Rapport_EMSI/) and [slides](Presentation_EMSI/). Running the development app requires locally generated experiment checkpoints and reports. Raw datasets and full training runs are excluded.

Phase 0 establishes the experimental protocol and Windows environment for a five-class waste classifier.

## Setup and verification

Run from the project root in PowerShell. The workspace-local Python and cache directories keep setup files together.

```powershell
uv --version
git --version
nvidia-smi
$env:UV_PYTHON_INSTALL_DIR = Join-Path $PWD '.python'
uv venv --python 3.11 --cache-dir .uv-cache .venv
uv pip install --python .venv/Scripts/python.exe --cache-dir .uv-cache torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/Scripts/python.exe --cache-dir .uv-cache -r requirements.txt
uv pip check --python .venv/Scripts/python.exe
.venv/Scripts/python.exe -m src.init_project
.venv/Scripts/python.exe -m src.check_protocol
.venv/Scripts/python.exe -m compileall -q src
.venv/Scripts/python.exe -m src.preflight --require-cuda | Tee-Object -FilePath local/environment.json
uv pip freeze --python .venv/Scripts/python.exe | Out-File -Encoding utf8 local/requirements-lock.txt
(Get-Item experiments/run_log.jsonl).Length
```

The CUDA preflight must pass real CPU and GPU gradient calculations. Review the output before proceeding. The preflight report and resolved package list stay private. Initialization preserves existing contents, and the checker exercises its ledger in an isolated temporary directory.

## Protocol and records

- [Experimental protocol](docs/EXPERIMENTAL_PROTOCOL.md)
- [Manifest and experiment ledger contracts](docs/DATA_CONTRACTS.md)

Verify local Git privacy using `git check-ignore data/manifests/images.csv experiments/run_log.jsonl local/environment.json local/requirements-lock.txt .venv/Scripts/python.exe`. The Phase 0 snapshot stages the four configuration files, these docs, requirements, the ignore file and five Python modules. Use an annotated `protocol-v3-YYYYMMDD-HHMMSS` tag with a UTC timestamp. Review the local commit and tag with `git log -1 --format=fuller` and `git tag -n`.

For Phase 1 acquisition, audit, duplicate review, and manifest freezing, see the [Phase 1 workflow](docs/PHASE1.md).

## Create the local protocol commit and tag

If Git metadata writes are restricted in your current shell, run these commands from a regular PowerShell session in this same project directory. The repository is already initialized.

```powershell
git check-ignore data/manifests/images.csv experiments/run_log.jsonl local/environment.json local/requirements-lock.txt .venv/Scripts/python.exe
git add -- .gitignore README.md requirements.txt configs/dataset.yaml configs/training.yaml configs/experiments.yaml configs/benchmark.yaml docs/EXPERIMENTAL_PROTOCOL.md docs/DATA_CONTRACTS.md src/__init__.py src/init_project.py src/experiment_log.py src/preflight.py src/check_protocol.py
git diff --cached --check
git diff --cached --name-only
git commit -m "Phase 0: Freeze WasteSort V3 experimental protocol"
$timestamp = (Get-Date).ToUniversalTime().ToString("yyyyMMdd-HHmmss")
$tag = "protocol-v3-$timestamp"
git tag -a $tag -m "V3 protocol frozen before dataset and model experiments"
git log -1 --format=fuller
git show --stat $tag
```

For the academic record, capture the successful hardware preflight, the protocol check, and the commit with its annotated tag. Keep any screenshot that includes hardware details private.