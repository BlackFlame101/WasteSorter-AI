"""Check package versions and run a tensor gradient calculation on each device."""

import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
import sys


def verify_tensor(torch, device: str) -> None:
    x = torch.ones((2, 3), device=device, requires_grad=True)
    loss = (x * x).sum()
    loss.backward()
    torch.testing.assert_close(loss, torch.tensor(6.0, device=device))
    torch.testing.assert_close(x.grad, torch.full_like(x, 2.0))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()
    packages = (
        "torch", "torchvision", "numpy", "pandas", "scikit-learn", "Pillow",
        "opencv-python", "matplotlib", "PyYAML",
    )
    versions = {}
    for name in packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None

    report = {
        "python": platform.python_version(),
        "virtual_environment": sys.prefix != sys.base_prefix,
        "platform": platform.platform(),
        "logical_cores": os.cpu_count(),
        "packages": versions,
        "cpu_tensor": "SKIP",
        "cuda_available": False,
        "cuda_runtime": None,
        "cuda_tensor": "SKIP",
    }
    if sys.platform == "win32":
        try:
            command = (
                "$ErrorActionPreference = 'Stop'; "
                "$cpu = Get-CimInstance Win32_Processor; "
                "[pscustomobject]@{cpu_model=@($cpu.Name); "
                "physical_cores=($cpu | Measure-Object NumberOfCores -Sum).Sum; "
                "ram_bytes=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory} "
                "| ConvertTo-Json -Compress"
            )
            hardware = subprocess.check_output(
                ["powershell.exe", "-NoProfile", "-Command", command],
                text=True, timeout=10, stderr=subprocess.PIPE,
            )
            report.update(json.loads(hardware))
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            report["hardware_inventory_error"] = str(error)

    try:
        import torch
        import torchvision

        report["torchvision_import"] = torchvision.__version__
        report["cuda_available"] = torch.cuda.is_available()
        report["cuda_runtime"] = torch.version.cuda
        for device in ("cpu", "cuda"):
            if device == "cuda" and not report["cuda_available"]:
                continue
            try:
                verify_tensor(torch, device)
                report[f"{device}_tensor"] = "PASS"
                if device == "cuda":
                    report["gpu"] = torch.cuda.get_device_name()
            except Exception as error:
                report[f"{device}_tensor"] = "FAIL"
                report[f"{device}_error"] = str(error)
    except Exception as error:
        report["import_or_device_error"] = str(error)

    print(json.dumps(report, indent=2))
    ready = (
        sys.version_info[:2] == (3, 11)
        and report["virtual_environment"]
        and all(versions.values())
        and report["cpu_tensor"] == "PASS"
        and report["cuda_tensor"] != "FAIL"
        and (not args.require_cuda or report["cuda_tensor"] == "PASS")
    )
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
