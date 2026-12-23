"""Private Windows benchmark inventory without extra dependencies."""
import ctypes
from ctypes import wintypes
from importlib.metadata import version
import os
import platform
import struct
import subprocess
import winreg

import cv2
import torch


def physical_cores():
    query = ctypes.windll.kernel32.GetLogicalProcessorInformationEx
    query.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD))
    query.restype = wintypes.BOOL
    size = wintypes.DWORD()
    query(0, None, ctypes.byref(size))
    if not size.value:
        raise OSError("Cannot discover physical CPU cores")
    buffer = ctypes.create_string_buffer(size.value)
    if not query(0, buffer, ctypes.byref(size)):
        raise OSError("Cannot read physical CPU core records")
    offset, cores = 0, 0
    while offset < size.value:
        relationship, length = struct.unpack_from("II", buffer, offset)
        if not length:
            raise OSError("Invalid CPU topology record")
        cores += relationship == 0
        offset += length
    return cores


def available_cpus():
    mask = ctypes.c_size_t()
    system = ctypes.c_size_t()
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    query = kernel.GetProcessAffinityMask
    query.argtypes = (wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t))
    query.restype = wintypes.BOOL
    if not query(kernel.GetCurrentProcess(), ctypes.byref(mask), ctypes.byref(system)):
        raise OSError("Cannot read the process CPU affinity")
    return mask.value.bit_count()


class PhysicalMemory(ctypes.Structure):
    _fields_ = [("length", wintypes.DWORD), ("memory_load", wintypes.DWORD)] + [
        (name, ctypes.c_ulonglong) for name in (
            "total_physical", "available_physical", "total_page_file", "available_page_file",
            "total_virtual", "available_virtual", "available_extended_virtual",
        )
    ]


def inventory():
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                        r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as processor:
        cpu = winreg.QueryValueEx(processor, "ProcessorNameString")[0].strip()
    memory = PhysicalMemory()
    memory.length = ctypes.sizeof(memory)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
        raise OSError("Cannot read physical RAM")
    gpu = torch.cuda.get_device_properties(0)
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--id=0", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, timeout=10, stderr=subprocess.PIPE).strip()
    except (OSError, subprocess.SubprocessError):
        driver = None
    return {"cpu": cpu, "physical_cores": physical_cores(), "logical_cores": os.cpu_count(),
            "process_affinity_logical_cores": available_cpus(), "ram_bytes": memory.total_physical,
            "gpu": gpu.name, "gpu_memory_bytes": gpu.total_memory, "gpu_driver": driver,
            "platform": platform.platform(), "python": platform.python_version(),
            "packages": {name: version(name) for name in (
                "torch", "torchvision", "numpy", "Pillow", "opencv-python", "matplotlib", "PyYAML")},
            "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "opencv_threads": cv2.getNumThreads()}
