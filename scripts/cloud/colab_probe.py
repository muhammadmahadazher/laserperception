"""Collect setup facts inside an explicitly selected Colab runtime."""

import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

FIXTURE = Path("/content/laserperception-fixture.txt")
RECEIPT = Path("/content/laserperception-receipt.json")
HEADERS = (
    "cuda.h",
    "cuda_runtime.h",
    "cuda_runtime_api.h",
    "cusparse.h",
    "cublas_v2.h",
    "cusolverDn.h",
    "curand.h",
)
CUDA_LIBRARIES = ("cudart", "cusparse", "cublas", "cusolver", "curand")


def installed(distribution: str) -> str | None:
    try:
        return version(distribution)
    except PackageNotFoundError:
        return None


def command_output(*command: str) -> str:
    return subprocess.check_output(command, text=True, timeout=10).strip()


def cuda_tensor_check() -> dict:
    """Try a bounded operation with stock Torch and keep inventory on failure."""
    if installed("torch") is None:
        return {"status": "torch_not_installed"}
    code = (
        "import torch; "
        "value = torch.tensor([1, 2], device='cuda').sum().item(); "
        "assert value == 3; print(torch.version.cuda)"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=10
        )
    except subprocess.TimeoutExpired:
        return {"status": "timed_out"}
    except OSError:
        return {"status": "failed_to_start"}
    if result.returncode:
        return {"status": "failed", "exit_code": result.returncode}
    return {"status": "passed", "torch_build_cuda": result.stdout.strip()}


def gpu_inventory() -> dict:
    devices = list(
        csv.reader(
            command_output(
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version,uuid,compute_cap",
                "--format=csv,noheader,nounits",
            ).splitlines(),
            skipinitialspace=True,
        )
    )
    [(name, memory, driver, uuid, capability)] = devices
    nvcc = shutil.which("nvcc")
    toolkit = Path(os.environ.get("CUDA_HOME") or "/usr/local/cuda").resolve()
    if not toolkit.is_dir() and nvcc:
        toolkit = Path(nvcc).resolve().parent.parent
    return {
        "accelerator": name,
        "vram_mib": int(memory),
        "driver": driver,
        "gpu_uuid": uuid,
        "compute_capability": capability,
        "nvcc": command_output(nvcc, "--version") if nvcc else None,
        "toolkit_root": str(toolkit),
        "headers": {name: (toolkit / "include" / name).is_file() for name in HEADERS},
        "development_libraries": {
            name: any((toolkit / libdir / f"lib{name}.so").is_file() for libdir in ("lib64", "lib"))
            for name in CUDA_LIBRARIES
        },
        "compilers": {
            name: command_output(name, "--version").splitlines()[0] if shutil.which(name) else None
            for name in ("gcc", "g++", "gcc-11", "g++-11", "ninja")
        },
        "distributions": {
            name: installed(name)
            for name in ("torch", "torchvision", "numpy", "spconv-cu118", "torch-scatter")
        },
        "cuda_tensor_check": cuda_tensor_check(),
    }


def write_receipt(accelerator: str) -> None:
    fixture = FIXTURE.read_bytes()
    receipt = {
        "schema": "laserperception.colab.probe.v1",
        "fixture_sha256": hashlib.sha256(fixture).hexdigest(),
        "fixture_size": len(fixture),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "requested_accelerator": accelerator,
        "gpu": gpu_inventory() if accelerator != "CPU" else None,
    }
    with RECEIPT.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
