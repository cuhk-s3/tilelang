"""Environment checks, wrapper execution, and latency extraction."""

from __future__ import annotations

import json
import math
import os
import re
import runpy
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


_LATENCY_PATTERNS = (
    re.compile(r"AUTODIAL_LATENCY_MS\s*[=:]\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"),
    re.compile(r"tilelang(?:\s+Latency|)\s*:\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*ms", re.IGNORECASE),
    re.compile(r"latency\s*[=:]\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*ms", re.IGNORECASE),
)


@dataclass
class Evaluation:
    status: str
    runs_ms: list[float]
    mean_ms: float | None
    error: str | None = None
    kernels: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def hardware_info() -> dict[str, Any]:
    repo_root = Path(__file__).resolve()
    while repo_root != repo_root.parent and not (repo_root / "tilelang/cuda/compile_options/ptxas.py").is_file():
        repo_root = repo_root.parent
    if (repo_root / "tilelang/cuda/compile_options/ptxas.py").is_file():
        sys.path.insert(0, str(repo_root))
    try:
        import torch
        import tilelang
    except Exception as exc:
        raise RuntimeError(f"TileLang environment import failed: {exc}") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch reports that CUDA is unavailable")
    device = torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(device)
    return {
        "device_index": device,
        "gpu": torch.cuda.get_device_name(device),
        "gpu_uuid": str(getattr(torch.cuda.get_device_properties(device), "uuid", "unknown")),
        "compute_capability": f"{major}.{minor}",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "tilelang_version": getattr(tilelang, "__version__", "unknown"),
        "python": sys.version.split()[0],
    }


def check_environment() -> dict[str, Any]:
    info = hardware_info()
    print(json.dumps(info, indent=2, sort_keys=True))
    return info


def extract_latency(output: str) -> float | None:
    for pattern in _LATENCY_PATTERNS:
        matches = pattern.findall(output)
        if matches:
            return float(matches[-1])
    return None


def benchmark_env(repo_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(repo_root), env.get("PYTHONPATH"))))
    return env


def evaluate(
    wrapper: Path,
    config: dict[str, Any],
    *,
    repo_root: Path,
    repeats: int = 3,
    timeout: float = 300.0,
) -> Evaluation:
    runs_ms: list[float] = []
    kernels = set()
    for repeat in range(repeats):
        try:
            process = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), str(wrapper)],
                input=json.dumps(config, sort_keys=True),
                cwd=repo_root,
                env=benchmark_env(repo_root),
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return Evaluation("timeout", runs_ms, None, f"run {repeat + 1}: timed out after {timeout:g}s ({exc})")
        except Exception as exc:
            return Evaluation("failed", runs_ms, None, f"run {repeat + 1}: failed to start: {exc}")

        output = f"{process.stdout}\n{process.stderr}"
        if process.returncode != 0:
            details = output.strip()[-4000:]
            return Evaluation("failed", runs_ms, None, f"run {repeat + 1}: exit code {process.returncode}\n{details}")
        latency = extract_latency(output)
        if latency is None or not math.isfinite(latency) or latency <= 0:
            details = output.strip()[-4000:]
            return Evaluation("failed", runs_ms, None, f"run {repeat + 1}: no valid latency marker found\n{details}")
        kernels.update(re.findall(r"^AUTODIAL_KERNEL=(\w+)$", process.stdout, re.MULTILINE))
        runs_ms.append(latency)

    return Evaluation("ok", runs_ms, sum(runs_ms) / len(runs_ms), kernels=sorted(kernels))


def _run_benchmark(wrapper: str) -> None:
    """Pass trial data directly to main(dials=...), including for older generated wrappers."""
    from ncu import discover_kernels

    sys.argv = [wrapper]
    benchmark = runpy.run_path(wrapper)["main"]
    with discover_kernels() as kernels:
        latency = float(benchmark(dials=json.load(sys.stdin)))
    if not math.isfinite(latency) or latency <= 0:
        raise ValueError(f"Invalid benchmark latency: {latency}")
    for name in sorted(kernels):
        print(f"AUTODIAL_KERNEL={name}")
    print(f"AUTODIAL_LATENCY_MS={latency}")


if __name__ == "__main__":
    _run_benchmark(sys.argv[1])
