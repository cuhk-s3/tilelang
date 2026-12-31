"""Profile one benchmark launch of a measured TileLang CUDA kernel with Nsight Compute."""

from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import runpy
import signal
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from runner import benchmark_env


SECTIONS = {
    "SpeedOfLight": "GPU Speed Of Light Throughput",
    "LaunchStats": "Launch Statistics",
    "Occupancy": "Occupancy",
    "MemoryWorkloadAnalysis": "Memory Workload Analysis",
    "WarpStateStats": "Warp State Statistics",
    "SchedulerStats": "Scheduler Statistics",
    "ComputeWorkloadAnalysis": "Compute Workload Analysis",
}
RANGE = "AutoDialBenchmark"
_GLOBAL = re.compile(r"\b__global__\s+void\s+(?:__launch_bounds__\s*\([^)]*\)\s*)?(\w+)\s*\(")


@contextmanager
def discover_kernels():
    """Read emitted device symbols on fresh and cached JIT loads, not in the timed callable."""
    from tilelang.jit.kernel import JITKernel

    names = set()
    install = JITKernel._set_adapter

    def capture(kernel, adapter):
        install(kernel, adapter)
        try:
            names.update(_GLOBAL.findall(kernel.get_kernel_source()))
        except Exception as exc:
            print(f"AutoDial: CUDA source unavailable: {exc}", file=sys.stderr)

    with patch.object(JITKernel, "_set_adapter", capture):
        yield names


def _profile_once(wrapper: str, config_file: str) -> None:
    """Run original setup and checks but replace timing/CUPTI with one NVTX-scoped call."""
    import torch
    import tilelang.profiler as profiler
    import tilelang.profiler.bench as bench

    def launch(fn, *args, **kwargs):
        with torch.cuda.nvtx.range(RANGE):
            fn()
        torch.cuda.synchronize()
        return 1.0

    sys.argv = [wrapper]
    with patch.object(profiler, "do_bench", launch), patch.object(bench, "do_bench", launch):
        runpy.run_path(wrapper)["main"](dials=json.loads(Path(config_file).read_text()))


def _value(text: str):
    text = text.strip()
    if text.lower() in ("", "n/a", "no data", "nan", "--"):
        return None
    try:
        number = float(text.replace(",", ""))
        return number if math.isfinite(number) else None
    except ValueError:
        return text


def parse_csv(text: str, kernel: str) -> dict:
    """Parse the details page, retaining repeated metrics, body labels and rule findings."""
    titles = {title.casefold(): name for name, title in SECTIONS.items()}
    sections = {name: [] for name in SECTIONS}
    rules = []
    launch = None
    reader = csv.reader(io.StringIO(text))
    required = {"ID", "Kernel Name", "Section Name", "Metric Name", "Metric Value"}
    header = next((row for row in reader if required.issubset(row)), None)
    if not header:
        raise ValueError(f"No NCU details for {kernel}: {text[-1500:]}")
    for row in reader:
        fields = dict(zip(header, row))
        if not fields.get("ID", "").isdigit():
            continue
        identity = {
            key: fields.get(key) for key in ("ID", "Process ID", "Kernel Name", "Context", "Stream", "Device", "Grid Size", "Block Size")
        }
        if identity["Kernel Name"] != kernel or (launch and identity != launch):
            raise ValueError(f"Expected exactly one launch of {kernel}, got {identity}")
        launch = identity
        title = fields.get("Section Name", "")
        section = titles.get(title.casefold(), title)
        if section not in sections:
            continue
        if fields.get("Metric Name") and "Metric Value" in fields:
            metric = {"name": fields["Metric Name"], "unit": fields.get("Metric Unit", ""), "value": _value(fields["Metric Value"])}
            if fields.get("Body Item Label"):
                metric["body"] = fields["Body Item Label"]
            sections[section].append(metric)
        if fields.get("Rule Name"):
            rules.append({"section": section, "name": fields["Rule Name"], "description": fields.get("Rule Description")})
    missing = [name for name, metrics in sections.items() if not metrics]
    if len(missing) == len(SECTIONS):
        raise ValueError(f"No usable metrics for {kernel}: {text[-1500:]}")
    return {"status": "partial" if missing else "ok", "launch": launch, "sections": sections, "missing": missing, "rules": rules}


def profile(wrapper: Path, measurement: dict, *, repo_root: Path, kernel: str | None, timeout: float) -> dict:
    """Never profile an invalid configuration or silently pick a launch in a multi-kernel operator."""
    if measurement["status"] != "ok":
        return {"status": "skipped", "error": "Benchmark failed"}
    names = measurement["kernels"]
    if kernel is None and len(names) == 1:
        kernel = names[0]
    if kernel not in names:
        return {"status": "failed", "error": f"Select an exact JIT CUDA symbol with --kernel; discovered: {names}"}
    with tempfile.TemporaryDirectory(prefix="autodial-ncu-") as directory:
        report = Path(directory) / "report.csv"
        config = Path(directory) / "config.json"
        config.write_text(json.dumps(measurement["config"]))
        cmd = [
            "ncu",
            "--config-file",
            "off",
            "--target-processes",
            "application-only",
            "--nvtx",
            "--nvtx-include",
            f"{RANGE}/",
            "--kernel-name-base",
            "function",
            "--kernel-name",
            kernel,
            "--launch-count",
            "1",
            "--print-kernel-base",
            "function",
            "--csv",
            "--page",
            "details",
            "--print-details",
            "all",
            "--print-units",
            "base",
            "--log-file",
            str(report),
        ]
        for section in SECTIONS:
            cmd.extend(["--section", section])
        cmd.extend([sys.executable, str(Path(__file__).resolve()), str(wrapper), str(config)])
        try:
            with subprocess.Popen(
                cmd,
                cwd=repo_root,
                env=benchmark_env(repo_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                start_new_session=True,
            ) as process:
                try:
                    output, _ = process.communicate(timeout=timeout)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    return {"status": "timeout", "error": f"NCU timed out after {timeout:g}s"}
            text = report.read_text(errors="replace") if report.exists() else ""
            if process.returncode or "==ERROR==" in text or not text:
                raise ValueError(f"NCU exit {process.returncode}: {output[-1500:]} {text[-1500:]}")
            return parse_csv(text, kernel)
        except (OSError, ValueError, csv.Error) as exc:
            return {"status": "failed", "error": str(exc)}


if __name__ == "__main__":
    _profile_once(*sys.argv[1:])
