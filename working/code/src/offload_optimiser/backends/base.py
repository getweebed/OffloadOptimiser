"""Base backend interface, isolated subprocess runner, and failure classification."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import os
import re
import signal
import statistics
import subprocess
import time
from typing import Any

from offload_optimiser.monitor import MonitorSnapshot, ProcessMonitor
from offload_optimiser.schema import (
    HardwareProfile,
    ModelSpec,
    TrialConfig,
    TrialMetrics,
    WorkloadSpec,
)

_VRAM_OOM_PATTERNS = (
    re.compile(r"cuda\s+out\s+of\s+memory", re.IGNORECASE),
    re.compile(r"cudaerrorMemoryAllocation", re.IGNORECASE),
    re.compile(r"failed to allocate\s+cuda", re.IGNORECASE),
    re.compile(r"out of memory.*(cuda|vram|gpu|metal|vulkan|hip|rocm)", re.IGNORECASE),
    re.compile(r"(cuda|metal|vulkan|hip|cublas|ggml_cuda|ggml_metal).*out of memory", re.IGNORECASE),
    re.compile(r"not enough vram", re.IGNORECASE),
    re.compile(r"kIOGPUCommandBufferCallbackErrorOutOfMemory", re.IGNORECASE),
    re.compile(r"ggml_(?:backend_)?metal.*failed to allocate", re.IGNORECASE),
    re.compile(r"failed to allocate.*metal", re.IGNORECASE),
    re.compile(r"failed to (?:create|allocate).*mtlbuffer", re.IGNORECASE),
    re.compile(r"torch\.OutOfMemoryError", re.IGNORECASE),
    re.compile(r"CUDA error: out of memory", re.IGNORECASE),
    re.compile(r"enough gpu ram", re.IGNORECASE),
    re.compile(r"llm_int8_enable_fp32_cpu_offload", re.IGNORECASE),
)

_RAM_OOM_PATTERNS = (
    re.compile(r"std::bad_alloc", re.IGNORECASE),
    re.compile(r"cannot allocate memory", re.IGNORECASE),
    re.compile(r"memoryerror", re.IGNORECASE),
    re.compile(r"failed to allocate.*(cpu|host|ram|buffer)", re.IGNORECASE),
    re.compile(r"out of memory", re.IGNORECASE),
)

_UNSUPPORTED_FLAG_PATTERNS = (
    re.compile(r"error:\s*invalid argument:", re.IGNORECASE),
    re.compile(r"unknown argument:", re.IGNORECASE),
    re.compile(r"unrecognized arguments?:", re.IGNORECASE),
    re.compile(r"invalid option", re.IGNORECASE),
    re.compile(r"unsupported.*flag", re.IGNORECASE),
)


def classify_failure(
    exit_code: int | None,
    stdout: str,
    stderr: str,
    timed_out: bool = False,
) -> tuple[str, str]:
    """Classify a failed trial into schema v1.0 status + concise error snippet."""
    if timed_out:
        return "timeout", "Process exceeded configured timeout"

    combined = f"{stderr}\n{stdout}"
    for pat in _UNSUPPORTED_FLAG_PATTERNS:
        m = pat.search(combined)
        if m:
            return "unsupported_flag", _extract_snippet(combined, m.start())

    for pat in _VRAM_OOM_PATTERNS:
        m = pat.search(combined)
        if m:
            return "oom_vram", _extract_snippet(combined, m.start())

    for pat in _RAM_OOM_PATTERNS:
        m = pat.search(combined)
        if m:
            return "oom_ram", _extract_snippet(combined, m.start())

    # SIGKILL (137 or -9) on Linux is commonly the kernel OOM killer
    if exit_code in (-9, 137):
        return "oom_ram", f"Process killed with SIGKILL (exit_code={exit_code}, likely host OOM)"

    tail = _extract_tail(stderr or stdout)
    return "error", tail or f"Process exited with code {exit_code}"


def _extract_snippet(text: str, pos: int, max_chars: int = 240) -> str:
    start = max(0, text.rfind("\n", 0, pos) + 1)
    snippet = text[start : start + max_chars].strip()
    return " ".join(snippet.split())


def _extract_tail(text: str, max_chars: int = 240) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    joined = " | ".join(lines[-3:])
    return joined[-max_chars:]


def kill_process_tree(proc: subprocess.Popen[str]) -> None:
    """Force-terminate a subprocess and its entire process group."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "posix":
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGTERM)
            try:
                proc.wait(timeout=3.0)
                return
            except subprocess.TimeoutExpired:
                os.killpg(pgid, signal.SIGKILL)
        else:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
                return
            except subprocess.TimeoutExpired:
                proc.kill()
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        pass


@dataclass
class SubprocessRunResult:
    """Raw output and monitored telemetry from an isolated subprocess run."""

    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool
    elapsed_s: float
    monitor: MonitorSnapshot = field(default_factory=MonitorSnapshot)


def run_isolated_subprocess(
    cmd: list[str],
    timeout_s: int = 300,
    env: dict[str, str] | None = None,
    cwd: str | None = None,
    poll_interval_s: float = 0.1,
    monitor_gpu: bool = True,
) -> SubprocessRunResult:
    """Launch a subprocess in its own process group with live telemetry & timeout kill."""
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)

    start = time.monotonic()
    popen_kwargs: dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "env": merged_env,
        "cwd": cwd,
    }
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen(cmd, **popen_kwargs)
    monitor = ProcessMonitor(proc.pid, interval_s=poll_interval_s, enable_gpu=monitor_gpu)
    monitor.start()

    timed_out = False
    stdout = ""
    stderr = ""
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        kill_process_tree(proc)
        try:
            stdout, stderr = proc.communicate(timeout=2.0)
        except Exception:
            pass
    finally:
        snap = monitor.stop()

    elapsed_s = round(time.monotonic() - start, 3)
    return SubprocessRunResult(
        exit_code=proc.returncode,
        stdout=stdout or "",
        stderr=stderr or "",
        timed_out=timed_out,
        elapsed_s=elapsed_s,
        monitor=snap,
    )


def summarize_samples(samples: list[float]) -> tuple[float | None, float | None]:
    """Return `(mean, stddev)` rounded to 3 decimals for non-empty samples."""
    if not samples:
        return None, None
    mean_v = round(statistics.mean(samples), 3)
    std_v = round(statistics.stdev(samples), 3) if len(samples) > 1 else 0.0
    return mean_v, std_v


@dataclass
class TrialOutcome:
    """Result returned by a BackendAdapter for a single TrialConfig."""

    config: TrialConfig
    command_str: str
    backend_info: dict[str, Any]
    metrics: TrialMetrics
    notes: str = ""


class BackendAdapter(ABC):
    """Abstract interface implemented by `llama.cpp`, `PyTorch/HF`, and mock backends."""

    name: str = "base"

    @abstractmethod
    def is_available(self) -> tuple[bool, str]:
        """Return `(available, reason)` for this backend on the current host."""

    @abstractmethod
    def get_backend_info(self) -> dict[str, Any]:
        """Return schema v1.0 `backend` metadata dict (`name`, `tool`, `version`, `extra_libs`)."""

    @abstractmethod
    def validate_config(
        self,
        model: ModelSpec,
        config: TrialConfig,
        hardware: HardwareProfile,
    ) -> tuple[bool, str | None]:
        """Check whether `config` is valid/supported before launching a process."""

    @abstractmethod
    def build_command(
        self,
        model: ModelSpec,
        config: TrialConfig,
        workload: WorkloadSpec,
    ) -> list[str]:
        """Construct the exact reproducible command list for `config`."""

    @abstractmethod
    def run_trial(
        self,
        model: ModelSpec,
        config: TrialConfig,
        workload: WorkloadSpec,
        hardware: HardwareProfile,
    ) -> TrialOutcome:
        """Execute `config` (warmup + repetitions) and return a populated TrialOutcome."""
