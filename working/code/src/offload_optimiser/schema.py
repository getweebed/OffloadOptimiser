"""Core data models, JSONL v1.0 schema validation, and atomic logging."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from typing import Any

SCHEMA_VERSION = "1.0"

VALID_STATUSES = frozenset(
    {
        "ok",
        "oom_vram",
        "oom_ram",
        "jetsam_kill",
        "timeout",
        "unsupported_flag",
        "error",
    }
)

VALID_ARCHITECTURES = frozenset({"dense", "moe", "unknown"})


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 Z format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_run_id(device_id: str, model_tag: str, backend_name: str, strategy_tag: str) -> str:
    """Generate a compact, filesystem-safe run identifier."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    parts = [stamp, device_id, model_tag, backend_name, strategy_tag]
    cleaned = [
        "".join(ch if ch.isalnum() or ch in ("-", "_") else "-" for ch in p.lower()).strip("-")
        for p in parts
        if p
    ]
    return "-".join(cleaned)


@dataclass
class GPUInfo:
    """Detected GPU device metadata."""

    name: str
    vendor: str  # "nvidia", "apple", "amd", "intel", "none"
    vram_total_mb: int
    vram_free_mb: int | None = None
    vram_used_mb: int | None = None
    driver_version: str | None = None
    unified_memory: bool = False
    index: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ToolInfo:
    """Installed CLI binary or Python library availability."""

    available: bool
    path: str | None = None
    version: str | None = None
    detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HardwareProfile:
    """Machine hardware & inference runtime profile."""

    device_id: str
    os_name: str  # "linux", "darwin", "windows", "ios"
    os_version: str
    arch: str
    cpu_model: str
    cpu_cores_physical: int
    cpu_threads: int
    ram_total_mb: int
    ram_available_mb: int
    swap_total_mb: int = 0
    swap_used_mb: int = 0
    disk_free_gb: float | None = None
    power_state: str = "unknown"  # "ac", "battery", "unknown"
    gpus: list[GPUInfo] = field(default_factory=list)
    tools: dict[str, ToolInfo] = field(default_factory=dict)
    python_libs: dict[str, ToolInfo] = field(default_factory=dict)

    @property
    def primary_gpu(self) -> GPUInfo | None:
        return self.gpus[0] if self.gpus else None

    @property
    def vram_total_mb(self) -> int:
        return self.primary_gpu.vram_total_mb if self.primary_gpu else 0

    @property
    def vram_free_mb(self) -> int:
        if not self.primary_gpu:
            return 0
        if self.primary_gpu.vram_free_mb is not None:
            return self.primary_gpu.vram_free_mb
        return self.primary_gpu.vram_total_mb

    @property
    def is_unified_memory(self) -> bool:
        return bool(self.primary_gpu and self.primary_gpu.unified_memory)

    def to_device_record(self) -> dict[str, Any]:
        """Serialize to the JSONL schema v1.0 `device` block."""
        gpu = self.primary_gpu
        driver_or_os = (
            gpu.driver_version
            if (gpu and gpu.driver_version)
            else self.os_version
        )
        return {
            "id": self.device_id,
            "os": self.os_name,
            "cpu": self.cpu_model,
            "cpu_cores_physical": self.cpu_cores_physical,
            "cpu_threads": self.cpu_threads,
            "gpu": gpu.name if gpu else "none",
            "vram_total_mb": gpu.vram_total_mb if gpu else 0,
            "ram_total_mb": self.ram_total_mb,
            "driver_or_os_ver": driver_or_os,
            "power_state": self.power_state,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "os_name": self.os_name,
            "os_version": self.os_version,
            "arch": self.arch,
            "cpu_model": self.cpu_model,
            "cpu_cores_physical": self.cpu_cores_physical,
            "cpu_threads": self.cpu_threads,
            "ram_total_mb": self.ram_total_mb,
            "ram_available_mb": self.ram_available_mb,
            "swap_total_mb": self.swap_total_mb,
            "swap_used_mb": self.swap_used_mb,
            "disk_free_gb": self.disk_free_gb,
            "power_state": self.power_state,
            "gpus": [g.to_dict() for g in self.gpus],
            "tools": {k: v.to_dict() for k, v in self.tools.items()},
            "python_libs": {k: v.to_dict() for k, v in self.python_libs.items()},
        }


@dataclass
class ModelSpec:
    """Normalized model metadata probed from GGUF header, HF config, or CLI args."""

    path_or_repo: str
    repo_id: str = ""
    filename: str = ""
    architecture: str = "dense"  # "dense", "moe", "unknown"
    model_family: str = "unknown"  # e.g. "qwen3", "llama", "olmoe", "mistral"
    n_layers: int = 32
    n_experts: int = 0
    n_experts_used: int = 0
    n_kv_heads: int = 8
    head_dim: int = 128
    params_total_b: float | None = None
    params_active_b: float | None = None
    quant: str = "unknown"
    file_size_bytes: int = 0
    sha256: str | None = None

    @property
    def is_moe(self) -> bool:
        return self.architecture == "moe" or self.n_experts > 0

    def estimate_kv_cache_bytes(
        self,
        ctx_size: int,
        cache_type_k: str = "f16",
        cache_type_v: str = "f16",
    ) -> int:
        """Estimate KV cache footprint in bytes for a given context and quant type."""
        bytes_per_elem = {
            "f32": 4.0,
            "f16": 2.0,
            "bf16": 2.0,
            "f8_e4m3": 1.0,
            "fp8": 1.0,
            "q8_0": 1.0625,
            "int8": 1.0,
            "q5_1": 0.75,
            "q5_0": 0.6875,
            "q4_1": 0.625,
            "q4_0": 0.5625,
            "iq4_nl": 0.5625,
            "int4": 0.5,
            "int2": 0.25,
        }
        bk = bytes_per_elem.get(cache_type_k.lower(), 2.0)
        bv = bytes_per_elem.get(cache_type_v.lower(), 2.0)
        elems_per_side = self.n_layers * self.n_kv_heads * self.head_dim * ctx_size
        return int(elems_per_side * (bk + bv))

    def to_model_record(self) -> dict[str, Any]:
        return {
            "repo_id": self.repo_id or self.path_or_repo,
            "filename": self.filename or Path(self.path_or_repo).name,
            "architecture": self.architecture,
            "params_total_b": self.params_total_b,
            "params_active_b": self.params_active_b,
            "quant": self.quant,
            "file_size_bytes": self.file_size_bytes,
            "sha256": self.sha256,
        }


@dataclass
class WorkloadSpec:
    """Standardized benchmark workload parameters."""

    prompt_id: str = "bench-512-v1"
    prompt_text: str = (
        "Explain how memory hierarchy, virtual memory paging, PCIe bandwidth, "
        "and GPU tensor offloading interact when executing large transformer "
        "language models on consumer hardware. Cover prefill compute bottlenecks, "
        "autoregressive decode memory bandwidth limits, KV cache growth with "
        "context length, and practical trade-offs between quantization and "
        "layer-wise CPU offloading."
    )
    ctx_size: int = 4096
    n_prompt: int = 512
    n_gen: int = 128
    n_depth: int = 0
    warmup_runs: int = 1
    repetitions: int = 3
    timeout_s: int = 300
    temperature: float = 0.0
    seed: int = 42

    def to_workload_record(self) -> dict[str, Any]:
        return {
            "prompt_id": self.prompt_id,
            "warmup_runs": self.warmup_runs,
            "repetitions": self.repetitions,
            "timeout_s": self.timeout_s,
            "temperature": self.temperature,
        }


@dataclass
class TrialConfig:
    """Single candidate offload configuration to benchmark."""

    backend: str  # "llama.cpp" or "pytorch_hf"
    strategy: str  # e.g. "dense_partial_ngl", "moe_partial_cpu", "bnb_4bit_nf4"
    params: dict[str, Any] = field(default_factory=dict)
    ctx_size: int = 4096
    n_prompt: int = 512
    n_gen: int = 128
    n_depth: int = 0
    stage: str = "manual"
    label: str = ""

    def signature(
        self,
        *,
        warmup_runs: int | None = None,
        repetitions: int | None = None,
    ) -> str:
        """Stable canonical signature used for deduplication."""
        payload: dict[str, Any] = {
            "backend": self.backend,
            "strategy": self.strategy,
            "ctx_size": self.ctx_size,
            "n_prompt": self.n_prompt,
            "n_gen": self.n_gen,
            "n_depth": self.n_depth,
            "params": self.params,
        }
        if warmup_runs is not None:
            payload["warmup_runs"] = warmup_runs
        if repetitions is not None:
            payload["repetitions"] = repetitions
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))


@dataclass
class TrialMetrics:
    """Measured telemetry and timing metrics for a single trial."""

    status: str = "error"
    exit_code: int | None = None
    error_message: str | None = None
    load_time_s: float | None = None
    pp_tps_mean: float | None = None
    pp_tps_stddev: float | None = None
    pp_tps_samples: list[float] = field(default_factory=list)
    tg_tps_mean: float | None = None
    tg_tps_stddev: float | None = None
    tg_tps_samples: list[float] = field(default_factory=list)
    ttft_ms_mean: float | None = None
    ttft_ms_samples: list[float] = field(default_factory=list)
    peak_vram_mb: float | None = None
    peak_vram_process_mb: float | None = None
    peak_rss_mb: float | None = None
    swap_used_delta_mb: float | None = None
    disk_read_mb: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BenchmarkRecord:
    """Complete JSONL v1.0 benchmark record matching `benchmark-plan-v1.md`."""

    schema_version: str
    run_id: str
    timestamp_utc: str
    device: dict[str, Any]
    backend: dict[str, Any]
    model: dict[str, Any]
    config: dict[str, Any]
    workload: dict[str, Any]
    metrics: dict[str, Any]
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BenchmarkRecord":
        validate_record_dict(data)
        return cls(
            schema_version=str(data["schema_version"]),
            run_id=str(data["run_id"]),
            timestamp_utc=str(data["timestamp_utc"]),
            device=dict(data["device"]),
            backend=dict(data["backend"]),
            model=dict(data["model"]),
            config=dict(data["config"]),
            workload=dict(data["workload"]),
            metrics=dict(data["metrics"]),
            notes=str(data.get("notes", "")),
        )


REQUIRED_TOP_KEYS = (
    "schema_version",
    "run_id",
    "timestamp_utc",
    "device",
    "backend",
    "model",
    "config",
    "workload",
    "metrics",
)

REQUIRED_DEVICE_KEYS = ("id", "os", "cpu", "gpu", "vram_total_mb", "ram_total_mb")
REQUIRED_BACKEND_KEYS = ("name", "tool")
REQUIRED_MODEL_KEYS = ("repo_id", "filename", "architecture")
REQUIRED_CONFIG_KEYS = ("strategy", "ctx_size", "n_prompt", "n_gen", "params", "command")
REQUIRED_WORKLOAD_KEYS = ("prompt_id", "warmup_runs", "repetitions", "timeout_s", "temperature")
REQUIRED_METRICS_KEYS = ("status",)


def validate_record_dict(data: dict[str, Any]) -> list[str]:
    """Validate a benchmark record dict against schema v1.0.

    Raises ValueError on schema violations and returns an empty list when valid.
    """
    errors: list[str] = []
    if not isinstance(data, dict):
        raise ValueError("Benchmark record must be a JSON object")

    for key in REQUIRED_TOP_KEYS:
        if key not in data:
            errors.append(f"missing top-level key: {key}")

    if errors:
        raise ValueError("; ".join(errors))

    if str(data["schema_version"]) != SCHEMA_VERSION:
        errors.append(
            f"unsupported schema_version: {data['schema_version']!r} (expected {SCHEMA_VERSION!r})"
        )

    section_checks = [
        ("device", REQUIRED_DEVICE_KEYS),
        ("backend", REQUIRED_BACKEND_KEYS),
        ("model", REQUIRED_MODEL_KEYS),
        ("config", REQUIRED_CONFIG_KEYS),
        ("workload", REQUIRED_WORKLOAD_KEYS),
        ("metrics", REQUIRED_METRICS_KEYS),
    ]
    for section, req_keys in section_checks:
        val = data.get(section)
        if not isinstance(val, dict):
            errors.append(f"section {section!r} must be an object")
            continue
        for req in req_keys:
            if req not in val:
                errors.append(f"missing {section}.{req}")

    if isinstance(data.get("model"), dict):
        arch = data["model"].get("architecture")
        if arch not in VALID_ARCHITECTURES:
            errors.append(f"invalid model.architecture: {arch!r}")

    if isinstance(data.get("metrics"), dict):
        status = data["metrics"].get("status")
        if status not in VALID_STATUSES:
            errors.append(f"invalid metrics.status: {status!r}")

    if errors:
        raise ValueError("; ".join(errors))
    return []


class JsonlLogger:
    """Crash-safe JSONL writer that validates every record before appending."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: BenchmarkRecord | dict[str, Any]) -> None:
        """Validate and atomically append a single JSONL line with fsync."""
        payload = record.to_dict() if isinstance(record, BenchmarkRecord) else dict(record)
        validate_record_dict(payload)
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        encoded = line.encode("utf-8")

        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
        fd = os.open(str(self.path), flags, 0o644)
        try:
            os.write(fd, encoded)
            os.fsync(fd)
        finally:
            os.close(fd)

    def write_all_atomic(self, records: list[BenchmarkRecord | dict[str, Any]]) -> None:
        """Atomically replace the JSONL file via temp file + os.replace."""
        lines: list[str] = []
        for rec in records:
            payload = rec.to_dict() if isinstance(rec, BenchmarkRecord) else dict(rec)
            validate_record_dict(payload)
            lines.append(json.dumps(payload, ensure_ascii=False) + "\n")

        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.path.parent),
            prefix=f".{self.path.name}.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.writelines(lines)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self.path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise


def load_jsonl_records(path: str | Path, strict: bool = True) -> list[BenchmarkRecord]:
    """Read and validate benchmark records from a JSONL file."""
    records: list[BenchmarkRecord] = []
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
                records.append(BenchmarkRecord.from_dict(obj))
            except Exception as exc:
                if strict:
                    raise ValueError(f"{file_path}:{line_no}: {exc}") from exc
    return records
