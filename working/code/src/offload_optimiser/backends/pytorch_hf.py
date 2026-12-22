"""PyTorch / HuggingFace offload adapter (`accelerate`, `bitsandbytes`, KV cache, Linux-only `AirLLM`)."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import shlex
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

from offload_optimiser.backends.base import (
    BackendAdapter,
    SubprocessRunResult,
    TrialOutcome,
    classify_failure,
    run_isolated_subprocess,
    summarize_samples,
)
from offload_optimiser.gguf_probe import is_gguf_model
from offload_optimiser.profiler import profile_hardware
from offload_optimiser.schema import (
    HardwareProfile,
    ModelSpec,
    TrialConfig,
    TrialMetrics,
    WorkloadSpec,
)

RESULT_MARKER = "__OFFLOAD_OPT_RESULT__:"

VALID_PYTORCH_MODES = frozenset(
    {
        "accelerate_gpu_cpu",
        "accelerate_disk",
        "bnb_4bit",
        "bnb_8bit",
        "bnb_8bit_cpu_offload",
        "airllm",
    }
)

VALID_KV_CACHE_MODES = frozenset(
    {"default", "offloaded", "offloaded_static", "quantized_fp8", "quantized_quanto", "quantized_hqq"}
)

SubprocessRunner = Callable[..., SubprocessRunResult]


def _lib_installed(mod_name: str) -> tuple[bool, str | None]:
    if importlib.util.find_spec(mod_name) is None:
        return False, None
    try:
        return True, importlib.metadata.version(mod_name)
    except importlib.metadata.PackageNotFoundError:
        return True, "installed"


def build_worker_payload(
    model: ModelSpec,
    config: TrialConfig,
    workload: WorkloadSpec,
    hardware: HardwareProfile,
    *,
    offload_dir: str | None = None,
) -> dict[str, Any]:
    """Serialize all trial settings into a structured payload for `pytorch_worker`."""
    params = dict(config.params)
    mode = str(params.get("mode", config.strategy))

    # Default VRAM & RAM limits leaving explicit headroom
    default_gpu_gib = (
        max(1, int((hardware.vram_free_mb - 1536) // 1024))
        if hardware.vram_free_mb > 2048
        else max(1, int(hardware.vram_total_mb // 1024) - 2)
    )
    default_cpu_gib = (
        max(2, int((hardware.ram_available_mb - 2048) // 1024))
        if hardware.ram_available_mb > 4096
        else max(2, int(hardware.ram_total_mb // 1024) - 2)
    )
    weights_gib = model.file_size_bytes / float(1024**3) if model.file_size_bytes > 0 else 0.0

    max_memory: dict[str, str] | None = params.get("max_memory")
    if max_memory is None:
        if mode == "accelerate_gpu_cpu":
            if hardware.is_unified_memory:
                # On Apple Silicon unified memory (MPS), leave max_memory=None unless
                # explicitly overridden so accelerate places weights on "mps" rather than CPU-only.
                if params.get("max_gpu_gib") is not None or params.get("max_cpu_gib") is not None:
                    mps_gib = int(params.get("max_gpu_gib", max(1, default_cpu_gib)))
                    cpu_gib = int(params.get("max_cpu_gib", max(1, default_cpu_gib)))
                    max_memory = {"mps": f"{mps_gib}GiB", "cpu": f"{cpu_gib}GiB"}
            else:
                gpu_gib = int(params.get("max_gpu_gib", max(1, default_gpu_gib)))
                cpu_gib = int(params.get("max_cpu_gib", max(2, default_cpu_gib)))
                max_memory = {}
                if hardware.gpus:
                    max_memory["0"] = f"{gpu_gib}GiB"
                max_memory["cpu"] = f"{cpu_gib}GiB"
        elif mode == "bnb_8bit_cpu_offload":
            gpu_gib = int(params.get("max_gpu_gib", max(1, default_gpu_gib)))
            cpu_gib = int(params.get("max_cpu_gib", max(2, default_cpu_gib)))
            max_memory = {}
            if hardware.gpus and not hardware.is_unified_memory:
                max_memory["0"] = f"{gpu_gib}GiB"
            max_memory["cpu"] = f"{cpu_gib}GiB"
        elif mode == "accelerate_disk":
            # Tighten memory budgets below model weight footprint when max_cpu_gib is unset
            # so accelerate genuinely spills layers to offload_folder on disk.
            if hardware.is_unified_memory:
                mps_gib = (
                    int(params["max_gpu_gib"])
                    if params.get("max_gpu_gib") is not None
                    else (
                        max(1, min(default_cpu_gib // 2, int(weights_gib * 0.35)))
                        if weights_gib > 0
                        else max(1, min(default_cpu_gib // 2, 2))
                    )
                )
                if params.get("max_cpu_gib") is not None:
                    cpu_gib = int(params["max_cpu_gib"])
                elif weights_gib > 0:
                    rem = max(1.0, weights_gib - mps_gib)
                    target_cpu = int(rem * 0.4)
                    if mps_gib + max(1, target_cpu) >= weights_gib and weights_gib > mps_gib + 1:
                        target_cpu = max(1, int(weights_gib - mps_gib - 1))
                    cpu_gib = max(1, min(max(1, default_cpu_gib // 2), max(1, target_cpu)))
                else:
                    cpu_gib = max(1, min(max(1, default_cpu_gib // 2), 2))
                max_memory = {"mps": f"{mps_gib}GiB", "cpu": f"{cpu_gib}GiB"}
            else:
                has_discrete_gpu = bool(hardware.gpus)
                if has_discrete_gpu:
                    if params.get("max_gpu_gib") is not None:
                        gpu_gib = int(params["max_gpu_gib"])
                    elif weights_gib > 0 and default_gpu_gib >= weights_gib:
                        gpu_gib = max(1, int(weights_gib * 0.4))
                    else:
                        gpu_gib = max(1, default_gpu_gib)
                else:
                    gpu_gib = 0

                if params.get("max_cpu_gib") is not None:
                    cpu_gib = int(params["max_cpu_gib"])
                elif weights_gib > 0:
                    rem = max(1.0, weights_gib - gpu_gib)
                    target_cpu = int(rem * 0.5)
                    if gpu_gib + max(1, target_cpu) >= weights_gib and weights_gib > gpu_gib + 1:
                        target_cpu = max(1, int(weights_gib - gpu_gib - 1))
                    cpu_gib = max(1, min(default_cpu_gib, max(1, target_cpu)))
                else:
                    cpu_gib = max(1, min(default_cpu_gib, 2))

                max_memory = {}
                if has_discrete_gpu:
                    max_memory["0"] = f"{gpu_gib}GiB"
                max_memory["cpu"] = f"{cpu_gib}GiB"

    # Restrict disk offload_folder strictly to accelerate_disk (or explicit user override)
    # so accelerate_gpu_cpu never silently spills to disk.
    if params.get("offload_folder"):
        resolved_offload_folder: str | None = str(params["offload_folder"])
    elif mode == "accelerate_disk":
        resolved_offload_folder = offload_dir or str(Path(tempfile.gettempdir()) / "offload_opt_disk")
    else:
        resolved_offload_folder = None

    if params.get("layer_shards_saving_path"):
        resolved_airllm_shards: str | None = str(params["layer_shards_saving_path"])
    elif mode == "airllm":
        resolved_airllm_shards = offload_dir or str(Path(tempfile.gettempdir()) / "offload_opt_airllm_shards")
    else:
        resolved_airllm_shards = None

    kv_cache_mode = str(params.get("kv_cache", "default"))
    kv_cache_config: dict[str, Any] = {"mode": kv_cache_mode}
    if kv_cache_mode == "quantized_fp8":
        # Per transformers kv_cache.md: fp8 backend rejects nbits/axis_key/axis_value/q_group_size/residual_length
        kv_cache_config["cache_implementation"] = "quantized"
        kv_cache_config["cache_config"] = {"backend": "fp8"}
    elif kv_cache_mode == "quantized_quanto":
        kv_cache_config["cache_implementation"] = "quantized"
        kv_cache_config["cache_config"] = {
            "backend": "quanto",
            "nbits": int(params.get("kv_nbits", 4)),
        }
    elif kv_cache_mode == "quantized_hqq":
        kv_cache_config["cache_implementation"] = "quantized"
        kv_cache_config["cache_config"] = {
            "backend": "hqq",
            "nbits": int(params.get("kv_nbits", 4)),
        }
    elif kv_cache_mode in ("offloaded", "offloaded_static"):
        kv_cache_config["cache_implementation"] = kv_cache_mode

    payload: dict[str, Any] = {
        "model_path_or_repo": model.path_or_repo,
        "model_family": model.model_family,
        "mode": mode,
        "dtype": str(params.get("dtype", "bfloat16")),
        "device_map": params.get("device_map", "auto"),
        "max_memory": max_memory,
        "offload_folder": resolved_offload_folder,
        "offload_state_dict": bool(params.get("offload_state_dict", True)),
        "offload_buffers": bool(params.get("offload_buffers", True)),
        "bnb_4bit_quant_type": str(params.get("bnb_4bit_quant_type", "nf4")),
        "bnb_4bit_compute_dtype": str(params.get("bnb_4bit_compute_dtype", "bfloat16")),
        "bnb_4bit_use_double_quant": bool(params.get("bnb_4bit_use_double_quant", True)),
        "llm_int8_enable_fp32_cpu_offload": bool(
            params.get("llm_int8_enable_fp32_cpu_offload", mode == "bnb_8bit_cpu_offload")
        ),
        "airllm_compression": params.get("airllm_compression", "4bit"),
        "airllm_prefetching": bool(params.get("airllm_prefetching", True)),
        "airllm_shards_dir": resolved_airllm_shards,
        "airllm_delete_original": bool(params.get("delete_original", False)),
        "kv_cache": kv_cache_config,
        "ctx_size": config.ctx_size,
        "n_prompt": config.n_prompt,
        "n_gen": config.n_gen,
        "prompt_text": workload.prompt_text,
        "warmup_runs": workload.warmup_runs,
        "repetitions": workload.repetitions,
        "temperature": workload.temperature,
        "seed": workload.seed,
        # Finding 4: keep reasoning disabled by default for Qwen3 parity with llama.cpp
        "disable_thinking": bool(params.get("disable_thinking", model.model_family == "qwen3")),
    }
    return payload


def parse_worker_stdout(stdout: str) -> dict[str, Any] | None:
    """Extract the JSON result emitted by `pytorch_worker.py` after RESULT_MARKER."""
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith(RESULT_MARKER):
            raw_json = stripped[len(RESULT_MARKER) :].strip()
            try:
                parsed = json.loads(raw_json)
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
    return None


class PyTorchHFBackend(BackendAdapter):
    """Isolated-subprocess PyTorch / HuggingFace offload backend."""

    name = "pytorch_hf"

    def __init__(
        self,
        python_executable: str | None = None,
        runner: SubprocessRunner = run_isolated_subprocess,
        lib_checker: Callable[[str], tuple[bool, str | None]] = _lib_installed,
    ) -> None:
        self.python_executable = python_executable or sys.executable
        self._runner = runner
        self._lib_checker = lib_checker

    def is_available(self) -> tuple[bool, str]:
        missing: list[str] = []
        versions: list[str] = []
        for lib in ("torch", "transformers", "accelerate"):
            ok, ver = self._lib_checker(lib)
            if ok:
                versions.append(f"{lib}={ver}")
            else:
                missing.append(lib)
        if missing:
            return (
                False,
                f"Missing required Python packages for PyTorch/HF backend: {', '.join(missing)}. "
                "Install optional extras (`pip install torch transformers accelerate`) to enable.",
            )
        return True, ", ".join(versions)

    def get_backend_info(self) -> dict[str, Any]:
        extra: dict[str, str] = {}
        for lib in ("torch", "transformers", "accelerate", "bitsandbytes", "airllm"):
            ok, ver = self._lib_checker(lib)
            if ok and ver:
                extra[lib] = ver
        return {
            "name": self.name,
            "tool": "transformers+accelerate",
            "version": extra.get("transformers", "uninstalled"),
            "extra_libs": extra,
        }

    def validate_config(
        self,
        model: ModelSpec,
        config: TrialConfig,
        hardware: HardwareProfile,
    ) -> tuple[bool, str | None]:
        if is_gguf_model(model.path_or_repo) or is_gguf_model(model.filename):
            return (
                False,
                f"PyTorch/HF backend requires a HuggingFace model directory or org/repo ID "
                f"(got GGUF file {model.path_or_repo!r})",
            )

        mode = str(config.params.get("mode", config.strategy))
        if mode not in VALID_PYTORCH_MODES:
            return False, f"Unknown PyTorch/HF offload mode: {mode!r}"

        kv_cache = str(config.params.get("kv_cache", "default"))
        if kv_cache not in VALID_KV_CACHE_MODES:
            return False, f"Unknown KV cache mode: {kv_cache!r}"

        # Finding 2: AirLLM is Linux-only here (macOS AirLLM only supports Llama/Mistral, NOT Qwen3)
        if mode == "airllm":
            if hardware.os_name != "linux":
                return (
                    False,
                    f"AirLLM adapter is restricted to Linux (current OS: {hardware.os_name}); "
                    "AirLLM on macOS only supports Llama/Mistral architectures and is disabled for Qwen3/non-Linux.",
                )
            ok_air, _ = self._lib_checker("airllm")
            if not ok_air:
                return False, "Optional package 'airllm' is not installed"
            air_comp = config.params.get("airllm_compression", "4bit")
            if air_comp in ("4bit", "8bit"):
                ok_bnb, _ = self._lib_checker("bitsandbytes")
                if not ok_bnb:
                    return (
                        False,
                        f"AirLLM compression={air_comp!r} requires optional package 'bitsandbytes' "
                        "(install bitsandbytes or set airllm_compression=None)",
                    )

        # bitsandbytes is not supported on macOS Metal
        if mode.startswith("bnb_"):
            if hardware.os_name == "darwin":
                return False, "bitsandbytes is not supported on macOS / Apple Metal"
            ok_bnb, _ = self._lib_checker("bitsandbytes")
            if not ok_bnb:
                return False, "Optional package 'bitsandbytes' is not installed"

        avail, reason = self.is_available()
        if not avail:
            return False, reason

        return True, None

    def build_command(
        self,
        model: ModelSpec,
        config: TrialConfig,
        workload: WorkloadSpec,
        config_file: str | None = None,
        *,
        hardware: HardwareProfile | None = None,
        payload: dict[str, Any] | None = None,
    ) -> list[str]:
        cmd = [self.python_executable, "-m", "offload_optimiser.backends.pytorch_worker"]
        if config_file:
            cmd.extend(["--config", config_file])
        else:
            resolved_payload = payload
            if resolved_payload is None:
                hw = hardware if hardware is not None else profile_hardware()
                resolved_payload = build_worker_payload(model, config, workload, hw)
            cmd.extend(
                [
                    "--payload-json",
                    json.dumps(resolved_payload, sort_keys=True, separators=(",", ":")),
                ]
            )
        return cmd

    def run_trial(
        self,
        model: ModelSpec,
        config: TrialConfig,
        workload: WorkloadSpec,
        hardware: HardwareProfile,
    ) -> TrialOutcome:
        valid, reason = self.validate_config(model, config, hardware)
        if not valid:
            return TrialOutcome(
                config=config,
                command_str="",
                backend_info=self.get_backend_info(),
                metrics=TrialMetrics(
                    status="unsupported_flag",
                    exit_code=None,
                    error_message=reason,
                ),
            )

        mode = str(config.params.get("mode", config.strategy))
        with tempfile.TemporaryDirectory(prefix="offload_opt_pt_") as tmp_dir:
            offload_dir: str | None = None
            if mode in ("accelerate_disk", "airllm") or config.params.get("offload_folder"):
                offload_dir = str(Path(tmp_dir) / "offload")
                Path(offload_dir).mkdir(parents=True, exist_ok=True)
            cfg_path = Path(tmp_dir) / "trial_payload.json"

            payload = build_worker_payload(
                model,
                config,
                workload,
                hardware,
                offload_dir=offload_dir,
            )
            cfg_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

            repro_payload = build_worker_payload(
                model,
                config,
                workload,
                hardware,
                offload_dir=None,
            )
            cmd = self.build_command(model, config, workload, config_file=str(cfg_path))
            repro_cmd = shlex.join(
                self.build_command(model, config, workload, payload=repro_payload)
            )
            monitor_gpu = bool(hardware.gpus and not hardware.is_unified_memory)

            res = self._runner(
                cmd,
                timeout_s=workload.timeout_s,
                monitor_gpu=monitor_gpu,
            )

            if res.timed_out:
                status, err_msg = classify_failure(
                    res.exit_code, res.stdout, res.stderr, timed_out=True
                )
                return TrialOutcome(
                    config=config,
                    command_str=repro_cmd,
                    backend_info=self.get_backend_info(),
                    metrics=TrialMetrics(
                        status=status,
                        exit_code=res.exit_code,
                        error_message=err_msg,
                        peak_vram_mb=res.monitor.peak_vram_mb,
                        peak_vram_process_mb=res.monitor.peak_vram_process_mb,
                        peak_rss_mb=res.monitor.peak_rss_mb,
                        swap_used_delta_mb=res.monitor.swap_used_delta_mb,
                        disk_read_mb=res.monitor.disk_read_mb,
                    ),
                )

            # Parse structured worker result BEFORE classify_failure() so structured
            # statuses (oom_vram, oom_ram, unsupported_flag) emitted with exit_code=1 are preserved.
            parsed = parse_worker_stdout(res.stdout)
            if parsed is not None and parsed.get("status") != "ok":
                return TrialOutcome(
                    config=config,
                    command_str=repro_cmd,
                    backend_info=self.get_backend_info(),
                    metrics=TrialMetrics(
                        status=str(parsed.get("status", "error")),
                        exit_code=res.exit_code,
                        error_message=parsed.get("error_message"),
                        peak_vram_mb=res.monitor.peak_vram_mb,
                        peak_vram_process_mb=res.monitor.peak_vram_process_mb,
                        peak_rss_mb=res.monitor.peak_rss_mb,
                        swap_used_delta_mb=res.monitor.swap_used_delta_mb,
                        disk_read_mb=res.monitor.disk_read_mb,
                    ),
                )

            if res.exit_code != 0:
                status, err_msg = classify_failure(
                    res.exit_code, res.stdout, res.stderr, res.timed_out
                )
                return TrialOutcome(
                    config=config,
                    command_str=repro_cmd,
                    backend_info=self.get_backend_info(),
                    metrics=TrialMetrics(
                        status=status,
                        exit_code=res.exit_code,
                        error_message=err_msg,
                        peak_vram_mb=res.monitor.peak_vram_mb,
                        peak_vram_process_mb=res.monitor.peak_vram_process_mb,
                        peak_rss_mb=res.monitor.peak_rss_mb,
                        swap_used_delta_mb=res.monitor.swap_used_delta_mb,
                        disk_read_mb=res.monitor.disk_read_mb,
                    ),
                )

            if not parsed:
                return TrialOutcome(
                    config=config,
                    command_str=repro_cmd,
                    backend_info=self.get_backend_info(),
                    metrics=TrialMetrics(
                        status="error",
                        exit_code=0,
                        error_message="PyTorch worker exited 0 without emitting structured result",
                        peak_vram_mb=res.monitor.peak_vram_mb,
                        peak_vram_process_mb=res.monitor.peak_vram_process_mb,
                        peak_rss_mb=res.monitor.peak_rss_mb,
                        swap_used_delta_mb=res.monitor.swap_used_delta_mb,
                        disk_read_mb=res.monitor.disk_read_mb,
                    ),
                )

            pp_samples = [float(x) for x in parsed.get("pp_tps_samples", [])]
            tg_samples = [float(x) for x in parsed.get("tg_tps_samples", [])]
            ttft_samples = [float(x) for x in parsed.get("ttft_ms_samples", [])]
            pp_mean, pp_std = summarize_samples(pp_samples)
            tg_mean, tg_std = summarize_samples(tg_samples)
            ttft_mean, _ = summarize_samples(ttft_samples)

            # Combine NVML monitor VRAM with PyTorch internal max_memory_reserved
            torch_vram_mb = parsed.get("torch_max_memory_reserved_mb")
            peak_vram_proc = res.monitor.peak_vram_process_mb
            if torch_vram_mb is not None:
                peak_vram_proc = max(peak_vram_proc or 0.0, float(torch_vram_mb))

            return TrialOutcome(
                config=config,
                command_str=repro_cmd,
                backend_info=self.get_backend_info(),
                metrics=TrialMetrics(
                    status="ok",
                    exit_code=0,
                    error_message=None,
                    load_time_s=parsed.get("load_time_s"),
                    pp_tps_mean=pp_mean,
                    pp_tps_stddev=pp_std,
                    pp_tps_samples=pp_samples,
                    tg_tps_mean=tg_mean,
                    tg_tps_stddev=tg_std,
                    tg_tps_samples=tg_samples,
                    ttft_ms_mean=ttft_mean,
                    ttft_ms_samples=ttft_samples,
                    peak_vram_mb=res.monitor.peak_vram_mb or peak_vram_proc,
                    peak_vram_process_mb=peak_vram_proc,
                    peak_rss_mb=res.monitor.peak_rss_mb,
                    swap_used_delta_mb=res.monitor.swap_used_delta_mb,
                    disk_read_mb=res.monitor.disk_read_mb,
                ),
                notes=str(parsed.get("notes", "")),
            )
