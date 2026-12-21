"""Unit tests for PyTorch / HuggingFace offload adapter (mocked configs, OOM & macOS guards)."""

from __future__ import annotations

import json
import unittest

from offload_optimiser.backends.base import SubprocessRunResult
from offload_optimiser.backends.pytorch_hf import (
    RESULT_MARKER,
    PyTorchHFBackend,
    build_worker_payload,
)
from offload_optimiser.monitor import MonitorSnapshot
from offload_optimiser.schema import GPUInfo, HardwareProfile, ModelSpec, TrialConfig, WorkloadSpec


def _linux_hw() -> HardwareProfile:
    return HardwareProfile(
        device_id="linux-rtx5070",
        os_name="linux",
        os_version="Linux",
        arch="x86_64",
        cpu_model="Ryzen 7 7800X3D",
        cpu_cores_physical=8,
        cpu_threads=16,
        ram_total_mb=32768,
        ram_available_mb=24576,
        gpus=[GPUInfo("RTX 5070", "nvidia", 12227, 11000, 1227, "620.85")],
    )


def _macos_hw() -> HardwareProfile:
    return HardwareProfile(
        device_id="darwin-m2",
        os_name="darwin",
        os_version="macOS 15.2",
        arch="arm64",
        cpu_model="Apple M2",
        cpu_cores_physical=8,
        cpu_threads=8,
        ram_total_mb=8192,
        ram_available_mb=5200,
        gpus=[GPUInfo("Apple M2 (Unified Metal GPU)", "apple", 8192, 5200, 2992, "15.2", unified_memory=True)],
    )


def _all_libs_present(name: str) -> tuple[bool, str | None]:
    return True, "test-1.0"


def _no_libs_present(name: str) -> tuple[bool, str | None]:
    return False, None


class TestPyTorchHFAdapter(unittest.TestCase):
    """Mocked unit tests for PyTorch/HF config building, guards, and subprocess OOM handling."""

    def test_lazy_import_missing_libs_message(self) -> None:
        backend = PyTorchHFBackend(lib_checker=_no_libs_present)
        ok, msg = backend.is_available()
        self.assertFalse(ok)
        self.assertIn("torch", msg)
        self.assertIn("transformers", msg)
        self.assertIn("accelerate", msg)

    def test_airllm_blocked_on_macos_for_qwen3(self) -> None:
        # Finding 2: AirLLM must NOT be enabled on macOS (only Llama/Mistral on macOS, not Qwen3)
        backend = PyTorchHFBackend(lib_checker=_all_libs_present)
        model = ModelSpec(path_or_repo="Qwen/Qwen3-8B", model_family="qwen3", n_layers=36)
        cfg = TrialConfig(backend="pytorch_hf", strategy="airllm", params={"mode": "airllm"})

        ok_mac, reason_mac = backend.validate_config(model, cfg, _macos_hw())
        self.assertFalse(ok_mac)
        self.assertIn("Linux", reason_mac or "")

        ok_linux, _ = backend.validate_config(model, cfg, _linux_hw())
        self.assertTrue(ok_linux)

    def test_bnb_blocked_on_macos(self) -> None:
        backend = PyTorchHFBackend(lib_checker=_all_libs_present)
        model = ModelSpec(path_or_repo="Qwen/Qwen3-8B", model_family="qwen3")
        cfg = TrialConfig(backend="pytorch_hf", strategy="bnb_4bit", params={"mode": "bnb_4bit"})
        ok_mac, reason = backend.validate_config(model, cfg, _macos_hw())
        self.assertFalse(ok_mac)
        self.assertIn("bitsandbytes", reason or "")

    def test_payload_accelerate_bnb_and_kv_cache_fp8(self) -> None:
        hw = _linux_hw()
        model = ModelSpec(path_or_repo="Qwen/Qwen3-8B", model_family="qwen3", n_layers=36)
        wl = WorkloadSpec(ctx_size=4096, n_prompt=512, n_gen=128)

        # accelerate GPU+CPU with fp8 quantized KV cache
        cfg_acc = TrialConfig(
            backend="pytorch_hf",
            strategy="accelerate_gpu_cpu",
            params={"mode": "accelerate_gpu_cpu", "kv_cache": "quantized_fp8"},
        )
        p_acc = build_worker_payload(model, cfg_acc, wl, hw, offload_dir="/tmp/offload")
        self.assertEqual(p_acc["device_map"], "auto")
        self.assertIn("0", p_acc["max_memory"])
        self.assertIn("cpu", p_acc["max_memory"])
        self.assertEqual(p_acc["offload_folder"], "/tmp/offload")
        self.assertTrue(p_acc["offload_state_dict"])
        self.assertTrue(p_acc["offload_buffers"])
        self.assertTrue(p_acc["disable_thinking"])  # Finding 4 for Qwen3
        # Per transformers kv_cache.md, fp8 backend rejects nbits/q_group_size/axis_*
        self.assertEqual(p_acc["kv_cache"]["cache_implementation"], "quantized")
        self.assertEqual(p_acc["kv_cache"]["cache_config"], {"backend": "fp8"})

        # bitsandbytes 4-bit NF4 + double quant + bfloat16 compute
        cfg_bnb4 = TrialConfig(
            backend="pytorch_hf",
            strategy="bnb_4bit",
            params={"mode": "bnb_4bit", "kv_cache": "offloaded"},
        )
        p_bnb4 = build_worker_payload(model, cfg_bnb4, wl, hw)
        self.assertEqual(p_bnb4["bnb_4bit_quant_type"], "nf4")
        self.assertEqual(p_bnb4["bnb_4bit_compute_dtype"], "bfloat16")
        self.assertTrue(p_bnb4["bnb_4bit_use_double_quant"])
        self.assertEqual(p_bnb4["kv_cache"]["cache_implementation"], "offloaded")

        # bitsandbytes 8-bit + FP32 CPU offload
        cfg_bnb8 = TrialConfig(
            backend="pytorch_hf",
            strategy="bnb_8bit_cpu_offload",
            params={"mode": "bnb_8bit_cpu_offload"},
        )
        p_bnb8 = build_worker_payload(model, cfg_bnb8, wl, hw)
        self.assertTrue(p_bnb8["llm_int8_enable_fp32_cpu_offload"])

    def test_mocked_subprocess_success_and_cuda_oom(self) -> None:
        hw = _linux_hw()
        model = ModelSpec(path_or_repo="Qwen/Qwen3-8B", model_family="qwen3")
        cfg = TrialConfig(backend="pytorch_hf", strategy="bnb_4bit", params={"mode": "bnb_4bit"})
        wl = WorkloadSpec(warmup_runs=1, repetitions=2)

        # Mocked successful worker stdout
        mock_payload = {
            "status": "ok",
            "load_time_s": 6.4,
            "pp_tps_samples": [310.0, 320.0],
            "tg_tps_samples": [24.0, 25.0],
            "ttft_ms_samples": [1650.0, 1600.0],
            "torch_max_memory_reserved_mb": 6420.5,
            "notes": "mocked worker run",
        }

        def ok_runner(cmd: list[str], **_kwargs: object) -> SubprocessRunResult:
            return SubprocessRunResult(
                exit_code=0,
                stdout=f"Loading checkpoint...\n{RESULT_MARKER}{json.dumps(mock_payload)}\n",
                stderr="",
                timed_out=False,
                elapsed_s=10.0,
                monitor=MonitorSnapshot(peak_vram_mb=7000.0, peak_vram_process_mb=6300.0, peak_rss_mb=4100.0),
            )

        backend = PyTorchHFBackend(runner=ok_runner, lib_checker=_all_libs_present)
        out = backend.run_trial(model, cfg, wl, hw)
        self.assertEqual(out.metrics.status, "ok")
        self.assertAlmostEqual(out.metrics.tg_tps_mean or 0.0, 24.5, places=2)
        self.assertEqual(out.metrics.peak_vram_process_mb, 6420.5)

        # Mocked CUDA OOM crash in isolated subprocess (never crashes caller!)
        def oom_runner(cmd: list[str], **_kwargs: object) -> SubprocessRunResult:
            return SubprocessRunResult(
                exit_code=1,
                stdout="",
                stderr="torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 512.00 MiB",
                timed_out=False,
                elapsed_s=2.1,
                monitor=MonitorSnapshot(peak_vram_mb=12150.0, peak_rss_mb=5000.0),
            )

        backend_oom = PyTorchHFBackend(runner=oom_runner, lib_checker=_all_libs_present)
        out_oom = backend_oom.run_trial(model, cfg, wl, hw)
        self.assertEqual(out_oom.metrics.status, "oom_vram")
        self.assertEqual(out_oom.metrics.exit_code, 1)


if __name__ == "__main__":
    unittest.main()
