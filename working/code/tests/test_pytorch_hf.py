"""Unit tests for PyTorch / HuggingFace offload adapter (mocked configs, OOM & macOS guards)."""

from __future__ import annotations

import json
import shlex
import subprocess
import unittest

from offload_optimiser.backends.base import SubprocessRunResult
from offload_optimiser.backends.pytorch_hf import (
    RESULT_MARKER,
    PyTorchHFBackend,
    build_worker_payload,
    parse_worker_stdout,
)
from offload_optimiser.backends.pytorch_worker import (
    _build_prompt_ids,
    _resolve_model_input_device,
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
        model = ModelSpec(
            path_or_repo="Qwen/Qwen3-8B",
            model_family="qwen3",
            n_layers=36,
            file_size_bytes=16 * (1024**3),
        )
        wl = WorkloadSpec(ctx_size=4096, n_prompt=512, n_gen=128)

        # accelerate GPU+CPU: NO disk offload_folder (Finding 4)
        cfg_acc = TrialConfig(
            backend="pytorch_hf",
            strategy="accelerate_gpu_cpu",
            params={"mode": "accelerate_gpu_cpu", "kv_cache": "quantized_fp8"},
        )
        p_acc = build_worker_payload(model, cfg_acc, wl, hw, offload_dir="/tmp/offload")
        self.assertEqual(p_acc["device_map"], "auto")
        self.assertIn("0", p_acc["max_memory"])
        self.assertIn("cpu", p_acc["max_memory"])
        self.assertIsNone(p_acc["offload_folder"])
        self.assertTrue(p_acc["offload_state_dict"])
        self.assertTrue(p_acc["offload_buffers"])
        self.assertTrue(p_acc["disable_thinking"])  # Finding 4 for Qwen3
        # Per transformers kv_cache.md, fp8 backend rejects nbits/q_group_size/axis_*
        self.assertEqual(p_acc["kv_cache"]["cache_implementation"], "quantized")
        self.assertEqual(p_acc["kv_cache"]["cache_config"], {"backend": "fp8"})

        # accelerate_disk: sets offload_folder AND tightens gpu+cpu max_memory < model weights (16 GiB)
        cfg_disk = TrialConfig(
            backend="pytorch_hf",
            strategy="accelerate_disk",
            params={"mode": "accelerate_disk"},
        )
        p_disk = build_worker_payload(model, cfg_disk, wl, hw, offload_dir="/tmp/offload")
        self.assertEqual(p_disk["offload_folder"], "/tmp/offload")
        gpu_gib = int(str(p_disk["max_memory"]["0"]).replace("GiB", ""))
        cpu_gib = int(str(p_disk["max_memory"]["cpu"]).replace("GiB", ""))
        self.assertLess(gpu_gib + cpu_gib, 16)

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
        self.assertIsNone(p_bnb4["offload_folder"])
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

    def test_reproducible_command_payload_json_runs_without_config_error(self) -> None:
        hw = _linux_hw()
        model = ModelSpec(
            path_or_repo="Qwen/Qwen3-8B",
            model_family="qwen3",
            file_size_bytes=16 * (1024**3),
        )
        cfg = TrialConfig(
            backend="pytorch_hf",
            strategy="accelerate_disk",
            params={
                "mode": "accelerate_disk",
                "kv_cache": "quantized_fp8",
                "offload_folder": "/tmp/custom_offload_test",
            },
            ctx_size=4096,
            n_prompt=256,
            n_gen=64,
        )
        wl = WorkloadSpec(ctx_size=4096, n_prompt=256, n_gen=64, warmup_runs=0, repetitions=1)

        def ok_runner(cmd: list[str], **_kwargs: object) -> SubprocessRunResult:
            return SubprocessRunResult(
                exit_code=0,
                stdout=f"{RESULT_MARKER}{json.dumps({'status': 'ok', 'pp_tps_samples': [100.0], 'tg_tps_samples': [10.0], 'ttft_ms_samples': [2560.0]})}\n",
                stderr="",
                timed_out=False,
                elapsed_s=1.0,
            )

        backend = PyTorchHFBackend(runner=ok_runner, lib_checker=_all_libs_present)
        outcome = backend.run_trial(model, cfg, wl, hw)
        self.assertIn("--payload-json", outcome.command_str)

        argv = shlex.split(outcome.command_str)
        payload_idx = argv.index("--payload-json") + 1
        embedded = json.loads(argv[payload_idx])
        self.assertEqual(embedded["mode"], "accelerate_disk")
        self.assertEqual(embedded["offload_folder"], "/tmp/custom_offload_test")
        self.assertEqual(embedded["kv_cache"]["cache_config"], {"backend": "fp8"})
        self.assertIn("max_memory", embedded)

        # Execute the emitted repro command for real and verify it parses --payload-json (never EXIT=2)
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=15, check=False)
        self.assertNotEqual(proc.returncode, 2, f"Unexpected argparse failure: {proc.stderr}")
        parsed = parse_worker_stdout(proc.stdout)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertIn(parsed["status"], ("ok", "unsupported_flag", "error"))

    def test_structured_worker_failures_preserved_on_exit_code_1(self) -> None:
        hw = _linux_hw()
        model = ModelSpec(path_or_repo="Qwen/Qwen3-8B", model_family="qwen3")
        cfg = TrialConfig(backend="pytorch_hf", strategy="bnb_4bit", params={"mode": "bnb_4bit"})
        wl = WorkloadSpec(warmup_runs=0, repetitions=1)

        for expected_status, err_msg in (
            ("unsupported_flag", "Missing required ML dependency: No module named 'torch'"),
            ("oom_ram", ""),  # Empty MemoryError() message with empty stderr
            ("oom_vram", "Allocated tensor exceeded limit"),
        ):
            worker_out = {"status": expected_status, "error_message": err_msg}

            def fail_runner(cmd: list[str], _out: dict = worker_out, **_kw: object) -> SubprocessRunResult:
                return SubprocessRunResult(
                    exit_code=1,
                    stdout=f"{RESULT_MARKER}{json.dumps(_out)}\n",
                    stderr="",
                    timed_out=False,
                    elapsed_s=0.5,
                    monitor=MonitorSnapshot(peak_rss_mb=1024.0),
                )

            backend = PyTorchHFBackend(runner=fail_runner, lib_checker=_all_libs_present)
            outcome = backend.run_trial(model, cfg, wl, hw)
            self.assertEqual(outcome.metrics.status, expected_status)
            self.assertEqual(outcome.metrics.error_message, err_msg)

    def test_airllm_compression_requires_bitsandbytes_or_none(self) -> None:
        def libs_no_bnb(name: str) -> tuple[bool, str | None]:
            if name == "bitsandbytes":
                return False, None
            return True, "1.0"

        backend = PyTorchHFBackend(lib_checker=libs_no_bnb)
        model = ModelSpec(path_or_repo="Qwen/Qwen3-8B", model_family="qwen3")

        cfg_4bit = TrialConfig(
            backend="pytorch_hf",
            strategy="airllm",
            params={"mode": "airllm", "airllm_compression": "4bit"},
        )
        ok_4bit, reason_4bit = backend.validate_config(model, cfg_4bit, _linux_hw())
        self.assertFalse(ok_4bit)
        self.assertIn("bitsandbytes", reason_4bit or "")

        cfg_uncomp = TrialConfig(
            backend="pytorch_hf",
            strategy="airllm",
            params={"mode": "airllm", "airllm_compression": None},
        )
        ok_uncomp, _ = backend.validate_config(model, cfg_uncomp, _linux_hw())
        self.assertTrue(ok_uncomp)

    def test_macos_mps_unified_memory_and_input_device_placement(self) -> None:
        mac_hw = _macos_hw()
        model = ModelSpec(
            path_or_repo="Qwen/Qwen3-8B",
            model_family="qwen3",
            file_size_bytes=16 * (1024**3),
        )
        wl = WorkloadSpec()

        # accelerate_gpu_cpu on macOS unified memory must NOT force {"cpu": ...} excluding "mps"
        cfg_gpu_cpu = TrialConfig(
            backend="pytorch_hf",
            strategy="accelerate_gpu_cpu",
            params={"mode": "accelerate_gpu_cpu"},
        )
        p_mac = build_worker_payload(model, cfg_gpu_cpu, wl, mac_hw)
        self.assertIsNone(p_mac["max_memory"])
        self.assertIsNone(p_mac["offload_folder"])

        # accelerate_disk on macOS includes "mps" and sets offload_folder
        cfg_disk = TrialConfig(
            backend="pytorch_hf",
            strategy="accelerate_disk",
            params={"mode": "accelerate_disk"},
        )
        p_mac_disk = build_worker_payload(model, cfg_disk, wl, mac_hw, offload_dir="/tmp/mac_disk")
        self.assertIn("mps", p_mac_disk["max_memory"])
        self.assertEqual(p_mac_disk["offload_folder"], "/tmp/mac_disk")

        # Input embedding device placement across MPS, sharded GPU+disk, and CPU
        class _FakeCuda:
            @staticmethod
            def is_available() -> bool:
                return False

        class _FakeMps:
            @staticmethod
            def is_available() -> bool:
                return True

        class _FakeBackends:
            mps = _FakeMps()

        class _FakeTorch:
            cuda = _FakeCuda()
            backends = _FakeBackends()
            mps = _FakeMps()

        class _FakeMpsModel:
            hf_device_map = {"model.embed_tokens": "mps", "model.layers.30": "disk"}

        class _FakeCudaShardModel:
            hf_device_map = {"model.embed_tokens": 0, "model.layers.20": "cpu", "lm_head": "disk"}

        self.assertEqual(_resolve_model_input_device(_FakeTorch, _FakeMpsModel()), "mps")
        self.assertEqual(_resolve_model_input_device(_FakeTorch, _FakeCudaShardModel()), "cuda:0")
        self.assertEqual(_resolve_model_input_device(_FakeTorch, object()), "mps")

        # Test disable_thinking wiring in _build_prompt_ids
        class _FakeTokenizer:
            def __init__(self) -> None:
                self.chat_calls: list[bool | None] = []

            def encode(self, _text: str, add_special_tokens: bool = True) -> list[int]:
                _ = add_special_tokens
                return [101, 102, 103, 104]

            def apply_chat_template(
                self,
                _msgs: object,
                tokenize: bool = True,
                add_generation_prompt: bool = True,
                enable_thinking: bool | None = None,
            ) -> list[int]:
                _ = (tokenize, add_generation_prompt)
                self.chat_calls.append(enable_thinking)
                return [201, 202, 203, 204]

        tok = _FakeTokenizer()
        raw_ids = _build_prompt_ids(tok, "hello", 8, disable_thinking=True, use_chat_template=False)
        self.assertEqual(len(raw_ids), 8)
        self.assertEqual(tok.chat_calls, [])

        chat_ids = _build_prompt_ids(tok, "hello", 8, disable_thinking=True, use_chat_template=True)
        self.assertEqual(len(chat_ids), 8)
        self.assertEqual(tok.chat_calls, [False])

    def test_validate_config_rejects_gguf_model(self) -> None:
        backend = PyTorchHFBackend(lib_checker=_all_libs_present)
        gguf_model = ModelSpec(path_or_repo="/models/Qwen3-14B-Q4_K_M.gguf", filename="Qwen3-14B-Q4_K_M.gguf")
        cfg = TrialConfig(backend="pytorch_hf", strategy="bnb_4bit", params={"mode": "bnb_4bit"})
        ok, reason = backend.validate_config(gguf_model, cfg, _linux_hw())
        self.assertFalse(ok)
        self.assertIn("GGUF", reason or "")

    def test_bnb_8bit_cpu_dispatch_valueerror_classified_as_oom_vram(self) -> None:
        from offload_optimiser.backends.base import classify_failure

        msg = (
            "Some modules are dispatched on the CPU or the disk. "
            "Make sure you have enough GPU RAM to fit the quantized model. "
            "If you want to dispatch the model on the CPU or the disk while keeping these modules in 32-bit, "
            "you need to set `llm_int8_enable_fp32_cpu_offload=True` and pass a custom `device_map`."
        )
        status, _ = classify_failure(1, "", msg, timed_out=False)
        self.assertEqual(status, "oom_vram")


if __name__ == "__main__":
    unittest.main()
