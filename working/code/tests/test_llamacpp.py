"""Unit tests for `llama.cpp` flag prober (master vs legacy), command builders, and parsers."""

from __future__ import annotations

import unittest

from offload_optimiser.backends.base import SubprocessRunResult, classify_failure
from offload_optimiser.backends.llamacpp import (
    LLAMA_MOE_EXPS_REGEX,
    LlamaCppBackend,
    build_llama_bench_command,
    build_llama_cli_command,
    parse_llama_bench_jsonl,
    parse_llama_cli_perf,
    parse_llama_metal_working_set_mb,
    parse_llamacpp_help,
    resolve_llamacpp_binary,
)
from offload_optimiser.monitor import MonitorSnapshot
from offload_optimiser.schema import GPUInfo, HardwareProfile, ModelSpec, TrialConfig, WorkloadSpec

MASTER_HELP = """\
-t, --threads N
-c, --ctx-size N
-b, --batch-size N
-ub, --ubatch-size N
-fa, --flash-attn [on|off|auto]
--perf, --no-perf
-kvo, --kv-offload, -nkvo, --no-kv-offload
-ctk, --cache-type-k TYPE
-ctv, --cache-type-v TYPE
-lm, --load-mode MODE
-lzm, --lazy-mode MODE
-ot, --override-tensor <pattern>=<buft>,...
-cmoe, --cpu-moe
-ncmoe, --n-cpu-moe N
--moe-cache-mib N
--moe-cache-cpu-share F
--moe-cache-fit
-ncffn, --n-cpu-ffn N
-ngl, --gpu-layers, --n-gpu-layers N
-fit, --fit [on|off]
-fitt, --fit-target MiB
-fitc, --fit-ctx N
-rea, --reasoning [on|off|auto]
-st, --single-turn
--ignore-eos
--simple-io
--no-display-prompt
--warmup, --no-warmup
"""

LEGACY_HELP = """\
-t, --threads N
-c, --ctx-size N
-b, --batch-size N
-ub, --ubatch-size N
-fa, --flash-attn                       enable Flash Attention (default: disabled)
--no-mmap                               do not memory-map model
--mlock                                 force system to keep model in RAM
-ctk, --cache-type-k TYPE
-ctv, --cache-type-v TYPE
-nkvo, --no-kv-offload
-ot, --override-tensor <pattern>=<buft>,...
-ngl, --gpu-layers N
-no-cnv, --no-conversation
--ignore-eos
--simple-io
--no-display-prompt
"""

CLASSIC_PERF_OUTPUT = """\
llama_perf_context_print:        load time =    3450.25 ms
llama_perf_context_print: prompt eval time =    1180.50 ms /   512 tokens (    2.31 ms per token,   433.71 tokens per second)
llama_perf_context_print:        eval time =    4250.00 ms /   128 runs   (   33.20 ms per token,    30.12 tokens per second)
"""

MODERN_SUMMARY_OUTPUT = """\
[ Prompt: 512.4 t/s | Generation: 41.8 t/s ]
"""


def _mock_hw() -> HardwareProfile:
    return HardwareProfile(
        device_id="linux-rtx5070",
        os_name="linux",
        os_version="Linux",
        arch="x86_64",
        cpu_model="Ryzen 7 7800X3D",
        cpu_cores_physical=8,
        cpu_threads=16,
        ram_total_mb=32768,
        ram_available_mb=24000,
        gpus=[GPUInfo("RTX 5070", "nvidia", 12227, 10500, 1727, "620.85")],
    )


class TestLlamaCppAdapter(unittest.TestCase):
    """Mocked tests for llama.cpp capability probing, command building, and parsing."""

    def test_probe_master_vs_legacy_help(self) -> None:
        m_caps = parse_llamacpp_help(MASTER_HELP, binary="/usr/bin/llama-cli", version="master-test")
        self.assertTrue(m_caps.supports_load_mode)
        self.assertFalse(m_caps.supports_no_mmap)
        self.assertFalse(m_caps.supports_mlock)
        self.assertTrue(m_caps.supports_flash_attn_value)
        self.assertFalse(m_caps.supports_flash_attn_bool)
        self.assertTrue(m_caps.supports_fit)
        self.assertTrue(m_caps.supports_cpu_moe)
        self.assertTrue(m_caps.supports_n_cpu_moe)
        self.assertTrue(m_caps.supports_moe_cache_mib)
        self.assertTrue(m_caps.supports_moe_cache_fit)
        self.assertTrue(m_caps.supports_n_cpu_ffn)
        self.assertTrue(m_caps.supports_reasoning)
        self.assertTrue(m_caps.supports_single_turn)

        l_caps = parse_llamacpp_help(LEGACY_HELP, binary="/usr/bin/llama-cli", version="legacy-test")
        self.assertFalse(l_caps.supports_load_mode)
        self.assertTrue(l_caps.supports_no_mmap)
        self.assertTrue(l_caps.supports_mlock)
        self.assertFalse(l_caps.supports_flash_attn_value)
        self.assertTrue(l_caps.supports_flash_attn_bool)
        self.assertFalse(l_caps.supports_fit)
        self.assertFalse(l_caps.supports_cpu_moe)
        self.assertTrue(l_caps.supports_override_tensor)
        self.assertTrue(l_caps.supports_no_conversation)

    def test_command_builder_master_moe_and_qwen3_reasoning_off(self) -> None:
        caps = parse_llamacpp_help(MASTER_HELP)
        model = ModelSpec(
            path_or_repo="/models/Qwen3-30B-A3B-Q4_K_M.gguf",
            architecture="moe",
            model_family="qwen3",
            n_layers=48,
            n_experts=128,
        )
        cfg = TrialConfig(
            backend="llama.cpp",
            strategy="moe_partial_cpu",
            params={
                "n_gpu_layers": "all",
                "n_cpu_moe": 18,
                "moe_cache_mib": 2048,
                "cache_type_k": "q8_0",
                "cache_type_v": "q8_0",
                "flash_attn": "on",
                "load_mode": "mmap",
                "threads": 8,
                "ubatch_size": 256,
                "fit": "off",
            },
            ctx_size=4096,
            n_prompt=512,
            n_gen=128,
        )
        cmd = build_llama_cli_command(caps, model, cfg, WorkloadSpec())
        self.assertIn("-fit", cmd)
        self.assertEqual(cmd[cmd.index("-fit") + 1], "off")
        self.assertIn("-ncmoe", cmd)
        self.assertEqual(cmd[cmd.index("-ncmoe") + 1], "18")
        self.assertIn("--moe-cache-mib", cmd)
        self.assertEqual(cmd[cmd.index("--moe-cache-mib") + 1], "2048")
        self.assertIn("-fa", cmd)
        self.assertEqual(cmd[cmd.index("-fa") + 1], "on")
        self.assertIn("-lm", cmd)
        self.assertEqual(cmd[cmd.index("-lm") + 1], "mmap")
        # Finding 4: Qwen3 passes --reasoning off automatically
        self.assertIn("--reasoning", cmd)
        self.assertEqual(cmd[cmd.index("--reasoning") + 1], "off")
        self.assertIn("-st", cmd)

    def test_command_builder_legacy_fallback_exact_moe_regex(self) -> None:
        caps = parse_llamacpp_help(LEGACY_HELP)
        model = ModelSpec(
            path_or_repo="/models/Qwen3-30B-A3B-Q4_K_M.gguf",
            architecture="moe",
            model_family="qwen3",
            n_layers=48,
        )
        cfg = TrialConfig(
            backend="llama.cpp",
            strategy="moe_all_cpu",
            params={
                "n_gpu_layers": "all",
                "cpu_moe": True,
                "flash_attn": "on",
                "load_mode": "none",
                "fit": "off",
            },
        )
        cmd = build_llama_cli_command(caps, model, cfg, WorkloadSpec())
        # Legacy build falls back to exact regex `\.ffn_.*exps=CPU` (Finding 1)
        self.assertIn("-ot", cmd)
        self.assertEqual(cmd[cmd.index("-ot") + 1], LLAMA_MOE_EXPS_REGEX)
        self.assertNotEqual(cmd[cmd.index("-ot") + 1], "exps=CPU")
        # Legacy load mode uses --no-mmap instead of -lm
        self.assertIn("--no-mmap", cmd)
        self.assertNotIn("-lm", cmd)
        # Legacy bare boolean -fa
        fa_idx = cmd.index("-fa")
        self.assertNotEqual(cmd[fa_idx + 1], "on")
        self.assertIn("-no-cnv", cmd)

    def test_llama_bench_command_separators(self) -> None:
        model = ModelSpec(path_or_repo="/models/m.gguf", architecture="moe")
        cfg = TrialConfig(
            backend="llama.cpp",
            strategy="moe_all_cpu",
            params={
                "n_gpu_layers": "all",
                "override_tensor": [LLAMA_MOE_EXPS_REGEX, "blk\\.0\\.ffn=CPU"],
                "device": "CUDA0,CUDA1",
            },
        )
        cmd = build_llama_bench_command("llama-bench", model, cfg, WorkloadSpec(repetitions=3))
        self.assertEqual(cmd[cmd.index("-ngl") + 1], "-1")
        # llama-bench uses `;` for -ot and `/` for -dev
        self.assertEqual(
            cmd[cmd.index("-ot") + 1],
            f"{LLAMA_MOE_EXPS_REGEX};blk\\.0\\.ffn=CPU",
        )
        self.assertEqual(cmd[cmd.index("-dev") + 1], "CUDA0/CUDA1")

    def test_parse_perf_and_llama_bench_jsonl(self) -> None:
        p1 = parse_llama_cli_perf(CLASSIC_PERF_OUTPUT)
        self.assertAlmostEqual(p1.load_time_s or 0.0, 3.4502, places=3)
        self.assertAlmostEqual(p1.pp_tps or 0.0, 433.71, places=2)
        self.assertAlmostEqual(p1.tg_tps or 0.0, 30.12, places=2)
        self.assertAlmostEqual(p1.ttft_ms or 0.0, 1180.50 + 4250.0 / 128.0, places=1)

        p2 = parse_llama_cli_perf(MODERN_SUMMARY_OUTPUT)
        self.assertAlmostEqual(p2.pp_tps or 0.0, 512.4, places=1)
        self.assertAlmostEqual(p2.tg_tps or 0.0, 41.8, places=1)

        bench_jsonl = (
            '{"n_prompt": 512, "n_gen": 0, "avg_ts": 410.5, "stddev_ts": 5.2, "samples_ts": [405.0, 416.0]}\n'
            '{"n_prompt": 0, "n_gen": 128, "avg_ts": 29.4, "stddev_ts": 0.4, "samples_ts": [29.0, 29.8]}\n'
        )
        parsed_b = parse_llama_bench_jsonl(bench_jsonl)
        self.assertEqual(parsed_b["pp_tps_mean"], 410.5)
        self.assertEqual(parsed_b["tg_tps_mean"], 29.4)
        self.assertEqual(len(parsed_b["tg_tps_samples"]), 2)

    def test_mocked_backend_run_trial_success_and_oom(self) -> None:
        caps = parse_llamacpp_help(MASTER_HELP)
        model = ModelSpec(path_or_repo="/models/qwen.gguf", n_layers=32, model_family="qwen3")
        cfg = TrialConfig(backend="llama.cpp", strategy="dense_partial_ngl", params={"n_gpu_layers": 20})
        wl = WorkloadSpec(warmup_runs=1, repetitions=2)

        # Mocked successful runner
        def ok_runner(cmd: list[str], **_kwargs: object) -> SubprocessRunResult:
            return SubprocessRunResult(
                exit_code=0,
                stdout="",
                stderr=CLASSIC_PERF_OUTPUT,
                timed_out=False,
                elapsed_s=5.0,
                monitor=MonitorSnapshot(
                    peak_vram_mb=9800.0,
                    peak_vram_process_mb=9200.0,
                    peak_rss_mb=14200.0,
                    swap_used_delta_mb=0.0,
                    disk_read_mb=4096.0,
                    samples=10,
                ),
            )

        backend = LlamaCppBackend(capabilities=caps, runner=ok_runner)
        outcome = backend.run_trial(model, cfg, wl, _mock_hw())
        self.assertEqual(outcome.metrics.status, "ok")
        self.assertEqual(len(outcome.metrics.tg_tps_samples), 2)
        self.assertEqual(outcome.metrics.peak_vram_mb, 9800.0)
        self.assertEqual(outcome.metrics.peak_rss_mb, 14200.0)

        # Mocked CUDA OOM runner
        def oom_runner(cmd: list[str], **_kwargs: object) -> SubprocessRunResult:
            return SubprocessRunResult(
                exit_code=1,
                stdout="",
                stderr="ggml_cuda_op_mul_mat: CUDA error: out of memory",
                timed_out=False,
                elapsed_s=1.2,
                monitor=MonitorSnapshot(peak_vram_mb=12100.0),
            )

        backend_oom = LlamaCppBackend(capabilities=caps, runner=oom_runner)
        oom_out = backend_oom.run_trial(model, cfg, wl, _mock_hw())
        self.assertEqual(oom_out.metrics.status, "oom_vram")

    def test_classify_failure_modes(self) -> None:
        self.assertEqual(classify_failure(1, "", "CUDA out of memory")[0], "oom_vram")
        self.assertEqual(classify_failure(1, "", "std::bad_alloc")[0], "oom_ram")
        self.assertEqual(classify_failure(137, "", "")[0], "oom_ram")
        self.assertEqual(classify_failure(1, "", "error: invalid argument: --foo")[0], "unsupported_flag")
        self.assertEqual(classify_failure(None, "", "", timed_out=True)[0], "timeout")

    def test_auto_prefers_llama_completion_and_no_cnv(self) -> None:
        # Both binaries available -> prefer llama-completion
        self.assertEqual(
            resolve_llamacpp_binary(
                "auto",
                which_fn=lambda b: f"/usr/sbin/{b}" if b in ("llama-completion", "llama-cli") else None,
            ),
            "llama-completion",
        )
        # Only llama-cli available -> fallback cleanly to llama-cli
        self.assertEqual(
            resolve_llamacpp_binary(
                "auto",
                which_fn=lambda b: "/usr/sbin/llama-cli" if b == "llama-cli" else None,
            ),
            "llama-cli",
        )

        # llama-completion supports BOTH -no-cnv and -st; must prefer -no-cnv for raw prompt parity
        completion_help = MASTER_HELP + "\n-cnv, --conversation, -no-cnv, --no-conversation\n"
        caps = parse_llamacpp_help(completion_help, binary="/usr/sbin/llama-completion", version="1.2.0-dev")
        self.assertTrue(caps.supports_no_conversation)
        self.assertTrue(caps.supports_single_turn)

        model = ModelSpec(
            path_or_repo="/models/Qwen3-14B-Q4_K_M.gguf",
            architecture="dense",
            model_family="qwen3",
            n_layers=40,
        )
        cfg = TrialConfig(backend="llama.cpp", strategy="dense_partial_ngl", params={"n_gpu_layers": 20})
        cmd = build_llama_cli_command(caps, model, cfg, WorkloadSpec())
        self.assertIn("-no-cnv", cmd)
        self.assertNotIn("-st", cmd)
        self.assertIn("--reasoning", cmd)

        # Explicit chat_mode=True uses -st and --reasoning off
        cfg_chat = TrialConfig(
            backend="llama.cpp",
            strategy="dense_partial_ngl",
            params={"n_gpu_layers": 20, "chat_mode": True},
        )
        cmd_chat = build_llama_cli_command(caps, model, cfg_chat, WorkloadSpec())
        self.assertIn("-st", cmd_chat)
        self.assertNotIn("-no-cnv", cmd_chat)
        self.assertEqual(cmd_chat[cmd_chat.index("--reasoning") + 1], "off")

    def test_modern_summary_derives_fallback_ttft_with_note(self) -> None:
        parsed = parse_llama_cli_perf(MODERN_SUMMARY_OUTPUT, n_prompt_hint=512)
        expected_ttft = round((512.0 / 512.4) * 1000.0 + (1000.0 / 41.8), 2)
        self.assertTrue(parsed.ttft_estimated)
        self.assertAlmostEqual(parsed.ttft_ms or 0.0, expected_ttft, places=2)

        caps = parse_llamacpp_help(MASTER_HELP, binary="/usr/sbin/llama-cli")
        model = ModelSpec(path_or_repo="/models/qwen.gguf", n_layers=32, model_family="qwen3")
        cfg = TrialConfig(
            backend="llama.cpp",
            strategy="dense_partial_ngl",
            params={"n_gpu_layers": 20},
            n_prompt=512,
            n_gen=128,
        )

        def modern_runner(cmd: list[str], **_kwargs: object) -> SubprocessRunResult:
            return SubprocessRunResult(
                exit_code=0,
                stdout=MODERN_SUMMARY_OUTPUT,
                stderr="",
                timed_out=False,
                elapsed_s=3.5,
                monitor=MonitorSnapshot(peak_vram_mb=8000.0, peak_rss_mb=10000.0),
            )

        backend = LlamaCppBackend(capabilities=caps, runner=modern_runner)
        outcome = backend.run_trial(model, cfg, WorkloadSpec(warmup_runs=0, repetitions=2), _mock_hw())
        self.assertEqual(outcome.metrics.status, "ok")
        self.assertIsNotNone(outcome.metrics.ttft_ms_mean)
        self.assertAlmostEqual(outcome.metrics.ttft_ms_mean or 0.0, expected_ttft, places=2)
        self.assertIn("ttft_ms derived from summary rates", outcome.notes)

    def test_validate_config_rejects_non_gguf_model(self) -> None:
        caps = parse_llamacpp_help(MASTER_HELP)
        backend = LlamaCppBackend(capabilities=caps)
        hf_model = ModelSpec(path_or_repo="Qwen/Qwen3-8B", filename="Qwen3-8B")
        cfg = TrialConfig(backend="llama.cpp", strategy="dense_partial_ngl", params={"n_gpu_layers": 10})
        ok, reason = backend.validate_config(hf_model, cfg, _mock_hw())
        self.assertFalse(ok)
        self.assertIn(".gguf", reason or "")

    def test_macos_metal_working_set_and_oom_classification(self) -> None:
        metal_stderr = (
            "ggml_metal_device_init: GPU name:   Apple M2\n"
            "ggml_metal_device_init: recommendedMaxWorkingSetSize  =  5726.63 MB\n"
            + CLASSIC_PERF_OUTPUT
        )
        self.assertAlmostEqual(parse_llama_metal_working_set_mb(metal_stderr) or 0.0, 5726.63, places=2)

        # Verify Metal buffer allocation error classifies as oom_vram (enabling monotonic pruning)
        st, _ = classify_failure(
            1,
            "",
            "ggml_backend_metal_buffer_type_alloc_buffer: error: failed to allocate buffer of size 5120 MB",
        )
        self.assertEqual(st, "oom_vram")

        # Verify Apple Silicon unified memory disables nvidia-smi monitoring & logs Metal working set
        mac_hw = HardwareProfile(
            device_id="macbook-m2-8gb",
            os_name="darwin",
            os_version="macOS 27.3",
            arch="arm64",
            cpu_model="Apple M2",
            cpu_cores_physical=8,
            cpu_threads=8,
            ram_total_mb=8192,
            ram_available_mb=5000,
            gpus=[GPUInfo("Apple M2 (Unified Metal GPU)", "apple", 8192, 5000, 3192, "27.3", unified_memory=True)],
        )
        observed_monitor_gpu: list[bool] = []

        def mac_runner(cmd: list[str], **kwargs: object) -> SubprocessRunResult:
            observed_monitor_gpu.append(bool(kwargs.get("monitor_gpu")))
            return SubprocessRunResult(
                exit_code=0,
                stdout="",
                stderr=metal_stderr,
                timed_out=False,
                elapsed_s=2.0,
                monitor=MonitorSnapshot(peak_rss_mb=3200.0, swap_used_delta_mb=0.0),
            )

        caps = parse_llamacpp_help(MASTER_HELP, binary="/opt/homebrew/bin/llama-completion")
        backend = LlamaCppBackend(capabilities=caps, runner=mac_runner)
        model = ModelSpec(path_or_repo="/models/Qwen3-4B-Q4_K_M.gguf", n_layers=36, model_family="qwen3")
        cfg = TrialConfig(backend="llama.cpp", strategy="dense_full_gpu", params={"n_gpu_layers": "all"})
        outcome = backend.run_trial(model, cfg, WorkloadSpec(warmup_runs=1, repetitions=1), mac_hw)
        self.assertEqual(outcome.metrics.status, "ok")
        self.assertEqual(observed_monitor_gpu, [False, False])
        self.assertIn("metal_recommended_max_working_set_mb=5726.63", outcome.notes)


if __name__ == "__main__":
    unittest.main()
