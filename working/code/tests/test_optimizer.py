"""Unit tests for the 4-stage pruned auto-optimizer using clearly labeled mocked backends."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from typing import Any

from offload_optimiser.analyzer import compute_pareto_summary
from offload_optimiser.backends.base import BackendAdapter, TrialOutcome
from offload_optimiser.backends.pytorch_hf import PyTorchHFBackend
from offload_optimiser.optimizer import (
    AutoOptimizer,
    OptimizerConfig,
    assess_feasibility,
    build_default_backends,
)
from offload_optimiser.schema import (
    SCHEMA_VERSION,
    BenchmarkRecord,
    GPUInfo,
    HardwareProfile,
    ModelSpec,
    TrialConfig,
    TrialMetrics,
    WorkloadSpec,
    load_jsonl_records,
)


class SyntheticMockBackend(BackendAdapter):
    """Deterministic MOCKED backend simulating VRAM OOM thresholds and tok/s curves.

    Used strictly for unit testing optimizer binary search, monotonic OOM pruning,
    and coordinate refinement — NOT real hardware benchmark data.
    """

    def __init__(
        self,
        name: str,
        *,
        max_dense_ngl: int = 24,
        min_ncffn: int = 16,
        min_ncmoe: int = 18,
        fail_bnb8: bool = True,
    ) -> None:
        self.name = name
        self.max_dense_ngl = max_dense_ngl
        self.min_ncffn = min_ncffn
        self.min_ncmoe = min_ncmoe
        self.fail_bnb8 = fail_bnb8
        self.calls: list[TrialConfig] = []

    def is_available(self) -> tuple[bool, str]:
        return True, "mocked-backend"

    def get_backend_info(self) -> dict[str, Any]:
        return {"name": self.name, "tool": "mock-tool", "version": "mock-0.0", "extra_libs": {}}

    def validate_config(
        self,
        model: ModelSpec,
        config: TrialConfig,
        hardware: HardwareProfile,
    ) -> tuple[bool, str | None]:
        return True, None

    def build_command(
        self,
        model: ModelSpec,
        config: TrialConfig,
        workload: WorkloadSpec,
    ) -> list[str]:
        return ["mock-bin", config.strategy, config.label]

    def run_trial(
        self,
        model: ModelSpec,
        config: TrialConfig,
        workload: WorkloadSpec,
        hardware: HardwareProfile,
    ) -> TrialOutcome:
        self.calls.append(config)
        p = config.params
        cmd = f"mock-bin --strategy {config.strategy} --label {config.label}"

        if self.name == "llama.cpp":
            # Dense -ngl boundary simulation
            ngl = p.get("n_gpu_layers")
            ncffn = int(p.get("n_cpu_ffn") or 0)
            ncmoe = p.get("n_cpu_moe")
            kv_bonus = 2 if p.get("cache_type_k") in ("q8_0", "q4_0") else 0

            if model.is_moe:
                if ncmoe is not None and not p.get("cpu_moe"):
                    if int(ncmoe) < (self.min_ncmoe - kv_bonus):
                        return self._oom(config, cmd)
                    tg = 42.0 - 0.8 * int(ncmoe) + (1.5 if p.get("flash_attn") == "on" else 0.0)
                    vram = 10500.0 - 150.0 * int(ncmoe)
                    return self._ok(config, cmd, tg=max(5.0, tg), pp=tg * 12.0, vram=vram, rss=18000.0)
                if p.get("cpu_moe"):
                    cache = int(p.get("moe_cache_mib") or 0)
                    if cache > 3500:
                        return self._oom(config, cmd)
                    tg = 18.0 + (cache / 500.0) * 3.0
                    return self._ok(config, cmd, tg=tg, pp=tg * 10.0, vram=4200.0 + cache, rss=19500.0)
            else:
                if ncffn > 0:
                    if ncffn < self.min_ncffn:
                        return self._oom(config, cmd)
                    tg = 26.0 - 0.5 * ncffn
                    return self._ok(config, cmd, tg=max(4.0, tg), pp=tg * 11.0, vram=10000.0 - 100.0 * ncffn, rss=17000.0)
                if isinstance(ngl, int) or ngl == "all":
                    eff_ngl = (model.n_layers + 1) if ngl == "all" else int(ngl)
                    if eff_ngl > (self.max_dense_ngl + kv_bonus):
                        return self._oom(config, cmd)
                    tg = 3.5 + 0.9 * eff_ngl + (1.2 if p.get("threads") == 8 else 0.0)
                    if p.get("cache_type_k") == "q8_0":
                        tg += 0.8
                    vram = 800.0 + 380.0 * eff_ngl
                    return self._ok(config, cmd, tg=tg, pp=tg * 10.0, vram=vram, rss=20000.0 - 300.0 * eff_ngl)

            # Fallback baseline (-fit on, etc.)
            return self._ok(config, cmd, tg=14.0, pp=160.0, vram=9500.0, rss=16000.0)

        # PyTorch/HF mock behavior
        mode = str(p.get("mode", config.strategy))
        if mode == "bnb_8bit" and self.fail_bnb8:
            return self._oom(config, cmd)
        speeds = {
            "bnb_4bit": (29.0, 320.0, 6200.0, 4200.0),
            "bnb_8bit_cpu_offload": (11.5, 140.0, 9800.0, 14000.0),
            "accelerate_gpu_cpu": (8.2, 110.0, 10200.0, 16500.0),
            "accelerate_disk": (1.4, 25.0, 4000.0, 8000.0),
            "airllm": (0.4, 8.0, 2800.0, 4500.0),
        }
        tg, pp, vram, rss = speeds.get(mode, (5.0, 50.0, 5000.0, 8000.0))
        if p.get("kv_cache") == "quantized_fp8":
            vram -= 600.0
            tg += 0.5
        return self._ok(config, cmd, tg=tg, pp=pp, vram=vram, rss=rss)

    def _ok(self, cfg: TrialConfig, cmd: str, *, tg: float, pp: float, vram: float, rss: float) -> TrialOutcome:
        ttft_ms = round(float(cfg.n_prompt) / max(pp, 1.0) * 1000.0, 2)
        return TrialOutcome(
            config=cfg,
            command_str=cmd,
            backend_info=self.get_backend_info(),
            metrics=TrialMetrics(
                status="ok",
                exit_code=0,
                load_time_s=2.0,
                pp_tps_mean=round(pp, 2),
                pp_tps_stddev=0.0,
                pp_tps_samples=[round(pp, 2)],
                tg_tps_mean=round(tg, 2),
                tg_tps_stddev=0.0,
                tg_tps_samples=[round(tg, 2)],
                ttft_ms_mean=ttft_ms,
                ttft_ms_samples=[ttft_ms],
                peak_vram_mb=round(vram, 1),
                peak_vram_process_mb=round(vram * 0.95, 1),
                peak_rss_mb=round(rss, 1),
                swap_used_delta_mb=0.0,
                disk_read_mb=1024.0,
            ),
            notes="MOCKED TEST DATA",
        )

    def _oom(self, cfg: TrialConfig, cmd: str) -> TrialOutcome:
        return TrialOutcome(
            config=cfg,
            command_str=cmd,
            backend_info=self.get_backend_info(),
            metrics=TrialMetrics(
                status="oom_vram",
                exit_code=1,
                error_message="Mocked CUDA OOM",
                peak_vram_mb=12200.0,
            ),
            notes="MOCKED OOM TEST DATA",
        )


def _pc_hw() -> HardwareProfile:
    return HardwareProfile(
        device_id="linux-rtx5070",
        os_name="linux",
        os_version="Linux",
        arch="x86_64",
        cpu_model="Ryzen 7 7800X3D",
        cpu_cores_physical=8,
        cpu_threads=16,
        ram_total_mb=32768,
        ram_available_mb=26000,
        gpus=[GPUInfo("RTX 5070", "nvidia", 12227, 11200, 1027, "620.85")],
    )


class TestAutoOptimizer(unittest.TestCase):
    """Mocked tests verifying Stage 0–4 pruning, binary search, JSONL logging, and Pareto output."""

    def test_stage0_feasibility_disk_only_prefilter(self) -> None:
        hw = _pc_hw()
        huge_model = ModelSpec(
            path_or_repo="huge-70b.gguf",
            architecture="dense",
            n_layers=80,
            file_size_bytes=45 * (1024**3),  # 45 GiB > 11 GiB VRAM + 24 GiB RAM
        )
        feas = assess_feasibility(hw, huge_model, WorkloadSpec(), OptimizerConfig())
        self.assertFalse(feas.fits_vram)
        self.assertFalse(feas.fits_ram_and_vram)
        self.assertTrue(feas.disk_only_required)

    def test_dense_binary_search_monotonic_oom_pruning_and_jsonl(self) -> None:
        hw = _pc_hw()
        model = ModelSpec(
            path_or_repo="Qwen3-32B-Q4_K_M.gguf",
            architecture="dense",
            model_family="qwen3",
            n_layers=64,
            file_size_bytes=18 * (1024**3),
        )
        mock_backend = SyntheticMockBackend("llama.cpp", max_dense_ngl=24, min_ncffn=20)

        with tempfile.TemporaryDirectory() as tmp:
            out_jsonl = Path(tmp) / "runs.jsonl"
            opt = AutoOptimizer(
                hardware=hw,
                model=model,
                workload=WorkloadSpec(repetitions=2),
                backends={"llama.cpp": mock_backend},
                config=OptimizerConfig(output_jsonl=out_jsonl),
            )
            report = opt.run()
            self.assertFalse(report.dry_run)
            self.assertGreater(report.pruned_count, 0)
            self.assertIsNotNone(report.pareto)
            assert report.pareto is not None
            self.assertIsNotNone(report.pareto.fastest_decode)

            # Binary search on L=64 should execute far fewer than 64 dense -ngl probes!
            ngl_probes = [
                c for c in mock_backend.calls
                if c.stage == "stage2_boundary" and c.strategy in ("dense_full_gpu", "dense_partial_ngl")
            ]
            self.assertLessEqual(len(ngl_probes), 10)
            # And should discover exact boundary ngl=24 (plus optional KV-promoted 26 in stage 3!)
            ok_ngls = [
                r.config["params"]["n_gpu_layers"]
                for r in report.records
                if r.metrics["status"] == "ok" and isinstance(r.config["params"].get("n_gpu_layers"), int)
            ]
            self.assertIn(24, ok_ngls)

            # Verify crash-safe JSONL output is readable & schema-valid
            loaded = load_jsonl_records(out_jsonl, strict=True)
            self.assertEqual(len(loaded), len(report.records))

    def test_moe_binary_search_and_cache_sweep(self) -> None:
        hw = _pc_hw()
        model = ModelSpec(
            path_or_repo="Qwen3-30B-A3B-Q4_K_M.gguf",
            architecture="moe",
            model_family="qwen3",
            n_layers=48,
            n_experts=128,
            file_size_bytes=18 * (1024**3),
        )
        mock_backend = SyntheticMockBackend("llama.cpp", min_ncmoe=18)
        opt = AutoOptimizer(
            hardware=hw,
            model=model,
            workload=WorkloadSpec(repetitions=1),
            backends={"llama.cpp": mock_backend},
            config=OptimizerConfig(),
        )
        report = opt.run()
        self.assertGreater(report.pruned_count, 0)
        ok_ncmoes = [
            r.config["params"]["n_cpu_moe"]
            for r in report.records
            if r.metrics["status"] == "ok" and r.config["params"].get("n_cpu_moe") is not None
        ]
        self.assertIn(18, ok_ncmoes)
        # Also tested -cmoe + --moe-cache-mib
        strategies_run = {r.config["strategy"] for r in report.records}
        self.assertIn("moe_all_cpu", strategies_run)
        self.assertIn("moe_cpu_gpu_cache", strategies_run)

    def test_pytorch_sweep_and_bnb8_oom_fallback(self) -> None:
        hw = _pc_hw()
        model = ModelSpec(
            path_or_repo="Qwen/Qwen3-8B",
            architecture="dense",
            model_family="qwen3",
            n_layers=36,
            file_size_bytes=16 * (1024**3),
        )
        mock_pt = SyntheticMockBackend("pytorch_hf", fail_bnb8=True)
        opt = AutoOptimizer(
            hardware=hw,
            model=model,
            workload=WorkloadSpec(repetitions=1),
            backends={"pytorch_hf": mock_pt},
            config=OptimizerConfig(include_extreme=True),
        )
        report = opt.run()
        strategies = [r.config["strategy"] for r in report.records]
        self.assertIn("bnb_4bit", strategies)
        self.assertIn("bnb_8bit", strategies)
        # Triggered fallback after bnb_8bit OOM!
        self.assertIn("bnb_8bit_cpu_offload", strategies)
        self.assertIn("accelerate_gpu_cpu", strategies)
        self.assertIn("airllm", strategies)
        assert report.pareto is not None
        self.assertEqual(report.pareto.fastest_decode.config["strategy"], "bnb_4bit")  # type: ignore[union-attr]

    def test_dry_run_launches_zero_trials(self) -> None:
        hw = _pc_hw()
        model = ModelSpec(path_or_repo="Qwen3-14B-Q4_K_M.gguf", n_layers=40, file_size_bytes=9 * (1024**3))
        mock_backend = SyntheticMockBackend("llama.cpp")
        opt = AutoOptimizer(
            hardware=hw,
            model=model,
            workload=WorkloadSpec(),
            backends={"llama.cpp": mock_backend},
            config=OptimizerConfig(dry_run=True),
        )
        report = opt.run()
        self.assertTrue(report.dry_run)
        self.assertEqual(len(mock_backend.calls), 0)
        self.assertEqual(len(report.records), 0)
        self.assertGreater(len(report.planned_configs), 5)

    def test_short_probe_never_beats_faster_3rep_512_verification_run(self) -> None:
        # Regression test for Finding 2:
        # A 1-rep n_prompt=128 probe at 400 tok/s (ttft=320 ms) must NEVER beat
        # a 2x faster 3-rep n_prompt=512 verification run at 800 tok/s (ttft=640 ms).
        def _rec(
            run_id: str,
            *,
            n_prompt: int,
            reps: int,
            pp: float,
            tg: float,
            notes: str,
        ) -> BenchmarkRecord:
            return BenchmarkRecord.from_dict(
                {
                    "schema_version": SCHEMA_VERSION,
                    "run_id": run_id,
                    "timestamp_utc": "2026-12-23T00:00:00Z",
                    "device": _pc_hw().to_device_record(),
                    "backend": {"name": "llama.cpp", "tool": "llama-completion", "version": "mock"},
                    "model": {
                        "repo_id": "Qwen/Qwen3-14B-GGUF",
                        "filename": "Qwen3-14B-Q4_K_M.gguf",
                        "architecture": "dense",
                    },
                    "config": {
                        "strategy": "dense_partial_ngl",
                        "ctx_size": 4096,
                        "n_prompt": n_prompt,
                        "n_gen": 32 if reps == 1 else 128,
                        "params": {},
                        "command": "mock",
                    },
                    "workload": {
                        "prompt_id": "bench-512-v1",
                        "warmup_runs": 1,
                        "repetitions": reps,
                        "timeout_s": 300,
                        "temperature": 0.0,
                    },
                    "metrics": {
                        "status": "ok",
                        "exit_code": 0,
                        "pp_tps_mean": pp,
                        "tg_tps_mean": tg,
                        "ttft_ms_mean": round(n_prompt / pp * 1000.0, 2),
                        "peak_vram_mb": 9000.0,
                        "peak_rss_mb": 12000.0,
                    },
                    "notes": notes,
                }
            )

        short_probe = _rec(
            "probe-128-slow",
            n_prompt=128,
            reps=1,
            pp=400.0,
            tg=20.0,
            notes="stage=stage2_boundary; MOCKED TEST DATA",
        )
        full_verify = _rec(
            "verify-512-fast",
            n_prompt=512,
            reps=3,
            pp=800.0,
            tg=38.0,
            notes="stage=stage3_refine; MOCKED TEST DATA",
        )
        summary = compute_pareto_summary([short_probe, full_verify])
        assert summary.fastest_prefill_or_ttft is not None
        self.assertEqual(summary.fastest_prefill_or_ttft.run_id, "verify-512-fast")
        self.assertEqual([r.run_id for r in summary.pareto_frontier], ["verify-512-fast"])

        # Also test WITHOUT stage notes (raw workload difference alone must still reject short probe)
        short_unlabeled = _rec(
            "probe-128-unlabeled",
            n_prompt=128,
            reps=1,
            pp=400.0,
            tg=20.0,
            notes="MOCKED TEST DATA",
        )
        full_unlabeled = _rec(
            "verify-512-unlabeled",
            n_prompt=512,
            reps=3,
            pp=800.0,
            tg=38.0,
            notes="MOCKED TEST DATA",
        )
        summary2 = compute_pareto_summary([short_unlabeled, full_unlabeled])
        assert summary2.fastest_prefill_or_ttft is not None
        self.assertEqual(summary2.fastest_prefill_or_ttft.run_id, "verify-512-unlabeled")
        self.assertEqual([r.run_id for r in summary2.pareto_frontier], ["verify-512-unlabeled"])

    def test_stage3_not_skipped_at_short_prompt_and_lowest_memory_verified(self) -> None:
        hw = _pc_hw()
        model = ModelSpec(
            path_or_repo="Qwen3-32B-Q4_K_M.gguf",
            architecture="dense",
            model_family="qwen3",
            n_layers=32,
            file_size_bytes=18 * (1024**3),
        )
        # Set min_usable_tps=3.0 so ngl=0 (tg=3.5 tok/s, lowest VRAM=800 MiB) is usable
        # while top-2 by decode speed are ngl=24 and ncffn=20.
        mock_backend = SyntheticMockBackend("llama.cpp", max_dense_ngl=24, min_ncffn=20)
        opt = AutoOptimizer(
            hardware=hw,
            model=model,
            workload=WorkloadSpec(n_prompt=128, n_gen=32, warmup_runs=1, repetitions=3),
            backends={"llama.cpp": mock_backend},
            config=OptimizerConfig(min_usable_tps=3.0),
        )
        report = opt.run()
        assert report.pareto is not None
        assert report.pareto.fastest_prefill_or_ttft is not None
        assert report.pareto.lowest_memory is not None

        # Verify Stage 3 base verification ran with repetitions=3 (not deduplicated by probe)
        stage3_recs = [r for r in report.records if "stage=stage3_" in r.notes]
        self.assertGreater(len(stage3_recs), 0)
        self.assertTrue(all(r.workload["repetitions"] == 3 for r in stage3_recs))

        # Lowest memory winner must come from Stage 3 verification (lowmem-verify of cpu_only ngl=0)
        self.assertIn("stage=stage3_", report.pareto.lowest_memory.notes)
        self.assertEqual(report.pareto.lowest_memory.config["strategy"], "cpu_only")
        self.assertTrue(all("stage=stage3_" in r.notes for r in report.pareto.pareto_frontier))

    def test_auto_backend_routing_and_airllm_without_bnb_fallback(self) -> None:
        gguf_backends = build_default_backends("auto", model_path_or_repo="Qwen3-14B-Q4_K_M.gguf")
        self.assertEqual(list(gguf_backends.keys()), ["llama.cpp"])

        hf_backends = build_default_backends("auto", model_path_or_repo="Qwen/Qwen3-8B")
        self.assertEqual(list(hf_backends.keys()), ["pytorch_hf"])

        # AirLLM in AutoOptimizer falls back to airllm_compression=None when bitsandbytes is absent
        pt_no_bnb = PyTorchHFBackend(
            lib_checker=lambda mod: (False, None) if mod == "bitsandbytes" else (True, "1.0")
        )
        opt = AutoOptimizer(
            hardware=_pc_hw(),
            model=ModelSpec(path_or_repo="Qwen/Qwen3-8B", model_family="qwen3", file_size_bytes=16 * (1024**3)),
            workload=WorkloadSpec(),
            backends={"pytorch_hf": pt_no_bnb},
            config=OptimizerConfig(include_extreme=True, dry_run=True),
        )
        rep = opt.run()
        air_trials = [c for c in rep.planned_configs if c.strategy == "airllm"]
        self.assertEqual(len(air_trials), 1)
        self.assertIsNone(air_trials[0].params["airllm_compression"])

    def test_dense_full_gpu_uses_ngl_all_and_skips_cpu_threads(self) -> None:
        hw = _pc_hw()
        model = ModelSpec(
            path_or_repo="Qwen3-8B-Q4_K_M.gguf",
            architecture="dense",
            model_family="qwen3",
            n_layers=36,
            file_size_bytes=5 * (1024**3),
        )
        # Model fits completely on GPU (all 36 blocks + output head = 37)
        mock_backend = SyntheticMockBackend("llama.cpp", max_dense_ngl=37)
        opt = AutoOptimizer(
            hardware=hw,
            model=model,
            workload=WorkloadSpec(repetitions=1),
            backends={"llama.cpp": mock_backend},
            config=OptimizerConfig(),
        )
        report = opt.run()
        full_trials = [c for c in mock_backend.calls if c.strategy == "dense_full_gpu"]
        self.assertGreater(len(full_trials), 0)
        self.assertTrue(all(c.params.get("n_gpu_layers") == "all" for c in full_trials))
        # No -ncffn probes should run when full GPU fits
        self.assertFalse(any(c.strategy == "dense_hybrid_ncffn" for c in mock_backend.calls))
        # Stage 3 on dense_full_gpu (-ngl all) should skip CPU thread sweep
        full_stage3_threads = [
            c for c in mock_backend.calls
            if c.stage == "stage3_refine"
            and c.strategy == "dense_full_gpu"
            and "-t" in c.label
        ]
        self.assertEqual(full_stage3_threads, [])

    def test_moe_cache_mib_accounts_for_desktop_vram_usage(self) -> None:
        # Simulate heavy desktop VRAM usage (5500 MiB already used of 12227 MiB)
        hw = HardwareProfile(
            device_id="linux-rtx5070",
            os_name="linux",
            os_version="Linux",
            arch="x86_64",
            cpu_model="Ryzen 7 7800X3D",
            cpu_cores_physical=8,
            cpu_threads=16,
            ram_total_mb=32768,
            ram_available_mb=24000,
            gpus=[GPUInfo("RTX 5070", "nvidia", 12227, 6727, 5500, "620.85")],
        )
        model = ModelSpec(
            path_or_repo="Qwen3-30B-A3B-Q4_K_M.gguf",
            architecture="moe",
            model_family="qwen3",
            n_layers=48,
            n_experts=128,
            file_size_bytes=18 * (1024**3),
        )

        class DesktopAwareMoEBackend(SyntheticMockBackend):
            def run_trial(self, m, cfg, wl, h):
                out = super().run_trial(m, cfg, wl, h)
                if cfg.params.get("cpu_moe") and not cfg.params.get("moe_cache_mib"):
                    # Desktop (5500) + process (3500) = 9000 total GPU VRAM used
                    out.metrics.peak_vram_mb = 9000.0
                    out.metrics.peak_vram_process_mb = 3500.0
                return out

        mock_backend = DesktopAwareMoEBackend("llama.cpp", min_ncmoe=30)
        opt = AutoOptimizer(
            hardware=hw,
            model=model,
            workload=WorkloadSpec(repetitions=1),
            backends={"llama.cpp": mock_backend},
            config=OptimizerConfig(vram_safety_margin_mb=1024),
        )
        opt.run()
        # Remaining VRAM = 12227 - 9000 - 1024 = 2203 MiB; 75% max cache <= 1652 MiB
        cache_sizes = [
            int(c.params["moe_cache_mib"])
            for c in mock_backend.calls
            if c.strategy == "moe_cpu_gpu_cache" and c.params.get("moe_cache_mib")
        ]
        self.assertGreater(len(cache_sizes), 0)
        self.assertLessEqual(max(cache_sizes), 1700)

    def test_macos_8gb_unified_memory_moe_does_not_overalloca_moe_cache(self) -> None:
        mac_hw = HardwareProfile(
            device_id="macbook-m2-8gb",
            os_name="darwin",
            os_version="macOS 27.3",
            arch="arm64",
            cpu_model="Apple M2",
            cpu_cores_physical=8,
            cpu_threads=8,
            ram_total_mb=8192,
            ram_available_mb=5200,
            gpus=[
                GPUInfo(
                    "Apple M2 (Unified Metal GPU)",
                    "apple",
                    8192,
                    5200,
                    2992,
                    "27.3",
                    unified_memory=True,
                )
            ],
        )
        olmoe = ModelSpec(
            path_or_repo="OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf",
            architecture="moe",
            model_family="olmoe",
            n_layers=16,
            n_experts=64,
            file_size_bytes=int(4.2 * (1024**3)),
        )

        # Dry-run: 5200 available - 4300 weights - 1750 unified margin = 0 -> no moe_cache_mib
        opt_dry = AutoOptimizer(
            hardware=mac_hw,
            model=olmoe,
            workload=WorkloadSpec(repetitions=1),
            backends={"llama.cpp": SyntheticMockBackend("llama.cpp")},
            config=OptimizerConfig(unified_safety_margin_mb=1750, dry_run=True),
        )
        dry_rep = opt_dry.run()
        self.assertFalse(any(c.strategy == "moe_cpu_gpu_cache" for c in dry_rep.planned_configs))

        # Live run: -cmoe peak_rss_mb=4350 MiB leaves < 512 MiB under 1750 MiB unified safety margin
        class MacUnifiedMoEBackend(SyntheticMockBackend):
            def run_trial(self, m, cfg, wl, h):
                out = super().run_trial(m, cfg, wl, h)
                if out.metrics.status == "ok":
                    out.metrics.peak_vram_mb = None
                    out.metrics.peak_vram_process_mb = None
                    out.metrics.peak_rss_mb = 4350.0
                return out

        mock_mac = MacUnifiedMoEBackend("llama.cpp", min_ncmoe=8)
        opt_live = AutoOptimizer(
            hardware=mac_hw,
            model=olmoe,
            workload=WorkloadSpec(repetitions=1),
            backends={"llama.cpp": mock_mac},
            config=OptimizerConfig(unified_safety_margin_mb=1750),
        )
        opt_live.run()
        self.assertFalse(any(c.strategy == "moe_cpu_gpu_cache" for c in mock_mac.calls))

        # Live run when RSS monitoring returns None: must fall back to model file_size_bytes
        # (~4300 MiB) rather than 0.0 so --moe-cache-mib still does not over-allocate.
        class MacUnifiedNoRssMoEBackend(SyntheticMockBackend):
            def run_trial(self, m, cfg, wl, h):
                out = super().run_trial(m, cfg, wl, h)
                if out.metrics.status == "ok":
                    out.metrics.peak_vram_mb = None
                    out.metrics.peak_vram_process_mb = None
                    out.metrics.peak_rss_mb = None
                return out

        mock_mac_norss = MacUnifiedNoRssMoEBackend("llama.cpp", min_ncmoe=8)
        opt_live_norss = AutoOptimizer(
            hardware=mac_hw,
            model=olmoe,
            workload=WorkloadSpec(repetitions=1),
            backends={"llama.cpp": mock_mac_norss},
            config=OptimizerConfig(unified_safety_margin_mb=1750),
        )
        opt_live_norss.run()
        self.assertFalse(any(c.strategy == "moe_cpu_gpu_cache" for c in mock_mac_norss.calls))


if __name__ == "__main__":
    unittest.main()
