"""Unit tests for schema v1.0 validation, atomic JSONL logging, mobile import, and Pareto analyzer."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from offload_optimiser.analyzer import (
    analyze_grouped_records,
    compute_pareto_summary,
    create_mobile_record,
    filter_records,
    format_grouped_pareto_markdown,
    format_pareto_markdown,
    import_mobile_jsonl,
)
from offload_optimiser.schema import (
    SCHEMA_VERSION,
    BenchmarkRecord,
    JsonlLogger,
    load_jsonl_records,
    validate_record_dict,
)


def _mock_record(
    run_id: str,
    strategy: str,
    *,
    tg: float,
    pp: float,
    ttft: float,
    vram: float,
    rss: float,
    status: str = "ok",
) -> BenchmarkRecord:
    """Create a synthetic mocked BenchmarkRecord for analyzer unit tests."""
    return BenchmarkRecord.from_dict(
        {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "timestamp_utc": "2026-12-22T12:00:00Z",
            "device": {
                "id": "linux-rtx5070",
                "os": "linux",
                "cpu": "AMD Ryzen 7 7800X3D",
                "cpu_cores_physical": 8,
                "cpu_threads": 16,
                "gpu": "NVIDIA GeForce RTX 5070",
                "vram_total_mb": 12227,
                "ram_total_mb": 32768,
                "driver_or_os_ver": "620.85",
                "power_state": "ac",
            },
            "backend": {"name": "llama.cpp", "tool": "llama-cli", "version": "mock"},
            "model": {
                "repo_id": "Qwen/Qwen3-30B-A3B-GGUF",
                "filename": "Qwen3-30B-A3B-Q4_K_M.gguf",
                "architecture": "moe",
                "quant": "Q4_K_M",
                "file_size_bytes": 18000000000,
            },
            "config": {
                "strategy": strategy,
                "ctx_size": 4096,
                "n_prompt": 512,
                "n_gen": 128,
                "params": {},
                "command": f"llama-cli --mock {strategy}",
            },
            "workload": {
                "prompt_id": "bench-512-v1",
                "warmup_runs": 1,
                "repetitions": 3,
                "timeout_s": 300,
                "temperature": 0.0,
            },
            "metrics": {
                "status": status,
                "exit_code": 0 if status == "ok" else 1,
                "tg_tps_mean": tg if status == "ok" else None,
                "pp_tps_mean": pp if status == "ok" else None,
                "ttft_ms_mean": ttft if status == "ok" else None,
                "peak_vram_mb": vram,
                "peak_vram_process_mb": vram,
                "peak_rss_mb": rss,
            },
            "notes": "MOCKED TEST RECORD",
        }
    )


class TestAnalyzerAndSchema(unittest.TestCase):
    """Schema validation, atomic JSONL, mobile import, and Pareto frontier tests."""

    def test_schema_validation_rejects_invalid_records(self) -> None:
        with self.assertRaises(ValueError):
            validate_record_dict({"schema_version": "1.0"})

        bad = _mock_record("r1", "s1", tg=10.0, pp=100.0, ttft=500.0, vram=8000.0, rss=12000.0).to_dict()
        bad["metrics"]["status"] = "bogus_status"
        with self.assertRaises(ValueError):
            validate_record_dict(bad)

        bad_arch = _mock_record("r1", "s1", tg=10.0, pp=100.0, ttft=500.0, vram=8000.0, rss=12000.0).to_dict()
        bad_arch["model"]["architecture"] = "cnn"
        with self.assertRaises(ValueError):
            validate_record_dict(bad_arch)

    def test_atomic_jsonl_append_and_replace(self) -> None:
        r1 = _mock_record("r1", "s1", tg=28.0, pp=400.0, ttft=1200.0, vram=10400.0, rss=18000.0)
        r2 = _mock_record("r2", "s2", tg=15.0, pp=250.0, ttft=2000.0, vram=4500.0, rss=19000.0)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "nested" / "bench.jsonl"
            logger = JsonlLogger(p)
            logger.append(r1)
            logger.append(r2)
            loaded = load_jsonl_records(p)
            self.assertEqual([r.run_id for r in loaded], ["r1", "r2"])

            logger.write_all_atomic([r2])
            loaded2 = load_jsonl_records(p)
            self.assertEqual([r.run_id for r in loaded2], ["r2"])

    def test_pareto_ranking_and_frontier(self) -> None:
        # r_fast_decode: best decode, high VRAM
        r_fast_decode = _mock_record("fast-decode", "ncmoe14", tg=35.0, pp=380.0, ttft=1350.0, vram=10800.0, rss=17000.0)
        # r_fast_ttft: best TTFT/prefill, medium decode, medium VRAM
        r_fast_ttft = _mock_record("fast-ttft", "ncmoe18-ub1024", tg=29.0, pp=520.0, ttft=980.0, vram=9500.0, rss=18000.0)
        # r_low_mem: lowest VRAM while staying >= 5 tok/s
        r_low_mem = _mock_record("low-mem", "cmoe", tg=12.0, pp=220.0, ttft=2300.0, vram=3800.0, rss=19500.0)
        # r_too_slow: even lower VRAM but below min_usable_tps=5.0
        r_too_slow = _mock_record("too-slow", "cpu-only", tg=2.5, pp=60.0, ttft=8500.0, vram=100.0, rss=20000.0)
        # r_dominated: worse than r_fast_ttft on all 3 axes!
        r_dominated = _mock_record("dominated", "bad-cfg", tg=20.0, pp=200.0, ttft=2500.0, vram=10200.0, rss=19000.0)
        # r_oom: failed run, must be excluded from winners
        r_oom = _mock_record("oom", "ncmoe0", tg=0.0, pp=0.0, ttft=0.0, vram=12227.0, rss=10000.0, status="oom_vram")

        summary = compute_pareto_summary(
            [r_fast_decode, r_fast_ttft, r_low_mem, r_too_slow, r_dominated, r_oom],
            min_usable_tps=5.0,
        )
        self.assertEqual(summary.total_runs, 6)
        self.assertEqual(summary.ok_runs, 5)
        self.assertEqual(summary.failed_runs, 1)
        self.assertEqual(summary.fastest_decode.run_id, "fast-decode")  # type: ignore[union-attr]
        self.assertEqual(summary.fastest_prefill_or_ttft.run_id, "fast-ttft")  # type: ignore[union-attr]
        self.assertEqual(summary.lowest_memory.run_id, "low-mem")  # type: ignore[union-attr]

        frontier_ids = {r.run_id for r in summary.pareto_frontier}
        self.assertIn("fast-decode", frontier_ids)
        self.assertIn("fast-ttft", frontier_ids)
        self.assertIn("low-mem", frontier_ids)
        self.assertNotIn("dominated", frontier_ids)
        self.assertNotIn("oom", frontier_ids)

        md = format_pareto_markdown(summary, records=[r_fast_decode, r_oom])
        self.assertIn("Fastest Decode", md)
        self.assertIn("fast-decode", md)

    def test_manual_mobile_record_and_import(self) -> None:
        rec = create_mobile_record(
            device_id="iphone-15",
            tool="pocketpal-ai",
            tool_version="1.13.1",
            repo_id="Qwen/Qwen3-1.7B-GGUF",
            filename="Qwen3-1.7B-Q4_K_M.gguf",
            tg_tps=18.4,
            pp_tps=145.0,
            ttft_ms=3500.0,
            peak_rss_mb=2150.0,
            notes="Mocked mobile schema test",
        )
        self.assertEqual(rec.device["os"], "ios")
        self.assertEqual(rec.backend["tool"], "pocketpal-ai")
        self.assertIn("Manual mobile benchmark capture", rec.notes)

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "mobile_input.json"
            out = Path(tmp) / "combined.jsonl"
            src.write_text(
                json.dumps(
                    [
                        {
                            "device_id": "iphone-15",
                            "tool": "pocketpal-ai",
                            "repo_id": "Qwen/Qwen3-4B-GGUF",
                            "filename": "Qwen3-4B-Q4_K_M.gguf",
                            "status": "jetsam_kill",
                            "peak_rss_mb": 4180.0,
                            "notes": "Mocked Jetsam OOM test",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            imported = import_mobile_jsonl(src, out)
            self.assertEqual(len(imported), 1)
            self.assertEqual(imported[0].metrics["status"], "jetsam_kill")
            loaded = load_jsonl_records(out)
            self.assertEqual(len(loaded), 1)

    def test_grouped_partition_and_filter_isolates_phone_from_pc(self) -> None:
        pc_rec = _mock_record(
            "pc-14b",
            "dense_partial_ngl",
            tg=28.0,
            pp=420.0,
            ttft=1200.0,
            vram=9200.0,
            rss=14000.0,
        )
        phone_rec = create_mobile_record(
            device_id="iphone-15",
            tool="pocketpal-ai",
            repo_id="Qwen/Qwen3-1.7B-GGUF",
            filename="Qwen3-1.7B-Q4_K_M.gguf",
            tg_tps=18.0,
            pp_tps=140.0,
            ttft_ms=3600.0,
            peak_rss_mb=1850.0,
            notes="MOCKED TEST RECORD",
        )

        groups = analyze_grouped_records([pc_rec, phone_rec], min_usable_tps=5.0)
        self.assertEqual(len(groups), 2)
        pc_group = next(g for g in groups if g.device_id == "linux-rtx5070")
        phone_group = next(g for g in groups if g.device_id == "iphone-15")
        assert pc_group.summary.lowest_memory is not None
        assert phone_group.summary.lowest_memory is not None
        self.assertEqual(pc_group.summary.lowest_memory.run_id, "pc-14b")
        self.assertEqual(phone_group.summary.lowest_memory.run_id, phone_rec.run_id)

        only_pc = filter_records([pc_rec, phone_rec], device="rtx5070")
        self.assertEqual([r.run_id for r in only_pc], ["pc-14b"])
        only_1_7b = filter_records([pc_rec, phone_rec], model="1.7B")
        self.assertEqual([r.run_id for r in only_1_7b], [phone_rec.run_id])

        md = format_grouped_pareto_markdown(groups, include_all_runs=True)
        self.assertIn("Multi-Target Analysis Report", md)
        self.assertIn("linux-rtx5070", md)
        self.assertIn("iphone-15", md)

    def test_iphone15_template_rejects_pending_and_imports_filled_strict_schema(self) -> None:
        template_path = Path(__file__).resolve().parents[2] / "benchmarks" / "iphone15-results-template.json"
        self.assertTrue(template_path.exists(), f"Expected template at {template_path}")

        with tempfile.TemporaryDirectory() as tmp:
            out_jsonl = Path(tmp) / "iphone-15-pocketpal.jsonl"
            # Unfilled template contains status='pending' and must be rejected so placeholders never leak
            with self.assertRaises(ValueError) as ctx:
                import_mobile_jsonl(template_path, out_jsonl, replace=True)
            self.assertIn("pending", str(ctx.exception).lower())

            # Populate a synthetic test copy (clearly marked MOCKED) and verify strict schema v1.0 output
            raw_tpl = json.loads(template_path.read_text(encoding="utf-8"))
            raw_tpl["device"]["os_version"] = "iOS 18.4"
            raw_tpl["defaults"]["tool_version"] = "1.13.1"
            for idx, run in enumerate(raw_tpl["runs"]):
                if idx == 0:
                    run["status"] = "ok"
                    run["tg_tps_samples"] = [21.0, 20.5, 20.0]
                    run["pp_tps_samples"] = [140.0, 138.0, 136.0]
                    run["ttft_ms_samples"] = [480.0, 490.0, 500.0]
                    run["load_time_s"] = 1.8
                    run["peak_rss_mb"] = 1950.0
                    run["notes"] = "MOCKED UNIT TEST RUN"
                elif idx == 4:
                    run["status"] = "jetsam_kill"
                    run["error_message"] = "Mocked iOS Jetsam kill during model load"
                    run["peak_rss_mb"] = 4150.0
                    run["notes"] = "MOCKED JETSAM TEST"
                else:
                    run["status"] = "skip"

            filled_path = Path(tmp) / "filled.json"
            filled_path.write_text(json.dumps(raw_tpl, indent=2), encoding="utf-8")

            imported = import_mobile_jsonl(filled_path, out_jsonl, replace=True)
            self.assertEqual(len(imported), 2)

            # Strict schema v1.0 reload check
            loaded = load_jsonl_records(out_jsonl, strict=True)
            self.assertEqual(len(loaded), 2)
            ok_rec = next(r for r in loaded if r.metrics["status"] == "ok")
            kill_rec = next(r for r in loaded if r.metrics["status"] == "jetsam_kill")
            self.assertEqual(ok_rec.device["id"], "iphone-15")
            self.assertEqual(ok_rec.device["driver_or_os_ver"], "iOS 18.4")
            self.assertEqual(ok_rec.backend["tool"], "pocketpal-ai")
            self.assertEqual(ok_rec.backend["version"], "1.13.1")
            self.assertEqual(ok_rec.workload["repetitions"], 3)
            self.assertAlmostEqual(ok_rec.metrics["tg_tps_mean"], 20.5, places=2)
            self.assertAlmostEqual(ok_rec.metrics["tg_tps_stddev"], 0.5, places=2)
            self.assertEqual(ok_rec.config["params"]["n_gpu_layers"], 99)
            self.assertEqual(kill_rec.metrics["exit_code"], 1)

            # Re-importing with replace=True must not duplicate records
            import_mobile_jsonl(filled_path, out_jsonl, replace=True)
            self.assertEqual(len(load_jsonl_records(out_jsonl, strict=True)), 2)

    def test_import_mobile_rejects_unfilled_placeholders_and_empty_ok_metrics(self) -> None:
        template_path = Path(__file__).resolve().parents[2] / "benchmarks" / "iphone15-results-template.json"
        with tempfile.TemporaryDirectory() as tmp:
            out_jsonl = Path(tmp) / "out.jsonl"

            def _base_tpl() -> dict:
                raw_tpl = json.loads(template_path.read_text(encoding="utf-8"))
                for idx, run in enumerate(raw_tpl["runs"]):
                    if idx == 0:
                        run["status"] = "ok"
                        run["tg_tps_samples"] = [19.5]
                    else:
                        run["status"] = "skip"
                return raw_tpl

            # 1. Unfilled os_version placeholder rejected
            tpl_bad_os = _base_tpl()
            tpl_bad_os["defaults"]["tool_version"] = "1.13.1"
            p1 = Path(tmp) / "bad_os.json"
            p1.write_text(json.dumps(tpl_bad_os), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx1:
                import_mobile_jsonl(p1, out_jsonl, replace=True)
            self.assertIn("os_version", str(ctx1.exception))

            # 2. Unfilled tool_version placeholder rejected
            tpl_bad_tool = _base_tpl()
            tpl_bad_tool["device"]["os_version"] = "iOS 18.4"
            p2 = Path(tmp) / "bad_tool.json"
            p2.write_text(json.dumps(tpl_bad_tool), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx2:
                import_mobile_jsonl(p2, out_jsonl, replace=True)
            self.assertIn("tool_version", str(ctx2.exception))

            # 3. status='ok' with neither tg_tps nor pp_tps rejected
            tpl_empty_ok = _base_tpl()
            tpl_empty_ok["device"]["os_version"] = "iOS 18.4"
            tpl_empty_ok["defaults"]["tool_version"] = "1.13.1"
            tpl_empty_ok["runs"][0]["tg_tps_samples"] = []
            tpl_empty_ok["runs"][0]["pp_tps_samples"] = []
            p3 = Path(tmp) / "empty_ok.json"
            p3.write_text(json.dumps(tpl_empty_ok), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx3:
                import_mobile_jsonl(p3, out_jsonl, replace=True)
            self.assertIn("throughput", str(ctx3.exception).lower())

            # Ensure rejected runs did not create output file
            self.assertFalse(out_jsonl.exists())


if __name__ == "__main__":
    unittest.main()
