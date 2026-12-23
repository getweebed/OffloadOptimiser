"""End-to-end CLI tests (`profile`, `optimize --dry-run`, mocked `optimize`, `import-mobile`, `analyze`)."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from offload_optimiser.cli import main
from offload_optimiser.gguf_probe import GGUF_TYPE_STRING, GGUF_TYPE_UINT32
from tests.test_gguf_probe import _pack_gguf_str, _write_synthetic_gguf
from tests.test_optimizer import SyntheticMockBackend


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = main(argv)
    return rc, out.getvalue(), err.getvalue()


class TestCLI(unittest.TestCase):
    """CLI integration tests (real profile + mocked end-to-end optimize/analyze flows)."""

    def test_cli_profile_json(self) -> None:
        rc, out, _ = _run_cli(["profile", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(out)
        self.assertIn("device_id", data)
        self.assertGreater(data["ram_total_mb"], 0)
        self.assertIn("tools", data)
        self.assertIn("python_libs", data)

    def test_cli_optimize_dry_run_dense_and_moe(self) -> None:
        rc, out, _ = _run_cli(
            [
                "optimize",
                "--model",
                "Qwen3-30B-A3B-Q4_K_M.gguf",
                "--backend",
                "llama.cpp",
                "--arch",
                "moe",
                "--n-layers",
                "48",
                "--file-size-gb",
                "18.0",
                "--dry-run",
                "--json",
            ]
        )
        self.assertEqual(rc, 0)
        payload = json.loads(out)
        self.assertTrue(payload["dry_run"])
        self.assertEqual(payload["executed_count"], 0)
        self.assertGreater(payload["planned_count"], 8)

    def test_cli_mocked_optimize_then_import_mobile_then_analyze(self) -> None:
        mock_backend = SyntheticMockBackend("llama.cpp", max_dense_ngl=20, min_ncffn=18)
        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = Path(tmp) / "results.jsonl"
            gguf_path = Path(tmp) / "Qwen3-14B-Q4_K_M.gguf"
            _write_synthetic_gguf(
                gguf_path,
                [
                    ("general.architecture", GGUF_TYPE_STRING, _pack_gguf_str("qwen3")),
                    ("general.file_type", GGUF_TYPE_UINT32, (15).to_bytes(4, "little")),
                    ("qwen3.block_count", GGUF_TYPE_UINT32, (40).to_bytes(4, "little")),
                ],
            )

            with patch(
                "offload_optimiser.cli.build_default_backends",
                return_value={"llama.cpp": mock_backend},
            ):
                rc, out, _ = _run_cli(
                    [
                        "optimize",
                        "--model",
                        str(gguf_path),
                        "--backend",
                        "llama.cpp",
                        "--n-layers",
                        "40",
                        "--file-size-gb",
                        "9.0",
                        "--repetitions",
                        "2",
                        "--output",
                        str(jsonl_path),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn("Recommended Pareto-Optimal Configurations", out)
            self.assertTrue(jsonl_path.exists())

            # Append a mocked manual mobile run into the same JSONL
            rc_mob, out_mob, _ = _run_cli(
                [
                    "import-mobile",
                    "--output",
                    str(jsonl_path),
                    "--repo-id",
                    "Qwen/Qwen3-1.7B-GGUF",
                    "--filename",
                    "Qwen3-1.7B-Q4_K_M.gguf",
                    "--tg-tps",
                    "16.5",
                    "--pp-tps",
                    "120.0",
                    "--ttft-ms",
                    "4200.0",
                    "--peak-rss-mb",
                    "1900.0",
                    "--notes",
                    "Mocked CLI test entry",
                ]
            )
            self.assertEqual(rc_mob, 0)
            self.assertIn("Recorded mobile run", out_mob)

            # Analyze combined JSONL: must partition (PC 14B) and (iPhone 1.7B) into 2 separate targets!
            rc_ana, out_ana, _ = _run_cli(["analyze", str(jsonl_path), "--format", "json"])
            self.assertEqual(rc_ana, 0)
            summary = json.loads(out_ana)
            self.assertTrue(summary["partitioned_by_device_and_model"])
            self.assertEqual(summary["group_count"], 2)
            self.assertGreater(summary["ok_runs"], 2)
            pc_grp = next(g for g in summary["groups"] if g["model_filename"] == "Qwen3-14B-Q4_K_M.gguf")
            mob_grp = next(g for g in summary["groups"] if g["model_filename"] == "Qwen3-1.7B-Q4_K_M.gguf")
            self.assertEqual(
                pc_grp["summary"]["lowest_memory"]["model"]["filename"],
                "Qwen3-14B-Q4_K_M.gguf",
            )
            self.assertEqual(
                mob_grp["summary"]["lowest_memory"]["device"]["id"],
                "iphone-15",
            )

            # Single-target filtered analysis (--device iphone-15) returns unpartitioned single summary
            rc_flt, out_flt, _ = _run_cli(
                ["analyze", str(jsonl_path), "--device", "iphone-15", "--format", "json"]
            )
            self.assertEqual(rc_flt, 0)
            flt_summary = json.loads(out_flt)
            self.assertEqual(flt_summary["group_count"], 1)
            self.assertEqual(flt_summary["lowest_memory"]["device"]["id"], "iphone-15")

            rc_md, out_md, _ = _run_cli(["analyze", str(jsonl_path), "--all-runs"])
            self.assertEqual(rc_md, 0)
            self.assertIn("Multi-Target Analysis Report", out_md)
            self.assertIn("### All Runs", out_md)

    def test_cli_auto_backend_routes_gguf_vs_hf_in_dry_run(self) -> None:
        rc_gguf, out_gguf, _ = _run_cli(
            [
                "optimize",
                "--model",
                "Qwen3-30B-A3B-Q4_K_M.gguf",
                "--file-size-gb",
                "18.0",
                "--n-layers",
                "48",
                "--dry-run",
                "--json",
            ]
        )
        self.assertEqual(rc_gguf, 0)
        plan_gguf = json.loads(out_gguf)
        self.assertGreater(plan_gguf["planned_count"], 0)
        self.assertEqual({c["backend"] for c in plan_gguf["planned_configs"]}, {"llama.cpp"})

        rc_hf, out_hf, _ = _run_cli(
            [
                "optimize",
                "--model",
                "Qwen/Qwen3-8B",
                "--file-size-gb",
                "16.0",
                "--n-layers",
                "36",
                "--dry-run",
                "--json",
            ]
        )
        self.assertEqual(rc_hf, 0)
        plan_hf = json.loads(out_hf)
        self.assertGreater(plan_hf["planned_count"], 0)
        self.assertEqual({c["backend"] for c in plan_hf["planned_configs"]}, {"pytorch_hf"})

    def test_cli_clean_errors_without_tracebacks_on_invalid_inputs(self) -> None:
        # 1. probe-model on nonexistent .gguf -> exit 2, clean stderr
        rc1, _, err1 = _run_cli(["probe-model", "/nonexistent/model.gguf"])
        self.assertEqual(rc1, 2)
        self.assertIn("Error:", err1)
        self.assertNotIn("Traceback", err1)

        # 2. non-dry-run optimize on nonexistent .gguf -> exit 2, clean stderr
        rc2, _, err2 = _run_cli(["optimize", "--model", "/nonexistent/model.gguf"])
        self.assertEqual(rc2, 2)
        self.assertIn("Error:", err2)
        self.assertNotIn("Traceback", err2)

        # 3. incompatible explicit backend + model format -> exit 2
        rc3, _, err3 = _run_cli(["optimize", "--model", "Qwen/Qwen3-8B", "--backend", "llama.cpp", "--dry-run"])
        self.assertEqual(rc3, 2)
        self.assertIn(".gguf", err3)

        rc4, _, err4 = _run_cli(["optimize", "--model", "foo.gguf", "--backend", "pytorch_hf", "--dry-run"])
        self.assertEqual(rc4, 2)
        self.assertIn("GGUF", err4)

        # 4. analyze on nonexistent file -> exit 2, no traceback
        rc5, _, err5 = _run_cli(["analyze", "/nonexistent/results.jsonl"])
        self.assertEqual(rc5, 2)
        self.assertIn("Error:", err5)
        self.assertNotIn("Traceback", err5)

        # 5. analyze & import-mobile on malformed JSONL -> exit 2, no traceback
        with tempfile.TemporaryDirectory() as tmp:
            bad_jsonl = Path(tmp) / "bad.jsonl"
            bad_jsonl.write_text("{not valid json\n", encoding="utf-8")

            rc6, _, err6 = _run_cli(["analyze", str(bad_jsonl)])
            self.assertEqual(rc6, 2)
            self.assertIn("Error:", err6)
            self.assertNotIn("Traceback", err6)

            rc7, _, err7 = _run_cli(
                ["import-mobile", "--from-json", str(bad_jsonl), "--output", str(Path(tmp) / "out.jsonl")]
            )
            self.assertEqual(rc7, 2)
            self.assertIn("Error:", err7)
            self.assertNotIn("Traceback", err7)

            rc8, _, err8 = _run_cli(
                ["import-mobile", "--from-json", "/nonexistent/mobile.json", "--output", str(Path(tmp) / "out.jsonl")]
            )
            self.assertEqual(rc8, 2)
            self.assertIn("Error:", err8)
            self.assertNotIn("Traceback", err8)

    def test_cli_import_mobile_single_record_replace_overwrites_file(self) -> None:
        from offload_optimiser.schema import load_jsonl_records

        with tempfile.TemporaryDirectory() as tmp:
            out_jsonl = Path(tmp) / "mobile.jsonl"
            rc1, out1, _ = _run_cli(
                [
                    "import-mobile",
                    "--output",
                    str(out_jsonl),
                    "--repo-id",
                    "Qwen/Qwen3-1.7B-GGUF",
                    "--filename",
                    "Qwen3-1.7B-Q4_K_M.gguf",
                    "--os-ver",
                    "iOS 18.4",
                    "--tool-version",
                    "1.13.1",
                    "--tg-tps",
                    "18.0",
                ]
            )
            self.assertEqual(rc1, 0)
            self.assertIn("Recorded mobile run", out1)
            self.assertEqual(len(load_jsonl_records(out_jsonl, strict=True)), 1)

            rc2, out2, _ = _run_cli(
                [
                    "import-mobile",
                    "--output",
                    str(out_jsonl),
                    "--replace",
                    "--repo-id",
                    "HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF",
                    "--filename",
                    "SmolLM2-1.7B-Instruct-Q4_K_M.gguf",
                    "--os-ver",
                    "iOS 18.4",
                    "--tool-version",
                    "1.13.1",
                    "--tg-tps",
                    "22.5",
                ]
            )
            self.assertEqual(rc2, 0)
            self.assertIn("Replaced", out2)
            loaded = load_jsonl_records(out_jsonl, strict=True)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].model["filename"], "SmolLM2-1.7B-Instruct-Q4_K_M.gguf")
            self.assertAlmostEqual(loaded[0].metrics["tg_tps_mean"], 22.5, places=2)


if __name__ == "__main__":
    unittest.main()
