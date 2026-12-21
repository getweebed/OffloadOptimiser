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

            with patch(
                "offload_optimiser.cli.build_default_backends",
                return_value={"llama.cpp": mock_backend},
            ):
                rc, out, _ = _run_cli(
                    [
                        "optimize",
                        "--model",
                        "Qwen3-14B-Q4_K_M.gguf",
                        "--backend",
                        "llama.cpp",
                        "--n-layers",
                        "40",
                        "--file-size-gb",
                        "9.0",
                        "--repetitions",
                        "1",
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

            # Analyze combined JSONL in both JSON and Markdown formats
            rc_ana, out_ana, _ = _run_cli(["analyze", str(jsonl_path), "--format", "json"])
            self.assertEqual(rc_ana, 0)
            summary = json.loads(out_ana)
            self.assertGreater(summary["ok_runs"], 2)
            self.assertIsNotNone(summary["fastest_decode"])
            self.assertIsNotNone(summary["lowest_memory"])

            rc_md, out_md, _ = _run_cli(["analyze", str(jsonl_path), "--all-runs"])
            self.assertEqual(rc_md, 0)
            self.assertIn("## All Runs", out_md)


if __name__ == "__main__":
    unittest.main()
