"""Real-subprocess tests for ProcessMonitor telemetry & kill-tree timeout cleanup."""

from __future__ import annotations

import sys
import unittest
from unittest.mock import patch

from offload_optimiser.backends.base import run_isolated_subprocess
from offload_optimiser.monitor import ProcessMonitor, _parse_macos_swapusage_used_mb


class TestSubprocessAndMonitor(unittest.TestCase):
    """Verify real subprocess isolation, live RSS sampling, and timeout termination."""

    def test_real_subprocess_captures_rss_and_stdout(self) -> None:
        res = run_isolated_subprocess(
            [sys.executable, "-c", "import time; buf = bytearray(8*1024*1024); time.sleep(0.25); print('ok', len(buf))"],
            timeout_s=10,
            poll_interval_s=0.05,
            monitor_gpu=False,
        )
        self.assertFalse(res.timed_out)
        self.assertEqual(res.exit_code, 0)
        self.assertIn("ok 8388608", res.stdout)
        self.assertIsNotNone(res.monitor.peak_rss_mb)
        self.assertGreater(res.monitor.peak_rss_mb or 0.0, 5.0)
        self.assertGreater(res.monitor.samples, 0)

    def test_real_subprocess_timeout_kills_process_group(self) -> None:
        res = run_isolated_subprocess(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            timeout_s=1,
            poll_interval_s=0.05,
            monitor_gpu=False,
        )
        self.assertTrue(res.timed_out)
        self.assertLess(res.elapsed_s, 6.0)

    def test_macos_ps_rss_fallback_when_psutil_and_proc_absent(self) -> None:
        # Simulate macOS host without psutil and without Linux /proc/<pid>/status
        with (
            patch.object(ProcessMonitor, "_try_import_psutil", return_value=None),
            patch("offload_optimiser.monitor._read_linux_proc_rss_mb", return_value=None),
        ):
            res = run_isolated_subprocess(
                [
                    sys.executable,
                    "-c",
                    "import time; buf = bytearray(8*1024*1024); time.sleep(0.25); print('ps_ok', len(buf))",
                ],
                timeout_s=10,
                poll_interval_s=0.05,
                monitor_gpu=False,
            )
        self.assertFalse(res.timed_out)
        self.assertEqual(res.exit_code, 0)
        self.assertIn("ps_ok 8388608", res.stdout)
        self.assertIsNotNone(res.monitor.peak_rss_mb)
        self.assertGreater(res.monitor.peak_rss_mb or 0.0, 2.0)

    def test_macos_swapusage_parser_and_fallback(self) -> None:
        self.assertAlmostEqual(
            _parse_macos_swapusage_used_mb("total = 2048.00M  used = 512.25M  free = 1535.75M") or 0.0,
            512.25,
            places=2,
        )
        self.assertAlmostEqual(
            _parse_macos_swapusage_used_mb("total = 4.00G  used = 1.50G  free = 2.50G") or 0.0,
            1536.0,
            places=2,
        )
        self.assertIsNone(_parse_macos_swapusage_used_mb(""))

        with (
            patch.object(ProcessMonitor, "_try_import_psutil", return_value=None),
            patch("offload_optimiser.monitor._read_linux_swap_used_mb", return_value=None),
            patch("offload_optimiser.monitor._read_macos_swap_used_mb", side_effect=[200.0, 640.5]),
        ):
            mon = ProcessMonitor(pid=1, enable_gpu=False)
            mon._baseline_swap_mb = mon._current_swap_mb()
            cur = mon._current_swap_mb()
            self.assertEqual(mon._baseline_swap_mb, 200.0)
            self.assertEqual(cur, 640.5)


if __name__ == "__main__":
    unittest.main()
