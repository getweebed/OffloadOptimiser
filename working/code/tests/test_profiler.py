"""Unit tests for hardware profiler (mocked Linux/NVIDIA, macOS Apple Silicon, CPU-only)."""

from __future__ import annotations

import importlib.metadata
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from offload_optimiser.profiler import (
    CLI_TOOLS,
    detect_python_libs,
    format_profile_table,
    parse_macos_pmset_batt,
    parse_macos_swapusage,
    parse_macos_sysctl,
    parse_nvidia_smi_output,
    parse_proc_cpuinfo,
    parse_proc_meminfo,
    profile_hardware,
)

MOCK_PROC_MEMINFO = """\
MemTotal:       32768000 kB
MemFree:         8192000 kB
MemAvailable:   24576000 kB
SwapTotal:       8388608 kB
SwapFree:        8126464 kB
"""

MOCK_PROC_CPUINFO = """\
processor\t: 0
model name\t: AMD Ryzen 7 7800X3D 8-Core Processor
physical id\t: 0
core id\t\t: 0
cpu cores\t: 8

processor\t: 1
model name\t: AMD Ryzen 7 7800X3D 8-Core Processor
physical id\t: 0
core id\t\t: 1
cpu cores\t: 8

processor\t: 2
model name\t: AMD Ryzen 7 7800X3D 8-Core Processor
physical id\t: 0
core id\t\t: 0
cpu cores\t: 8

processor\t: 3
model name\t: AMD Ryzen 7 7800X3D 8-Core Processor
physical id\t: 0
core id\t\t: 1
cpu cores\t: 8
"""

MOCK_NVIDIA_SMI = "0, NVIDIA GeForce RTX 5070, 12227, 10800, 1427, 620.85.02\n"

MOCK_MACOS_VM_STAT = """\
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               100000.
Pages active:                             180000.
Pages inactive:                           120000.
Pages speculative:                         10000.
Pages purgeable:                           15000.
"""


class TestHardwareProfiler(unittest.TestCase):
    """Mocked hardware parser tests + live smoke test."""

    def test_parse_nvidia_smi(self) -> None:
        gpus = parse_nvidia_smi_output(MOCK_NVIDIA_SMI)
        self.assertEqual(len(gpus), 1)
        gpu = gpus[0]
        self.assertEqual(gpu.name, "NVIDIA GeForce RTX 5070")
        self.assertEqual(gpu.vendor, "nvidia")
        self.assertEqual(gpu.vram_total_mb, 12227)
        self.assertEqual(gpu.vram_free_mb, 10800)
        self.assertEqual(gpu.vram_used_mb, 1427)
        self.assertEqual(gpu.driver_version, "620.85.02")
        self.assertFalse(gpu.unified_memory)

    def test_parse_linux_meminfo_and_cpuinfo(self) -> None:
        mem = parse_proc_meminfo(MOCK_PROC_MEMINFO)
        self.assertEqual(mem["ram_total_mb"], 32000)
        self.assertEqual(mem["ram_available_mb"], 24000)
        self.assertEqual(mem["swap_total_mb"], 8192)
        self.assertEqual(mem["swap_used_mb"], 256)

        model, phys, logi = parse_proc_cpuinfo(MOCK_PROC_CPUINFO)
        self.assertIn("7800X3D", model)
        self.assertEqual(phys, 2)
        self.assertEqual(logi, 4)

    def test_profile_mocked_linux_nvidia(self) -> None:
        def fake_runner(cmd: list[str]) -> tuple[int, str, str]:
            if cmd[0] == "nvidia-smi" and "--query-gpu=index,name" in cmd[1]:
                return 0, MOCK_NVIDIA_SMI, ""
            return 1, "", "not found"

        prof = profile_hardware(
            os_override="linux",
            proc_meminfo_text=MOCK_PROC_MEMINFO,
            proc_cpuinfo_text=MOCK_PROC_CPUINFO,
            run_cmd=fake_runner,
        )
        self.assertEqual(prof.os_name, "linux")
        self.assertEqual(prof.vram_total_mb, 12227)
        self.assertEqual(prof.ram_total_mb, 32000)
        self.assertFalse(prof.is_unified_memory)
        self.assertIn("rtx5070", prof.device_id)
        table = format_profile_table(prof)
        self.assertIn("NVIDIA GeForce RTX 5070", table)

    def test_profile_mocked_macos_apple_silicon_8gb(self) -> None:
        sysctl_vals = {
            "machdep.cpu.brand_string": "Apple M2",
            "hw.physicalcpu": "8",
            "hw.logicalcpu": "8",
            "hw.memsize": str(8 * 1024 * 1024 * 1024),
            "hw.optional.arm64": "1",
            "kern.osproductversion": "27.3",
            "iogpu.wired_limit_mb": "0",
            "vm.swapusage": "total = 2048.00M  used = 512.50M  free = 1535.50M  (encrypted)",
        }
        parsed = parse_macos_sysctl(sysctl_vals, MOCK_MACOS_VM_STAT)
        self.assertEqual(parsed["ram_total_mb"], 8192)
        self.assertGreater(parsed["ram_available_mb"], 3000)
        self.assertEqual(parsed["swap_total_mb"], 2048)
        self.assertEqual(parsed["swap_used_mb"], 512)
        self.assertEqual(len(parsed["gpus"]), 1)
        self.assertTrue(parsed["gpus"][0].unified_memory)

        prof = profile_hardware(
            os_override="darwin",
            macos_sysctl=sysctl_vals,
            macos_vm_stat=MOCK_MACOS_VM_STAT,
            macos_pmset_batt="Now drawing from 'AC Power'\n -InternalBattery-0\t100%; charged; 0:00 remaining",
            run_cmd=lambda _cmd: (1, "", ""),
        )
        self.assertEqual(prof.os_name, "darwin")
        self.assertEqual(prof.os_version, "macOS 27.3")
        self.assertTrue(prof.is_unified_memory)
        self.assertEqual(prof.ram_total_mb, 8192)
        self.assertEqual(prof.swap_total_mb, 2048)
        self.assertEqual(prof.swap_used_mb, 512)
        self.assertEqual(prof.power_state, "ac")
        self.assertEqual(prof.cpu_cores_physical, 8)
        self.assertEqual(prof.device_id, "darwin-m2")

        # Verify battery power parsing & GB swap unit parsing
        self.assertEqual(parse_macos_pmset_batt("Now drawing from 'Battery Power'"), "battery")
        self.assertEqual(parse_macos_pmset_batt(""), "unknown")
        self.assertEqual(parse_macos_swapusage("total = 3.00G  used = 1.50G  free = 1.50G"), (3072, 1536))

    def test_profile_mocked_cpu_only_fallback(self) -> None:
        prof = profile_hardware(
            os_override="linux",
            proc_meminfo_text=MOCK_PROC_MEMINFO,
            proc_cpuinfo_text=MOCK_PROC_CPUINFO,
            run_cmd=lambda _cmd: (127, "", "nvidia-smi not found"),
        )
        self.assertEqual(prof.gpus, [])
        self.assertEqual(prof.vram_total_mb, 0)
        self.assertFalse(prof.is_unified_memory)
        self.assertIn("cpu", prof.device_id)
        self.assertIn("CPU-only fallback", format_profile_table(prof))

    def test_live_profile_smoke(self) -> None:
        self.assertIn("llama-completion", CLI_TOOLS)
        prof = profile_hardware()
        self.assertGreater(prof.ram_total_mb, 0)
        self.assertGreater(prof.cpu_threads, 0)
        self.assertIn("llama-completion", prof.tools)
        rec = prof.to_device_record()
        self.assertEqual(rec["id"], prof.device_id)

    def test_detect_python_libs_only_maps_pynvml_for_pynvml(self) -> None:
        # Regression test for Finding 8: a module missing dist-info must NOT inherit pynvml's version
        def fake_find_spec(name: str):
            if name in ("torch", "pynvml", "mlx_lm"):
                return SimpleNamespace(origin=f"/fake/{name}.py")
            return None

        def fake_version(dist_name: str) -> str:
            if dist_name == "nvidia-ml-py":
                return "12.560.30"
            if dist_name == "mlx-lm":
                return "0.21.1"
            raise importlib.metadata.PackageNotFoundError(dist_name)

        with (
            patch("importlib.util.find_spec", side_effect=fake_find_spec),
            patch("importlib.metadata.version", side_effect=fake_version),
        ):
            libs = detect_python_libs()

        self.assertTrue(libs["torch"].available)
        self.assertEqual(libs["torch"].version, "installed")
        self.assertNotEqual(libs["torch"].version, "12.560.30")
        self.assertTrue(libs["pynvml"].available)
        self.assertEqual(libs["pynvml"].version, "12.560.30")
        self.assertTrue(libs["mlx_lm"].available)
        self.assertEqual(libs["mlx_lm"].version, "0.21.1")


if __name__ == "__main__":
    unittest.main()
