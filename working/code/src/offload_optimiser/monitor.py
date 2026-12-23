"""Background process memory, VRAM, swap, and disk I/O monitor."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time


@dataclass
class MonitorSnapshot:
    """Aggregated peak telemetry captured over a subprocess lifetime."""

    peak_vram_mb: float | None = None
    peak_vram_process_mb: float | None = None
    peak_rss_mb: float | None = None
    swap_used_delta_mb: float | None = None
    disk_read_mb: float | None = None
    samples: int = 0


def _read_linux_swap_used_mb() -> float | None:
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return None
    try:
        text = meminfo.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    total = 0
    free = 0
    for line in text.splitlines():
        if line.startswith("SwapTotal:"):
            parts = line.split()
            if len(parts) >= 2:
                total = int(parts[1])
        elif line.startswith("SwapFree:"):
            parts = line.split()
            if len(parts) >= 2:
                free = int(parts[1])
    return round(max(0, total - free) / 1024.0, 2)


def _read_linux_proc_rss_mb(pid: int) -> float | None:
    status = Path(f"/proc/{pid}/status")
    if not status.exists():
        return None
    try:
        text = status.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    vm_hwm = None
    vm_rss = None
    for line in text.splitlines():
        m = re.match(r"^(VmHWM|VmRSS):\s+(\d+)\s*kB", line)
        if m:
            if m.group(1) == "VmHWM":
                vm_hwm = int(m.group(2))
            else:
                vm_rss = int(m.group(2))
    kb = vm_hwm if vm_hwm is not None else vm_rss
    return round(kb / 1024.0, 2) if kb is not None else None


def _read_linux_proc_disk_read_mb(pid: int) -> float | None:
    io_path = Path(f"/proc/{pid}/io")
    if not io_path.exists():
        return None
    try:
        text = io_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("read_bytes:"):
            parts = line.split(":", 1)
            try:
                return round(int(parts[1].strip()) / (1024.0 * 1024.0), 2)
            except ValueError:
                return None
    return None


def _parse_macos_swapusage_used_mb(text: str) -> float | None:
    """Parse `used = <val><unit>` from macOS `sysctl -n vm.swapusage` into MiB."""
    m = re.search(r"\bused\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*([BKMGT])", text, re.IGNORECASE)
    if not m:
        return None
    val = float(m.group(1))
    unit_to_mb = {
        "B": 1.0 / (1024.0 * 1024.0),
        "K": 1.0 / 1024.0,
        "M": 1.0,
        "G": 1024.0,
        "T": 1024.0 * 1024.0,
    }
    return round(val * unit_to_mb.get(m.group(2).upper(), 1.0), 2)


def _read_macos_swap_used_mb() -> float | None:
    """Zero-dependency macOS swap fallback using `sysctl -n vm.swapusage`."""
    if sys.platform != "darwin" or not shutil.which("sysctl"):
        return None
    try:
        proc = subprocess.run(
            ["sysctl", "-n", "vm.swapusage"],
            capture_output=True,
            text=True,
            timeout=1.0,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        return _parse_macos_swapusage_used_mb(proc.stdout)
    except (OSError, subprocess.TimeoutExpired):
        return None


def _read_ps_rss_mb(pid: int) -> float | None:
    """Zero-dependency POSIX/macOS RSS fallback using `ps -o rss= -p <pid>` (KiB)."""
    if not shutil.which("ps"):
        return None
    try:
        proc = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=1.0,
            check=False,
        )
        if proc.returncode != 0:
            return None
        val = proc.stdout.strip()
        if not val:
            return None
        kb = int(val.splitlines()[0].strip())
        return round(kb / 1024.0, 2) if kb > 0 else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def _query_nvidia_smi_vram(target_pids: set[int]) -> tuple[float | None, float | None]:
    """Return `(total_gpu_used_mb, process_gpu_used_mb)` via `nvidia-smi`."""
    if not shutil.which("nvidia-smi"):
        return None, None

    total_used: float | None = None
    proc_used: float | None = None
    try:
        r_gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        if r_gpu.returncode == 0 and r_gpu.stdout.strip():
            vals = [float(x.strip()) for x in r_gpu.stdout.splitlines() if x.strip()]
            if vals:
                total_used = max(vals)
    except Exception:
        pass

    try:
        r_apps = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        if r_apps.returncode == 0 and r_apps.stdout.strip():
            matched = 0.0
            found_any = False
            for line in r_apps.stdout.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 2:
                    continue
                try:
                    pid = int(parts[0])
                    mem = float(parts[1])
                except ValueError:
                    continue
                if pid in target_pids:
                    matched += mem
                    found_any = True
            if found_any:
                proc_used = matched
    except Exception:
        pass

    return total_used, proc_used


class ProcessMonitor:
    """Daemon thread polling a running subprocess's VRAM, RSS, swap, and disk I/O."""

    def __init__(self, pid: int, interval_s: float = 0.1, enable_gpu: bool = True) -> None:
        self.pid = pid
        self.interval_s = max(0.05, interval_s)
        self.enable_gpu = enable_gpu and bool(shutil.which("nvidia-smi"))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._baseline_swap_mb: float | None = None
        self._psutil = self._try_import_psutil()
        self.snapshot = MonitorSnapshot()

    @staticmethod
    def _try_import_psutil():
        try:
            import psutil  # type: ignore[import-not-found]

            return psutil
        except Exception:
            return None

    def _current_swap_mb(self) -> float | None:
        if self._psutil is not None:
            try:
                return round(self._psutil.swap_memory().used / (1024.0 * 1024.0), 2)
            except Exception:
                pass
        linux_swap = _read_linux_swap_used_mb()
        if linux_swap is not None:
            return linux_swap
        return _read_macos_swap_used_mb()

    def _collect_tree_pids_and_rss(self) -> tuple[set[int], float | None, float | None]:
        pids: set[int] = {self.pid}
        rss_mb: float | None = None
        disk_read_mb: float | None = None

        if self._psutil is not None:
            try:
                proc = self._psutil.Process(self.pid)
                procs = [proc] + proc.children(recursive=True)
                total_rss = 0
                total_read = 0
                got_read = False
                for p in procs:
                    try:
                        pids.add(p.pid)
                        total_rss += p.memory_info().rss
                        try:
                            io = p.io_counters()
                            total_read += getattr(io, "read_bytes", 0)
                            got_read = True
                        except Exception:
                            pass
                    except Exception:
                        continue
                rss_mb = round(total_rss / (1024.0 * 1024.0), 2)
                if got_read:
                    disk_read_mb = round(total_read / (1024.0 * 1024.0), 2)
            except Exception:
                pass

        # On Linux, VmHWM captures true kernel peak RSS even between poll ticks
        hwm = _read_linux_proc_rss_mb(self.pid)
        if hwm is not None:
            rss_mb = max(rss_mb or 0.0, hwm)
        if rss_mb is None:
            # Zero-dependency fallback for macOS / BSD hosts when psutil and /proc are absent
            rss_mb = _read_ps_rss_mb(self.pid)
        if disk_read_mb is None:
            disk_read_mb = _read_linux_proc_disk_read_mb(self.pid)

        return pids, rss_mb, disk_read_mb

    def _sample_once(self) -> None:
        pids, rss_mb, disk_mb = self._collect_tree_pids_and_rss()
        if rss_mb is not None:
            self.snapshot.peak_rss_mb = max(self.snapshot.peak_rss_mb or 0.0, rss_mb)
        if disk_mb is not None:
            self.snapshot.disk_read_mb = max(self.snapshot.disk_read_mb or 0.0, disk_mb)

        cur_swap = self._current_swap_mb()
        if cur_swap is not None and self._baseline_swap_mb is not None:
            delta = round(max(0.0, cur_swap - self._baseline_swap_mb), 2)
            self.snapshot.swap_used_delta_mb = max(self.snapshot.swap_used_delta_mb or 0.0, delta)

        if self.enable_gpu:
            total_vram, proc_vram = _query_nvidia_smi_vram(pids)
            if total_vram is not None:
                self.snapshot.peak_vram_mb = max(self.snapshot.peak_vram_mb or 0.0, total_vram)
            if proc_vram is not None:
                self.snapshot.peak_vram_process_mb = max(
                    self.snapshot.peak_vram_process_mb or 0.0, proc_vram
                )

        self.snapshot.samples += 1

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self._baseline_swap_mb = self._current_swap_mb()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> MonitorSnapshot:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return self.snapshot
