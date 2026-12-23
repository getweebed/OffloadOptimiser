"""Hardware and inference environment profiler (Linux, macOS, CPU-only fallback)."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import subprocess
from typing import Callable

from offload_optimiser.schema import GPUInfo, HardwareProfile, ToolInfo

CommandRunner = Callable[[list[str]], tuple[int, str, str]]

CLI_TOOLS = ("llama-completion", "llama-cli", "llama-bench", "llama-server", "nvidia-smi")
PYTHON_ML_LIBS = (
    "torch",
    "transformers",
    "accelerate",
    "bitsandbytes",
    "psutil",
    "airllm",
    "mlx_lm",
    "pynvml",
)


def _default_run_cmd(cmd: list[str], timeout_s: float = 8.0) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except (FileNotFoundError, PermissionError, subprocess.TimeoutExpired, OSError) as exc:
        return 127, "", str(exc)


def parse_nvidia_smi_output(stdout: str) -> list[GPUInfo]:
    """Parse `nvidia-smi --query-gpu=index,name,memory.total,memory.free,memory.used,driver_version --format=csv,noheader,nounits`."""
    gpus: list[GPUInfo] = []
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            if len(parts) >= 6:
                idx = int(parts[0])
                name = parts[1]
                total_mb = int(float(parts[2]))
                free_mb = int(float(parts[3]))
                used_mb = int(float(parts[4]))
                driver = parts[5]
            else:
                idx = len(gpus)
                name = parts[0]
                total_mb = int(float(parts[1]))
                free_mb = int(float(parts[2]))
                used_mb = int(float(parts[3]))
                driver = parts[4]
        except ValueError:
            continue

        gpus.append(
            GPUInfo(
                name=name,
                vendor="nvidia",
                vram_total_mb=total_mb,
                vram_free_mb=free_mb,
                vram_used_mb=used_mb,
                driver_version=driver,
                unified_memory=False,
                index=idx,
            )
        )
    return gpus


def parse_proc_meminfo(text: str) -> dict[str, int]:
    """Parse Linux `/proc/meminfo` into MiB integers."""
    raw_kb: dict[str, int] = {}
    for line in text.splitlines():
        match = re.match(r"^(\w+):\s+(\d+)\s*kB", line)
        if match:
            raw_kb[match.group(1)] = int(match.group(2))

    total_kb = raw_kb.get("MemTotal", 0)
    avail_kb = raw_kb.get("MemAvailable", raw_kb.get("MemFree", 0))
    swap_total_kb = raw_kb.get("SwapTotal", 0)
    swap_free_kb = raw_kb.get("SwapFree", 0)
    swap_used_kb = max(0, swap_total_kb - swap_free_kb)

    return {
        "ram_total_mb": total_kb // 1024,
        "ram_available_mb": avail_kb // 1024,
        "swap_total_mb": swap_total_kb // 1024,
        "swap_used_mb": swap_used_kb // 1024,
    }


def parse_proc_cpuinfo(text: str) -> tuple[str, int, int]:
    """Parse Linux `/proc/cpuinfo` into `(cpu_model, physical_cores, logical_threads)`."""
    model_name = ""
    logical = 0
    physical_pairs: set[tuple[str, str]] = set()
    reported_cpu_cores: int | None = None

    current_phys: str | None = None
    current_core: str | None = None

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            if current_phys is not None and current_core is not None:
                physical_pairs.add((current_phys, current_core))
            current_phys = None
            current_core = None
            continue
        if ":" not in stripped:
            continue
        key, val = [s.strip() for s in stripped.split(":", 1)]
        if key == "processor":
            logical += 1
        elif key in ("model name", "Model", "Hardware") and not model_name:
            model_name = val
        elif key == "physical id":
            current_phys = val
        elif key == "core id":
            current_core = val
        elif key == "cpu cores" and reported_cpu_cores is None:
            try:
                reported_cpu_cores = int(val)
            except ValueError:
                pass

    if current_phys is not None and current_core is not None:
        physical_pairs.add((current_phys, current_core))

    if physical_pairs:
        physical = len(physical_pairs)
    elif reported_cpu_cores:
        physical = reported_cpu_cores
    else:
        physical = max(1, logical)

    return model_name or "Unknown CPU", physical, max(1, logical)


def parse_macos_swapusage(text: str) -> tuple[int, int]:
    """Parse `sysctl -n vm.swapusage` into `(swap_total_mb, swap_used_mb)` integers."""
    unit_to_mb = {
        "B": 1.0 / (1024.0 * 1024.0),
        "K": 1.0 / 1024.0,
        "M": 1.0,
        "G": 1024.0,
        "T": 1024.0 * 1024.0,
    }

    def _extract_mb(label: str) -> int:
        m = re.search(rf"\b{label}\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*([BKMGT])", text, re.IGNORECASE)
        if not m:
            return 0
        val = float(m.group(1))
        unit = m.group(2).upper()
        return int(round(val * unit_to_mb.get(unit, 1.0)))

    return _extract_mb("total"), _extract_mb("used")


def parse_macos_pmset_batt(text: str) -> str:
    """Parse `pmset -g batt` output into `'ac'`, `'battery'`, or `'unknown'`."""
    low = text.lower()
    if "ac power" in low:
        return "ac"
    if "battery power" in low:
        return "battery"
    return "unknown"


def parse_macos_sysctl(values: dict[str, str], vm_stat_text: str = "") -> dict[str, object]:
    """Parse macOS sysctl key/value strings + optional `vm_stat` output."""
    cpu_brand = values.get("machdep.cpu.brand_string", "").strip() or "Apple Silicon"
    physical = int(values.get("hw.physicalcpu", "0") or 0) or 1
    logical = int(values.get("hw.logicalcpu", "0") or 0) or physical
    mem_bytes = int(values.get("hw.memsize", "0") or 0)
    ram_total_mb = mem_bytes // (1024 * 1024)

    ram_available_mb = ram_total_mb // 2  # conservative fallback if vm_stat unavailable
    if vm_stat_text:
        page_match = re.search(r"page size of (\d+) bytes", vm_stat_text)
        page_size = int(page_match.group(1)) if page_match else 16384
        pages: dict[str, int] = {}
        for line in vm_stat_text.splitlines():
            m = re.match(r"^([^:]+):\s+(\d+)\.?", line.strip())
            if m:
                pages[m.group(1).strip().lower()] = int(m.group(2))
        avail_pages = (
            pages.get("pages free", 0)
            + pages.get("pages inactive", 0)
            + pages.get("pages speculative", 0)
            + pages.get("pages purgeable", 0)
        )
        if avail_pages > 0:
            ram_available_mb = min(ram_total_mb, (avail_pages * page_size) // (1024 * 1024))

    swap_total_mb, swap_used_mb = parse_macos_swapusage(values.get("vm.swapusage", ""))

    is_apple_silicon = "apple" in cpu_brand.lower() or values.get("hw.optional.arm64", "0") == "1"
    gpus: list[GPUInfo] = []
    if is_apple_silicon and ram_total_mb > 0:
        # macOS Metal working set is typically ~67-75% of unified RAM; exact value
        # is logged by ggml_metal_init at runtime, so we record total unified pool
        # and flag unified_memory=True.
        wired_limit_raw = values.get("iogpu.wired_limit_mb", "").strip()
        wired_limit_mb = int(wired_limit_raw) if wired_limit_raw.isdigit() and int(wired_limit_raw) > 0 else None
        gpus.append(
            GPUInfo(
                name=f"{cpu_brand} (Unified Metal GPU)",
                vendor="apple",
                vram_total_mb=wired_limit_mb or ram_total_mb,
                vram_free_mb=min(wired_limit_mb or ram_total_mb, ram_available_mb),
                vram_used_mb=max(0, ram_total_mb - ram_available_mb),
                driver_version=values.get("kern.osproductversion") or None,
                unified_memory=True,
                index=0,
            )
        )

    return {
        "cpu_model": cpu_brand,
        "cpu_cores_physical": physical,
        "cpu_threads": logical,
        "ram_total_mb": ram_total_mb,
        "ram_available_mb": ram_available_mb,
        "swap_total_mb": swap_total_mb,
        "swap_used_mb": swap_used_mb,
        "gpus": gpus,
    }


def detect_cli_tools(run_cmd: CommandRunner = _default_run_cmd) -> dict[str, ToolInfo]:
    """Discover installed inference CLI binaries and their versions."""
    found: dict[str, ToolInfo] = {}
    for tool in CLI_TOOLS:
        binary = shutil.which(tool)
        if not binary:
            found[tool] = ToolInfo(available=False)
            continue
        version: str | None = None
        if tool == "nvidia-smi":
            rc, out, _ = run_cmd([binary, "--query-gpu=driver_version", "--format=csv,noheader"])
            if rc == 0 and out.strip():
                version = f"driver {out.splitlines()[0].strip()}"
        else:
            rc, out, err = run_cmd([binary, "--version"])
            combined = (out + "\n" + err).strip()
            for line in combined.splitlines():
                low = line.lower()
                if "version:" in low or "build" in low or "commit" in low:
                    version = line.strip()
                    break
            if not version and combined:
                version = combined.splitlines()[0].strip()[:120]
        found[tool] = ToolInfo(available=True, path=binary, version=version)
    return found


def detect_python_libs() -> dict[str, ToolInfo]:
    """Detect optional Python ML/telemetry libraries without importing heavy CUDA runtimes."""
    results: dict[str, ToolInfo] = {}
    dist_map = {
        "mlx_lm": "mlx-lm",
        "pynvml": "nvidia-ml-py",
    }
    for mod_name in PYTHON_ML_LIBS:
        spec = importlib.util.find_spec(mod_name)
        if spec is None:
            results[mod_name] = ToolInfo(available=False)
            continue
        ver: str | None = None
        dist_candidates = [mod_name]
        mapped_dist = dist_map.get(mod_name)
        if mapped_dist and mapped_dist not in dist_candidates:
            dist_candidates.append(mapped_dist)
        for dist_name in dist_candidates:
            try:
                ver = importlib.metadata.version(dist_name)
                break
            except importlib.metadata.PackageNotFoundError:
                continue
        results[mod_name] = ToolInfo(
            available=True,
            path=spec.origin,
            version=ver or "installed",
        )
    return results


def _detect_linux_power_state() -> str:
    power_dir = Path("/sys/class/power_supply")
    if not power_dir.exists():
        return "ac"
    has_system_battery = False
    for entry in power_dir.iterdir():
        # Ignore peripheral batteries (e.g. wireless mice/keyboards with scope=Device)
        if entry.name.startswith(("hidpp_", "hid-")):
            continue
        scope_file = entry / "scope"
        if scope_file.exists():
            try:
                scope = scope_file.read_text(encoding="utf-8").strip().lower()
                if scope == "device":
                    continue
            except OSError:
                pass
        type_file = entry / "type"
        if not type_file.exists():
            continue
        try:
            supply_type = type_file.read_text(encoding="utf-8").strip().lower()
        except OSError:
            continue
        if supply_type == "battery":
            has_system_battery = True
            status_file = entry / "status"
            if status_file.exists():
                try:
                    status = status_file.read_text(encoding="utf-8").strip().lower()
                    if status == "discharging":
                        return "battery"
                    if status in ("charging", "full", "not charging"):
                        return "ac"
                except OSError:
                    pass
    return "ac" if not has_system_battery else "unknown"


def _build_device_id(os_name: str, gpus: list[GPUInfo], ram_total_mb: int) -> str:
    host = re.sub(r"[^a-z0-9]+", "-", socket.gethostname().lower()).strip("-") or "host"
    if gpus:
        # Strip parenthetical annotations such as "(Unified Metal GPU)" before building slug
        clean_name = re.sub(r"\([^)]*\)", "", gpus[0].name).strip()
        gpu_slug = re.sub(r"[^a-z0-9]+", "", clean_name.lower())
        # Keep concise recognizable slug (e.g. rtx5070 or m2 / m2pro)
        m = re.search(r"(rtx\d+\w*|gtx\d+\w*|rx\d+\w*|m\d+\w*)", gpu_slug)
        tag = m.group(1) if m else gpu_slug[:12]
        return f"{os_name}-{tag}"
    ram_gb = max(1, round(ram_total_mb / 1024))
    return f"{os_name}-{host}-cpu-{ram_gb}gb"


def profile_hardware(
    device_id: str | None = None,
    disk_path: str | Path = ".",
    run_cmd: CommandRunner = _default_run_cmd,
    os_override: str | None = None,
    proc_meminfo_text: str | None = None,
    proc_cpuinfo_text: str | None = None,
    macos_sysctl: dict[str, str] | None = None,
    macos_vm_stat: str | None = None,
    macos_pmset_batt: str | None = None,
) -> HardwareProfile:
    """Profile the current (or mocked) machine's CPU, RAM, GPU, disk, and inference tools."""
    sys_name = (os_override or platform.system()).lower()
    if sys_name.startswith("darwin") or sys_name == "macos":
        os_name = "darwin"
    elif sys_name.startswith("linux"):
        os_name = "linux"
    elif sys_name.startswith("win"):
        os_name = "windows"
    else:
        os_name = sys_name

    arch = platform.machine() or "unknown"
    os_version = platform.platform()

    cpu_model = platform.processor() or "Unknown CPU"
    cpu_physical = os.cpu_count() or 1
    cpu_threads = os.cpu_count() or 1
    ram_total_mb = 0
    ram_available_mb = 0
    swap_total_mb = 0
    swap_used_mb = 0
    power_state = "unknown"
    gpus: list[GPUInfo] = []

    if os_name == "linux":
        mem_text = proc_meminfo_text
        if mem_text is None and Path("/proc/meminfo").exists():
            mem_text = Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace")
        if mem_text:
            mem = parse_proc_meminfo(mem_text)
            ram_total_mb = mem["ram_total_mb"]
            ram_available_mb = mem["ram_available_mb"]
            swap_total_mb = mem["swap_total_mb"]
            swap_used_mb = mem["swap_used_mb"]

        cpu_text = proc_cpuinfo_text
        if cpu_text is None and Path("/proc/cpuinfo").exists():
            cpu_text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
        if cpu_text:
            cpu_model, cpu_physical, cpu_threads = parse_proc_cpuinfo(cpu_text)

        power_state = _detect_linux_power_state()

    elif os_name == "darwin":
        if macos_sysctl is None:
            keys = [
                "machdep.cpu.brand_string",
                "hw.physicalcpu",
                "hw.logicalcpu",
                "hw.memsize",
                "hw.optional.arm64",
                "kern.osproductversion",
                "iogpu.wired_limit_mb",
                "vm.swapusage",
            ]
            sysctl_vals: dict[str, str] = {}
            for key in keys:
                rc, out, _ = run_cmd(["sysctl", "-n", key])
                if rc == 0 and out.strip():
                    sysctl_vals[key] = out.strip()
        else:
            sysctl_vals = dict(macos_sysctl)

        vm_text = macos_vm_stat
        if vm_text is None:
            rc, out, _ = run_cmd(["vm_stat"])
            vm_text = out if rc == 0 else ""

        parsed = parse_macos_sysctl(sysctl_vals, vm_text)
        cpu_model = str(parsed["cpu_model"])
        cpu_physical = int(parsed["cpu_cores_physical"])
        cpu_threads = int(parsed["cpu_threads"])
        ram_total_mb = int(parsed["ram_total_mb"])
        ram_available_mb = int(parsed["ram_available_mb"])
        swap_total_mb = int(parsed["swap_total_mb"])
        swap_used_mb = int(parsed["swap_used_mb"])
        gpus = list(parsed["gpus"])  # type: ignore[arg-type]
        if sysctl_vals.get("kern.osproductversion"):
            os_version = f"macOS {sysctl_vals['kern.osproductversion']}"

        batt_text = macos_pmset_batt
        if batt_text is None:
            rc, out, _ = run_cmd(["pmset", "-g", "batt"])
            batt_text = out if rc == 0 else ""
        power_state = parse_macos_pmset_batt(batt_text)

    # Probe NVIDIA GPUs on Linux/Windows (or if explicitly present)
    if os_name != "darwin":
        rc, out, _ = run_cmd(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free,memory.used,driver_version",
                "--format=csv,noheader,nounits",
            ]
        )
        if rc == 0 and out.strip():
            gpus.extend(parse_nvidia_smi_output(out))

    # Disk space check
    disk_free_gb: float | None = None
    try:
        usage = shutil.disk_usage(Path(disk_path))
        disk_free_gb = round(usage.free / (1024**3), 2)
    except OSError:
        disk_free_gb = None

    tools = detect_cli_tools(run_cmd=run_cmd)
    python_libs = detect_python_libs()

    # Fallback via psutil if RAM wasn't populated (e.g. non-Linux/macOS host)
    if ram_total_mb == 0 and python_libs.get("psutil", ToolInfo(False)).available:
        try:
            import psutil  # type: ignore[import-not-found]

            vm = psutil.virtual_memory()
            sm = psutil.swap_memory()
            ram_total_mb = int(vm.total // (1024 * 1024))
            ram_available_mb = int(vm.available // (1024 * 1024))
            swap_total_mb = int(sm.total // (1024 * 1024))
            swap_used_mb = int(sm.used // (1024 * 1024))
        except Exception:
            pass

    resolved_id = device_id or _build_device_id(os_name, gpus, ram_total_mb)
    return HardwareProfile(
        device_id=resolved_id,
        os_name=os_name,
        os_version=os_version,
        arch=arch,
        cpu_model=cpu_model,
        cpu_cores_physical=cpu_physical,
        cpu_threads=cpu_threads,
        ram_total_mb=ram_total_mb,
        ram_available_mb=ram_available_mb,
        swap_total_mb=swap_total_mb,
        swap_used_mb=swap_used_mb,
        disk_free_gb=disk_free_gb,
        power_state=power_state,
        gpus=gpus,
        tools=tools,
        python_libs=python_libs,
    )


def format_profile_table(profile: HardwareProfile) -> str:
    """Render a clean, human-readable summary of a HardwareProfile."""
    lines = [
        f"Device ID   : {profile.device_id}",
        f"OS / Arch   : {profile.os_name} ({profile.arch}) — {profile.os_version}",
        f"CPU         : {profile.cpu_model} ({profile.cpu_cores_physical}C / {profile.cpu_threads}T)",
        f"System RAM  : {profile.ram_total_mb:,} MiB total ({profile.ram_available_mb:,} MiB available, swap {profile.swap_used_mb:,}/{profile.swap_total_mb:,} MiB)",
        f"Disk Free   : {profile.disk_free_gb if profile.disk_free_gb is not None else 'unknown'} GiB",
        f"Power State : {profile.power_state}",
    ]
    if profile.gpus:
        for gpu in profile.gpus:
            mem_type = "unified" if gpu.unified_memory else "VRAM"
            free_str = f", {gpu.vram_free_mb:,} MiB free" if gpu.vram_free_mb is not None else ""
            drv_str = f" [driver {gpu.driver_version}]" if gpu.driver_version else ""
            lines.append(
                f"GPU [{gpu.index}]     : {gpu.name} — {gpu.vram_total_mb:,} MiB {mem_type}{free_str}{drv_str}"
            )
    else:
        lines.append("GPU         : None detected (CPU-only fallback)")

    lines.append("")
    lines.append("CLI Tools:")
    for name, info in profile.tools.items():
        if info.available:
            ver = f" ({info.version})" if info.version else ""
            lines.append(f"  [OK] {name:<17} {info.path}{ver}")
        else:
            lines.append(f"  [--] {name:<17} not found")

    lines.append("")
    lines.append("Python Libraries:")
    for name, info in profile.python_libs.items():
        if info.available:
            lines.append(f"  [OK] {name:<17} {info.version}")
        else:
            lines.append(f"  [--] {name:<17} not installed")

    return "\n".join(lines)
