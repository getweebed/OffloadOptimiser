"""Pareto frontier analyzer, Markdown/JSON report formatter, and mobile JSONL importer."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from offload_optimiser.schema import (
    SCHEMA_VERSION,
    BenchmarkRecord,
    JsonlLogger,
    load_jsonl_records,
    make_run_id,
    utc_now_iso,
    validate_record_dict,
)


def effective_memory_mb(record: BenchmarkRecord) -> float | None:
    """Return primary memory footprint metric (VRAM if GPU used, else peak RSS)."""
    m = record.metrics
    vram = m.get("peak_vram_process_mb")
    if vram is None:
        vram = m.get("peak_vram_mb")
    rss = m.get("peak_rss_mb")

    # For discrete GPU runs with non-zero VRAM, track combined or VRAM + RSS?
    # Use peak_vram when present and > 0; fall back to peak_rss for unified/CPU/mobile.
    is_mobile_or_mac = record.device.get("os") in ("darwin", "ios")
    if is_mobile_or_mac:
        return float(rss) if rss is not None else (float(vram) if vram is not None else None)
    if vram is not None and float(vram) > 0:
        return float(vram)
    if rss is not None:
        return float(rss)
    return None


def _dominates(a: BenchmarkRecord, b: BenchmarkRecord) -> bool:
    """Return True if record `a` Pareto-dominates `b` across (decode ↑, ttft ↓, memory ↓)."""
    a_tg = a.metrics.get("tg_tps_mean")
    b_tg = b.metrics.get("tg_tps_mean")
    a_ttft = a.metrics.get("ttft_ms_mean")
    b_ttft = b.metrics.get("ttft_ms_mean")
    a_mem = effective_memory_mb(a)
    b_mem = effective_memory_mb(b)

    comparisons: list[tuple[float, float]] = []  # (better_if_higher_a, b)
    if a_tg is not None and b_tg is not None:
        comparisons.append((float(a_tg), float(b_tg)))
    if a_ttft is not None and b_ttft is not None:
        comparisons.append((-float(a_ttft), -float(b_ttft)))
    if a_mem is not None and b_mem is not None:
        comparisons.append((-float(a_mem), -float(b_mem)))

    if not comparisons:
        return False
    no_worse = all(x >= y for x, y in comparisons)
    strictly_better = any(x > y for x, y in comparisons)
    return no_worse and strictly_better


@dataclass
class ParetoSummary:
    """Best configurations under the 3 benchmark objectives + non-dominated Pareto front."""

    total_runs: int
    ok_runs: int
    failed_runs: int
    status_counts: dict[str, int] = field(default_factory=dict)
    fastest_decode: BenchmarkRecord | None = None
    fastest_prefill_or_ttft: BenchmarkRecord | None = None
    lowest_memory: BenchmarkRecord | None = None
    pareto_frontier: list[BenchmarkRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_runs": self.total_runs,
            "ok_runs": self.ok_runs,
            "failed_runs": self.failed_runs,
            "status_counts": self.status_counts,
            "fastest_decode": self.fastest_decode.to_dict() if self.fastest_decode else None,
            "fastest_prefill_or_ttft": (
                self.fastest_prefill_or_ttft.to_dict() if self.fastest_prefill_or_ttft else None
            ),
            "lowest_memory": self.lowest_memory.to_dict() if self.lowest_memory else None,
            "pareto_frontier_run_ids": [r.run_id for r in self.pareto_frontier],
        }


def compute_pareto_summary(
    records: list[BenchmarkRecord],
    min_usable_tps: float = 5.0,
) -> ParetoSummary:
    """Rank benchmark records across the 3 explicit objectives and extract the Pareto frontier."""
    status_counts: dict[str, int] = {}
    ok_records: list[BenchmarkRecord] = []
    for rec in records:
        st = str(rec.metrics.get("status", "error"))
        status_counts[st] = status_counts.get(st, 0) + 1
        if st == "ok":
            ok_records.append(rec)

    fastest_decode: BenchmarkRecord | None = None
    with_tg = [r for r in ok_records if r.metrics.get("tg_tps_mean") is not None]
    if with_tg:
        fastest_decode = max(
            with_tg,
            key=lambda r: (
                float(r.metrics["tg_tps_mean"]),
                float(r.metrics.get("pp_tps_mean") or 0.0),
            ),
        )

    fastest_ttft: BenchmarkRecord | None = None
    with_ttft = [r for r in ok_records if r.metrics.get("ttft_ms_mean") is not None]
    if with_ttft:
        fastest_ttft = min(
            with_ttft,
            key=lambda r: (
                float(r.metrics["ttft_ms_mean"]),
                -float(r.metrics.get("pp_tps_mean") or 0.0),
            ),
        )
    else:
        with_pp = [r for r in ok_records if r.metrics.get("pp_tps_mean") is not None]
        if with_pp:
            fastest_ttft = max(with_pp, key=lambda r: float(r.metrics["pp_tps_mean"]))

    lowest_memory: BenchmarkRecord | None = None
    with_mem = [r for r in ok_records if effective_memory_mb(r) is not None]
    if with_mem:
        usable = [
            r
            for r in with_mem
            if r.metrics.get("tg_tps_mean") is not None
            and float(r.metrics["tg_tps_mean"]) >= min_usable_tps
        ]
        pool = usable if usable else with_mem
        lowest_memory = min(
            pool,
            key=lambda r: (
                float(effective_memory_mb(r) or 1e12),
                -float(r.metrics.get("tg_tps_mean") or 0.0),
            ),
        )

    frontier: list[BenchmarkRecord] = []
    for cand in ok_records:
        if not any(_dominates(other, cand) for other in ok_records if other is not cand):
            frontier.append(cand)
    frontier.sort(
        key=lambda r: float(r.metrics.get("tg_tps_mean") or 0.0),
        reverse=True,
    )

    return ParetoSummary(
        total_runs=len(records),
        ok_runs=len(ok_records),
        failed_runs=len(records) - len(ok_records),
        status_counts=status_counts,
        fastest_decode=fastest_decode,
        fastest_prefill_or_ttft=fastest_ttft,
        lowest_memory=lowest_memory,
        pareto_frontier=frontier,
    )


def format_pareto_markdown(
    summary: ParetoSummary,
    records: list[BenchmarkRecord] | None = None,
) -> str:
    """Format Pareto winners and run table as clean GitHub-flavored Markdown."""
    lines = [
        "# OffloadOptimiser Analysis Report",
        "",
        f"- **Total runs:** {summary.total_runs} ({summary.ok_runs} ok, {summary.failed_runs} failed)",
        f"- **Status breakdown:** {summary.status_counts}",
        "",
        "## Recommended Pareto-Optimal Configurations",
        "",
        "| Objective | Backend | Strategy | Decode (tok/s) | Prefill (tok/s) | TTFT (ms) | Peak VRAM (MiB) | Peak RSS (MiB) | Run ID |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]

    def _row(label: str, rec: BenchmarkRecord | None) -> str:
        if rec is None:
            return f"| {label} | — | — | — | — | — | — | — | — |"
        m = rec.metrics
        return (
            f"| {label} | {rec.backend.get('name')} | `{rec.config.get('strategy')}` | "
            f"{_fmt_num(m.get('tg_tps_mean'))} | {_fmt_num(m.get('pp_tps_mean'))} | "
            f"{_fmt_num(m.get('ttft_ms_mean'))} | {_fmt_num(m.get('peak_vram_mb'))} | "
            f"{_fmt_num(m.get('peak_rss_mb'))} | `{rec.run_id}` |"
        )

    lines.append(_row("Fastest Decode", summary.fastest_decode))
    lines.append(_row("Fastest Prefill / Lowest TTFT", summary.fastest_prefill_or_ttft))
    lines.append(_row("Lowest Peak Memory", summary.lowest_memory))

    if summary.pareto_frontier:
        lines.extend(["", "## Non-Dominated Pareto Frontier", ""])
        for rec in summary.pareto_frontier:
            lines.append(
                f"- **`{rec.config.get('strategy')}`** ({rec.backend.get('name')}): "
                f"decode={_fmt_num(rec.metrics.get('tg_tps_mean'))} tok/s, "
                f"ttft={_fmt_num(rec.metrics.get('ttft_ms_mean'))} ms, "
                f"vram={_fmt_num(rec.metrics.get('peak_vram_mb'))} MiB, "
                f"rss={_fmt_num(rec.metrics.get('peak_rss_mb'))} MiB"
            )
            if rec.config.get("command"):
                lines.append(f"  - Command: `{rec.config['command']}`")

    if records:
        lines.extend(
            [
                "",
                "## All Runs",
                "",
                "| Run ID | Backend | Strategy | Status | Decode (tok/s) | Prefill (tok/s) | TTFT (ms) | Peak VRAM | Peak RSS |",
                "|---|---|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for rec in records:
            m = rec.metrics
            lines.append(
                f"| `{rec.run_id}` | {rec.backend.get('name')} | `{rec.config.get('strategy')}` | "
                f"{m.get('status')} | {_fmt_num(m.get('tg_tps_mean'))} | "
                f"{_fmt_num(m.get('pp_tps_mean'))} | {_fmt_num(m.get('ttft_ms_mean'))} | "
                f"{_fmt_num(m.get('peak_vram_mb'))} | {_fmt_num(m.get('peak_rss_mb'))} |"
            )

    return "\n".join(lines)


def _fmt_num(val: Any) -> str:
    if val is None:
        return "—"
    if isinstance(val, float):
        return f"{val:.2f}"
    return str(val)


def create_mobile_record(
    *,
    device_id: str = "iphone-15",
    device_cpu: str = "Apple A16 Bionic",
    device_gpu: str = "Apple A16 5-core GPU",
    ram_total_mb: int = 6144,
    os_version: str = "iOS",
    power_state: str = "battery",
    tool: str = "pocketpal-ai",
    tool_version: str = "unknown",
    repo_id: str,
    filename: str,
    architecture: str = "dense",
    quant: str = "Q4_K_M",
    file_size_bytes: int = 0,
    params_total_b: float | None = None,
    params_active_b: float | None = None,
    strategy: str = "mobile_metal_gguf",
    ctx_size: int = 2048,
    n_prompt: int = 512,
    n_gen: int = 128,
    params: dict[str, Any] | None = None,
    pp_tps: float | None = None,
    tg_tps: float | None = None,
    ttft_ms: float | None = None,
    load_time_s: float | None = None,
    peak_rss_mb: float | None = None,
    status: str = "ok",
    error_message: str | None = None,
    notes: str = "",
) -> BenchmarkRecord:
    """Create a schema v1.0 record for manually captured mobile (e.g. iPhone 15) runs."""
    run_id = make_run_id(device_id, Path(filename).stem, tool, strategy)
    manual_note = (
        f"Manual mobile benchmark capture ({tool}). {notes}".strip()
        if notes
        else f"Manual mobile benchmark capture ({tool})."
    )
    record_dict: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "timestamp_utc": utc_now_iso(),
        "device": {
            "id": device_id,
            "os": "ios",
            "cpu": device_cpu,
            "cpu_cores_physical": 6,
            "cpu_threads": 6,
            "gpu": device_gpu,
            "vram_total_mb": ram_total_mb,
            "ram_total_mb": ram_total_mb,
            "driver_or_os_ver": os_version,
            "power_state": power_state,
        },
        "backend": {
            "name": "llama.cpp" if tool in ("pocketpal-ai", "llama.rn") else tool,
            "tool": tool,
            "version": tool_version,
            "extra_libs": {"manual_capture": True},
        },
        "model": {
            "repo_id": repo_id,
            "filename": filename,
            "architecture": architecture,
            "params_total_b": params_total_b,
            "params_active_b": params_active_b,
            "quant": quant,
            "file_size_bytes": file_size_bytes,
            "sha256": None,
        },
        "config": {
            "strategy": strategy,
            "ctx_size": ctx_size,
            "n_prompt": n_prompt,
            "n_gen": n_gen,
            "n_depth": 0,
            "params": params or {},
            "command": f"manual:{tool} model={filename} ctx={ctx_size}",
        },
        "workload": {
            "prompt_id": f"mobile-{n_prompt}-v1",
            "warmup_runs": 1,
            "repetitions": 1,
            "timeout_s": 300,
            "temperature": 0.0,
        },
        "metrics": {
            "status": status,
            "exit_code": 0 if status == "ok" else 1,
            "error_message": error_message,
            "load_time_s": load_time_s,
            "pp_tps_mean": pp_tps,
            "pp_tps_stddev": 0.0 if pp_tps is not None else None,
            "pp_tps_samples": [pp_tps] if pp_tps is not None else [],
            "tg_tps_mean": tg_tps,
            "tg_tps_stddev": 0.0 if tg_tps is not None else None,
            "tg_tps_samples": [tg_tps] if tg_tps is not None else [],
            "ttft_ms_mean": ttft_ms,
            "ttft_ms_samples": [ttft_ms] if ttft_ms is not None else [],
            "peak_vram_mb": None,
            "peak_vram_process_mb": None,
            "peak_rss_mb": peak_rss_mb,
            "swap_used_delta_mb": None,
            "disk_read_mb": None,
        },
        "notes": manual_note,
    }
    validate_record_dict(record_dict)
    return BenchmarkRecord.from_dict(record_dict)


def import_mobile_jsonl(source_path: str | Path, output_jsonl: str | Path) -> list[BenchmarkRecord]:
    """Validate and append manual mobile benchmark records from a JSON/JSONL file into output JSONL."""
    src = Path(source_path)
    raw = src.read_text(encoding="utf-8").strip()
    imported: list[BenchmarkRecord] = []

    if raw.startswith("["):
        items = json.loads(raw)
        if not isinstance(items, list):
            raise ValueError("JSON array expected")
    elif raw.startswith("{") and "\n" not in raw:
        items = [json.loads(raw)]
    else:
        items = [json.loads(line) for line in raw.splitlines() if line.strip()]

    logger = JsonlLogger(output_jsonl)
    for item in items:
        if "schema_version" in item:
            rec = BenchmarkRecord.from_dict(item)
        else:
            rec = create_mobile_record(**item)
        logger.append(rec)
        imported.append(rec)
    return imported


def load_multiple_jsonl(paths: list[str | Path]) -> list[BenchmarkRecord]:
    """Load and concatenate validated BenchmarkRecords across one or more JSONL files."""
    all_recs: list[BenchmarkRecord] = []
    for p in paths:
        all_recs.extend(load_jsonl_records(p, strict=True))
    return all_recs
