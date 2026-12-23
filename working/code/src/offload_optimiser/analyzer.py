"""Pareto frontier analyzer, Markdown/JSON report formatter, and mobile JSONL importer."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import statistics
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


def _is_probe_record(record: BenchmarkRecord) -> bool:
    """Return True if `record` is a short Stage 1 or Stage 2 optimizer probe."""
    notes = record.notes or ""
    return "stage=stage1_" in notes or "stage=stage2_" in notes


def _select_ranking_pool(ok_records: list[BenchmarkRecord]) -> list[BenchmarkRecord]:
    """Prefer full verification runs over short Stage 1/2 probes so TTFT & Pareto fronts aren't skewed."""
    if not ok_records:
        return []

    non_probes = [r for r in ok_records if not _is_probe_record(r)]
    pool = non_probes if non_probes else list(ok_records)

    prompts = [int(r.config.get("n_prompt") or 0) for r in pool]
    max_prompt = max(prompts, default=0)
    if max_prompt > 0 and any(0 < p < max_prompt for p in prompts):
        pool = [r for r in pool if int(r.config.get("n_prompt") or 0) == max_prompt]

    multi_rep = [r for r in pool if int(r.workload.get("repetitions") or 1) > 1]
    if multi_rep and len(multi_rep) < len(pool):
        pool = multi_rep

    return pool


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

    ranking_pool = _select_ranking_pool(ok_records)

    fastest_decode: BenchmarkRecord | None = None
    with_tg = [r for r in ranking_pool if r.metrics.get("tg_tps_mean") is not None]
    if with_tg:
        fastest_decode = max(
            with_tg,
            key=lambda r: (
                float(r.metrics["tg_tps_mean"]),
                float(r.metrics.get("pp_tps_mean") or 0.0),
            ),
        )

    fastest_ttft: BenchmarkRecord | None = None
    with_ttft = [r for r in ranking_pool if r.metrics.get("ttft_ms_mean") is not None]
    if with_ttft:
        fastest_ttft = min(
            with_ttft,
            key=lambda r: (
                float(r.metrics["ttft_ms_mean"]),
                -float(r.metrics.get("pp_tps_mean") or 0.0),
            ),
        )
    else:
        with_pp = [r for r in ranking_pool if r.metrics.get("pp_tps_mean") is not None]
        if with_pp:
            fastest_ttft = max(with_pp, key=lambda r: float(r.metrics["pp_tps_mean"]))

    lowest_memory: BenchmarkRecord | None = None
    with_mem = [r for r in ranking_pool if effective_memory_mb(r) is not None]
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
    for cand in ranking_pool:
        if not any(_dominates(other, cand) for other in ranking_pool if other is not cand):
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


@dataclass
class TargetParetoGroup:
    """Per-`(device.id, model.filename)` partitioned Pareto analysis."""

    device_id: str
    model_filename: str
    records: list[BenchmarkRecord]
    summary: ParetoSummary

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "model_filename": self.model_filename,
            "summary": self.summary.to_dict(),
        }


def filter_records(
    records: list[BenchmarkRecord],
    *,
    device: str | None = None,
    model: str | None = None,
) -> list[BenchmarkRecord]:
    """Filter records by `device.id` and/or `model.filename` / `model.repo_id`."""
    filtered = list(records)
    if device:
        needle = device.strip().lower()
        exact = [r for r in filtered if str(r.device.get("id", "")).lower() == needle]
        filtered = exact if exact else [r for r in filtered if needle in str(r.device.get("id", "")).lower()]
    if model:
        needle = model.strip().lower()
        exact = [
            r
            for r in filtered
            if needle in (
                str(r.model.get("filename", "")).lower(),
                str(r.model.get("repo_id", "")).lower(),
            )
        ]
        filtered = (
            exact
            if exact
            else [
                r
                for r in filtered
                if needle in str(r.model.get("filename", "")).lower()
                or needle in str(r.model.get("repo_id", "")).lower()
            ]
        )
    return filtered


def partition_records_by_target(
    records: list[BenchmarkRecord],
) -> list[tuple[tuple[str, str], list[BenchmarkRecord]]]:
    """Group records in insertion order by `(device.id, model.filename)`."""
    buckets: dict[tuple[str, str], list[BenchmarkRecord]] = {}
    for rec in records:
        dev_id = str(rec.device.get("id") or "unknown-device")
        mod_name = str(rec.model.get("filename") or rec.model.get("repo_id") or "unknown-model")
        key = (dev_id, mod_name)
        buckets.setdefault(key, []).append(rec)
    return list(buckets.items())


def analyze_grouped_records(
    records: list[BenchmarkRecord],
    *,
    min_usable_tps: float = 5.0,
) -> list[TargetParetoGroup]:
    """Partition records by `(device.id, model.filename)` and compute independent Pareto summaries."""
    groups: list[TargetParetoGroup] = []
    for (dev_id, mod_name), bucket in partition_records_by_target(records):
        groups.append(
            TargetParetoGroup(
                device_id=dev_id,
                model_filename=mod_name,
                records=bucket,
                summary=compute_pareto_summary(bucket, min_usable_tps=min_usable_tps),
            )
        )
    return groups


def grouped_pareto_to_dict(groups: list[TargetParetoGroup]) -> dict[str, Any]:
    """Serialize grouped Pareto summaries to JSON-friendly dict without mixing targets."""
    if len(groups) == 1:
        base = groups[0].summary.to_dict()
        base["device_id"] = groups[0].device_id
        base["model_filename"] = groups[0].model_filename
        base["partitioned_by_device_and_model"] = False
        base["group_count"] = 1
        base["groups"] = [groups[0].to_dict()]
        return base

    total_runs = sum(g.summary.total_runs for g in groups)
    ok_runs = sum(g.summary.ok_runs for g in groups)
    failed_runs = sum(g.summary.failed_runs for g in groups)
    status_counts: dict[str, int] = {}
    for g in groups:
        for st, cnt in g.summary.status_counts.items():
            status_counts[st] = status_counts.get(st, 0) + cnt

    return {
        "partitioned_by_device_and_model": True,
        "group_count": len(groups),
        "total_runs": total_runs,
        "ok_runs": ok_runs,
        "failed_runs": failed_runs,
        "status_counts": status_counts,
        "groups": [g.to_dict() for g in groups],
    }


def format_grouped_pareto_markdown(
    groups: list[TargetParetoGroup],
    *,
    include_all_runs: bool = False,
) -> str:
    """Format one or more `(device.id, model.filename)` Pareto groups as Markdown."""
    if len(groups) == 1:
        g = groups[0]
        body = format_pareto_markdown(
            g.summary,
            records=g.records if include_all_runs else None,
        )
        return body.replace(
            "# OffloadOptimiser Analysis Report\n",
            f"# OffloadOptimiser Analysis Report\n\n- **Target:** `{g.device_id}` · `{g.model_filename}`",
            1,
        )

    total_runs = sum(g.summary.total_runs for g in groups)
    ok_runs = sum(g.summary.ok_runs for g in groups)
    lines = [
        "# OffloadOptimiser Multi-Target Analysis Report",
        "",
        f"- **Targets partitioned:** {len(groups)} `(device.id, model.filename)` pairs ({total_runs} total runs, {ok_runs} ok)",
    ]
    for g in groups:
        sub_md = format_pareto_markdown(
            g.summary,
            records=g.records if include_all_runs else None,
        )
        # Demote top-level `# OffloadOptimiser Analysis Report` inside each group section
        sub_lines = sub_md.splitlines()
        if sub_lines and sub_lines[0].startswith("# "):
            sub_lines = sub_lines[1:]
        demoted = [
            f"#{ln}" if ln.startswith("## ") else ln
            for ln in sub_lines
        ]
        lines.extend(["", "---", "", f"## Target: `{g.device_id}` · `{g.model_filename}`"])
        lines.extend(demoted)
    return "\n".join(lines)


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


def _summarize_mobile_metric(
    scalar: float | None,
    samples: list[float] | None,
) -> tuple[float | None, float | None, list[float]]:
    """Compute `(mean, stddev, sample_list)` from either explicit samples or a single scalar."""
    if samples:
        clean = [round(float(x), 3) for x in samples]
        mean_v = round(statistics.mean(clean), 3)
        std_v = round(statistics.stdev(clean), 3) if len(clean) > 1 else 0.0
        return mean_v, std_v, clean
    if scalar is not None:
        val = round(float(scalar), 3)
        return val, 0.0, [val]
    return None, None, []


_UNFILLED_PLACEHOLDER_RE = re.compile(
    r"<\s*(?:fill|todo|tbd|replace|placeholder)\b[^>]*>",
    re.IGNORECASE,
)


def _reject_unfilled_placeholder(field_name: str, value: Any, *, context: str = "") -> None:
    """Reject unfilled angle-bracket template placeholders like '<fill exact version>'."""
    if isinstance(value, str) and _UNFILLED_PLACEHOLDER_RE.search(value):
        prefix = f"{context}: " if context else ""
        raise ValueError(
            f"{prefix}unfilled placeholder in {field_name}={value!r}. "
            "Replace template placeholders with real measured values before importing."
        )


def create_mobile_record(
    *,
    device_id: str = "iphone-15",
    device_cpu: str = "Apple A16 Bionic",
    device_gpu: str = "Apple A16 5-core GPU",
    cpu_cores_physical: int = 6,
    cpu_threads: int = 6,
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
    sha256: str | None = None,
    params_total_b: float | None = None,
    params_active_b: float | None = None,
    strategy: str = "mobile_metal_gguf",
    ctx_size: int = 2048,
    n_prompt: int = 512,
    n_gen: int = 128,
    n_depth: int = 0,
    params: dict[str, Any] | None = None,
    prompt_id: str | None = None,
    warmup_runs: int = 1,
    repetitions: int | None = None,
    temperature: float = 0.0,
    pp_tps: float | None = None,
    pp_tps_samples: list[float] | None = None,
    tg_tps: float | None = None,
    tg_tps_samples: list[float] | None = None,
    ttft_ms: float | None = None,
    ttft_ms_samples: list[float] | None = None,
    load_time_s: float | None = None,
    peak_rss_mb: float | None = None,
    status: str = "ok",
    error_message: str | None = None,
    notes: str = "",
) -> BenchmarkRecord:
    """Create a schema v1.0 record for manually captured mobile (e.g. iPhone 15) runs."""
    _reject_unfilled_placeholder("os_version", os_version)
    _reject_unfilled_placeholder("tool_version", tool_version)
    run_id = make_run_id(device_id, Path(filename).stem, tool, strategy)
    manual_note = (
        f"Manual mobile benchmark capture ({tool}). {notes}".strip()
        if notes
        else f"Manual mobile benchmark capture ({tool})."
    )
    pp_mean, pp_std, pp_list = _summarize_mobile_metric(pp_tps, pp_tps_samples)
    tg_mean, tg_std, tg_list = _summarize_mobile_metric(tg_tps, tg_tps_samples)
    ttft_mean, _, ttft_list = _summarize_mobile_metric(ttft_ms, ttft_ms_samples)

    if status == "ok" and tg_mean is None and pp_mean is None:
        raise ValueError(
            f"Mobile run ({filename}) has status='ok' but no measured throughput "
            "(provide tg_tps/tg_tps_samples or pp_tps/pp_tps_samples)."
        )

    inferred_reps = max(1, len(tg_list), len(pp_list), len(ttft_list))
    resolved_reps = int(repetitions) if repetitions is not None else inferred_reps
    clean_params = dict(params or {})

    cmd_parts = [f"manual:{tool}", f"model={filename}", f"ctx={ctx_size}"]
    for key in ("n_gpu_layers", "cache_type_k", "cache_type_v", "flash_attn", "mmap"):
        if key in clean_params and clean_params[key] is not None:
            cmd_parts.append(f"{key}={clean_params[key]}")

    record_dict: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "timestamp_utc": utc_now_iso(),
        "device": {
            "id": device_id,
            "os": "ios",
            "cpu": device_cpu,
            "cpu_cores_physical": cpu_cores_physical,
            "cpu_threads": cpu_threads,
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
            "sha256": sha256,
        },
        "config": {
            "strategy": strategy,
            "ctx_size": ctx_size,
            "n_prompt": n_prompt,
            "n_gen": n_gen,
            "n_depth": n_depth,
            "params": clean_params,
            "command": " ".join(cmd_parts),
        },
        "workload": {
            "prompt_id": prompt_id or f"mobile-{n_prompt}-v1",
            "warmup_runs": warmup_runs,
            "repetitions": resolved_reps,
            "timeout_s": 300,
            "temperature": temperature,
        },
        "metrics": {
            "status": status,
            "exit_code": 0 if status == "ok" else 1,
            "error_message": error_message,
            "load_time_s": load_time_s,
            "pp_tps_mean": pp_mean,
            "pp_tps_stddev": pp_std,
            "pp_tps_samples": pp_list,
            "tg_tps_mean": tg_mean,
            "tg_tps_stddev": tg_std,
            "tg_tps_samples": tg_list,
            "ttft_ms_mean": ttft_mean,
            "ttft_ms_samples": ttft_list,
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


def _strip_meta_keys(mapping: dict[str, Any]) -> dict[str, Any]:
    """Remove documentation/comment keys starting with `_` from template dicts."""
    return {k: v for k, v in mapping.items() if not str(k).startswith("_")}


def _parse_mobile_source_items(raw: str) -> list[dict[str, Any]]:
    """Parse JSON array, multi-line JSON object, template `{device, defaults, runs}`, or JSONL."""
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        items = [json.loads(line) for line in raw.splitlines() if line.strip()]
        if not all(isinstance(x, dict) for x in items):
            raise ValueError("Each JSONL line must be a JSON object")
        return items

    if isinstance(parsed, list):
        if not all(isinstance(x, dict) for x in parsed):
            raise ValueError("JSON array elements must be JSON objects")
        return parsed

    if isinstance(parsed, dict):
        if "runs" in parsed:
            runs = parsed["runs"]
            if not isinstance(runs, list):
                raise ValueError("'runs' field must be a JSON array")
            device_defaults = _strip_meta_keys(parsed.get("device") or {})
            base_defaults = _strip_meta_keys(parsed.get("defaults") or {})
            merged_items: list[dict[str, Any]] = []
            for run in runs:
                if not isinstance(run, dict):
                    raise ValueError("Each entry in 'runs' must be a JSON object")
                item: dict[str, Any] = {}
                item.update(device_defaults)
                item.update(base_defaults)
                # Deep-merge `params` if both defaults and run define it
                base_params = dict(item.get("params") or {}) if isinstance(item.get("params"), dict) else {}
                run_clean = _strip_meta_keys(run)
                run_params = run_clean.get("params")
                item.update(run_clean)
                if isinstance(run_params, dict):
                    merged_params = dict(base_params)
                    merged_params.update(_strip_meta_keys(run_params))
                    item["params"] = merged_params
                merged_items.append(item)
            return merged_items
        return [_strip_meta_keys(parsed)]

    raise ValueError("Expected a JSON object, JSON array, or JSONL input")


def import_mobile_jsonl(
    source_path: str | Path,
    output_jsonl: str | Path,
    *,
    replace: bool = False,
) -> list[BenchmarkRecord]:
    """Validate and write manual mobile benchmark records from JSON/JSONL into output JSONL.

    - Entries with `status` in `("skip", "skipped")` are ignored.
    - Entries with `status` in `("pending", "unmeasured", "todo")` raise `ValueError` so
      unfilled template placeholders can never leak into raw benchmark JSONL files.
    - Full schema v1.0 records (containing `schema_version`) are validated directly.
    """
    src = Path(source_path)
    raw = src.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"Input file is empty: {src}")

    items = _parse_mobile_source_items(raw)
    imported: list[BenchmarkRecord] = []

    for idx, raw_item in enumerate(items, start=1):
        item = _strip_meta_keys(raw_item)
        if "schema_version" in item:
            dev_block = item.get("device") if isinstance(item.get("device"), dict) else {}
            be_block = item.get("backend") if isinstance(item.get("backend"), dict) else {}
            ctx = f"Run #{idx}"
            _reject_unfilled_placeholder("device.driver_or_os_ver", dev_block.get("driver_or_os_ver"), context=ctx)
            _reject_unfilled_placeholder("backend.version", be_block.get("version"), context=ctx)
            rec = BenchmarkRecord.from_dict(item)
        else:
            status_val = str(item.get("status", "ok")).strip().lower()
            if status_val in ("skip", "skipped"):
                continue
            fname = item.get("filename", "unknown")
            ctx = f"Run #{idx} ({fname})"
            if status_val in ("pending", "unmeasured", "todo", ""):
                raise ValueError(
                    f"{ctx} has status={status_val!r}. "
                    "Fill in real measured values and set status to 'ok'/'jetsam_kill'/etc., "
                    "or set status to 'skip' to omit it."
                )
            _reject_unfilled_placeholder("os_version", item.get("os_version"), context=ctx)
            _reject_unfilled_placeholder("tool_version", item.get("tool_version"), context=ctx)
            if status_val == "ok":
                has_tg = item.get("tg_tps") is not None or bool(item.get("tg_tps_samples"))
                has_pp = item.get("pp_tps") is not None or bool(item.get("pp_tps_samples"))
                if not (has_tg or has_pp):
                    raise ValueError(
                        f"{ctx} has status='ok' but no measured throughput "
                        "(provide tg_tps/tg_tps_samples or pp_tps/pp_tps_samples)."
                    )
            item["status"] = status_val
            rec = create_mobile_record(**item)
        imported.append(rec)

    if not imported:
        raise ValueError(f"No measured mobile runs found in {src} (all entries were skipped).")

    logger = JsonlLogger(output_jsonl)
    if replace:
        logger.write_all_atomic(imported)
    else:
        for rec in imported:
            logger.append(rec)
    return imported


def load_multiple_jsonl(paths: list[str | Path]) -> list[BenchmarkRecord]:
    """Load and concatenate validated BenchmarkRecords across one or more JSONL files."""
    all_recs: list[BenchmarkRecord] = []
    for p in paths:
        all_recs.extend(load_jsonl_records(p, strict=True))
    return all_recs
