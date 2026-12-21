"""Command-line interface for OffloadOptimiser (`offload-opt`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from offload_optimiser import __version__
from offload_optimiser.analyzer import (
    compute_pareto_summary,
    create_mobile_record,
    format_pareto_markdown,
    import_mobile_jsonl,
    load_multiple_jsonl,
)
from offload_optimiser.gguf_probe import probe_model
from offload_optimiser.optimizer import (
    AutoOptimizer,
    OptimizerConfig,
    build_default_backends,
)
from offload_optimiser.profiler import format_profile_table, profile_hardware
from offload_optimiser.schema import JsonlLogger, WorkloadSpec


def _cmd_profile(args: argparse.Namespace) -> int:
    prof = profile_hardware(device_id=args.device_id)
    if args.json:
        print(json.dumps(prof.to_dict(), indent=2))
    else:
        print(format_profile_table(prof))
    return 0


def _cmd_probe_model(args: argparse.Namespace) -> int:
    spec = probe_model(
        args.model,
        repo_id=args.repo_id or "",
        compute_hash=args.sha256,
    )
    payload = {
        "path_or_repo": spec.path_or_repo,
        "repo_id": spec.repo_id,
        "filename": spec.filename,
        "architecture": spec.architecture,
        "model_family": spec.model_family,
        "n_layers": spec.n_layers,
        "n_experts": spec.n_experts,
        "n_experts_used": spec.n_experts_used,
        "n_kv_heads": spec.n_kv_heads,
        "head_dim": spec.head_dim,
        "quant": spec.quant,
        "file_size_bytes": spec.file_size_bytes,
        "sha256": spec.sha256,
        "estimated_kv_f16_4k_mb": round(
            spec.estimate_kv_cache_bytes(4096, "f16", "f16") / (1024 * 1024), 2
        ),
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_optimize(args: argparse.Namespace) -> int:
    hardware = profile_hardware(device_id=args.device_id)
    model = probe_model(
        args.model,
        repo_id=args.repo_id or "",
        architecture=args.arch,
        n_layers=args.n_layers,
        n_experts=args.n_experts,
        file_size_gb=args.file_size_gb,
        quant=args.quant,
        compute_hash=args.sha256,
    )
    workload = WorkloadSpec(
        ctx_size=args.ctx_size,
        n_prompt=args.n_prompt,
        n_gen=args.n_gen,
        n_depth=args.n_depth,
        warmup_runs=args.warmup,
        repetitions=args.repetitions,
        timeout_s=args.timeout,
    )
    opt_cfg = OptimizerConfig(
        probe_timeout_s=args.probe_timeout,
        verify_timeout_s=args.timeout,
        include_extreme=args.include_extreme,
        min_usable_tps=args.min_usable_tps,
        dry_run=args.dry_run,
        output_jsonl=None if args.dry_run else args.output,
    )
    backends = build_default_backends(
        backend_choice=args.backend,
        llama_cli_binary=args.llama_cli,
    )

    if not args.dry_run:
        available_any = False
        for name, adapter in backends.items():
            ok, reason = adapter.is_available()
            if ok:
                available_any = True
            else:
                print(f"[skip] backend {name}: {reason}", file=sys.stderr)
        if not available_any:
            print("Error: No requested backend is available on this host.", file=sys.stderr)
            return 2

    optimizer = AutoOptimizer(
        hardware=hardware,
        model=model,
        workload=workload,
        backends=backends,
        config=opt_cfg,
    )
    report = optimizer.run()

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0

    if args.dry_run:
        f = report.feasibility
        print(f"Dry-run optimization plan for {model.filename} ({model.architecture}, L={model.n_layers})")
        print(
            f"Hardware: {hardware.device_id} | VRAM budget: {f.vram_budget_mb:.0f} MiB | "
            f"RAM budget: {f.ram_budget_mb:.0f} MiB | Disk-only required: {f.disk_only_required}"
        )
        for note in f.notes:
            print(f"  Note: {note}")
        print(f"\nPlanned trials ({len(report.planned_configs)}):")
        for idx, cfg in enumerate(report.planned_configs, start=1):
            print(
                f"  {idx:2d}. [{cfg.stage}] {cfg.backend} :: {cfg.strategy} "
                f"({cfg.label}) params={json.dumps(cfg.params, sort_keys=True)}"
            )
        return 0

    assert report.pareto is not None
    print(format_pareto_markdown(report.pareto, records=report.records))
    if args.output:
        print(f"\nSaved {len(report.records)} records to {args.output}")
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    records = load_multiple_jsonl(args.files)
    summary = compute_pareto_summary(records, min_usable_tps=args.min_usable_tps)
    if args.format == "json":
        print(json.dumps(summary.to_dict(), indent=2))
    else:
        print(format_pareto_markdown(summary, records=records if args.all_runs else None))
    return 0


def _cmd_import_mobile(args: argparse.Namespace) -> int:
    if args.from_json:
        imported = import_mobile_jsonl(args.from_json, args.output)
        print(f"Imported {len(imported)} validated mobile record(s) into {args.output}")
        return 0

    if not args.repo_id or not args.filename:
        print("Error: --repo-id and --filename are required unless --from-json is given.", file=sys.stderr)
        return 2

    rec = create_mobile_record(
        device_id=args.device_id,
        device_cpu=args.device_cpu,
        device_gpu=args.device_gpu,
        ram_total_mb=args.ram_mb,
        os_version=args.os_ver,
        power_state=args.power_state,
        tool=args.tool,
        tool_version=args.tool_version,
        repo_id=args.repo_id,
        filename=args.filename,
        architecture=args.arch,
        quant=args.quant,
        file_size_bytes=args.file_size_bytes,
        strategy=args.strategy,
        ctx_size=args.ctx_size,
        n_prompt=args.n_prompt,
        n_gen=args.n_gen,
        pp_tps=args.pp_tps,
        tg_tps=args.tg_tps,
        ttft_ms=args.ttft_ms,
        load_time_s=args.load_time_s,
        peak_rss_mb=args.peak_rss_mb,
        status=args.status,
        error_message=args.error_message,
        notes=args.notes,
    )
    JsonlLogger(args.output).append(rec)
    print(f"Recorded mobile run {rec.run_id} -> {args.output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="offload-opt",
        description="OffloadOptimiser: local AI hardware profiler, offload auto-benchmarker & Pareto optimizer.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # profile
    p_prof = sub.add_parser("profile", help="Detect local CPU, RAM, GPU, disk, and inference tools.")
    p_prof.add_argument("--device-id", default=None, help="Override detected device ID.")
    p_prof.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    p_prof.set_defaults(func=_cmd_profile)

    # probe-model
    p_probe = sub.add_parser("probe-model", help="Inspect GGUF header or HF config.json metadata.")
    p_probe.add_argument("model", help="Path to .gguf file, local HF directory, or repo ID.")
    p_probe.add_argument("--repo-id", default="", help="Optional HuggingFace repo ID.")
    p_probe.add_argument("--sha256", action="store_true", help="Compute SHA-256 of GGUF file.")
    p_probe.set_defaults(func=_cmd_probe_model)

    # optimize
    p_opt = sub.add_parser("optimize", help="Run 4-stage pruned offload optimization.")
    p_opt.add_argument("--model", required=True, help="Path to .gguf file or HF model path/repo ID.")
    p_opt.add_argument("--repo-id", default="", help="Optional HF repo ID metadata.")
    p_opt.add_argument(
        "--backend",
        choices=("auto", "llama.cpp", "pytorch_hf"),
        default="auto",
        help="Backend adapter(s) to evaluate.",
    )
    p_opt.add_argument("--llama-cli", default="llama-cli", help="Path to llama-cli binary.")
    p_opt.add_argument("--output", default=None, help="Output JSONL file for crash-safe logging.")
    p_opt.add_argument("--device-id", default=None, help="Override detected device ID.")
    p_opt.add_argument("--arch", choices=("dense", "moe"), default=None, help="Override model architecture.")
    p_opt.add_argument("--n-layers", type=int, default=None, help="Override transformer layer count.")
    p_opt.add_argument("--n-experts", type=int, default=None, help="Override MoE expert count.")
    p_opt.add_argument("--file-size-gb", type=float, default=None, help="Override model weight size in GiB.")
    p_opt.add_argument("--quant", default=None, help="Override quant tag (e.g. Q4_K_M, BF16).")
    p_opt.add_argument("--sha256", action="store_true", help="Hash local GGUF file in metadata.")
    p_opt.add_argument("--ctx-size", type=int, default=4096, help="Context window size.")
    p_opt.add_argument("--n-prompt", type=int, default=512, help="Verification prompt token count.")
    p_opt.add_argument("--n-gen", type=int, default=128, help="Verification generated token count.")
    p_opt.add_argument("--n-depth", type=int, default=0, help="Pre-filled KV depth.")
    p_opt.add_argument("--warmup", type=int, default=1, help="Warmup runs per verification trial.")
    p_opt.add_argument("--repetitions", type=int, default=3, help="Timed repetitions per verification trial.")
    p_opt.add_argument("--probe-timeout", type=int, default=60, help="Timeout (s) for Stage 1-2 probes.")
    p_opt.add_argument("--timeout", type=int, default=300, help="Timeout (s) for Stage 3 verification.")
    p_opt.add_argument("--min-usable-tps", type=float, default=5.0, help="Decode floor for lowest-memory winner.")
    p_opt.add_argument(
        "--include-extreme",
        action="store_true",
        help="Include disk offload and Linux-only AirLLM even if model fits RAM+VRAM.",
    )
    p_opt.add_argument("--dry-run", action="store_true", help="Plan stages without running inference.")
    p_opt.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_opt.set_defaults(func=_cmd_optimize)

    # analyze
    p_ana = sub.add_parser("analyze", help="Compute Pareto-optimal configs from benchmark JSONL file(s).")
    p_ana.add_argument("files", nargs="+", help="One or more schema v1.0 JSONL files.")
    p_ana.add_argument("--min-usable-tps", type=float, default=5.0, help="Min tok/s for lowest-memory pick.")
    p_ana.add_argument("--format", choices=("markdown", "json"), default="markdown", help="Output format.")
    p_ana.add_argument("--all-runs", action="store_true", help="Include full run table in Markdown output.")
    p_ana.set_defaults(func=_cmd_analyze)

    # import-mobile
    p_mob = sub.add_parser("import-mobile", help="Import manual mobile/iPhone benchmark results into JSONL.")
    p_mob.add_argument("--output", required=True, help="Destination JSONL file.")
    p_mob.add_argument("--from-json", default=None, help="Import one or more entries from a JSON/JSONL file.")
    p_mob.add_argument("--device-id", default="iphone-15")
    p_mob.add_argument("--device-cpu", default="Apple A16 Bionic")
    p_mob.add_argument("--device-gpu", default="Apple A16 5-core GPU")
    p_mob.add_argument("--ram-mb", type=int, default=6144)
    p_mob.add_argument("--os-ver", default="iOS")
    p_mob.add_argument("--power-state", default="battery")
    p_mob.add_argument("--tool", default="pocketpal-ai", help="Mobile app/runtime (pocketpal-ai, mlc-chat).")
    p_mob.add_argument("--tool-version", default="unknown")
    p_mob.add_argument("--repo-id", default=None)
    p_mob.add_argument("--filename", default=None)
    p_mob.add_argument("--arch", choices=("dense", "moe"), default="dense")
    p_mob.add_argument("--quant", default="Q4_K_M")
    p_mob.add_argument("--file-size-bytes", type=int, default=0)
    p_mob.add_argument("--strategy", default="mobile_metal_gguf")
    p_mob.add_argument("--ctx-size", type=int, default=2048)
    p_mob.add_argument("--n-prompt", type=int, default=512)
    p_mob.add_argument("--n-gen", type=int, default=128)
    p_mob.add_argument("--pp-tps", type=float, default=None)
    p_mob.add_argument("--tg-tps", type=float, default=None)
    p_mob.add_argument("--ttft-ms", type=float, default=None)
    p_mob.add_argument("--load-time-s", type=float, default=None)
    p_mob.add_argument("--peak-rss-mb", type=float, default=None)
    p_mob.add_argument("--status", default="ok")
    p_mob.add_argument("--error-message", default=None)
    p_mob.add_argument("--notes", default="")
    p_mob.set_defaults(func=_cmd_import_mobile)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
