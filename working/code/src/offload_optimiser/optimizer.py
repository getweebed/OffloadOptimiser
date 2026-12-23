"""4-stage memory-pruned auto-optimizer implementing `benchmark-plan-v1.md`."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from offload_optimiser.analyzer import ParetoSummary, compute_pareto_summary, effective_memory_mb
from offload_optimiser.backends.base import BackendAdapter, TrialOutcome
from offload_optimiser.backends.llamacpp import LlamaCppBackend
from offload_optimiser.backends.pytorch_hf import PyTorchHFBackend
from offload_optimiser.gguf_probe import is_gguf_model
from offload_optimiser.schema import (
    SCHEMA_VERSION,
    BenchmarkRecord,
    HardwareProfile,
    JsonlLogger,
    ModelSpec,
    TrialConfig,
    WorkloadSpec,
    make_run_id,
    utc_now_iso,
)


@dataclass
class FeasibilityReport:
    """Stage 0 memory & storage feasibility assessment."""

    weights_mb: float
    kv_f16_mb: float
    vram_budget_mb: float
    ram_budget_mb: float
    total_memory_budget_mb: float
    fits_vram: bool
    fits_ram_and_vram: bool
    disk_only_required: bool
    notes: list[str] = field(default_factory=list)


@dataclass
class OptimizerConfig:
    """Knobs controlling the 4-stage pruned optimization run."""

    probe_timeout_s: int = 60
    verify_timeout_s: int = 300
    probe_n_prompt: int = 128
    probe_n_gen: int = 32
    include_extreme: bool = False  # Enables AirLLM / disk offload even if RAM fits
    vram_safety_margin_mb: int = 1024
    ram_safety_margin_mb: int = 2048
    unified_safety_margin_mb: int = 1750
    min_usable_tps: float = 5.0
    dry_run: bool = False
    output_jsonl: str | Path | None = None


@dataclass
class OptimizationReport:
    """Output of a complete (or dry-run) optimization session."""

    feasibility: FeasibilityReport
    planned_configs: list[TrialConfig] = field(default_factory=list)
    records: list[BenchmarkRecord] = field(default_factory=list)
    pruned_count: int = 0
    pareto: ParetoSummary | None = None
    dry_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "dry_run": self.dry_run,
            "feasibility": {
                "weights_mb": self.feasibility.weights_mb,
                "kv_f16_mb": self.feasibility.kv_f16_mb,
                "vram_budget_mb": self.feasibility.vram_budget_mb,
                "ram_budget_mb": self.feasibility.ram_budget_mb,
                "total_memory_budget_mb": self.feasibility.total_memory_budget_mb,
                "fits_vram": self.feasibility.fits_vram,
                "fits_ram_and_vram": self.feasibility.fits_ram_and_vram,
                "disk_only_required": self.feasibility.disk_only_required,
                "notes": self.feasibility.notes,
            },
            "planned_count": len(self.planned_configs),
            "planned_configs": [
                {
                    "stage": c.stage,
                    "backend": c.backend,
                    "strategy": c.strategy,
                    "label": c.label,
                    "params": c.params,
                }
                for c in self.planned_configs
            ],
            "executed_count": len(self.records),
            "pruned_count": self.pruned_count,
            "pareto": self.pareto.to_dict() if self.pareto else None,
        }


def assess_feasibility(
    hardware: HardwareProfile,
    model: ModelSpec,
    workload: WorkloadSpec,
    opt_cfg: OptimizerConfig,
) -> FeasibilityReport:
    """Stage 0: Estimate memory budgets and determine whether disk-only offload is required."""
    weights_mb = round(model.file_size_bytes / (1024.0 * 1024.0), 1)
    kv_f16_mb = round(
        model.estimate_kv_cache_bytes(workload.ctx_size, "f16", "f16") / (1024.0 * 1024.0),
        1,
    )
    compute_margin_mb = 512.0
    notes: list[str] = []

    if hardware.is_unified_memory:
        ram_budget = max(0.0, float(hardware.ram_available_mb - opt_cfg.unified_safety_margin_mb))
        vram_budget = ram_budget
        total_budget = ram_budget
        notes.append(
            f"Unified memory system detected ({hardware.ram_total_mb} MiB total); "
            f"leaving {opt_cfg.unified_safety_margin_mb} MiB OS safety margin."
        )
    else:
        vram_budget = max(0.0, float(hardware.vram_free_mb - opt_cfg.vram_safety_margin_mb))
        ram_budget = max(0.0, float(hardware.ram_available_mb - opt_cfg.ram_safety_margin_mb))
        total_budget = vram_budget + ram_budget

    needed_mb = weights_mb + kv_f16_mb + compute_margin_mb
    if weights_mb <= 0:
        notes.append("Model file size unknown (0 bytes); skipping hard size-based pruning.")
        fits_vram = vram_budget > 0
        fits_ram_vram = True
        disk_only = False
    else:
        fits_vram = needed_mb <= vram_budget
        fits_ram_vram = needed_mb <= total_budget
        disk_only = not fits_ram_vram
        if disk_only:
            notes.append(
                f"Estimated footprint ({needed_mb:.0f} MiB) exceeds combined free VRAM+RAM budget "
                f"({total_budget:.0f} MiB); prioritizing disk-offload / mmap+lazy / AirLLM strategies."
            )

    return FeasibilityReport(
        weights_mb=weights_mb,
        kv_f16_mb=kv_f16_mb,
        vram_budget_mb=round(vram_budget, 1),
        ram_budget_mb=round(ram_budget, 1),
        total_memory_budget_mb=round(total_budget, 1),
        fits_vram=fits_vram,
        fits_ram_and_vram=fits_ram_vram,
        disk_only_required=disk_only,
        notes=notes,
    )


class AutoOptimizer:
    """4-stage pruned offload optimizer across `llama.cpp` and `PyTorch/HF`."""

    def __init__(
        self,
        hardware: HardwareProfile,
        model: ModelSpec,
        workload: WorkloadSpec,
        backends: dict[str, BackendAdapter],
        config: OptimizerConfig | None = None,
    ) -> None:
        self.hardware = hardware
        self.model = model
        self.workload = workload
        self.backends = backends
        self.cfg = config or OptimizerConfig()
        self._logger = JsonlLogger(self.cfg.output_jsonl) if self.cfg.output_jsonl else None
        self._seen_signatures: dict[str, BenchmarkRecord] = {}
        self._records: list[BenchmarkRecord] = []
        self._planned: list[TrialConfig] = []
        self._pruned_count: int = 0

    def _probe_workload(self) -> WorkloadSpec:
        return replace(
            self.workload,
            n_prompt=min(self.cfg.probe_n_prompt, self.workload.n_prompt),
            n_gen=min(self.cfg.probe_n_gen, self.workload.n_gen),
            warmup_runs=min(1, self.workload.warmup_runs),
            repetitions=1,
            timeout_s=self.cfg.probe_timeout_s,
        )

    def _verify_workload(self) -> WorkloadSpec:
        return replace(self.workload, timeout_s=self.cfg.verify_timeout_s)

    def _make_trial(
        self,
        backend_name: str,
        strategy: str,
        params: dict[str, Any],
        stage: str,
        label: str,
        workload: WorkloadSpec,
    ) -> TrialConfig:
        return TrialConfig(
            backend=backend_name,
            strategy=strategy,
            params=dict(params),
            ctx_size=workload.ctx_size,
            n_prompt=workload.n_prompt,
            n_gen=workload.n_gen,
            n_depth=workload.n_depth,
            stage=stage,
            label=label,
        )

    def _outcome_to_record(
        self,
        outcome: TrialOutcome,
        workload: WorkloadSpec,
    ) -> BenchmarkRecord:
        model_tag = Path(self.model.filename or self.model.path_or_repo).stem[:28]
        run_id = make_run_id(
            self.hardware.device_id,
            model_tag,
            outcome.backend_info.get("name", outcome.config.backend),
            outcome.config.label or outcome.config.strategy,
        )
        stage_note = f"stage={outcome.config.stage}"
        combined_notes = f"{stage_note}; {outcome.notes}" if outcome.notes else stage_note
        return BenchmarkRecord(
            schema_version=SCHEMA_VERSION,
            run_id=run_id,
            timestamp_utc=utc_now_iso(),
            device=self.hardware.to_device_record(),
            backend=outcome.backend_info,
            model=self.model.to_model_record(),
            config={
                "strategy": outcome.config.strategy,
                "ctx_size": outcome.config.ctx_size,
                "n_prompt": outcome.config.n_prompt,
                "n_gen": outcome.config.n_gen,
                "n_depth": outcome.config.n_depth,
                "params": dict(outcome.config.params),
                "command": outcome.command_str,
            },
            workload=workload.to_workload_record(),
            metrics=outcome.metrics.to_dict(),
            notes=combined_notes,
        )

    def _run_or_plan(
        self,
        trial: TrialConfig,
        workload: WorkloadSpec,
    ) -> BenchmarkRecord | None:
        self._planned.append(trial)
        if self.cfg.dry_run:
            return None

        phase = "verify" if trial.stage.startswith("stage3") else "probe"
        sig = (
            f"{phase}:"
            f"{trial.signature(warmup_runs=workload.warmup_runs, repetitions=workload.repetitions)}"
        )
        if sig in self._seen_signatures:
            return self._seen_signatures[sig]

        adapter = self.backends.get(trial.backend)
        if adapter is None:
            return None

        outcome = adapter.run_trial(self.model, trial, workload, self.hardware)
        rec = self._outcome_to_record(outcome, workload)
        self._seen_signatures[sig] = rec
        self._records.append(rec)
        if self._logger is not None:
            self._logger.append(rec)
        return rec

    def _is_vram_oom(self, rec: BenchmarkRecord | None) -> bool:
        return bool(rec and rec.metrics.get("status") == "oom_vram")

    def _is_ok(self, rec: BenchmarkRecord | None) -> bool:
        return bool(rec and rec.metrics.get("status") == "ok")

    def _pick_lowest_memory_candidate(
        self,
        ok_cands: list[tuple[TrialConfig, BenchmarkRecord]],
    ) -> TrialConfig | None:
        """Select the lowest-memory usable Stage 1/2 candidate so it is also verified in Stage 3."""
        with_mem = [(cfg, rec) for cfg, rec in ok_cands if effective_memory_mb(rec) is not None]
        if not with_mem:
            return None
        usable = [
            (cfg, rec)
            for cfg, rec in with_mem
            if float(rec.metrics.get("tg_tps_mean") or 0.0) >= self.cfg.min_usable_tps
        ]
        pool = usable if usable else with_mem
        best_cfg, _ = min(
            pool,
            key=lambda pair: (
                float(effective_memory_mb(pair[1]) or 1e12),
                -float(pair[1].metrics.get("tg_tps_mean") or 0.0),
            ),
        )
        return best_cfg

    def _default_threads(self) -> int:
        return max(1, self.hardware.cpu_cores_physical)

    def _run_llamacpp_stages(
        self,
        adapter: BackendAdapter,
        feasibility: FeasibilityReport,
    ) -> list[TrialConfig]:
        probe_wl = self._probe_workload()
        verify_wl = self._verify_workload()
        caps = adapter.capabilities if isinstance(adapter, LlamaCppBackend) else None
        n_layers = max(1, self.model.n_layers)
        default_t = self._default_threads()
        base_params: dict[str, Any] = {
            "flash_attn": "on",
            "cache_type_k": "f16",
            "cache_type_v": "f16",
            "load_mode": "mmap",
            "batch_size": 2048,
            "ubatch_size": 512,
            "threads": default_t,
            "fit": "off",
        }
        if self.model.model_family == "qwen3":
            base_params["reasoning"] = "off"

        candidates: list[tuple[TrialConfig, BenchmarkRecord | None]] = []

        # --- Stage 1: Coarse baselines ---
        if caps is None or caps.supports_fit:
            fit_params = dict(base_params)
            fit_params["fit"] = "on"
            fit_params.pop("n_gpu_layers", None)
            t_fit = self._make_trial(
                "llama.cpp", "llamacpp_auto_fit", fit_params, "stage1_baseline", "fit-on", probe_wl
            )
            rec_fit = self._run_or_plan(t_fit, probe_wl)
            if self._is_ok(rec_fit):
                candidates.append((t_fit, rec_fit))

        if feasibility.fits_ram_and_vram or not feasibility.disk_only_required:
            cpu_params = dict(base_params, n_gpu_layers=0)
            t_cpu = self._make_trial(
                "llama.cpp", "cpu_only", cpu_params, "stage1_baseline", "ngl0", probe_wl
            )
            rec_cpu = self._run_or_plan(t_cpu, probe_wl)
            if self._is_ok(rec_cpu):
                candidates.append((t_cpu, rec_cpu))
        else:
            # Disk-only mode: use mmap + lazy loading
            lazy_params = dict(base_params, n_gpu_layers=0, load_mode="mmap")
            if caps is None or caps.supports_lazy_mode:
                lazy_params["lazy_mode"] = "on"
            t_lazy = self._make_trial(
                "llama.cpp", "mmap_lazy_disk", lazy_params, "stage1_baseline", "mmap-lazy", probe_wl
            )
            rec_lazy = self._run_or_plan(t_lazy, probe_wl)
            if self._is_ok(rec_lazy):
                candidates.append((t_lazy, rec_lazy))

        # --- Stage 2: Binary search on dominant offload boundary ---
        if self.hardware.gpus and self.hardware.vram_total_mb > 0:
            if self.model.is_moe:
                candidates.extend(
                    self._stage2_llamacpp_moe(adapter, caps, base_params, n_layers, probe_wl)
                )
            else:
                candidates.extend(
                    self._stage2_llamacpp_dense(adapter, caps, base_params, n_layers, probe_wl)
                )

        # Pick top-2 distinct successful configs from Stage 1-2 for Stage 3 refinement
        if self.cfg.dry_run:
            # In dry-run, show planned Stage 3 refinement on a representative candidate
            rep_params = dict(base_params)
            if self.model.is_moe:
                rep_params["n_gpu_layers"] = "all"
                rep_params["n_cpu_moe"] = max(1, n_layers // 2)
                rep_strat = "moe_partial_cpu"
            else:
                rep_params["n_gpu_layers"] = max(1, n_layers // 2)
                rep_strat = "dense_partial_ngl"
            rep_trial = self._make_trial(
                "llama.cpp", rep_strat, rep_params, "stage2_boundary", "representative", verify_wl
            )
            self._stage3_llamacpp_refine(rep_trial, caps, feasibility, verify_wl)
            return [rep_trial]

        ok_cands: list[tuple[TrialConfig, BenchmarkRecord]] = [
            (cfg, rec)
            for cfg, rec in candidates
            if rec is not None and rec.metrics.get("status") == "ok"
        ]
        ok_cands.sort(
            key=lambda pair: float(pair[1].metrics.get("tg_tps_mean") or 0.0),
            reverse=True,
        )

        def _llama_key(c: TrialConfig) -> str:
            return (
                f"{c.strategy}:{c.params.get('n_gpu_layers')}:"
                f"{c.params.get('n_cpu_moe')}:{c.params.get('n_cpu_ffn')}:"
                f"{c.params.get('moe_cache_mib')}"
            )

        top2: list[TrialConfig] = []
        seen_strat_keys: set[str] = set()
        for cfg, _ in ok_cands:
            key = _llama_key(cfg)
            if key not in seen_strat_keys:
                seen_strat_keys.add(key)
                top2.append(cfg)
            if len(top2) >= 2:
                break

        # --- Stage 3: Coordinate refinement on top-2 + verification of lowest-memory usable baseline ---
        for idx, base_cfg in enumerate(top2):
            self._stage3_llamacpp_refine(
                base_cfg, caps, feasibility, verify_wl, candidate_rank=idx + 1
            )

        low_mem_cfg = self._pick_lowest_memory_candidate(ok_cands)
        if low_mem_cfg is not None and _llama_key(low_mem_cfg) not in seen_strat_keys:
            t_low = self._make_trial(
                "llama.cpp",
                low_mem_cfg.strategy,
                dict(low_mem_cfg.params),
                "stage3_verify",
                "lowmem-verify",
                verify_wl,
            )
            self._run_or_plan(t_low, verify_wl)

        return top2

    def _stage2_llamacpp_dense(
        self,
        adapter: BackendAdapter,
        caps: Any,
        base_params: dict[str, Any],
        n_layers: int,
        probe_wl: WorkloadSpec,
    ) -> list[tuple[TrialConfig, BenchmarkRecord | None]]:
        results: list[tuple[TrialConfig, BenchmarkRecord | None]] = []

        if self.cfg.dry_run:
            # Show planned binary-search anchor probes (full, midpoint) + hybrid ncffn
            for ngl in ("all", max(1, n_layers // 2)):
                t = self._make_trial(
                    "llama.cpp",
                    "dense_full_gpu" if ngl == "all" else "dense_partial_ngl",
                    dict(base_params, n_gpu_layers=ngl),
                    "stage2_boundary",
                    "ngl-all" if ngl == "all" else f"ngl{ngl}",
                    probe_wl,
                )
                self._run_or_plan(t, probe_wl)
            if caps is None or caps.supports_n_cpu_ffn:
                t_ffn = self._make_trial(
                    "llama.cpp",
                    "dense_hybrid_ncffn",
                    dict(base_params, n_gpu_layers="all", n_cpu_ffn=max(1, n_layers // 2)),
                    "stage2_boundary",
                    f"ncffn{max(1, n_layers // 2)}",
                    probe_wl,
                )
                self._run_or_plan(t_ffn, probe_wl)
            return results

        # Binary search max non-OOM `-ngl` in [0, n_layers] with monotonic OOM pruning.
        # First test full GPU (`-ngl all`) because llama.cpp counts output.weight as an extra
        # layer (n_layers + 1); passing `-ngl n_layers` leaves layer 0 on CPU.
        lo = 0
        hi = n_layers
        oom_ceiling: int | None = None
        full_gpu_ok = False
        best_ngl = 0

        t_full = self._make_trial(
            "llama.cpp",
            "dense_full_gpu",
            dict(base_params, n_gpu_layers="all"),
            "stage2_boundary",
            "ngl-all",
            probe_wl,
        )
        rec_full = self._run_or_plan(t_full, probe_wl)
        results.append((t_full, rec_full))
        if self._is_ok(rec_full):
            full_gpu_ok = True
            best_ngl = n_layers + 1
        else:
            if self._is_vram_oom(rec_full):
                oom_ceiling = n_layers + 1
            hi = n_layers
            while lo <= hi:
                mid = (lo + hi + 1) // 2
                if mid == 0:
                    break
                if oom_ceiling is not None and mid >= oom_ceiling:
                    self._pruned_count += 1
                    hi = mid - 1
                    continue
                t_mid = self._make_trial(
                    "llama.cpp",
                    "dense_partial_ngl",
                    dict(base_params, n_gpu_layers=mid),
                    "stage2_boundary",
                    f"ngl{mid}",
                    probe_wl,
                )
                rec_mid = self._run_or_plan(t_mid, probe_wl)
                results.append((t_mid, rec_mid))
                if self._is_ok(rec_mid):
                    best_ngl = mid
                    lo = mid + 1
                else:
                    if self._is_vram_oom(rec_mid):
                        # Monotonic OOM pruning: all > mid are infeasible
                        pruned_above = max(0, (oom_ceiling or (n_layers + 1)) - mid - 1)
                        self._pruned_count += pruned_above
                        oom_ceiling = mid
                    hi = mid - 1

        # Compare hybrid `-ncffn` (attention on GPU, dense FFN on CPU) if full GPU didn't fit
        if not full_gpu_ok and (caps is None or caps.supports_n_cpu_ffn):
            lo_f = 1
            hi_f = n_layers
            best_ffn: int | None = None
            while lo_f <= hi_f:
                mid_f = (lo_f + hi_f) // 2
                t_ffn = self._make_trial(
                    "llama.cpp",
                    "dense_hybrid_ncffn",
                    dict(base_params, n_gpu_layers="all", n_cpu_ffn=mid_f),
                    "stage2_boundary",
                    f"ncffn{mid_f}",
                    probe_wl,
                )
                rec_ffn = self._run_or_plan(t_ffn, probe_wl)
                results.append((t_ffn, rec_ffn))
                if self._is_ok(rec_ffn):
                    best_ffn = mid_f
                    hi_f = mid_f - 1  # Try keeping more FFN on GPU (smaller ncffn)
                else:
                    if self._is_vram_oom(rec_ffn):
                        # Fewer CPU FFN layers (< mid_f) will also OOM VRAM
                        self._pruned_count += max(0, mid_f - lo_f)
                    lo_f = mid_f + 1
            _ = best_ffn

        return results

    def _stage2_llamacpp_moe(
        self,
        adapter: BackendAdapter,
        caps: Any,
        base_params: dict[str, Any],
        n_layers: int,
        probe_wl: WorkloadSpec,
    ) -> list[tuple[TrialConfig, BenchmarkRecord | None]]:
        results: list[tuple[TrialConfig, BenchmarkRecord | None]] = []

        if self.cfg.dry_run:
            if caps is None or caps.supports_n_cpu_moe:
                for ncmoe in (0, max(1, n_layers // 2)):
                    t = self._make_trial(
                        "llama.cpp",
                        "moe_partial_cpu",
                        dict(base_params, n_gpu_layers="all", n_cpu_moe=ncmoe),
                        "stage2_boundary",
                        f"ncmoe{ncmoe}",
                        probe_wl,
                    )
                    self._run_or_plan(t, probe_wl)
            if caps is None or caps.supports_cpu_moe or caps.supports_override_tensor:
                t_cmoe = self._make_trial(
                    "llama.cpp",
                    "moe_all_cpu",
                    dict(base_params, n_gpu_layers="all", cpu_moe=True),
                    "stage2_boundary",
                    "cmoe",
                    probe_wl,
                )
                self._run_or_plan(t_cmoe, probe_wl)
            if caps is None or caps.supports_moe_cache_mib:
                if self.hardware.is_unified_memory:
                    weights_mb = self.model.file_size_bytes / (1024.0 * 1024.0)
                    free_mb = max(
                        0.0,
                        float(self.hardware.ram_available_mb)
                        - weights_mb
                        - self.cfg.unified_safety_margin_mb,
                    )
                else:
                    free_mb = float(
                        max(1024, self.hardware.vram_free_mb - self.cfg.vram_safety_margin_mb)
                    )
                if free_mb >= 512:
                    for pct in (0.25, 0.50, 0.75):
                        cache_mb = max(256, int(free_mb * pct))
                        t_mc = self._make_trial(
                            "llama.cpp",
                            "moe_cpu_gpu_cache",
                            dict(base_params, n_gpu_layers="all", cpu_moe=True, moe_cache_mib=cache_mb),
                            "stage2_boundary",
                            f"cmoe-cache{cache_mb}",
                            probe_wl,
                        )
                        self._run_or_plan(t_mc, probe_wl)
            if caps is not None and caps.supports_moe_cache_fit:
                t_mcf = self._make_trial(
                    "llama.cpp",
                    "moe_cache_fit",
                    dict(base_params, n_gpu_layers="all", moe_cache_fit=True),
                    "stage2_boundary",
                    "moe-cache-fit",
                    probe_wl,
                )
                self._run_or_plan(t_mcf, probe_wl)
            return results

        # 1. Binary search minimum non-OOM `-ncmoe` in [0, n_layers] with `-ngl all`
        if caps is None or caps.supports_n_cpu_moe:
            lo = 0
            hi = n_layers
            while lo <= hi:
                mid = (lo + hi) // 2
                params = dict(base_params, n_gpu_layers="all", n_cpu_moe=mid)
                t_moe = self._make_trial(
                    "llama.cpp",
                    "moe_full_gpu" if mid == 0 else "moe_partial_cpu",
                    params,
                    "stage2_boundary",
                    f"ncmoe{mid}",
                    probe_wl,
                )
                rec = self._run_or_plan(t_moe, probe_wl)
                results.append((t_moe, rec))
                if self._is_ok(rec):
                    hi = mid - 1  # Try keeping more experts on GPU
                else:
                    if self._is_vram_oom(rec):
                        # Fewer CPU experts (< mid) would require even more VRAM -> prune!
                        self._pruned_count += max(0, mid - lo)
                    lo = mid + 1

        # 2. All MoE experts on CPU (`-cmoe`, or fallback `-ot \.ffn_.*exps=CPU`)
        if caps is None or caps.supports_cpu_moe or caps.supports_override_tensor:
            t_cmoe = self._make_trial(
                "llama.cpp",
                "moe_all_cpu",
                dict(base_params, n_gpu_layers="all", cpu_moe=True),
                "stage2_boundary",
                "cmoe",
                probe_wl,
            )
            rec_cmoe = self._run_or_plan(t_cmoe, probe_wl)
            results.append((t_cmoe, rec_cmoe))

            # 3. `-cmoe` + `--moe-cache-mib` at 25%, 50%, 75% of remaining VRAM headroom
            if self._is_ok(rec_cmoe) and (caps is None or caps.supports_moe_cache_mib):
                if self.hardware.is_unified_memory:
                    # On Apple Silicon unified memory, CPU-offloaded experts already reside in
                    # the same physical RAM pool; account for peak RSS (or model file size if
                    # RSS monitoring returned None) + unified OS safety margin so
                    # `--moe-cache-mib` never over-allocates an 8 GB unified-memory Mac.
                    peak_rss = rec_cmoe.metrics.get("peak_rss_mb") if rec_cmoe else None
                    used_unified = (
                        float(peak_rss)
                        if peak_rss is not None
                        else self.model.file_size_bytes / (1024.0 * 1024.0)
                    )
                    rem_vram = max(
                        0.0,
                        float(self.hardware.ram_available_mb)
                        - used_unified
                        - self.cfg.unified_safety_margin_mb,
                    )
                else:
                    total_used_vram = rec_cmoe.metrics.get("peak_vram_mb") if rec_cmoe else None
                    proc_used_vram = rec_cmoe.metrics.get("peak_vram_process_mb") if rec_cmoe else None
                    if total_used_vram is not None:
                        rem_vram = max(
                            0.0,
                            float(self.hardware.vram_total_mb)
                            - float(total_used_vram)
                            - self.cfg.vram_safety_margin_mb,
                        )
                    else:
                        rem_vram = max(
                            0.0,
                            float(self.hardware.vram_free_mb)
                            - float(proc_used_vram or 0.0)
                            - self.cfg.vram_safety_margin_mb,
                        )
                if rem_vram >= 512:
                    for pct in (0.25, 0.50, 0.75):
                        cache_mb = int(rem_vram * pct)
                        t_mc = self._make_trial(
                            "llama.cpp",
                            "moe_cpu_gpu_cache",
                            dict(
                                base_params,
                                n_gpu_layers="all",
                                cpu_moe=True,
                                moe_cache_mib=cache_mb,
                            ),
                            "stage2_boundary",
                            f"cmoe-cache{cache_mb}",
                            probe_wl,
                        )
                        rec_mc = self._run_or_plan(t_mc, probe_wl)
                        results.append((t_mc, rec_mc))
                        if self._is_vram_oom(rec_mc):
                            # Larger cache sizes will also OOM VRAM
                            break

        # 4. Native `--moe-cache-fit` (if probed as supported)
        if caps is not None and caps.supports_moe_cache_fit:
            t_mcf = self._make_trial(
                "llama.cpp",
                "moe_cache_fit",
                dict(base_params, n_gpu_layers="all", moe_cache_fit=True),
                "stage2_boundary",
                "moe-cache-fit",
                probe_wl,
            )
            rec_mcf = self._run_or_plan(t_mcf, probe_wl)
            results.append((t_mcf, rec_mcf))

        return results

    def _stage3_llamacpp_refine(
        self,
        base_cfg: TrialConfig,
        caps: Any,
        feasibility: FeasibilityReport,
        verify_wl: WorkloadSpec,
        candidate_rank: int = 1,
    ) -> None:
        """Stage 3: Local coordinate descent (one factor at a time) on a top candidate."""
        best_params = dict(base_cfg.params)
        prefix = f"r{candidate_rank}"

        # Run full verification on base config first
        t_base = self._make_trial(
            "llama.cpp",
            base_cfg.strategy,
            best_params,
            "stage3_refine",
            f"{prefix}-verify-base",
            verify_wl,
        )
        rec_base = self._run_or_plan(t_base, verify_wl)
        best_tg = float(rec_base.metrics.get("tg_tps_mean") or 0.0) if self._is_ok(rec_base) else 0.0

        # 1. KV cache quantization (`q8_0`, `q4_0`) when VRAM-tight or ctx >= 4096
        if (caps is None or caps.supports_kv_quant) and (
            verify_wl.ctx_size >= 4096 or not feasibility.fits_vram
        ):
            winning_kv = (best_params.get("cache_type_k", "f16"), best_params.get("cache_type_v", "f16"))
            for kv_t in ("q8_0", "q4_0"):
                cand_p = dict(best_params, cache_type_k=kv_t, cache_type_v=kv_t)
                t_kv = self._make_trial(
                    "llama.cpp",
                    base_cfg.strategy,
                    cand_p,
                    "stage3_refine",
                    f"{prefix}-kv-{kv_t}",
                    verify_wl,
                )
                rec_kv = self._run_or_plan(t_kv, verify_wl)
                if self._is_ok(rec_kv):
                    tg = float(rec_kv.metrics.get("tg_tps_mean") or 0.0)  # type: ignore[union-attr]
                    if tg > best_tg:
                        best_tg = tg
                        winning_kv = (kv_t, kv_t)
            best_params["cache_type_k"], best_params["cache_type_v"] = winning_kv

            # If KV quant was chosen and layers/experts were offloaded, test promoting +2 layers / -2 ncmoe
            if winning_kv[0] != "f16" and not self.cfg.dry_run:
                ngl = best_params.get("n_gpu_layers")
                if isinstance(ngl, int) and ngl <= self.model.n_layers:
                    promo_ngl: int | str = "all" if ngl + 2 > self.model.n_layers else ngl + 2
                    promo_p = dict(best_params, n_gpu_layers=promo_ngl)
                    t_p = self._make_trial(
                        "llama.cpp",
                        base_cfg.strategy,
                        promo_p,
                        "stage3_refine",
                        f"{prefix}-kv-promo-ngl-{promo_ngl}",
                        verify_wl,
                    )
                    rec_p = self._run_or_plan(t_p, verify_wl)
                    if self._is_ok(rec_p) and float(rec_p.metrics.get("tg_tps_mean") or 0.0) > best_tg:  # type: ignore[union-attr]
                        best_tg = float(rec_p.metrics.get("tg_tps_mean") or 0.0)  # type: ignore[union-attr]
                        best_params = promo_p
                ncmoe = best_params.get("n_cpu_moe")
                if isinstance(ncmoe, int) and ncmoe > 0:
                    promo_nc = max(0, ncmoe - 2)
                    promo_p = dict(best_params, n_cpu_moe=promo_nc)
                    t_p = self._make_trial(
                        "llama.cpp",
                        base_cfg.strategy,
                        promo_p,
                        "stage3_refine",
                        f"{prefix}-kv-promo-ncmoe{promo_nc}",
                        verify_wl,
                    )
                    rec_p = self._run_or_plan(t_p, verify_wl)
                    if self._is_ok(rec_p) and float(rec_p.metrics.get("tg_tps_mean") or 0.0) > best_tg:  # type: ignore[union-attr]
                        best_tg = float(rec_p.metrics.get("tg_tps_mean") or 0.0)  # type: ignore[union-attr]
                        best_params = promo_p

        # 2. Flash Attention: test toggling `off` vs `on`
        if caps is None or caps.supports_flash_attn_value or caps.supports_flash_attn_bool:
            alt_fa = "off" if str(best_params.get("flash_attn", "on")).lower() == "on" else "on"
            t_fa = self._make_trial(
                "llama.cpp",
                base_cfg.strategy,
                dict(best_params, flash_attn=alt_fa),
                "stage3_refine",
                f"{prefix}-fa-{alt_fa}",
                verify_wl,
            )
            rec_fa = self._run_or_plan(t_fa, verify_wl)
            if self._is_ok(rec_fa) and float(rec_fa.metrics.get("tg_tps_mean") or 0.0) > best_tg:  # type: ignore[union-attr]
                best_tg = float(rec_fa.metrics.get("tg_tps_mean") or 0.0)  # type: ignore[union-attr]
                best_params["flash_attn"] = alt_fa

        # 3. Load mode (`none`, and `mlock` only if RAM comfortably exceeds model weights)
        load_modes_to_try = ["none"]
        if feasibility.weights_mb > 0 and feasibility.ram_budget_mb > feasibility.weights_mb * 1.25:
            load_modes_to_try.append("mlock")
        for lm in load_modes_to_try:
            t_lm = self._make_trial(
                "llama.cpp",
                base_cfg.strategy,
                dict(best_params, load_mode=lm),
                "stage3_refine",
                f"{prefix}-lm-{lm}",
                verify_wl,
            )
            rec_lm = self._run_or_plan(t_lm, verify_wl)
            if self._is_ok(rec_lm) and float(rec_lm.metrics.get("tg_tps_mean") or 0.0) > best_tg:  # type: ignore[union-attr]
                best_tg = float(rec_lm.metrics.get("tg_tps_mean") or 0.0)  # type: ignore[union-attr]
                best_params["load_mode"] = lm

        # 4. CPU threads sweep (whenever CPU executes layers or experts)
        uses_cpu_compute = (
            best_params.get("n_gpu_layers") != "all"
        ) or bool(best_params.get("cpu_moe")) or int(best_params.get("n_cpu_moe") or 0) > 0 or int(best_params.get("n_cpu_ffn") or 0) > 0
        if uses_cpu_compute:
            phys = max(1, self.hardware.cpu_cores_physical)
            logi = max(phys, self.hardware.cpu_threads)
            thread_cands = sorted({max(1, phys // 2), phys, logi})
            for th in thread_cands:
                if th == best_params.get("threads"):
                    continue
                t_th = self._make_trial(
                    "llama.cpp",
                    base_cfg.strategy,
                    dict(best_params, threads=th),
                    "stage3_refine",
                    f"{prefix}-t{th}",
                    verify_wl,
                )
                rec_th = self._run_or_plan(t_th, verify_wl)
                if self._is_ok(rec_th) and float(rec_th.metrics.get("tg_tps_mean") or 0.0) > best_tg:  # type: ignore[union-attr]
                    best_tg = float(rec_th.metrics.get("tg_tps_mean") or 0.0)  # type: ignore[union-attr]
                    best_params["threads"] = th

        # 5. Micro-batch (`-ub`) sweep
        for ub in (128, 256, 1024):
            if ub == best_params.get("ubatch_size"):
                continue
            t_ub = self._make_trial(
                "llama.cpp",
                base_cfg.strategy,
                dict(best_params, ubatch_size=ub),
                "stage3_refine",
                f"{prefix}-ub{ub}",
                verify_wl,
            )
            rec_ub = self._run_or_plan(t_ub, verify_wl)
            if self._is_ok(rec_ub) and float(rec_ub.metrics.get("tg_tps_mean") or 0.0) > best_tg:  # type: ignore[union-attr]
                best_tg = float(rec_ub.metrics.get("tg_tps_mean") or 0.0)  # type: ignore[union-attr]
                best_params["ubatch_size"] = ub

    def _run_pytorch_stages(
        self,
        adapter: BackendAdapter,
        feasibility: FeasibilityReport,
    ) -> list[TrialConfig]:
        probe_wl = self._probe_workload()
        verify_wl = self._verify_workload()
        candidates: list[tuple[TrialConfig, BenchmarkRecord | None]] = []

        # Ordered viable PyTorch/HF strategies per benchmark-plan-v1.md
        strategies: list[tuple[str, dict[str, Any], str]] = []
        if not feasibility.disk_only_required:
            if self.hardware.os_name != "darwin":
                strategies.append(
                    (
                        "bnb_4bit",
                        {
                            "mode": "bnb_4bit",
                            "bnb_4bit_quant_type": "nf4",
                            "bnb_4bit_use_double_quant": True,
                            "bnb_4bit_compute_dtype": "bfloat16",
                        },
                        "bnb-4bit-nf4",
                    )
                )
                strategies.append(
                    ("bnb_8bit", {"mode": "bnb_8bit"}, "bnb-8bit")
                )
            strategies.append(
                (
                    "accelerate_gpu_cpu",
                    {
                        "mode": "accelerate_gpu_cpu",
                        "device_map": "auto",
                        "offload_state_dict": True,
                        "offload_buffers": True,
                    },
                    "accel-gpu-cpu",
                )
            )

        if feasibility.disk_only_required or self.cfg.include_extreme:
            strategies.append(
                (
                    "accelerate_disk",
                    {
                        "mode": "accelerate_disk",
                        "device_map": "auto",
                        "offload_state_dict": True,
                        "offload_buffers": True,
                    },
                    "accel-disk",
                )
            )
            # Finding 2: AirLLM is Linux-only (never enabled on macOS / Qwen3)
            if self.hardware.os_name == "linux":
                has_bnb = True
                if isinstance(adapter, PyTorchHFBackend):
                    has_bnb, _ = adapter._lib_checker("bitsandbytes")
                air_comp: str | None = "4bit" if has_bnb else None
                air_label = "airllm-4bit" if air_comp == "4bit" else "airllm-uncompressed"
                strategies.append(
                    (
                        "airllm",
                        {"mode": "airllm", "airllm_compression": air_comp, "airllm_prefetching": True},
                        air_label,
                    )
                )

        for idx, (strat, params, label) in enumerate(strategies):
            stage = "stage1_baseline" if idx == 0 else "stage2_boundary"
            t = self._make_trial("pytorch_hf", strat, params, stage, label, probe_wl)
            valid, _ = adapter.validate_config(self.model, t, self.hardware)
            if not valid and not self.cfg.dry_run:
                self._pruned_count += 1
                continue
            rec = self._run_or_plan(t, probe_wl)
            candidates.append((t, rec))

            # If bnb_8bit OOMs VRAM on Linux, test bnb_8bit + FP32 CPU offload
            if strat == "bnb_8bit" and self._is_vram_oom(rec):
                t_off = self._make_trial(
                    "pytorch_hf",
                    "bnb_8bit_cpu_offload",
                    {
                        "mode": "bnb_8bit_cpu_offload",
                        "llm_int8_enable_fp32_cpu_offload": True,
                    },
                    "stage2_boundary",
                    "bnb-8bit-cpu-offload",
                    probe_wl,
                )
                rec_off = self._run_or_plan(t_off, probe_wl)
                candidates.append((t_off, rec_off))

        # Stage 3: KV cache refinement on top-2 winners
        if self.cfg.dry_run:
            if strategies:
                base_s, base_p, _ = strategies[0]
                for kv_mode in ("offloaded", "quantized_fp8"):
                    t_kv = self._make_trial(
                        "pytorch_hf",
                        base_s,
                        dict(base_p, kv_cache=kv_mode),
                        "stage3_refine",
                        f"r1-kv-{kv_mode}",
                        verify_wl,
                    )
                    self._run_or_plan(t_kv, verify_wl)
            return []

        ok_cands: list[tuple[TrialConfig, BenchmarkRecord]] = [
            (cfg, rec)
            for cfg, rec in candidates
            if rec is not None and rec.metrics.get("status") == "ok"
        ]
        ok_cands.sort(
            key=lambda pair: float(pair[1].metrics.get("tg_tps_mean") or 0.0),
            reverse=True,
        )
        top2 = [cfg for cfg, _ in ok_cands[:2]]
        verified_strats = {c.strategy for c in top2}
        for rank, base_cfg in enumerate(top2, start=1):
            t_ver = self._make_trial(
                "pytorch_hf",
                base_cfg.strategy,
                dict(base_cfg.params),
                "stage3_refine",
                f"r{rank}-verify",
                verify_wl,
            )
            self._run_or_plan(t_ver, verify_wl)

            if base_cfg.strategy != "airllm":
                for kv_mode in ("offloaded", "quantized_fp8"):
                    t_kv = self._make_trial(
                        "pytorch_hf",
                        base_cfg.strategy,
                        dict(base_cfg.params, kv_cache=kv_mode),
                        "stage3_refine",
                        f"r{rank}-kv-{kv_mode}",
                        verify_wl,
                    )
                    self._run_or_plan(t_kv, verify_wl)

        low_mem_cfg = self._pick_lowest_memory_candidate(ok_cands)
        if low_mem_cfg is not None and low_mem_cfg.strategy not in verified_strats:
            t_low = self._make_trial(
                "pytorch_hf",
                low_mem_cfg.strategy,
                dict(low_mem_cfg.params),
                "stage3_verify",
                "lowmem-verify",
                verify_wl,
            )
            self._run_or_plan(t_low, verify_wl)

        return top2

    def run(self) -> OptimizationReport:
        """Execute Stages 0–4 (or Stage 0 + plan generation if `dry_run=True`)."""
        feasibility = assess_feasibility(self.hardware, self.model, self.workload, self.cfg)
        model_is_gguf = is_gguf_model(self.model.path_or_repo) or is_gguf_model(self.model.filename)

        for name, adapter in self.backends.items():
            if name == "llama.cpp" and not model_is_gguf:
                continue
            if name == "pytorch_hf" and model_is_gguf:
                continue
            if not self.cfg.dry_run:
                avail, _ = adapter.is_available()
                if not avail:
                    continue
            if name == "llama.cpp":
                self._run_llamacpp_stages(adapter, feasibility)
            elif name == "pytorch_hf":
                self._run_pytorch_stages(adapter, feasibility)

        pareto = (
            None
            if self.cfg.dry_run
            else compute_pareto_summary(self._records, min_usable_tps=self.cfg.min_usable_tps)
        )
        return OptimizationReport(
            feasibility=feasibility,
            planned_configs=list(self._planned),
            records=list(self._records),
            pruned_count=self._pruned_count,
            pareto=pareto,
            dry_run=self.cfg.dry_run,
        )


def build_default_backends(
    backend_choice: str = "auto",
    llama_cli_binary: str = "auto",
    model_path_or_repo: str | None = None,
) -> dict[str, BackendAdapter]:
    """Instantiate requested backend adapters, routing `auto` by model format (.gguf vs HF)."""
    selected: dict[str, BackendAdapter] = {}
    if backend_choice == "auto" and model_path_or_repo is not None:
        if is_gguf_model(model_path_or_repo):
            selected["llama.cpp"] = LlamaCppBackend(binary=llama_cli_binary)
        else:
            selected["pytorch_hf"] = PyTorchHFBackend()
        return selected

    if backend_choice in ("auto", "llama.cpp", "llamacpp"):
        selected["llama.cpp"] = LlamaCppBackend(binary=llama_cli_binary)
    if backend_choice in ("auto", "pytorch_hf", "pytorch", "hf"):
        selected["pytorch_hf"] = PyTorchHFBackend()
    return selected
