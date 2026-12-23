"""`llama.cpp` backend adapter with runtime `--help` flag probing & timing parsers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
from typing import Any, Callable

from offload_optimiser.backends.base import (
    BackendAdapter,
    SubprocessRunResult,
    TrialOutcome,
    classify_failure,
    run_isolated_subprocess,
    summarize_samples,
)
from offload_optimiser.gguf_probe import is_gguf_model
from offload_optimiser.schema import (
    HardwareProfile,
    ModelSpec,
    TrialConfig,
    TrialMetrics,
    WorkloadSpec,
)

# Exact llama.cpp MoE FFN expert tensor regex (from common/common.h LLM_FFN_EXPS_REGEX)
# Avoids loose `-ot exps=CPU` matching non-FFN tensors.
LLAMA_MOE_EXPS_REGEX = r"\.ffn_.*exps=CPU"

VALID_KV_TYPES = frozenset(
    {"f32", "f16", "bf16", "f8_e4m3", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"}
)
VALID_LOAD_MODES = frozenset({"auto", "none", "mmap", "mlock", "mmap+mlock", "dio"})


@dataclass
class LlamaCppCapabilities:
    """CLI capabilities detected dynamically from `llama-cli --help`."""

    binary: str = "llama-cli"
    version: str = "unknown"
    supports_load_mode: bool = False  # master: -lm / --load-mode
    supports_no_mmap: bool = False  # legacy: --no-mmap
    supports_mlock: bool = False  # legacy: --mlock
    supports_flash_attn_value: bool = False  # master: -fa [on|off|auto]
    supports_flash_attn_bool: bool = False  # legacy: -fa / --flash-attn (no arg)
    supports_fit: bool = False  # -fit / --fit [on|off]
    supports_fit_target: bool = False  # -fitt / --fit-target
    supports_fit_ctx: bool = False  # -fitc / --fit-ctx
    supports_cpu_moe: bool = False  # -cmoe / --cpu-moe
    supports_n_cpu_moe: bool = False  # -ncmoe / --n-cpu-moe
    supports_moe_cache_mib: bool = False  # --moe-cache-mib
    supports_moe_cache_cpu_share: bool = False  # --moe-cache-cpu-share
    supports_moe_cache_fit: bool = False  # --moe-cache-fit
    supports_n_cpu_ffn: bool = False  # -ncffn / --n-cpu-ffn
    supports_override_tensor: bool = False  # -ot / --override-tensor
    supports_kv_quant: bool = False  # -ctk / -ctv
    supports_no_kv_offload: bool = False  # -nkvo / --no-kv-offload
    supports_lazy_mode: bool = False  # -lzm / --lazy-mode
    supports_reasoning: bool = False  # -rea / --reasoning [on|off|auto]
    supports_single_turn: bool = False  # -st / --single-turn
    supports_no_conversation: bool = False  # -no-cnv / --no-conversation
    supports_perf: bool = False  # --perf
    supports_simple_io: bool = False  # --simple-io
    supports_no_display_prompt: bool = False  # --no-display-prompt
    supports_ignore_eos: bool = False  # --ignore-eos
    supports_no_warmup: bool = False  # --no-warmup

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_llamacpp_help(
    help_text: str,
    binary: str = "llama-cli",
    version: str = "unknown",
) -> LlamaCppCapabilities:
    """Parse `llama-cli --help` output into a LlamaCppCapabilities instance."""
    has_load_mode = bool(re.search(r"(?:^|\s)(?:-lm\b|--load-mode\b)", help_text, re.MULTILINE))
    has_no_mmap = bool(re.search(r"(?:^|\s)--no-mmap\b", help_text, re.MULTILINE))
    has_mlock = bool(re.search(r"(?:^|\s)--mlock\b", help_text, re.MULTILINE))

    fa_val = bool(
        re.search(r"--flash-attn\s+[\[\{<]?\s*on\|off", help_text, re.IGNORECASE)
        or re.search(r"-fa,\s*--flash-attn\s+[\[\{<]?(?:on|off|auto)", help_text, re.IGNORECASE)
    )
    fa_any = bool(re.search(r"(?:^|\s)(?:-fa\b|--flash-attn\b)", help_text, re.MULTILINE))

    return LlamaCppCapabilities(
        binary=binary,
        version=version,
        supports_load_mode=has_load_mode,
        supports_no_mmap=has_no_mmap,
        supports_mlock=has_mlock,
        supports_flash_attn_value=fa_val,
        supports_flash_attn_bool=fa_any and not fa_val,
        supports_fit=bool(re.search(r"(?:^|\s)(?:-fit\b|--fit\b)", help_text, re.MULTILINE)),
        supports_fit_target=bool(re.search(r"(?:^|\s)(?:-fitt\b|--fit-target\b)", help_text, re.MULTILINE)),
        supports_fit_ctx=bool(re.search(r"(?:^|\s)(?:-fitc\b|--fit-ctx\b)", help_text, re.MULTILINE)),
        supports_cpu_moe=bool(re.search(r"(?:^|\s)(?:-cmoe\b|--cpu-moe\b)", help_text, re.MULTILINE)),
        supports_n_cpu_moe=bool(re.search(r"(?:^|\s)(?:-ncmoe\b|--n-cpu-moe\b)", help_text, re.MULTILINE)),
        supports_moe_cache_mib=bool(re.search(r"(?:^|\s)--moe-cache-mib\b", help_text, re.MULTILINE)),
        supports_moe_cache_cpu_share=bool(
            re.search(r"(?:^|\s)--moe-cache-cpu-share\b", help_text, re.MULTILINE)
        ),
        supports_moe_cache_fit=bool(re.search(r"(?:^|\s)--moe-cache-fit\b", help_text, re.MULTILINE)),
        supports_n_cpu_ffn=bool(re.search(r"(?:^|\s)(?:-ncffn\b|--n-cpu-ffn\b)", help_text, re.MULTILINE)),
        supports_override_tensor=bool(
            re.search(r"(?:^|\s)(?:-ot\b|--override-tensor\b)", help_text, re.MULTILINE)
        ),
        supports_kv_quant=bool(
            re.search(r"(?:^|\s)(?:-ctk\b|--cache-type-k\b)", help_text, re.MULTILINE)
            and re.search(r"(?:^|\s)(?:-ctv\b|--cache-type-v\b)", help_text, re.MULTILINE)
        ),
        supports_no_kv_offload=bool(
            re.search(r"(?:^|\s)(?:-nkvo\b|--no-kv-offload\b)", help_text, re.MULTILINE)
        ),
        supports_lazy_mode=bool(re.search(r"(?:^|\s)(?:-lzm\b|--lazy-mode\b)", help_text, re.MULTILINE)),
        supports_reasoning=bool(re.search(r"(?:^|\s)(?:-rea\b|--reasoning\b)", help_text, re.MULTILINE)),
        supports_single_turn=bool(re.search(r"(?:^|\s)(?:-st\b|--single-turn\b)", help_text, re.MULTILINE)),
        supports_no_conversation=bool(
            re.search(r"(?:^|\s)(?:-no-cnv\b|--no-conversation\b)", help_text, re.MULTILINE)
        ),
        supports_perf=bool(re.search(r"(?:^|\s)--perf\b", help_text, re.MULTILINE)),
        supports_simple_io=bool(re.search(r"(?:^|\s)--simple-io\b", help_text, re.MULTILINE)),
        supports_no_display_prompt=bool(
            re.search(r"(?:^|\s)--no-display-prompt\b", help_text, re.MULTILINE)
        ),
        supports_ignore_eos=bool(re.search(r"(?:^|\s)--ignore-eos\b", help_text, re.MULTILINE)),
        supports_no_warmup=bool(re.search(r"(?:^|\s)--no-warmup\b", help_text, re.MULTILINE)),
    )


def resolve_llamacpp_binary(
    binary: str = "auto",
    which_fn: Callable[[str], str | None] = shutil.which,
) -> str:
    """Resolve `auto` to `llama-completion` when available, else `llama-cli`."""
    if binary in ("", "auto"):
        if which_fn("llama-completion"):
            return "llama-completion"
        return "llama-cli"
    return binary


def probe_llamacpp_capabilities(
    binary: str = "auto",
    help_text_override: str | None = None,
    version_override: str | None = None,
) -> LlamaCppCapabilities:
    """Run `<binary> --help` and `<binary> --version` to detect supported flags."""
    binary = resolve_llamacpp_binary(binary)
    if help_text_override is not None:
        return parse_llamacpp_help(
            help_text_override,
            binary=binary,
            version=version_override or "mocked",
        )

    resolved = shutil.which(binary) or binary
    version = version_override or "unknown"
    try:
        ver_proc = subprocess.run(
            [resolved, "--version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        combined_ver = (ver_proc.stdout + "\n" + ver_proc.stderr).strip()
        for line in combined_ver.splitlines():
            if "version:" in line.lower() or "build" in line.lower():
                version = line.strip()
                break
        if version == "unknown" and combined_ver:
            version = combined_ver.splitlines()[0].strip()
    except OSError:
        return LlamaCppCapabilities(binary=resolved, version="unavailable")

    try:
        help_proc = subprocess.run(
            [resolved, "--help"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        help_text = (help_proc.stdout or "") + "\n" + (help_proc.stderr or "")
    except OSError:
        return LlamaCppCapabilities(binary=resolved, version=version)

    return parse_llamacpp_help(help_text, binary=resolved, version=version)


@dataclass
class ParsedLlamaTiming:
    """Timing metrics extracted from a single `llama-completion` / `llama-cli` invocation."""

    load_time_s: float | None = None
    pp_tps: float | None = None
    tg_tps: float | None = None
    ttft_ms: float | None = None
    prompt_tokens: int | None = None
    eval_tokens: int | None = None
    ttft_estimated: bool = False


def parse_llama_cli_perf(
    output_text: str,
    *,
    n_prompt_hint: int | None = None,
) -> ParsedLlamaTiming:
    """Parse `llama_perf_context_print` and/or modern `[ Prompt: X t/s | Generation: Y t/s ]` lines."""
    res = ParsedLlamaTiming()

    # Load time: `llama_perf_context_print: load time = 1234.56 ms`
    m_load = re.search(r"load\s+time\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ms", output_text, re.IGNORECASE)
    if m_load:
        res.load_time_s = round(float(m_load.group(1)) / 1000.0, 4)

    # Prompt eval line:
    # `prompt eval time =   412.34 ms /   512 tokens (  0.81 ms per token,  1241.69 tokens per second)`
    m_pp = re.search(
        r"prompt\s+eval\s+time\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ms\s*/\s*(\d+)\s*tokens?[^)]*?([0-9]+(?:\.[0-9]+)?)\s*tokens\s+per\s+second",
        output_text,
        re.IGNORECASE,
    )
    if m_pp:
        prompt_ms = float(m_pp.group(1))
        res.prompt_tokens = int(m_pp.group(2))
        res.pp_tps = round(float(m_pp.group(3)), 3)
        res.ttft_ms = round(prompt_ms, 2)

    # Eval (generation) line:
    # `eval time =  4502.10 ms /   128 runs   (  35.17 ms per token,    28.43 tokens per second)`
    # Negative lookbehind ensures we don't match `prompt eval time`.
    m_tg = re.search(
        r"(?<!prompt\s)\beval\s+time\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ms\s*/\s*(\d+)\s*(?:runs?|tokens?)[^)]*?([0-9]+(?:\.[0-9]+)?)\s*tokens\s+per\s+second",
        output_text,
        re.IGNORECASE,
    )
    if m_tg:
        eval_ms = float(m_tg.group(1))
        eval_toks = int(m_tg.group(2))
        res.eval_tokens = eval_toks
        res.tg_tps = round(float(m_tg.group(3)), 3)
        # TTFT = prompt eval ms + 1st generated token latency
        if res.ttft_ms is not None and eval_toks > 0:
            res.ttft_ms = round(res.ttft_ms + (eval_ms / eval_toks), 2)

    # Modern llama-cli summary fallback: `[ Prompt: 412.3 t/s | Generation: 28.4 t/s ]`
    if res.pp_tps is None or res.tg_tps is None:
        m_modern = re.search(
            r"\[\s*Prompt:\s*([0-9]+(?:\.[0-9]+)?)\s*t/s\s*\|\s*Generation:\s*([0-9]+(?:\.[0-9]+)?)\s*t/s\s*\]",
            output_text,
            re.IGNORECASE,
        )
        if m_modern:
            if res.pp_tps is None:
                res.pp_tps = round(float(m_modern.group(1)), 3)
            if res.tg_tps is None:
                res.tg_tps = round(float(m_modern.group(2)), 3)

    # Fallback TTFT derivation when modern summary output is used without llama_perf_context_print
    if res.ttft_ms is None and res.pp_tps and res.pp_tps > 0 and n_prompt_hint and n_prompt_hint > 0:
        est_ms = (float(n_prompt_hint) / res.pp_tps) * 1000.0
        if res.tg_tps and res.tg_tps > 0:
            est_ms += 1000.0 / res.tg_tps
        res.ttft_ms = round(est_ms, 2)
        res.ttft_estimated = True

    return res


def parse_llama_metal_working_set_mb(output_text: str) -> float | None:
    """Extract Apple Silicon Metal `recommendedMaxWorkingSetSize` in MiB from llama.cpp logs."""
    m = re.search(
        r"recommendedMaxWorkingSetSize\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*(MiB|MB|GiB|GB)",
        output_text,
        re.IGNORECASE,
    )
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit in ("gib", "gb"):
        val *= 1024.0
    return round(val, 2)


def parse_llama_bench_jsonl(stdout: str) -> dict[str, Any]:
    """Parse `llama-bench -o jsonl` output into prefill/decode stats."""
    pp_samples: list[float] = []
    tg_samples: list[float] = []
    pp_mean: float | None = None
    pp_std: float | None = None
    tg_mean: float | None = None
    tg_std: float | None = None

    for line in stdout.splitlines():
        stripped = line.strip()
        if not stripped or not stripped.startswith("{"):
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        n_prompt = int(obj.get("n_prompt", 0) or 0)
        n_gen = int(obj.get("n_gen", 0) or 0)
        avg_ts = obj.get("avg_ts")
        std_ts = obj.get("stddev_ts")
        samples_ts = obj.get("samples_ts") or []

        if n_prompt > 0 and n_gen == 0:
            if avg_ts is not None:
                pp_mean = round(float(avg_ts), 3)
            if std_ts is not None:
                pp_std = round(float(std_ts), 3)
            if isinstance(samples_ts, list):
                pp_samples = [round(float(x), 3) for x in samples_ts]
        elif n_gen > 0 and n_prompt == 0:
            if avg_ts is not None:
                tg_mean = round(float(avg_ts), 3)
            if std_ts is not None:
                tg_std = round(float(std_ts), 3)
            if isinstance(samples_ts, list):
                tg_samples = [round(float(x), 3) for x in samples_ts]

    return {
        "pp_tps_mean": pp_mean,
        "pp_tps_stddev": pp_std,
        "pp_tps_samples": pp_samples,
        "tg_tps_mean": tg_mean,
        "tg_tps_stddev": tg_std,
        "tg_tps_samples": tg_samples,
    }


def _make_prompt_for_length(base_prompt: str, target_tokens: int) -> str:
    """Repeat/trim deterministic prompt text to roughly match `target_tokens`."""
    # ~1.3 tokens per English word on average; deterministic across runs.
    target_words = max(16, int(target_tokens / 1.3))
    words = base_prompt.split()
    if not words:
        words = ["benchmark"]
    repeated: list[str] = []
    while len(repeated) < target_words:
        repeated.extend(words)
    return " ".join(repeated[:target_words])


def build_llama_cli_command(
    caps: LlamaCppCapabilities,
    model: ModelSpec,
    config: TrialConfig,
    workload: WorkloadSpec,
    *,
    is_warmup: bool = False,
) -> list[str]:
    """Build a `llama-cli` command adapted to the probed binary capabilities."""
    params = config.params
    cmd: list[str] = [caps.binary, "-m", model.path_or_repo]

    # Auto-fit handling: disable `-fit` during controlled sweeps unless explicitly requested
    fit_mode = str(params.get("fit", "off")).lower()
    if caps.supports_fit:
        cmd.extend(["-fit", fit_mode])
        if fit_mode == "on":
            if params.get("fit_target_mib") is not None and caps.supports_fit_target:
                cmd.extend(["-fitt", str(params["fit_target_mib"])])
            if params.get("fit_ctx") is not None and caps.supports_fit_ctx:
                cmd.extend(["-fitc", str(params["fit_ctx"])])

    # Layer offload (`-ngl`)
    if "n_gpu_layers" in params and params["n_gpu_layers"] is not None:
        cmd.extend(["-ngl", str(params["n_gpu_layers"])])

    # Dense FFN CPU offload (`-ncffn`)
    if params.get("n_cpu_ffn") is not None and int(params["n_cpu_ffn"]) > 0:
        if not caps.supports_n_cpu_ffn:
            raise ValueError("Installed llama-cli does not support -ncffn / --n-cpu-ffn")
        cmd.extend(["-ncffn", str(int(params["n_cpu_ffn"]))])

    # MoE offloading: -cmoe, -ncmoe, --moe-cache-*, or explicit exact `-ot \.ffn_.*exps=CPU`
    if params.get("moe_cache_fit"):
        if not caps.supports_moe_cache_fit:
            raise ValueError("Installed llama-cli does not support --moe-cache-fit")
        cmd.append("--moe-cache-fit")

    override_rules: list[str] = []
    if params.get("cpu_moe"):
        if caps.supports_cpu_moe:
            cmd.append("-cmoe")
        elif caps.supports_override_tensor:
            override_rules.append(LLAMA_MOE_EXPS_REGEX)
        else:
            raise ValueError("Installed llama-cli supports neither -cmoe nor -ot")
    elif params.get("n_cpu_moe") is not None and int(params["n_cpu_moe"]) > 0:
        if not caps.supports_n_cpu_moe:
            raise ValueError("Installed llama-cli does not support -ncmoe / --n-cpu-moe")
        cmd.extend(["-ncmoe", str(int(params["n_cpu_moe"]))])

    if params.get("moe_cache_mib") is not None and int(params["moe_cache_mib"]) > 0:
        if not caps.supports_moe_cache_mib:
            raise ValueError("Installed llama-cli does not support --moe-cache-mib")
        cmd.extend(["--moe-cache-mib", str(int(params["moe_cache_mib"]))])

    if params.get("moe_cache_cpu_share") is not None and float(params["moe_cache_cpu_share"]) > 0.0:
        if not caps.supports_moe_cache_cpu_share:
            raise ValueError("Installed llama-cli does not support --moe-cache-cpu-share")
        cmd.extend(["--moe-cache-cpu-share", f"{float(params['moe_cache_cpu_share']):.2f}"])

    if params.get("use_ot_moe_regex"):
        if not caps.supports_override_tensor:
            raise ValueError("Installed llama-cli does not support -ot / --override-tensor")
        override_rules.append(LLAMA_MOE_EXPS_REGEX)

    extra_ot = params.get("override_tensor")
    if extra_ot:
        if not caps.supports_override_tensor:
            raise ValueError("Installed llama-cli does not support -ot / --override-tensor")
        if isinstance(extra_ot, str):
            override_rules.append(extra_ot)
        elif isinstance(extra_ot, list):
            override_rules.extend(str(r) for r in extra_ot)

    if override_rules:
        # llama-cli separates multiple -ot rules with `,`
        cmd.extend(["-ot", ",".join(dict.fromkeys(override_rules))])

    # KV cache quantization & KV offload toggle
    ctk = params.get("cache_type_k")
    ctv = params.get("cache_type_v")
    if ctk or ctv:
        if not caps.supports_kv_quant:
            raise ValueError("Installed llama-cli does not support -ctk/-ctv")
        if ctk:
            cmd.extend(["-ctk", str(ctk)])
        if ctv:
            cmd.extend(["-ctv", str(ctv)])

    if params.get("no_kv_offload"):
        if not caps.supports_no_kv_offload:
            raise ValueError("Installed llama-cli does not support -nkvo")
        cmd.append("-nkvo")

    # Flash Attention: master takes value (`-fa on|off|auto`), legacy is bare boolean `-fa`
    fa = params.get("flash_attn")
    if fa is not None:
        fa_str = str(fa).lower()
        if caps.supports_flash_attn_value:
            cmd.extend(["-fa", fa_str])
        elif caps.supports_flash_attn_bool:
            if fa_str in ("on", "true", "1"):
                cmd.append("-fa")
        elif fa_str == "on":
            raise ValueError("Installed llama-cli does not support -fa / --flash-attn")

    # Load mode: master `-lm MODE` vs legacy `--no-mmap` / `--mlock`
    load_mode = params.get("load_mode")
    if load_mode is not None:
        lm = str(load_mode).lower()
        if caps.supports_load_mode:
            cmd.extend(["-lm", lm])
        else:
            if lm == "none":
                if caps.supports_no_mmap:
                    cmd.append("--no-mmap")
                else:
                    raise ValueError("Installed llama-cli supports neither -lm none nor --no-mmap")
            elif lm == "mlock":
                if caps.supports_mlock:
                    if caps.supports_no_mmap:
                        cmd.append("--no-mmap")
                    cmd.append("--mlock")
                else:
                    raise ValueError("Installed llama-cli supports neither -lm mlock nor --mlock")
            elif lm == "mmap+mlock":
                if caps.supports_mlock:
                    cmd.append("--mlock")
                else:
                    raise ValueError("Installed llama-cli supports neither -lm mmap+mlock nor --mlock")
            elif lm == "dio":
                raise ValueError("Installed llama-cli does not support -lm dio")
            # "auto" and "mmap" are the legacy defaults (no flag needed)

    # Lazy tensor loading
    if params.get("lazy_mode") is not None:
        if not caps.supports_lazy_mode:
            raise ValueError("Installed llama-cli does not support -lzm / --lazy-mode")
        cmd.extend(["-lzm", str(params["lazy_mode"])])

    # Context, batch, ubatch, threads, multi-GPU split
    if config.ctx_size > 0:
        cmd.extend(["-c", str(config.ctx_size)])
    if params.get("batch_size") is not None:
        cmd.extend(["-b", str(int(params["batch_size"]))])
    if params.get("ubatch_size") is not None:
        cmd.extend(["-ub", str(int(params["ubatch_size"]))])
    if params.get("threads") is not None:
        cmd.extend(["-t", str(int(params["threads"]))])
    if params.get("threads_batch") is not None:
        cmd.extend(["-tb", str(int(params["threads_batch"]))])
    if params.get("split_mode") is not None:
        cmd.extend(["-sm", str(params["split_mode"])])
    if params.get("device") is not None:
        cmd.extend(["-dev", str(params["device"])])

    # Deterministic benchmark execution flags
    n_gen = 8 if is_warmup else config.n_gen
    cmd.extend(["-n", str(n_gen)])
    cmd.extend(["--temp", f"{workload.temperature:.2f}", "--top-k", "1", "-s", str(workload.seed)])

    # Prefer raw prompt completion (-no-cnv on llama-completion / legacy llama-cli) for
    # deterministic prefill parity with PyTorch/HF; fall back to -st when chat mode is used.
    use_chat_mode = bool(params.get("chat_mode", False))
    use_no_cnv = caps.supports_no_conversation and not use_chat_mode

    # Finding 4: prevent Qwen3 hybrid thinking mode from skewing TTFT across backends
    reasoning = params.get("reasoning")
    if reasoning is None and model.model_family == "qwen3":
        reasoning = "off"
    if reasoning is not None and caps.supports_reasoning:
        cmd.extend(["--reasoning", str(reasoning)])

    if caps.supports_ignore_eos:
        cmd.append("--ignore-eos")
    if caps.supports_perf:
        cmd.append("--perf")
    if caps.supports_simple_io:
        cmd.append("--simple-io")
    if caps.supports_no_display_prompt:
        cmd.append("--no-display-prompt")
    if use_no_cnv:
        cmd.append("-no-cnv")
    elif caps.supports_single_turn:
        cmd.append("-st")

    prompt_tokens = min(64, config.n_prompt) if is_warmup else config.n_prompt
    prompt_str = _make_prompt_for_length(workload.prompt_text, prompt_tokens)
    cmd.extend(["-p", prompt_str])
    return cmd


def build_llama_bench_command(
    binary: str,
    model: ModelSpec,
    config: TrialConfig,
    workload: WorkloadSpec,
) -> list[str]:
    """Build a `llama-bench -o jsonl` command respecting llama-bench syntax differences."""
    params = config.params
    cmd: list[str] = [
        binary,
        "-m",
        model.path_or_repo,
        "-o",
        "jsonl",
        "-p",
        str(config.n_prompt),
        "-n",
        str(config.n_gen),
        "-d",
        str(config.n_depth),
        "-r",
        str(workload.repetitions),
    ]
    if workload.warmup_runs == 0:
        cmd.append("--no-warmup")
    if params.get("n_gpu_layers") is not None:
        ngl = params["n_gpu_layers"]
        # llama-bench expects integer (-1 for all) rather than "all"
        ngl_val = "-1" if str(ngl).lower() in ("all", "auto") else str(ngl)
        cmd.extend(["-ngl", ngl_val])
    if params.get("n_cpu_moe") is not None and int(params["n_cpu_moe"]) > 0:
        cmd.extend(["-ncmoe", str(int(params["n_cpu_moe"]))])
    if params.get("cpu_moe") or params.get("use_ot_moe_regex"):
        # llama-bench has no -cmoe flag; use exact regex and `;` separator
        cmd.extend(["-ot", LLAMA_MOE_EXPS_REGEX])
    elif params.get("override_tensor"):
        raw = params["override_tensor"]
        rules = [raw] if isinstance(raw, str) else [str(x) for x in raw]
        cmd.extend(["-ot", ";".join(rules)])
    if params.get("cache_type_k"):
        cmd.extend(["-ctk", str(params["cache_type_k"])])
    if params.get("cache_type_v"):
        cmd.extend(["-ctv", str(params["cache_type_v"])])
    if params.get("no_kv_offload"):
        cmd.extend(["-nkvo", "1"])
    if params.get("flash_attn") is not None:
        cmd.extend(["-fa", str(params["flash_attn"]).lower()])
    if params.get("load_mode"):
        cmd.extend(["-lm", str(params["load_mode"]).lower()])
    if params.get("batch_size") is not None:
        cmd.extend(["-b", str(int(params["batch_size"]))])
    if params.get("ubatch_size") is not None:
        cmd.extend(["-ub", str(int(params["ubatch_size"]))])
    if params.get("threads") is not None:
        cmd.extend(["-t", str(int(params["threads"]))])
    if params.get("device") is not None:
        # llama-bench uses `/` separator for devices
        dev_str = str(params["device"]).replace(",", "/")
        cmd.extend(["-dev", dev_str])
    return cmd


SubprocessRunner = Callable[..., SubprocessRunResult]


class LlamaCppBackend(BackendAdapter):
    """Offload adapter driving `llama-completion` / `llama-cli` (with live VRAM/RSS monitoring)."""

    name = "llama.cpp"

    def __init__(
        self,
        binary: str = "auto",
        capabilities: LlamaCppCapabilities | None = None,
        runner: SubprocessRunner = run_isolated_subprocess,
        which_fn: Callable[[str], str | None] = shutil.which,
    ) -> None:
        self._requested_binary = binary
        self._which_fn = which_fn
        self.binary = (
            capabilities.binary
            if capabilities is not None and binary == "auto"
            else resolve_llamacpp_binary(binary, which_fn=which_fn)
        )
        self._capabilities = capabilities
        self._runner = runner

    @property
    def capabilities(self) -> LlamaCppCapabilities:
        if self._capabilities is None:
            self._capabilities = probe_llamacpp_capabilities(self.binary)
        return self._capabilities

    def is_available(self) -> tuple[bool, str]:
        if self._capabilities is not None:
            return True, f"{self._capabilities.binary} ({self._capabilities.version})"
        resolved = self._which_fn(self.binary)
        if not resolved:
            if self._requested_binary in ("", "auto"):
                return False, "Neither 'llama-completion' nor 'llama-cli' was found in PATH"
            return False, f"{self.binary!r} not found in PATH"
        caps = self.capabilities
        return True, f"{caps.binary} ({caps.version})"

    def get_backend_info(self) -> dict[str, Any]:
        caps = self.capabilities
        tool_name = Path(caps.binary).name or "llama-cli"
        return {
            "name": self.name,
            "tool": tool_name,
            "version": caps.version,
            "extra_libs": {
                "supports_load_mode": caps.supports_load_mode,
                "supports_cpu_moe": caps.supports_cpu_moe,
                "supports_n_cpu_moe": caps.supports_n_cpu_moe,
                "supports_moe_cache_mib": caps.supports_moe_cache_mib,
                "supports_moe_cache_fit": caps.supports_moe_cache_fit,
                "supports_n_cpu_ffn": caps.supports_n_cpu_ffn,
                "supports_reasoning": caps.supports_reasoning,
                "supports_no_conversation": caps.supports_no_conversation,
            },
        }

    def validate_config(
        self,
        model: ModelSpec,
        config: TrialConfig,
        hardware: HardwareProfile,
    ) -> tuple[bool, str | None]:
        if not is_gguf_model(model.path_or_repo) and not is_gguf_model(model.filename):
            return (
                False,
                f"llama.cpp backend requires a .gguf model file (got {model.path_or_repo!r})",
            )
        params = config.params
        ctk = params.get("cache_type_k")
        ctv = params.get("cache_type_v")
        if ctk and str(ctk).lower() not in VALID_KV_TYPES:
            return False, f"Invalid cache_type_k: {ctk!r}"
        if ctv and str(ctv).lower() not in VALID_KV_TYPES:
            return False, f"Invalid cache_type_v: {ctv!r}"
        lm = params.get("load_mode")
        if lm and str(lm).lower() not in VALID_LOAD_MODES:
            return False, f"Invalid load_mode: {lm!r}"
        try:
            build_llama_cli_command(self.capabilities, model, config, WorkloadSpec())
        except ValueError as exc:
            return False, str(exc)
        return True, None

    def build_command(
        self,
        model: ModelSpec,
        config: TrialConfig,
        workload: WorkloadSpec,
    ) -> list[str]:
        return build_llama_cli_command(self.capabilities, model, config, workload)

    def run_trial(
        self,
        model: ModelSpec,
        config: TrialConfig,
        workload: WorkloadSpec,
        hardware: HardwareProfile,
    ) -> TrialOutcome:
        valid, reason = self.validate_config(model, config, hardware)
        if not valid:
            return TrialOutcome(
                config=config,
                command_str="",
                backend_info=self.get_backend_info(),
                metrics=TrialMetrics(
                    status="unsupported_flag",
                    exit_code=None,
                    error_message=reason,
                ),
            )

        cmd = self.build_command(model, config, workload)
        cmd_str = shlex.join(cmd)
        monitor_gpu = bool(hardware.gpus and not hardware.is_unified_memory)

        # Optional warmup run
        for _ in range(max(0, workload.warmup_runs)):
            warm_cmd = build_llama_cli_command(
                self.capabilities, model, config, workload, is_warmup=True
            )
            warm_res = self._runner(
                warm_cmd,
                timeout_s=workload.timeout_s,
                monitor_gpu=monitor_gpu,
            )
            if warm_res.timed_out or warm_res.exit_code != 0:
                status, err_msg = classify_failure(
                    warm_res.exit_code, warm_res.stdout, warm_res.stderr, warm_res.timed_out
                )
                return TrialOutcome(
                    config=config,
                    command_str=cmd_str,
                    backend_info=self.get_backend_info(),
                    metrics=TrialMetrics(
                        status=status,
                        exit_code=warm_res.exit_code,
                        error_message=f"warmup failed: {err_msg}",
                        peak_vram_mb=warm_res.monitor.peak_vram_mb,
                        peak_vram_process_mb=warm_res.monitor.peak_vram_process_mb,
                        peak_rss_mb=warm_res.monitor.peak_rss_mb,
                        swap_used_delta_mb=warm_res.monitor.swap_used_delta_mb,
                        disk_read_mb=warm_res.monitor.disk_read_mb,
                    ),
                )

        # Timed repetitions
        pp_samples: list[float] = []
        tg_samples: list[float] = []
        ttft_samples: list[float] = []
        load_times: list[float] = []
        peak_vram: float | None = None
        peak_vram_proc: float | None = None
        peak_rss: float | None = None
        swap_delta: float | None = None
        disk_read: float | None = None

        reps = max(1, workload.repetitions)
        any_ttft_estimated = False
        metal_working_set_mb: float | None = None
        for rep_idx in range(reps):
            res = self._runner(
                cmd,
                timeout_s=workload.timeout_s,
                monitor_gpu=monitor_gpu,
            )
            peak_vram = _max_opt(peak_vram, res.monitor.peak_vram_mb)
            peak_vram_proc = _max_opt(peak_vram_proc, res.monitor.peak_vram_process_mb)
            peak_rss = _max_opt(peak_rss, res.monitor.peak_rss_mb)
            swap_delta = _max_opt(swap_delta, res.monitor.swap_used_delta_mb)
            disk_read = _max_opt(disk_read, res.monitor.disk_read_mb)

            if res.timed_out or res.exit_code != 0:
                status, err_msg = classify_failure(
                    res.exit_code, res.stdout, res.stderr, res.timed_out
                )
                return TrialOutcome(
                    config=config,
                    command_str=cmd_str,
                    backend_info=self.get_backend_info(),
                    metrics=TrialMetrics(
                        status=status,
                        exit_code=res.exit_code,
                        error_message=f"rep {rep_idx + 1}/{reps} failed: {err_msg}",
                        peak_vram_mb=peak_vram,
                        peak_vram_process_mb=peak_vram_proc,
                        peak_rss_mb=peak_rss,
                        swap_used_delta_mb=swap_delta,
                        disk_read_mb=disk_read,
                    ),
                )

            combined_out = f"{res.stdout}\n{res.stderr}"
            if metal_working_set_mb is None:
                metal_working_set_mb = parse_llama_metal_working_set_mb(combined_out)
            parsed = parse_llama_cli_perf(
                combined_out,
                n_prompt_hint=config.n_prompt,
            )
            if parsed.load_time_s is not None:
                load_times.append(parsed.load_time_s)
            if parsed.pp_tps is not None:
                pp_samples.append(parsed.pp_tps)
            if parsed.tg_tps is not None:
                tg_samples.append(parsed.tg_tps)
            if parsed.ttft_ms is not None:
                ttft_samples.append(parsed.ttft_ms)
            if parsed.ttft_estimated:
                any_ttft_estimated = True

        pp_mean, pp_std = summarize_samples(pp_samples)
        tg_mean, tg_std = summarize_samples(tg_samples)
        ttft_mean, _ = summarize_samples(ttft_samples)
        load_mean, _ = summarize_samples(load_times)

        if tg_mean is None and pp_mean is None:
            return TrialOutcome(
                config=config,
                command_str=cmd_str,
                backend_info=self.get_backend_info(),
                metrics=TrialMetrics(
                    status="error",
                    exit_code=0,
                    error_message="llama.cpp exited 0 but no performance timing lines were found in output",
                    peak_vram_mb=peak_vram,
                    peak_vram_process_mb=peak_vram_proc,
                    peak_rss_mb=peak_rss,
                    swap_used_delta_mb=swap_delta,
                    disk_read_mb=disk_read,
                ),
            )

        note_parts: list[str] = []
        if metal_working_set_mb is not None:
            note_parts.append(f"metal_recommended_max_working_set_mb={metal_working_set_mb:.2f}")
        if any_ttft_estimated:
            note_parts.append(
                "ttft_ms derived from summary rates (n_prompt/pp_tps*1000 + 1000/tg_tps) "
                "because llama_perf_context_print was absent"
            )
        notes = "; ".join(note_parts)

        return TrialOutcome(
            config=config,
            command_str=cmd_str,
            backend_info=self.get_backend_info(),
            metrics=TrialMetrics(
                status="ok",
                exit_code=0,
                error_message=None,
                load_time_s=load_mean,
                pp_tps_mean=pp_mean,
                pp_tps_stddev=pp_std,
                pp_tps_samples=pp_samples,
                tg_tps_mean=tg_mean,
                tg_tps_stddev=tg_std,
                tg_tps_samples=tg_samples,
                ttft_ms_mean=ttft_mean,
                ttft_ms_samples=ttft_samples,
                peak_vram_mb=peak_vram,
                peak_vram_process_mb=peak_vram_proc,
                peak_rss_mb=peak_rss,
                swap_used_delta_mb=swap_delta,
                disk_read_mb=disk_read,
            ),
            notes=notes,
        )


def _max_opt(a: float | None, b: float | None) -> float | None:
    if a is None:
        return b
    if b is None:
        return a
    return max(a, b)
