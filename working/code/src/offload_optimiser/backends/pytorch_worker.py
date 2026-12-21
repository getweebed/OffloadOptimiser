"""Isolated subprocess worker executing a single PyTorch / HuggingFace offload trial.

Heavy ML libraries (`torch`, `transformers`, `accelerate`, `bitsandbytes`, `airllm`)
are imported lazily inside `execute_payload()` so importing OffloadOptimiser never
requires CUDA or ML packages.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

from offload_optimiser.backends.pytorch_hf import RESULT_MARKER


def _resolve_torch_dtype(torch_mod: Any, name: str) -> Any:
    mapping = {
        "bfloat16": torch_mod.bfloat16,
        "bf16": torch_mod.bfloat16,
        "float16": torch_mod.float16,
        "fp16": torch_mod.float16,
        "float32": torch_mod.float32,
        "fp32": torch_mod.float32,
    }
    return mapping.get(name.lower(), torch_mod.bfloat16)


def _normalize_max_memory(raw: dict[str, str] | None) -> dict[int | str, str] | None:
    if not raw:
        return None
    out: dict[int | str, str] = {}
    for k, v in raw.items():
        if str(k).isdigit():
            out[int(k)] = str(v)
        else:
            out[str(k)] = str(v)
    return out


def _sync_device(torch_mod: Any) -> None:
    if torch_mod.cuda.is_available():
        torch_mod.cuda.synchronize()
    elif hasattr(torch_mod, "mps") and torch_mod.mps.is_available():
        torch_mod.mps.synchronize()


def _build_prompt_ids(tokenizer: Any, prompt_text: str, target_tokens: int) -> Any:
    """Create a deterministic input_ids tensor of length ~`target_tokens`."""
    tokens = tokenizer.encode(prompt_text, add_special_tokens=True)
    if not tokens:
        tokens = [1]
    body = tokens[1:] if len(tokens) > 1 else tokens
    while len(tokens) < target_tokens:
        tokens.extend(body)
    return tokens[:target_tokens]


def execute_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Load model with requested offload strategy, measure prefill/TTFT/decode, and return JSON dict."""
    try:
        import torch  # type: ignore[import-not-found]
        import transformers  # type: ignore[import-not-found]
    except ImportError as exc:
        return {
            "status": "unsupported_flag",
            "error_message": f"Missing required ML dependency: {exc}",
        }

    mode = str(payload["mode"])
    model_id = str(payload["model_path_or_repo"])
    dtype = _resolve_torch_dtype(torch, str(payload.get("dtype", "bfloat16")))
    compute_dtype = _resolve_torch_dtype(
        torch, str(payload.get("bnb_4bit_compute_dtype", "bfloat16"))
    )
    max_memory = _normalize_max_memory(payload.get("max_memory"))
    offload_folder = payload.get("offload_folder")
    if offload_folder:
        Path(offload_folder).mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_load_start = time.perf_counter()
    notes: list[str] = []

    try:
        if mode == "airllm":
            if sys.platform == "darwin":
                return {
                    "status": "unsupported_flag",
                    "error_message": "AirLLM adapter is disabled on macOS (only Llama/Mistral supported on macOS, not Qwen3).",
                }
            try:
                from airllm import AutoModel as AirAutoModel  # type: ignore[import-not-found]
            except ImportError as exc:
                return {
                    "status": "unsupported_flag",
                    "error_message": f"Missing optional dependency 'airllm': {exc}",
                }
            air_kwargs: dict[str, Any] = {
                "compression": payload.get("airllm_compression"),
                "prefetching": bool(payload.get("airllm_prefetching", True)),
                "delete_original": bool(payload.get("airllm_delete_original", False)),
            }
            if payload.get("airllm_shards_dir"):
                air_kwargs["layer_shards_saving_path"] = payload["airllm_shards_dir"]
            model = AirAutoModel.from_pretrained(model_id, **air_kwargs)
            tokenizer = model.tokenizer
            notes.append(f"AirLLM compression={air_kwargs['compression']}")
        else:
            tokenizer = transformers.AutoTokenizer.from_pretrained(model_id)
            load_kwargs: dict[str, Any] = {
                "device_map": payload.get("device_map", "auto"),
                "offload_state_dict": bool(payload.get("offload_state_dict", True)),
                "offload_buffers": bool(payload.get("offload_buffers", True)),
            }
            if max_memory is not None:
                load_kwargs["max_memory"] = max_memory
            if offload_folder:
                load_kwargs["offload_folder"] = offload_folder

            if mode == "bnb_4bit":
                load_kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type=str(payload.get("bnb_4bit_quant_type", "nf4")),
                    bnb_4bit_use_double_quant=bool(payload.get("bnb_4bit_use_double_quant", True)),
                    bnb_4bit_compute_dtype=compute_dtype,
                )
            elif mode in ("bnb_8bit", "bnb_8bit_cpu_offload"):
                fp32_offload = bool(payload.get("llm_int8_enable_fp32_cpu_offload", False))
                load_kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
                    load_in_8bit=True,
                    llm_int8_enable_fp32_cpu_offload=fp32_offload,
                )
                if fp32_offload:
                    notes.append("bitsandbytes 8-bit CPU-offloaded weights stored in FP32")
            else:
                load_kwargs["torch_dtype"] = dtype

            model = transformers.AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    except torch.OutOfMemoryError as exc:
        return {"status": "oom_vram", "error_message": str(exc)}
    except MemoryError as exc:
        return {"status": "oom_ram", "error_message": str(exc)}
    except Exception as exc:
        msg = str(exc)
        low = msg.lower()
        if "out of memory" in low and ("cuda" in low or "cublas" in low or "mps" in low):
            return {"status": "oom_vram", "error_message": msg}
        if "out of memory" in low or "cannot allocate" in low:
            return {"status": "oom_ram", "error_message": msg}
        return {"status": "error", "error_message": msg}

    _sync_device(torch)
    load_time_s = round(time.perf_counter() - t_load_start, 3)

    n_prompt = int(payload.get("n_prompt", 512))
    n_gen = int(payload.get("n_gen", 128))
    warmup_runs = max(0, int(payload.get("warmup_runs", 1)))
    repetitions = max(1, int(payload.get("repetitions", 3)))

    token_ids = _build_prompt_ids(tokenizer, str(payload.get("prompt_text", "Hello")), n_prompt)
    exec_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=exec_device)
    attention_mask = torch.ones_like(input_ids)

    gen_kwargs: dict[str, Any] = {
        "do_sample": False,
        "use_cache": True,
        "pad_token_id": tokenizer.eos_token_id,
    }
    kv_cfg = payload.get("kv_cache") or {}
    if kv_cfg.get("cache_implementation"):
        gen_kwargs["cache_implementation"] = kv_cfg["cache_implementation"]
    if kv_cfg.get("cache_config"):
        gen_kwargs["cache_config"] = kv_cfg["cache_config"]

    pp_samples: list[float] = []
    tg_samples: list[float] = []
    ttft_samples: list[float] = []

    try:
        with torch.inference_mode():
            for _ in range(warmup_runs):
                _ = model.generate(
                    input_ids=input_ids[:, : min(64, n_prompt)],
                    attention_mask=attention_mask[:, : min(64, n_prompt)],
                    max_new_tokens=4,
                    min_new_tokens=4,
                    **gen_kwargs,
                )
                _sync_device(torch)

            for _ in range(repetitions):
                # Measure TTFT & prefill using max_new_tokens=1
                _sync_device(torch)
                t0 = time.perf_counter()
                _ = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=1,
                    min_new_tokens=1,
                    **gen_kwargs,
                )
                _sync_device(torch)
                ttft_s = max(1e-6, time.perf_counter() - t0)
                ttft_samples.append(round(ttft_s * 1000.0, 2))
                pp_samples.append(round(n_prompt / ttft_s, 3))

                # Measure full generation to derive pure decode throughput
                _sync_device(torch)
                t1 = time.perf_counter()
                out_ids = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=n_gen,
                    min_new_tokens=n_gen,
                    **gen_kwargs,
                )
                _sync_device(torch)
                total_s = max(1e-6, time.perf_counter() - t1)
                generated = int(out_ids.shape[-1] - input_ids.shape[-1])
                decode_s = max(1e-6, total_s - ttft_s) if total_s > ttft_s else total_s
                decode_tokens = max(1, generated - 1) if total_s > ttft_s and generated > 1 else max(1, generated)
                tg_samples.append(round(decode_tokens / decode_s, 3))
    except torch.OutOfMemoryError as exc:
        return {"status": "oom_vram", "error_message": str(exc)}
    except MemoryError as exc:
        return {"status": "oom_ram", "error_message": str(exc)}
    except Exception as exc:
        return {"status": "error", "error_message": str(exc)}

    torch_reserved_mb: float | None = None
    if torch.cuda.is_available():
        torch_reserved_mb = round(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0), 2)

    return {
        "status": "ok",
        "load_time_s": load_time_s,
        "pp_tps_samples": pp_samples,
        "tg_tps_samples": tg_samples,
        "ttft_ms_samples": ttft_samples,
        "torch_max_memory_reserved_mb": torch_reserved_mb,
        "notes": "; ".join(notes),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated PyTorch/HF offload trial worker")
    parser.add_argument("--config", required=True, help="Path to JSON trial payload")
    args = parser.parse_args(argv)

    payload = json.loads(Path(args.config).read_text(encoding="utf-8"))
    result = execute_payload(payload)
    print(f"{RESULT_MARKER}{json.dumps(result)}", flush=True)
    return 0 if result.get("status") == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
