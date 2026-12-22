"""Zero-dependency GGUF binary header & HuggingFace config.json model prober."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import struct
from typing import Any, BinaryIO

from offload_optimiser.schema import ModelSpec

GGUF_MAGIC = b"GGUF"

# GGUF metadata value type IDs (ggml/gguf spec)
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_SCALAR_STRUCTS: dict[int, tuple[str, int]] = {
    GGUF_TYPE_UINT8: ("<B", 1),
    GGUF_TYPE_INT8: ("<b", 1),
    GGUF_TYPE_UINT16: ("<H", 2),
    GGUF_TYPE_INT16: ("<h", 2),
    GGUF_TYPE_UINT32: ("<I", 4),
    GGUF_TYPE_INT32: ("<i", 4),
    GGUF_TYPE_FLOAT32: ("<f", 4),
    GGUF_TYPE_BOOL: ("<?", 1),
    GGUF_TYPE_UINT64: ("<Q", 8),
    GGUF_TYPE_INT64: ("<q", 8),
    GGUF_TYPE_FLOAT64: ("<d", 8),
}

_GGUF_FILE_TYPES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    19: "IQ2_XXS",
    20: "IQ2_XS",
    21: "Q2_K_S",
    22: "IQ3_XS",
    23: "IQ3_XXS",
    24: "IQ1_S",
    25: "IQ4_NL",
    26: "IQ3_S",
    27: "IQ3_M",
    28: "IQ2_S",
    29: "IQ2_M",
    30: "IQ4_XS",
    31: "IQ1_M",
    32: "BF16",
}


def _read_exact(fh: BinaryIO, n: int) -> bytes:
    data = fh.read(n)
    if len(data) != n:
        raise ValueError(f"Unexpected EOF while reading GGUF header (wanted {n} bytes, got {len(data)})")
    return data


def _read_gguf_string(fh: BinaryIO, max_len: int = 16 * 1024 * 1024) -> str:
    (length,) = struct.unpack("<Q", _read_exact(fh, 8))
    if length > max_len:
        raise ValueError(f"GGUF string length {length} exceeds safety limit {max_len}")
    return _read_exact(fh, length).decode("utf-8", errors="replace")


def _skip_gguf_value(fh: BinaryIO, val_type: int) -> None:
    if val_type in _SCALAR_STRUCTS:
        _, size = _SCALAR_STRUCTS[val_type]
        fh.seek(size, 1)
        return
    if val_type == GGUF_TYPE_STRING:
        (length,) = struct.unpack("<Q", _read_exact(fh, 8))
        fh.seek(length, 1)
        return
    if val_type == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(fh, 12))
        if elem_type in _SCALAR_STRUCTS:
            _, size = _SCALAR_STRUCTS[elem_type]
            fh.seek(size * count, 1)
        else:
            for _ in range(count):
                _skip_gguf_value(fh, elem_type)
        return
    raise ValueError(f"Unsupported GGUF metadata type id: {val_type}")


def _read_gguf_value(fh: BinaryIO, val_type: int, keep_arrays: bool = False) -> Any:
    if val_type in _SCALAR_STRUCTS:
        fmt, size = _SCALAR_STRUCTS[val_type]
        return struct.unpack(fmt, _read_exact(fh, size))[0]
    if val_type == GGUF_TYPE_STRING:
        return _read_gguf_string(fh)
    if val_type == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(fh, 12))
        if not keep_arrays or count > 256:
            if elem_type in _SCALAR_STRUCTS:
                _, size = _SCALAR_STRUCTS[elem_type]
                fh.seek(size * count, 1)
            else:
                for _ in range(count):
                    _skip_gguf_value(fh, elem_type)
            return f"<array[{count}]>"
        return [_read_gguf_value(fh, elem_type, keep_arrays=False) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF metadata type id: {val_type}")


def read_gguf_metadata(path: str | Path) -> dict[str, Any]:
    """Read GGUF v2/v3 header key-value metadata without loading tensor weights."""
    file_path = Path(path)
    meta: dict[str, Any] = {}
    with file_path.open("rb") as fh:
        magic = _read_exact(fh, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{file_path} is not a GGUF file (magic={magic!r})")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(fh, 20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} (expected 2 or 3)")
        meta["_gguf_version"] = version
        meta["_tensor_count"] = tensor_count
        meta["_kv_count"] = kv_count

        # Skip huge tokenizer arrays quickly while keeping architectural metadata
        interesting_prefixes = (
            "general.",
            ".block_count",
            ".expert_count",
            ".expert_used_count",
            ".embedding_length",
            ".attention.",
            ".context_length",
        )
        for _ in range(kv_count):
            key = _read_gguf_string(fh)
            (val_type,) = struct.unpack("<I", _read_exact(fh, 4))
            keep = key.startswith("general.") or any(p in key for p in interesting_prefixes)
            if keep:
                meta[key] = _read_gguf_value(fh, val_type, keep_arrays=False)
            else:
                _skip_gguf_value(fh, val_type)
    return meta


def compute_sha256(path: str | Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _infer_quant_from_name(name: str) -> str:
    match = re.search(
        r"(IQ\d_[A-Z0-9]+|Q\d_K_[SML]|Q\d_K|Q\d_\d|BF16|F16|F32|FP8)",
        name.upper(),
    )
    return match.group(1) if match else "unknown"


def _infer_family_from_name(text: str) -> str:
    low = text.lower()
    for fam in ("qwen3", "qwen2", "qwen", "llama", "mistral", "olmoe", "deepseek", "smollm", "gemma", "phi"):
        if fam in low:
            return fam
    return "unknown"


def probe_gguf_model(
    path: str | Path,
    repo_id: str = "",
    compute_hash: bool = False,
) -> ModelSpec:
    """Inspect a local GGUF model file and build a ModelSpec."""
    file_path = Path(path)
    meta = read_gguf_metadata(file_path)
    arch_prefix = str(meta.get("general.architecture", "unknown"))

    n_layers = int(meta.get(f"{arch_prefix}.block_count", 32) or 32)
    n_experts = int(meta.get(f"{arch_prefix}.expert_count", 0) or 0)
    n_experts_used = int(meta.get(f"{arch_prefix}.expert_used_count", 0) or 0)

    n_heads = int(meta.get(f"{arch_prefix}.attention.head_count", 32) or 32)
    kv_raw = meta.get(f"{arch_prefix}.attention.head_count_kv", n_heads)
    if isinstance(kv_raw, int) and kv_raw > 0:
        n_kv_heads = kv_raw
    else:
        n_kv_heads = n_heads

    embd = int(meta.get(f"{arch_prefix}.embedding_length", 4096) or 4096)
    head_dim = int(meta.get(f"{arch_prefix}.attention.key_length", 0) or 0)
    if head_dim <= 0:
        head_dim = max(64, embd // max(1, n_heads))

    ft_id = meta.get("general.file_type")
    quant = _GGUF_FILE_TYPES.get(int(ft_id), "") if isinstance(ft_id, int) else ""
    if not quant:
        quant = _infer_quant_from_name(file_path.name)

    is_moe = n_experts > 0 or "moe" in arch_prefix.lower()
    general_name = str(meta.get("general.name", ""))
    family = _infer_family_from_name(f"{arch_prefix} {general_name} {file_path.name} {repo_id}")

    file_size = file_path.stat().st_size if file_path.exists() else 0
    sha256 = compute_sha256(file_path) if compute_hash and file_path.exists() else None

    return ModelSpec(
        path_or_repo=str(file_path),
        repo_id=repo_id or file_path.stem,
        filename=file_path.name,
        architecture="moe" if is_moe else "dense",
        model_family=family,
        n_layers=n_layers,
        n_experts=n_experts,
        n_experts_used=n_experts_used,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        quant=quant,
        file_size_bytes=file_size,
        sha256=sha256,
    )


def probe_hf_config(path: str | Path, repo_id: str = "") -> ModelSpec:
    """Inspect a local HuggingFace model directory or `config.json` file."""
    target = Path(path)
    config_file = target / "config.json" if target.is_dir() else target
    data = json.loads(config_file.read_text(encoding="utf-8"))

    model_type = str(data.get("model_type", "unknown"))
    archs = data.get("architectures", [])
    arch_str = " ".join(str(a) for a in archs) if isinstance(archs, list) else str(archs)

    n_layers = int(data.get("num_hidden_layers", data.get("n_layer", 32)) or 32)
    n_heads = int(data.get("num_attention_heads", data.get("n_head", 32)) or 32)
    n_kv_heads = int(data.get("num_key_value_heads", n_heads) or n_heads)
    hidden = int(data.get("hidden_size", 4096) or 4096)
    head_dim = int(data.get("head_dim", hidden // max(1, n_heads)) or 128)

    n_experts = int(
        data.get("num_experts", data.get("num_local_experts", data.get("n_routed_experts", 0))) or 0
    )
    n_experts_used = int(
        data.get("num_experts_per_tok", data.get("top_k", 0)) or 0
    )
    is_moe = n_experts > 0 or "moe" in model_type.lower() or "moe" in arch_str.lower()

    model_dir = config_file.parent
    weight_bytes = 0
    if model_dir.is_dir():
        for ext in ("*.safetensors", "*.bin"):
            for wf in model_dir.glob(ext):
                weight_bytes += wf.stat().st_size

    dtype = str(data.get("torch_dtype", data.get("dtype", "bf16"))).upper()
    family = _infer_family_from_name(f"{model_type} {arch_str} {model_dir.name} {repo_id}")

    return ModelSpec(
        path_or_repo=str(target),
        repo_id=repo_id or model_dir.name,
        filename=config_file.name,
        architecture="moe" if is_moe else "dense",
        model_family=family,
        n_layers=n_layers,
        n_experts=n_experts,
        n_experts_used=n_experts_used,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        quant=dtype,
        file_size_bytes=weight_bytes,
    )


_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


def is_gguf_model(path_or_repo: str) -> bool:
    """Return True if the model reference targets a GGUF file."""
    return path_or_repo.strip().lower().endswith(".gguf")


def is_hf_repo_id(path_or_repo: str) -> bool:
    """Return True if `path_or_repo` looks like a remote HuggingFace `org/repo` identifier."""
    s = path_or_repo.strip()
    if not s or is_gguf_model(s):
        return False
    if s.startswith(("/", "./", "../", "~")):
        return False
    return bool(_HF_REPO_ID_RE.match(s))


def detect_model_format(path_or_repo: str) -> str:
    """Classify a model reference as `'gguf'` or `'hf'`."""
    if is_gguf_model(path_or_repo):
        return "gguf"
    return "hf"


def probe_model(
    path_or_repo: str,
    *,
    repo_id: str = "",
    architecture: str | None = None,
    n_layers: int | None = None,
    n_experts: int | None = None,
    file_size_gb: float | None = None,
    quant: str | None = None,
    compute_hash: bool = False,
    require_exists: bool = False,
) -> ModelSpec:
    """Auto-probe a GGUF file, local HF directory/config.json, or fallback metadata from repo ID.

    When `require_exists=True`, nonexistent local filesystem paths (including `.gguf` files
    or directories without `config.json`) raise `FileNotFoundError` rather than silently
    falling back to synthetic defaults; valid remote `org/repo` HF IDs are still permitted.
    """
    p = Path(path_or_repo)
    if p.is_file() and p.suffix.lower() == ".gguf":
        spec = probe_gguf_model(p, repo_id=repo_id, compute_hash=compute_hash)
    elif (p.is_dir() and (p / "config.json").exists()) or (p.is_file() and p.name == "config.json"):
        spec = probe_hf_config(p, repo_id=repo_id)
    else:
        if require_exists:
            if p.is_dir():
                raise FileNotFoundError(
                    f"Directory {path_or_repo!r} does not contain config.json (not a valid HuggingFace model directory)."
                )
            if p.is_file():
                raise ValueError(
                    f"Unsupported local model file format: {path_or_repo!r} (expected a .gguf file or HF config.json/directory)."
                )
            if not is_hf_repo_id(path_or_repo):
                raise FileNotFoundError(
                    f"Model path does not exist: {path_or_repo!r}. "
                    "Provide an existing .gguf file, a local HuggingFace directory, a valid org/repo ID, or pass --dry-run."
                )

        name = p.name if p.name else path_or_repo
        low = f"{path_or_repo} {repo_id}".lower()
        inferred_moe = any(tok in low for tok in ("moe", "a3b", "a22b", "mixtral", "deepseek-v2", "deepseek-v3"))
        spec = ModelSpec(
            path_or_repo=path_or_repo,
            repo_id=repo_id or path_or_repo,
            filename=name,
            architecture="moe" if inferred_moe else "dense",
            model_family=_infer_family_from_name(f"{path_or_repo} {repo_id}"),
            n_layers=n_layers or 32,
            n_experts=n_experts or (128 if inferred_moe else 0),
            quant=quant or _infer_quant_from_name(name),
            file_size_bytes=int(file_size_gb * (1024**3)) if file_size_gb else 0,
        )

    if architecture:
        spec.architecture = architecture
    if n_layers is not None:
        spec.n_layers = n_layers
    if n_experts is not None:
        spec.n_experts = n_experts
        if n_experts > 0:
            spec.architecture = "moe"
    if file_size_gb is not None:
        spec.file_size_bytes = int(file_size_gb * (1024**3))
    if quant:
        spec.quant = quant
    return spec
