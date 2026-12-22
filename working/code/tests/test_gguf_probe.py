"""Unit tests for pure-stdlib GGUF header and HuggingFace config.json probing."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile
import unittest

from offload_optimiser.gguf_probe import (
    GGUF_MAGIC,
    GGUF_TYPE_ARRAY,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
    probe_gguf_model,
    probe_hf_config,
    probe_model,
)


def _pack_gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_synthetic_gguf(path: Path, kvs: list[tuple[str, int, bytes]]) -> None:
    """Write a minimal valid GGUF v3 binary header for unit testing."""
    with path.open("wb") as fh:
        fh.write(GGUF_MAGIC)
        fh.write(struct.pack("<IQQ", 3, 0, len(kvs)))
        for key, vtype, encoded in kvs:
            fh.write(_pack_gguf_str(key))
            fh.write(struct.pack("<I", vtype))
            fh.write(encoded)
        # Pad payload to simulate non-zero file size
        fh.write(b"\x00" * 4096)


class TestModelProber(unittest.TestCase):
    """Synthetic GGUF binary header & HF config.json parsing tests."""

    def test_probe_synthetic_gguf_dense(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gguf = Path(tmp) / "Qwen3-14B-Q4_K_M.gguf"
            kvs = [
                ("general.architecture", GGUF_TYPE_STRING, _pack_gguf_str("qwen3")),
                ("general.name", GGUF_TYPE_STRING, _pack_gguf_str("Qwen3-14B")),
                ("general.file_type", GGUF_TYPE_UINT32, struct.pack("<I", 15)),  # Q4_K_M
                ("qwen3.block_count", GGUF_TYPE_UINT32, struct.pack("<I", 40)),
                ("qwen3.embedding_length", GGUF_TYPE_UINT32, struct.pack("<I", 5120)),
                ("qwen3.attention.head_count", GGUF_TYPE_UINT32, struct.pack("<I", 40)),
                ("qwen3.attention.head_count_kv", GGUF_TYPE_UINT32, struct.pack("<I", 8)),
                ("qwen3.attention.key_length", GGUF_TYPE_UINT32, struct.pack("<I", 128)),
                # Tokenizer array should be skipped cleanly
                (
                    "tokenizer.ggml.tokens",
                    GGUF_TYPE_ARRAY,
                    struct.pack("<IQ", GGUF_TYPE_STRING, 2) + _pack_gguf_str("a") + _pack_gguf_str("b"),
                ),
            ]
            _write_synthetic_gguf(gguf, kvs)

            spec = probe_gguf_model(gguf, compute_hash=True)
            self.assertEqual(spec.architecture, "dense")
            self.assertEqual(spec.model_family, "qwen3")
            self.assertEqual(spec.n_layers, 40)
            self.assertEqual(spec.n_kv_heads, 8)
            self.assertEqual(spec.head_dim, 128)
            self.assertEqual(spec.quant, "Q4_K_M")
            self.assertFalse(spec.is_moe)
            self.assertIsNotNone(spec.sha256)
            self.assertEqual(len(spec.sha256 or ""), 64)

            # Verify KV cache estimate scales with quant type (q4_0 < q8_0 < f16)
            kv_f16 = spec.estimate_kv_cache_bytes(4096, "f16", "f16")
            kv_q8 = spec.estimate_kv_cache_bytes(4096, "q8_0", "q8_0")
            kv_q4 = spec.estimate_kv_cache_bytes(4096, "q4_0", "q4_0")
            self.assertGreater(kv_f16, kv_q8)
            self.assertGreater(kv_q8, kv_q4)

    def test_probe_synthetic_gguf_moe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gguf = Path(tmp) / "Qwen3-30B-A3B-Q4_K_M.gguf"
            kvs = [
                ("general.architecture", GGUF_TYPE_STRING, _pack_gguf_str("qwen3moe")),
                ("general.file_type", GGUF_TYPE_UINT32, struct.pack("<I", 15)),
                ("qwen3moe.block_count", GGUF_TYPE_UINT32, struct.pack("<I", 48)),
                ("qwen3moe.expert_count", GGUF_TYPE_UINT32, struct.pack("<I", 128)),
                ("qwen3moe.expert_used_count", GGUF_TYPE_UINT32, struct.pack("<I", 8)),
                ("qwen3moe.attention.head_count", GGUF_TYPE_UINT32, struct.pack("<I", 32)),
                ("qwen3moe.attention.head_count_kv", GGUF_TYPE_UINT32, struct.pack("<I", 4)),
                ("qwen3moe.attention.key_length", GGUF_TYPE_UINT32, struct.pack("<I", 128)),
            ]
            _write_synthetic_gguf(gguf, kvs)

            spec = probe_model(str(gguf))
            self.assertTrue(spec.is_moe)
            self.assertEqual(spec.architecture, "moe")
            self.assertEqual(spec.n_layers, 48)
            self.assertEqual(spec.n_experts, 128)
            self.assertEqual(spec.n_experts_used, 8)
            self.assertEqual(spec.model_family, "qwen3")

    def test_probe_hf_config_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp) / "Qwen3-8B"
            mdir.mkdir()
            cfg = {
                "model_type": "qwen3",
                "architectures": ["Qwen3ForCausalLM"],
                "num_hidden_layers": 36,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "hidden_size": 4096,
                "head_dim": 128,
                "torch_dtype": "bfloat16",
            }
            (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            (mdir / "model.safetensors").write_bytes(b"\x00" * 2048)

            spec = probe_hf_config(mdir, repo_id="Qwen/Qwen3-8B")
            self.assertEqual(spec.filename, "Qwen3-8B")
            self.assertEqual(spec.architecture, "dense")
            self.assertEqual(spec.n_layers, 36)
            self.assertEqual(spec.n_kv_heads, 8)
            self.assertEqual(spec.quant, "BFLOAT16")
            self.assertEqual(spec.file_size_bytes, 2048)
            self.assertEqual(spec.model_family, "qwen3")

    def test_probe_model_require_exists_rejects_missing_local_paths(self) -> None:
        with self.assertRaises(FileNotFoundError):
            probe_model("/nonexistent/path/to/model.gguf", require_exists=True)

        with self.assertRaises(FileNotFoundError):
            probe_model("missing-local.gguf", require_exists=True)

        with tempfile.TemporaryDirectory() as tmp:
            # Directory without config.json must fail when require_exists=True
            with self.assertRaises(FileNotFoundError):
                probe_model(tmp, require_exists=True)

        # Remote org/repo HuggingFace ID is permitted
        hf_spec = probe_model("Qwen/Qwen3-8B", require_exists=True)
        self.assertEqual(hf_spec.repo_id, "Qwen/Qwen3-8B")
        self.assertEqual(hf_spec.model_family, "qwen3")


if __name__ == "__main__":
    unittest.main()
