"""Inference backend adapters for OffloadOptimiser."""

from __future__ import annotations

from offload_optimiser.backends.base import BackendAdapter, TrialOutcome, classify_failure
from offload_optimiser.backends.llamacpp import LlamaCppBackend, LlamaCppCapabilities
from offload_optimiser.backends.pytorch_hf import PyTorchHFBackend

__all__ = [
    "BackendAdapter",
    "LlamaCppBackend",
    "LlamaCppCapabilities",
    "PyTorchHFBackend",
    "TrialOutcome",
    "classify_failure",
]
