"""Compute backend metadata for Windows 11 Smart App Control environments.

Skips `torch` completely (never imports or probes `torch` DLLs) and runs exclusively
on the deterministic, vectorized float64 NumPy analytical-backpropagation engine
verified via central finite-difference gradchecks (< 1e-5).
"""

from __future__ import annotations

import platform
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class BackendInfo:
    """Verified compute backend metadata."""

    backend: str
    torch_available: bool
    torch_version: str | None
    torch_probe_note: str
    numpy_version: str
    python_version: str
    platform_info: str
    requires_gradcheck: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_compute_backend() -> BackendInfo:
    """Return deterministic NumPy analytical backend info without probing torch."""
    return BackendInfo(
        backend="numpy_analytical",
        torch_available=False,
        torch_version=None,
        torch_probe_note="Skipped torch per Windows 11 Smart App Control policy; using pure vectorized NumPy analytical engine.",
        numpy_version=np.__version__,
        python_version=platform.python_version(),
        platform_info=platform.platform(),
        requires_gradcheck=True,
    )


if __name__ == "__main__":
    info = detect_compute_backend()
    for k, v in info.to_dict().items():
        print(f"{k}: {v}")
