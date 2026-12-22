"""Compatibility helpers for importing ChromaDB across NumPy versions."""

from __future__ import annotations

import numpy as np


def _restore_numpy_legacy_aliases() -> None:
    """Restore aliases removed in NumPy 2 that older ChromaDB releases still use."""
    legacy_aliases = {
        "float_": np.float64,
        "int_": np.int64,
        "uint": np.uint64,
    }
    for alias, target in legacy_aliases.items():
        if not hasattr(np, alias):
            setattr(np, alias, target)


_restore_numpy_legacy_aliases()

import chromadb as chromadb  # noqa: E402

