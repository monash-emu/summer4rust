"""Shared fixtures: reference loading from ``parity/refs`` (skips when absent)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

REFS = Path(__file__).resolve().parents[3] / "parity" / "refs" / "models"


@pytest.fixture
def refs():
    """``refs(case)`` returns ``(meta, arrays)`` of ``parity/refs/models/<case>``."""

    def load(case: str):
        folder = REFS / case
        if not (folder / "meta.json").exists() or not (folder / "arrays.npz").exists():
            pytest.skip(f"no parity reference for {case}")
        meta = json.loads((folder / "meta.json").read_text())
        arrays = dict(np.load(folder / "arrays.npz"))
        return meta, arrays

    return load
