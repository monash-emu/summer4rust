"""Native NUTS result (`docs/specs/native-nuts.md` §2.1).

No JAX or numpyro: ``BayesianModel.sample`` builds this from ``_native.sample_nuts``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["NutsResult"]


@dataclass(frozen=True)
class NutsResult:
    """Constrained draws and NUTS diagnostics from a native ``BayesianModel.sample`` run."""

    draws: dict[str, np.ndarray]
    stats: dict[str, np.ndarray]
    warmup_stats: dict[str, np.ndarray]
    wall_seconds: float
    gradient_evals: np.ndarray
    settings: dict[str, Any]

    def get_samples(self, group_by_chain: bool = False) -> dict[str, np.ndarray]:
        """Draws as numpyro's ``MCMC.get_samples``: ``(chains, draws)`` or flattened."""
        if group_by_chain:
            return {k: np.asarray(v) for k, v in self.draws.items()}
        return {k: np.asarray(v).reshape(-1) for k, v in self.draws.items()}
