"""Native NUTS result (`docs/specs/native-nuts.md` §2.1).

No JAX or numpyro: ``BayesianModel.sample`` builds this from ``_native.sample_nuts``.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

__all__ = ["NutsResult"]


@dataclass(frozen=True)
class NutsResult:
    """Constrained draws and NUTS diagnostics from a native ``BayesianModel.sample`` run.

    The mappings are read-only views and the stored arrays are read-only;
    ``get_samples`` returns writable copies.
    """

    draws: dict[str, np.ndarray]
    stats: dict[str, np.ndarray]
    warmup_stats: dict[str, np.ndarray]
    wall_seconds: float
    gradient_evals: np.ndarray
    settings: dict[str, Any]

    def __post_init__(self) -> None:
        for f in ("draws", "stats", "warmup_stats", "settings"):
            object.__setattr__(self, f, MappingProxyType(dict(getattr(self, f))))
        for d in (self.draws, self.stats, self.warmup_stats):
            for v in d.values():
                v.flags.writeable = False

    def get_samples(self, group_by_chain: bool = False) -> dict[str, np.ndarray]:
        """Draws as numpyro's ``MCMC.get_samples``: ``(chains, draws)`` or flattened."""
        if group_by_chain:
            return {k: np.array(v) for k, v in self.draws.items()}
        return {k: np.array(v).reshape(-1) for k, v in self.draws.items()}
