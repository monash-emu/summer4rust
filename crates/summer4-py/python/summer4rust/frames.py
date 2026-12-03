"""Frames of an ``Output`` (decision D13: dataframes stay at the edge, lazy imports).

``to_frame`` and ``to_pandas`` mirror summer4's ``Output.to_frame`` / ``Output.to_pandas``
(``results/output.py:873-922``) column for column, so a frame from summer4rust and one from
summer4 have the same names (decision D18):

* a time-free output is one row: ``time`` (the anchor time) then one column per label;
* a 1-d series is ``time`` and ``value``;
* anything else is ``time`` then one column per label (``state=S``, ``state=S -> state=I``
  for flow edges) or ``v0, v1, ...`` when the output has no labels.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["frame_columns", "to_frame", "to_pandas"]


def frame_columns(output: Any) -> dict[str, np.ndarray]:
    """The columns of ``to_frame(output)`` as numpy arrays, in order (no dataframe library)."""
    values = np.asarray(output.array())
    times = np.asarray(output.times.values, dtype=np.float64)
    labels = tuple(output.labels())
    dims = tuple(output.dims)

    def _names(width: int) -> list[str]:
        if labels and len(labels) == width:
            return list(labels)
        return [f"v{j}" for j in range(width)]

    if "time" not in dims:
        flat = values.reshape(1, -1) if values.size else np.zeros((1, 0))
        cols: dict[str, np.ndarray] = {"time": times[:1]}
        for j, name in enumerate(_names(flat.shape[1])):
            cols[name] = flat[:, j]
        return cols

    if values.ndim == 1:
        return {"time": times, "value": values}
    t_ax = dims.index("time")
    if t_ax != 0:
        values = np.moveaxis(values, t_ax, 0)
    n_t = values.shape[0]
    flat = values.reshape(n_t, -1)
    cols = {"time": times[:n_t]}
    for j, name in enumerate(_names(flat.shape[1])):
        cols[name] = flat[:, j]
    return cols


def to_frame(output: Any) -> Any:
    """A polars ``DataFrame`` of ``output`` (needs polars)."""
    try:
        import polars as pl
    except ImportError as exc:  # pragma: no cover - exercised only without polars
        raise ImportError("to_frame() needs polars: pip install summer4rust[frames]") from exc
    return pl.DataFrame(frame_columns(output))


def to_pandas(output: Any) -> Any:
    """A pandas ``DataFrame`` of ``output`` indexed by ``time`` (needs polars and pandas)."""
    frame = to_frame(output)
    try:
        pdf = frame.to_pandas()
    except ImportError as exc:  # pragma: no cover - exercised only without pandas/pyarrow
        raise ImportError("to_pandas() needs pandas: pip install summer4rust[frames]") from exc
    pdf = pdf.set_index("time")
    pdf.index.name = "time"
    return pdf
