"""numpy views of the 64-byte records produced by the Rust engine (see rust/core/src/records.rs)."""

from __future__ import annotations

import numpy as np

SAMPLE_DTYPE = np.dtype(
    [
        ("pos", "<u8"),
        ("mask", "<u8"),
        ("visits", "<u2", (7,)),
        ("opp_visits", "<u2", (7,)),
        ("search_wdl", "<u2", (3,)),
        ("outcome", "i1"),
        ("moves_left", "u1"),
        ("ply", "u1"),
        ("flags", "u1"),
        ("_pad", "u1", (2,)),
        ("model_version", "<u4"),
        ("game_seq", "<u4"),
    ]
)

GAME_DTYPE = np.dtype(
    [
        ("game_seq", "<u8"),
        ("version_start", "<u4"),
        ("version_end", "<u4"),
        ("n_plies", "u1"),
        ("prefix_plies", "u1"),
        ("result", "i1"),
        ("flags", "u1"),
        ("moves", "u1", (42,)),
        ("_pad", "u1", (2,)),
    ]
)

assert SAMPLE_DTYPE.itemsize == 64 and GAME_DTYPE.itemsize == 64

FLAG_FULL = 1
FLAG_PROVEN = 2
FLAG_ADJUDICATED = 4
FLAG_HAS_OPP = 8
FLAG_FORCED = 16


def as_samples(raw: np.ndarray) -> np.ndarray:
    """uint8 [n, 64] → structured SAMPLE_DTYPE [n] (zero-copy)."""
    return np.ascontiguousarray(raw).reshape(-1).view(SAMPLE_DTYPE)


def as_games(raw: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(raw).reshape(-1).view(GAME_DTYPE)


def check_layout() -> None:
    """Assert that the numpy dtypes match the Rust structs."""
    from . import _engine

    for dtype, layout in ((SAMPLE_DTYPE, _engine.sample_layout()), (GAME_DTYPE, _engine.game_layout())):
        for name, offset, size in layout:
            f = dtype.fields[name]
            assert f[1] == offset, (name, f[1], offset)
            assert f[0].itemsize == size, (name, f[0].itemsize, size)
