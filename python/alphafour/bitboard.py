"""Vectorised numpy helpers for (pos, mask) bitboards (same layout as the Rust engine)."""

from __future__ import annotations

import numpy as np

WIDTH, HEIGHT, H1 = 7, 6, 7
BOTTOM = sum(1 << (c * H1) for c in range(WIDTH))
BOARD_MASK = BOTTOM * ((1 << HEIGHT) - 1)
# bit index of cell (row, col), row 0 = bottom
BIT_INDEX = np.array([[c * H1 + r for c in range(WIDTH)] for r in range(HEIGHT)], dtype=np.int64)


def mirror_bits(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint64)
    r = np.zeros_like(x)
    for c in range(WIDTH):
        col = (x >> np.uint64(c * H1)) & np.uint64(0x7F)
        r |= col << np.uint64((WIDTH - 1 - c) * H1)
    return r


def keys(pos: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return pos.astype(np.uint64) + mask.astype(np.uint64)


def canonical(pos: np.ndarray, mask: np.ndarray):
    """Return (pos, mask, key, mirrored) in canonical orientation (smaller key)."""
    pos = pos.astype(np.uint64)
    mask = mask.astype(np.uint64)
    k = pos + mask
    mk = mirror_bits(k)
    mirrored = mk < k
    cpos = np.where(mirrored, mirror_bits(pos), pos)
    cmask = np.where(mirrored, mirror_bits(mask), mask)
    return cpos, cmask, np.minimum(k, mk), mirrored


def ply(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(np.uint64)
    out = np.zeros(m.shape, dtype=np.int64)
    for b in range(49):
        out += ((m >> np.uint64(b)) & np.uint64(1)).astype(np.int64)
    return out


def legal_cols(mask: np.ndarray) -> np.ndarray:
    """bool [N, 7]: column playable."""
    m = mask.astype(np.uint64)
    top = np.array([1 << (HEIGHT - 1 + c * H1) for c in range(WIDTH)], dtype=np.uint64)
    return (m[:, None] & top[None, :]) == 0
