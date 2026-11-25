"""Network input encoding on the GPU from int64 (pos, mask) bitboards.

Planes (side-to-move view), shape [B, 5, 6, 7], row 0 = bottom:
  0 mine, 1 theirs, 2 playable landing cells, 3 side-to-move-is-first-player (constant), 4 ones.
Must match `Board::encode_planes` in rust/core/src/board.rs (tested).
"""

from __future__ import annotations

import torch

from .bitboard import BIT_INDEX, BOARD_MASK, BOTTOM

NUM_PLANES = 5
_IDX_CACHE: dict = {}


def _bit_index(device) -> torch.Tensor:
    key = str(device)
    if key not in _IDX_CACHE:
        _IDX_CACHE[key] = torch.as_tensor(BIT_INDEX.reshape(1, 42), device=device)
    return _IDX_CACHE[key]


def encode(boards: torch.Tensor) -> torch.Tensor:
    """boards: int64 [B, 2] (pos, mask) → float32 planes [B, 5, 6, 7]."""
    idx = _bit_index(boards.device)
    pos = boards[:, 0:1]
    mask = boards[:, 1:2]
    mine = (pos >> idx) & 1
    occ = (mask >> idx) & 1
    theirs = occ - mine
    possible = (mask + BOTTOM) & BOARD_MASK
    playable = (possible >> idx) & 1
    ply = occ.sum(1, keepdim=True)
    first = (1 - (ply & 1)).expand(-1, 42)
    ones = torch.ones_like(first)
    planes = torch.stack([mine, theirs, playable, first, ones], 1)
    return planes.to(torch.float32).view(-1, NUM_PLANES, 6, 7)


def legal_from_planes(planes: torch.Tensor) -> torch.Tensor:
    """bool [B, 7] from the playable plane."""
    return planes[:, 2].sum(1) > 0
