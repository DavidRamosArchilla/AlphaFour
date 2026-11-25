"""Heads shared by every architecture so that only the trunk differs between families."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = -1.0e4  # finite "minus infinity" (safe in bf16/fp16, ONNX and numpy)


def landing_logits(cell_logits: torch.Tensor, playable: torch.Tensor) -> torch.Tensor:
    """Per-column logit = logit of the cell where a stone would land; full columns get NEG.

    cell_logits, playable: [B, 6, 7] → [B, 7]. Exactly one playable cell per non-full column.
    """
    col = (cell_logits * playable).sum(1)
    legal = playable.sum(1)
    return col * legal + (1.0 - legal) * NEG


class Heads(nn.Module):
    """policy / opponent-policy from per-cell logits, W/D/L and moves-left from pooled features."""

    def __init__(self, feat: int, value_hidden: int = 128):
        super().__init__()
        self.value = nn.Sequential(nn.Linear(2 * feat, value_hidden), nn.ReLU(), nn.Linear(value_hidden, 3))
        self.ml = nn.Sequential(nn.Linear(2 * feat, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, cell: torch.Tensor, opp_cell: torch.Tensor, pooled: torch.Tensor, playable: torch.Tensor):
        return {
            "policy": landing_logits(cell, playable),
            "opp": landing_logits(opp_cell, playable),
            "wdl": self.value(pooled),
            "ml": self.ml(pooled).squeeze(-1),
        }


def pack_outputs(out: dict) -> torch.Tensor:
    """Inference row format consumed by the Rust engine: 7 policy logits, W/D/L probs, plies left."""
    wdl = F.softmax(out["wdl"].float(), dim=-1)
    ml = (out["ml"].float() * 42.0).clamp(0.0, 42.0).unsqueeze(-1)
    return torch.cat([out["policy"].float(), wdl, ml], dim=-1)


class RMSNorm(nn.Module):
    """Explicit RMSNorm (exports to plain ONNX ops)."""

    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight
