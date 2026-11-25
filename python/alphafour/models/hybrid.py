"""Hybrid trunk (ResTNet-style): residual conv blocks interleaved with attention blocks that
share the same width. `pattern` is a string of 'R' (residual) and 'A' (attention) blocks."""

from __future__ import annotations

import torch
import torch.nn as nn

from .heads import Heads, RMSNorm
from .resnet import ResBlock
from .transformer import Attention, Block


class Hybrid(nn.Module):
    def __init__(self, channels: int = 64, pattern: str = "RRARRA", heads: int = 4, ffn_mult: int = 2, in_planes: int = 5, value_hidden: int = 128):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_planes, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels), nn.ReLU())
        self.kinds = pattern
        self.blocks = nn.ModuleList([ResBlock(channels) if k == "R" else Block(channels, heads, ffn_mult) for k in pattern])
        self.norm = RMSNorm(channels)
        self.policy = nn.Linear(channels, 1)
        self.opp = nn.Linear(channels, 1)
        self.heads = Heads(channels, value_hidden)

    def set_sdpa(self, flag: bool):
        for m in self.modules():
            if isinstance(m, Attention):
                m.use_sdpa = flag

    def forward(self, x):
        B = x.shape[0]
        playable = x[:, 2]
        h = self.stem(x)  # [B, C, 6, 7]
        C = h.shape[1]
        for k, blk in zip(self.kinds, self.blocks):
            if k == "R":
                h = blk(h)
            else:
                t = h.flatten(2).transpose(1, 2)  # [B, 42, C]
                t = blk(t)
                h = t.transpose(1, 2).reshape(B, C, 6, 7)
        t = self.norm(h.flatten(2).transpose(1, 2))
        pooled = torch.cat([t.mean(1), t.amax(1)], 1)
        cell = self.policy(t).view(B, 6, 7)
        opp = self.opp(t).view(B, 6, 7)
        return self.heads(cell, opp, pooled, playable)
