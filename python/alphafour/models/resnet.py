"""AlphaZero-style residual network (baseline)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .heads import Heads


class ResBlock(nn.Module):
    """conv-BN-ReLU-(global pool bias)-conv-BN + skip. KataGo-style global pooling adds a
    per-channel bias computed from the mean and max over the board."""

    def __init__(self, c: int, gpool: bool = False):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(c)
        nn.init.zeros_(self.b2.weight)  # start as identity
        self.gpool = nn.Linear(2 * c, c) if gpool else None

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        if self.gpool is not None:
            g = torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1)
            h = h + self.gpool(g)[:, :, None, None]
        h = self.b2(self.c2(h))
        return F.relu(x + h)


class ResNet(nn.Module):
    def __init__(self, channels: int = 64, blocks: int = 6, gpool_every: int = 3, in_planes: int = 5, value_hidden: int = 128):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_planes, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels), nn.ReLU())
        self.blocks = nn.Sequential(
            *[ResBlock(channels, gpool=gpool_every > 0 and (i % gpool_every) == gpool_every - 1) for i in range(blocks)]
        )
        self.policy = nn.Conv2d(channels, 1, 1)
        self.opp = nn.Conv2d(channels, 1, 1)
        self.heads = Heads(channels, value_hidden)

    def forward(self, x):
        playable = x[:, 2]
        h = self.blocks(self.stem(x))
        pooled = torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1)
        return self.heads(self.policy(h).squeeze(1), self.opp(h).squeeze(1), pooled, playable)
