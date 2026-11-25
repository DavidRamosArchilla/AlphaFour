"""Transformer on the 42 board cells (a ViT with 1×1 patches) with a learned 2D relative
position bias per head: attention logits get bias[head, Δrow, Δcol], which directly encodes
rows, columns and diagonals at each distance — the geometry of four-in-a-row."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .heads import Heads, RMSNorm

ROWS, COLS = 6, 7


def relative_index() -> torch.Tensor:
    """[42, 42] index into a (2*ROWS-1) × (2*COLS-1) table for cell pairs (i, j)."""
    r = torch.arange(ROWS).repeat_interleave(COLS)
    c = torch.arange(COLS).repeat(ROWS)
    dr = r[:, None] - r[None, :] + ROWS - 1
    dc = c[:, None] - c[None, :] + COLS - 1
    return dr * (2 * COLS - 1) + dc


class Attention(nn.Module):
    def __init__(self, d: int, heads: int, rel_bias: bool = True, smolgen: int = 0):
        super().__init__()
        assert d % heads == 0
        self.h = heads
        self.hd = d // heads
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.rel = nn.Parameter(torch.zeros(heads, (2 * ROWS - 1) * (2 * COLS - 1))) if rel_bias else None
        self.register_buffer("rel_idx", relative_index(), persistent=False)
        # optional "smolgen-lite": position-dependent attention bias from a compressed board summary
        if smolgen > 0:
            self.sg_in = nn.Linear(d, 8)
            self.sg_mid = nn.Linear(8 * ROWS * COLS, smolgen)
            self.sg_out = nn.Linear(smolgen, heads * 42 * 42)
            nn.init.zeros_(self.sg_out.weight)
            nn.init.zeros_(self.sg_out.bias)
        else:
            self.sg_in = None
        self.use_sdpa = True  # set False for ONNX export / numpy parity

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        bias = None
        if self.rel is not None:
            bias = self.rel[:, self.rel_idx].unsqueeze(0)  # [1, h, 42, 42]
        if self.sg_in is not None:
            s = self.sg_in(x).reshape(B, -1)
            s = self.sg_out(F.gelu(self.sg_mid(s), approximate="tanh")).view(B, self.h, N, N)
            bias = s if bias is None else bias + s
        if self.use_sdpa:
            if bias is not None:
                bias = bias.to(q.dtype)
                if bias.shape[0] != B:
                    bias = bias.expand(B, -1, -1, -1)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        else:
            att = (q @ k.transpose(-2, -1)) * (self.hd ** -0.5)
            if bias is not None:
                att = att + bias
            o = att.softmax(-1) @ v
        return self.proj(o.transpose(1, 2).reshape(B, N, D))


class Block(nn.Module):
    def __init__(self, d: int, heads: int, ffn_mult: int = 2, rel_bias: bool = True, smolgen: int = 0):
        super().__init__()
        self.n1 = RMSNorm(d)
        self.attn = Attention(d, heads, rel_bias, smolgen)
        self.n2 = RMSNorm(d)
        self.ff1 = nn.Linear(d, ffn_mult * d)
        self.ff2 = nn.Linear(ffn_mult * d, d)
        nn.init.zeros_(self.ff2.weight)
        nn.init.zeros_(self.ff2.bias)

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.ff2(F.gelu(self.ff1(self.n2(x)), approximate="tanh"))


class Transformer(nn.Module):
    def __init__(
        self,
        d: int = 96,
        layers: int = 6,
        heads: int = 4,
        ffn_mult: int = 2,
        in_planes: int = 5,
        rel_bias: bool = True,
        abs_pos: bool = True,
        smolgen: int = 0,
        value_hidden: int = 128,
    ):
        super().__init__()
        self.embed = nn.Linear(in_planes, d)  # constant planes act as bias + "moved first" embedding
        self.pos = nn.Parameter(torch.randn(ROWS * COLS, d) * 0.02) if abs_pos else None
        self.blocks = nn.Sequential(*[Block(d, heads, ffn_mult, rel_bias, smolgen) for _ in range(layers)])
        self.norm = RMSNorm(d)
        self.policy = nn.Linear(d, 1)
        self.opp = nn.Linear(d, 1)
        self.heads = Heads(d, value_hidden)

    def set_sdpa(self, flag: bool):
        for m in self.modules():
            if isinstance(m, Attention):
                m.use_sdpa = flag

    def forward(self, x):
        B = x.shape[0]
        playable = x[:, 2]
        t = x.flatten(2).transpose(1, 2)  # [B, 42, planes]
        h = self.embed(t)
        if self.pos is not None:
            h = h + self.pos
        h = self.norm(self.blocks(h))
        pooled = torch.cat([h.mean(1), h.amax(1)], 1)
        cell = self.policy(h).view(B, ROWS, COLS)
        opp = self.opp(h).view(B, ROWS, COLS)
        return self.heads(cell, opp, pooled, playable)
