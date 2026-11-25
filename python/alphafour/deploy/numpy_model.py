"""Pure-numpy forward pass for exported AlphaFour networks (no torch needed).

`weights` is a dict of float32 arrays produced by `alphafour.export.numpy_weights` (BatchNorm
folded into the convolutions) and `arch` the model config dict. Input planes: [B, 5, 6, 7].
Returns rows [B, 11]: 7 policy logits, W/D/L probabilities, plies-to-end.
This file is also embedded verbatim into the Kaggle agent.
"""

import json

import numpy as np

NEG = -1.0e4


def _relu(x):
    return np.maximum(x, 0.0)


def _gelu(x):
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


def _softmax(x, axis=-1):
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


def _conv3x3(x, w, b):
    """x [B, C, 6, 7], w [Cout, C*9] (row-major over C, kh, kw), b [Cout] → [B, Cout, 6, 7]."""
    B, C, H, W = x.shape
    xp = np.zeros((B, C, H + 2, W + 2), dtype=x.dtype)
    xp[:, :, 1:-1, 1:-1] = x
    cols = np.empty((B, C, 3, 3, H, W), dtype=x.dtype)
    for i in range(3):
        for j in range(3):
            cols[:, :, i, j] = xp[:, :, i : i + H, j : j + W]
    cols = cols.reshape(B, C * 9, H * W)
    out = np.einsum("ok,bkp->bop", w, cols, optimize=True) + b[None, :, None]
    return out.reshape(B, -1, H, W)


def _conv1x1(x, w, b):
    B, C, H, W = x.shape
    return (np.einsum("oc,bcp->bop", w, x.reshape(B, C, H * W)) + b[None, :, None]).reshape(B, -1, H, W)


def _linear(x, w, b):
    return x @ w.T + b


def _rmsnorm(x, w, eps=1e-6):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def _landing(cell, playable):
    col = (cell * playable).sum(1)
    legal = playable.sum(1)
    return col * legal + (1.0 - legal) * NEG


def _heads(W, cell, pooled, playable):
    pol = _landing(cell, playable)
    v = _linear(_relu(_linear(pooled, W["heads.value.0.weight"], W["heads.value.0.bias"])), W["heads.value.2.weight"], W["heads.value.2.bias"])
    ml = _linear(_relu(_linear(pooled, W["heads.ml.0.weight"], W["heads.ml.0.bias"])), W["heads.ml.2.weight"], W["heads.ml.2.bias"])[:, 0]
    wdl = _softmax(v)
    return np.concatenate([pol, wdl, np.clip(ml * 42.0, 0.0, 42.0)[:, None]], 1).astype(np.float32)


def _resblock(W, p, x, gpool):
    h = _relu(_conv3x3(x, W[p + "c1.w"], W[p + "c1.b"]))
    if gpool:
        g = np.concatenate([h.mean((2, 3)), h.max((2, 3))], 1)
        h = h + _linear(g, W[p + "gpool.weight"], W[p + "gpool.bias"])[:, :, None, None]
    h = _conv3x3(h, W[p + "c2.w"], W[p + "c2.b"])
    return _relu(x + h)


def _attention(W, p, x, heads, rel_idx):
    B, N, D = x.shape
    hd = D // heads
    qkv = _linear(x, W[p + "qkv.weight"], W[p + "qkv.bias"]).reshape(B, N, 3, heads, hd).transpose(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    att = np.einsum("bhid,bhjd->bhij", q, k) * (hd ** -0.5)
    if p + "rel" in W:
        att = att + W[p + "rel"][:, rel_idx][None]
    o = np.einsum("bhij,bhjd->bhid", _softmax(att), v)
    return _linear(o.transpose(0, 2, 1, 3).reshape(B, N, D), W[p + "proj.weight"], W[p + "proj.bias"])


def _tblock(W, p, x, heads, rel_idx):
    x = x + _attention(W, p + "attn.", _rmsnorm(x, W[p + "n1.weight"]), heads, rel_idx)
    h = _gelu(_linear(_rmsnorm(x, W[p + "n2.weight"]), W[p + "ff1.weight"], W[p + "ff1.bias"]))
    return x + _linear(h, W[p + "ff2.weight"], W[p + "ff2.bias"])


def _rel_index():
    r = np.repeat(np.arange(6), 7)
    c = np.tile(np.arange(7), 6)
    return (r[:, None] - r[None, :] + 5) * 13 + (c[:, None] - c[None, :] + 6)


class NumpyNet:
    def __init__(self, weights: dict, arch: dict):
        self.W = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
        self.arch = dict(arch)
        self.rel_idx = _rel_index()

    @classmethod
    def load(cls, path):
        z = np.load(path)
        arch = json.loads(str(z["__arch__"]))
        return cls({k: z[k] for k in z.files if k != "__arch__"}, arch)

    def __call__(self, planes: np.ndarray) -> np.ndarray:
        x = np.asarray(planes, dtype=np.float32)
        W, a = self.W, self.arch
        playable = x[:, 2]
        kind = a["arch"]
        if kind == "resnet":
            h = _relu(_conv3x3(x, W["stem.w"], W["stem.b"]))
            ge = a.get("gpool_every", 3)
            for i in range(a.get("blocks", 6)):
                h = _resblock(W, f"blocks.{i}.", h, ge > 0 and i % ge == ge - 1)
            pooled = np.concatenate([h.mean((2, 3)), h.max((2, 3))], 1)
            cell = _conv1x1(h, W["policy.weight"].reshape(1, -1), W["policy.bias"])[:, 0]
            return _heads(W, cell, pooled, playable)
        if kind == "transformer":
            B = x.shape[0]
            t = x.reshape(B, x.shape[1], 42).transpose(0, 2, 1)
            h = _linear(t, W["embed.weight"], W["embed.bias"])
            if "pos" in W:
                h = h + W["pos"]
            for i in range(a.get("layers", 6)):
                h = _tblock(W, f"blocks.{i}.", h, a.get("heads", 4), self.rel_idx)
            h = _rmsnorm(h, W["norm.weight"])
            pooled = np.concatenate([h.mean(1), h.max(1)], 1)
            cell = _linear(h, W["policy.weight"], W["policy.bias"])[:, :, 0].reshape(B, 6, 7)
            return _heads(W, cell, pooled, playable)
        if kind == "hybrid":
            B = x.shape[0]
            h = _relu(_conv3x3(x, W["stem.w"], W["stem.b"]))
            C = h.shape[1]
            for i, k in enumerate(a.get("pattern", "RRARRA")):
                if k == "R":
                    h = _resblock(W, f"blocks.{i}.", h, False)
                else:
                    t = h.reshape(B, C, 42).transpose(0, 2, 1)
                    t = _tblock(W, f"blocks.{i}.", t, a.get("heads", 4), self.rel_idx)
                    h = t.transpose(0, 2, 1).reshape(B, C, 6, 7)
            t = _rmsnorm(h.reshape(B, C, 42).transpose(0, 2, 1), W["norm.weight"])
            pooled = np.concatenate([t.mean(1), t.max(1)], 1)
            cell = _linear(t, W["policy.weight"], W["policy.bias"])[:, :, 0].reshape(B, 6, 7)
            return _heads(W, cell, pooled, playable)
        raise ValueError(kind)
