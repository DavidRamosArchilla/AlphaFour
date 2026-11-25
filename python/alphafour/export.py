"""Export trained networks: ONNX (web) and numpy weights with folded BatchNorm (Kaggle).

  python -m alphafour.export runs/X/models/model_000123.pt --onnx web/models/alphafour.onnx --npz out.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .models import build_model, resolve
from .models.heads import pack_outputs


def load_model_file(path: str | Path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    meta = ck.get("meta", {})
    arch = resolve(meta["model"])
    model = build_model(arch)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, arch, ck


class Packed(nn.Module):
    """planes [B, 5, 6, 7] → rows [B, 11] (policy logits, W/D/L probs, plies to end)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, planes):
        return pack_outputs(self.model(planes))


def set_sdpa(model, flag):
    if hasattr(model, "set_sdpa"):
        model.set_sdpa(flag)


def random_planes(n: int, seed: int = 0) -> np.ndarray:
    from . import _engine

    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        b = _engine.Board()
        for _ in range(int(rng.integers(0, 30))):
            c = int(rng.choice(b.legal_moves()))
            if b.is_winning_move(c):
                break
            b.play(c)
        out.append((b.pos, b.mask))
    return _engine.encode_planes(np.array(out, dtype=np.int64))


def export_onnx(model, path: str | Path, opset: int = 17, check: bool = True) -> float:
    model = model.eval()
    set_sdpa(model, False)
    wrap = Packed(model).eval()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.from_numpy(random_planes(2))
    torch.onnx.export(
        wrap,
        (dummy,),
        str(path),
        input_names=["planes"],
        output_names=["out"],
        dynamic_axes={"planes": {0: "batch"}, "out": {0: "batch"}},
        opset_version=opset,
        dynamo=False,
    )
    err = 0.0
    if check:
        import onnxruntime as ort

        x = random_planes(256, seed=1)
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        got = sess.run(None, {"planes": x})[0]
        with torch.no_grad():
            ref = wrap(torch.from_numpy(x)).numpy()
        err = float(np.abs(got - ref).max())
    set_sdpa(model, True)
    return err


def fold_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d):
    w = conv.weight.detach().double()
    b = conv.bias.detach().double() if conv.bias is not None else torch.zeros(w.shape[0], dtype=torch.float64)
    scale = bn.weight.detach().double() / torch.sqrt(bn.running_var.double() + bn.eps)
    w = w * scale[:, None, None, None]
    b = (b - bn.running_mean.double()) * scale + bn.bias.detach().double()
    return w.reshape(w.shape[0], -1).float().numpy(), b.float().numpy()


def numpy_weights(model) -> dict:
    """Flatten to numpy, folding conv+BN pairs into '<prefix>.w' / '<prefix>.b'."""
    from .models.resnet import ResBlock

    W: dict = {}
    sd = {k: v.detach().float().numpy() for k, v in model.state_dict().items() if not k.endswith("num_batches_tracked") and "rel_idx" not in k}
    if hasattr(model, "stem"):
        W["stem.w"], W["stem.b"] = fold_bn(model.stem[0], model.stem[1])
    for name, mod in model.named_modules():
        if isinstance(mod, ResBlock):
            W[f"{name}.c1.w"], W[f"{name}.c1.b"] = fold_bn(mod.c1, mod.b1)
            W[f"{name}.c2.w"], W[f"{name}.c2.b"] = fold_bn(mod.c2, mod.b2)
            if mod.gpool is not None:
                W[f"{name}.gpool.weight"] = sd[f"{name}.gpool.weight"]
                W[f"{name}.gpool.bias"] = sd[f"{name}.gpool.bias"]
    for k, v in sd.items():
        if k.startswith("stem.") or ".c1." in k or ".c2." in k or ".b1." in k or ".b2." in k or ".gpool." in k:
            continue
        if k.endswith(".rel"):
            W[k] = v
        else:
            W[k] = v
    return W


def export_numpy(model, arch: dict, path: str | Path, dtype=np.float32) -> float:
    from .deploy.numpy_model import NumpyNet

    W = numpy_weights(model)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, __arch__=np.array(json.dumps(arch)), **{k: v.astype(dtype) for k, v in W.items()})
    net = NumpyNet.load(path)
    x = random_planes(64, seed=2)
    set_sdpa(model, False)
    with torch.no_grad():
        ref = Packed(model)(torch.from_numpy(x)).numpy()
    set_sdpa(model, True)
    return float(np.abs(net(x) - ref).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--onnx", default=None)
    ap.add_argument("--npz", default=None)
    a = ap.parse_args()
    model, arch, ck = load_model_file(a.model)
    print(f"model {arch} version {ck.get('version')}")
    if a.onnx:
        print(f"onnx → {a.onnx}  max abs err vs torch {export_onnx(model, a.onnx):.2e}")
    if a.npz:
        print(f"numpy → {a.npz}  max abs err vs torch {export_numpy(model, arch, a.npz):.2e}")


if __name__ == "__main__":
    main()
