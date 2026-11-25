"""Model zoo: build networks from a config dict {"arch": ..., **kwargs}."""

from __future__ import annotations

import torch
import torch.nn as nn

from .heads import pack_outputs  # noqa: F401
from .hybrid import Hybrid
from .resnet import ResNet
from .transformer import Transformer

ARCHS = {"resnet": ResNet, "transformer": Transformer, "hybrid": Hybrid}

# Named tiers (see the plan): S is the deployable size.
PRESETS = {
    "resnet_xs": {"arch": "resnet", "channels": 48, "blocks": 4},
    "resnet_s": {"arch": "resnet", "channels": 64, "blocks": 6},
    "resnet_m": {"arch": "resnet", "channels": 128, "blocks": 10},
    "resnet_l": {"arch": "resnet", "channels": 192, "blocks": 15},
    "resnet_xl": {"arch": "resnet", "channels": 256, "blocks": 20},
    "transformer_xs": {"arch": "transformer", "d": 64, "layers": 4, "heads": 4},
    "transformer_s": {"arch": "transformer", "d": 96, "layers": 6, "heads": 4},
    "transformer_m": {"arch": "transformer", "d": 192, "layers": 10, "heads": 8},
    "transformer_l": {"arch": "transformer", "d": 320, "layers": 12, "heads": 10},
    "transformer_xl": {"arch": "transformer", "d": 512, "layers": 12, "heads": 16},
    "hybrid_s": {"arch": "hybrid", "channels": 64, "pattern": "RRARRA", "heads": 4},
    "hybrid_m": {"arch": "hybrid", "channels": 128, "pattern": "RRARRARRARRA", "heads": 8},
}


def resolve(cfg) -> dict:
    """Accept a preset name, or a dict optionally containing "preset" plus overrides."""
    if isinstance(cfg, str):
        return dict(PRESETS[cfg])
    cfg = dict(cfg)
    if "preset" in cfg:
        base = dict(PRESETS[cfg.pop("preset")])
        base.update(cfg)
        cfg = base
    return cfg


def build_model(cfg) -> nn.Module:
    cfg = resolve(cfg)
    arch = cfg.pop("arch")
    return ARCHS[arch](**cfg)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_flops(model: nn.Module) -> int:
    """FLOPs of one forward pass for a single position (matmul/conv FLOPs, 2 per MAC)."""
    from torch.utils.flop_counter import FlopCounterMode

    dev = next(model.parameters()).device
    x = torch.zeros(1, 5, 6, 7, device=dev)
    x[:, 2, 0, :] = 1
    x[:, 4] = 1
    was_training = model.training
    model.eval()
    sdpa = []
    for m in model.modules():
        if hasattr(m, "use_sdpa"):
            sdpa.append((m, m.use_sdpa))
            m.use_sdpa = False  # count attention matmuls explicitly
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x)
    for m, f in sdpa:
        m.use_sdpa = f
    model.train(was_training)
    return int(fc.get_total_flops())
