"""Trainer: AdamW, warmup + optional final decay, EMA weights, bf16, losses in fp32."""

from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoding import encode


def split_decay(model: nn.Module):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "pos" not in name.split(".")[-1]:
            decay.append(p)
        else:
            no_decay.append(p)  # biases, norms, relative-bias tables, positional embeddings
    return decay, no_decay


def soft_ce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return -(target * F.log_softmax(logits.float(), dim=-1)).sum(-1)


class Trainer:
    def __init__(self, model: nn.Module, cfg, device: str | torch.device = "cuda"):
        self.cfg = cfg
        self.device = torch.device(device)
        self.model = model.to(self.device).train()
        decay, no_decay = split_decay(self.model)
        fused = self.device.type == "cuda"
        self.opt = torch.optim.AdamW(
            [{"params": decay, "weight_decay": cfg["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}],
            lr=cfg["lr"],
            betas=tuple(cfg["betas"]),
            fused=fused,
        )
        self.ema = copy.deepcopy(self.model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.step = 0
        self.samples_seen = 0
        self.fwd = torch.compile(self.model, dynamic=False) if cfg.get("compile", False) and fused else self.model
        self.amp = self.device.type == "cuda"

    # ---------------------------------------------------------------- schedule
    def lr_at(self, step: int) -> float:
        lr = self.cfg["lr"]
        warm = self.cfg.get("warmup_steps", 0)
        if warm and step < warm:
            return lr * (step + 1) / warm
        total = self.cfg.get("total_steps", 0)
        frac = self.cfg.get("decay_frac", 0.15)
        if total and step > total * (1 - frac):
            t = min(1.0, (step - total * (1 - frac)) / max(1.0, total * frac))
            return lr * (0.1 ** t)  # 10× decay over the last `frac` of the run
        return lr

    # ---------------------------------------------------------------- step
    def losses(self, batch: dict, model=None):
        model = model or self.fwd
        boards = batch["boards"]
        planes = encode(boards)
        pi, opp = batch["pi"], batch["opp"]
        # random left-right mirror
        flip = torch.rand(planes.shape[0], device=planes.device) < 0.5
        planes = torch.where(flip[:, None, None, None], planes.flip(-1), planes)
        pi = torch.where(flip[:, None], pi.flip(-1), pi)
        opp = torch.where(flip[:, None], opp.flip(-1), opp)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            out = model(planes)
        pol = soft_ce(out["policy"], pi).mean()
        val = soft_ce(out["wdl"], batch["vt"]).mean()
        ho = batch["has_opp"].float()
        oppl = (soft_ce(out["opp"], opp) * ho).sum() / ho.sum().clamp(min=1.0)
        mll = F.smooth_l1_loss(out["ml"].float(), batch["ml"], beta=0.1)
        c = self.cfg
        total = pol + c["w_value"] * val + c["w_opp"] * oppl + c["w_ml"] * mll
        with torch.no_grad():
            ent = -(pi * torch.log(pi.clamp(min=1e-8))).sum(-1).mean()
        return total, {"loss": total.detach(), "policy": pol.detach(), "value": val.detach(), "opp": oppl.detach(), "ml": mll.detach(), "policy_kl": (pol - ent).detach()}

    def train_step(self, batch: dict) -> dict:
        lr = self.lr_at(self.step)
        for g in self.opt.param_groups:
            g["lr"] = lr
        loss, parts = self.losses(batch)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg["grad_clip"])
        self.opt.step()
        self.update_ema()
        self.step += 1
        self.samples_seen += batch["boards"].shape[0]
        parts["grad_norm"] = gn.detach()
        return parts

    @torch.no_grad()
    def update_ema(self):
        d = self.cfg["ema_decay"]
        # warm start: faster averaging early on
        d = min(d, (1 + self.step) / (10 + self.step))
        ep = [p for p in self.ema.parameters()]
        mp = [p.detach() for p in self.model.parameters()]
        torch._foreach_lerp_(ep, mp, 1.0 - d)
        for eb, mb in zip(self.ema.buffers(), self.model.buffers()):
            if eb.dtype.is_floating_point:
                eb.lerp_(mb, 1.0 - d)
            else:
                eb.copy_(mb)

    def ema_state(self) -> dict:
        return {k: v.detach().clone() for k, v in self.ema.state_dict().items()}

    # ---------------------------------------------------------------- persistence
    def state_dict(self) -> dict:
        return {
            "model": self.model.state_dict(),
            "ema": self.ema.state_dict(),
            "opt": self.opt.state_dict(),
            "step": self.step,
            "samples_seen": self.samples_seen,
        }

    def load_state_dict(self, sd: dict):
        self.model.load_state_dict(sd["model"])
        self.ema.load_state_dict(sd["ema"])
        self.opt.load_state_dict(sd["opt"])
        self.step = sd["step"]
        self.samples_seen = sd["samples_seen"]


def finite(x: float) -> bool:
    return not (math.isnan(x) or math.isinf(x))
