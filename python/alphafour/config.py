"""Run configuration: YAML files deep-merged over DEFAULTS. Plain nested dicts with attribute
access (`cfg.train.lr`)."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULTS: dict = {
    "name": "run",
    "seed": 0,
    "model": "resnet_s",
    # overrides for the Rust SearchParams used in self-play (see rust/core/src/mcts/params.rs)
    "search": {
        "full_visits": 600,
        "fast_visits": 100,
        "p_full": 0.25,
        "c_init": 2.0,
        "fpu_reduction": 0.25,
        "dirichlet_alpha": 1.0,
        "dirichlet_eps": 0.25,
        "temp_plies": 6,
        "temperature": 1.0,
        "prefix_prob": 0.5,
        "prefix_max": 8,
        "prefix_temp": 2.0,
        "tactics": True,
        "solver_bounds": True,
        "adjudicate": True,
        "tree_reuse": True,
    },
    "selfplay": {
        "games_per_group": 1024,
        "n_groups": 2,
        "threads": 6,
        "cache_log2": 22,
        "infer_compile": True,
        "infer_bucket": 128,
        "drain_every": 64,  # engine steps between drains
        "shard_samples": 65536,
    },
    "train": {
        "batch_size": 1024,
        "lr": 1.0e-3,
        "weight_decay": 0.01,
        "betas": [0.9, 0.99],
        "warmup_steps": 1000,
        "grad_clip": 1.0,
        "ema_decay": 0.999,
        "reuse": 4.0,
        "min_samples": 50000,
        "value_lambda": 0.5,
        "w_value": 1.0,
        "w_opp": 0.15,
        "w_ml": 0.05,
        "window": {"c": 150000, "alpha": 0.75, "beta": 0.4, "max": 3000000},
        "capacity": 4000000,
        "dedup": True,
        "dedup_new_weight": 0.8,
        "publish_every": 200,
        "total_steps": 0,  # 0 = open-ended (no final decay)
        "decay_frac": 0.15,
        "init_from": None,  # model file to initialise the weights (distillation / fine-tuning)
        # torch.compile of the training step gave NaN gradients (torch 2.7, bf16); eager is stable
        "compile": False,
    },
    "run": {
        "minutes": 70,
        "checkpoint_minutes": 10,
        "eval_minutes": 10,
        "log_seconds": 30,
        "eval_sets": ["data/eval/pons.npz", "data/eval/random.npz"],
        "eval_visits": [64],
        "eval_search_positions": 1000,
    },
}


class Cfg(dict):
    """dict with attribute access; nested dicts are wrapped on access."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Cfg(v) if isinstance(v, dict) and not isinstance(v, Cfg) else v

    def __setattr__(self, k, v):
        self[k] = v


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k not in ("model",):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> Cfg:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path) as f:
            user = yaml.safe_load(f) or {}
        # optional "base:" key pointing to another YAML file
        if "base" in user:
            basep = Path(path).parent / user.pop("base")
            cfg = dict(load_config(basep))
        cfg = deep_merge(cfg, user)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return Cfg(cfg)


def parse_overrides(items: list[str]) -> dict:
    """["train.lr=3e-4", "model=transformer_s"] → nested dict (values parsed as YAML)."""
    out: dict = {}
    for it in items or []:
        k, v = it.split("=", 1)
        d = out
        parts = k.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        val = yaml.safe_load(v)
        if isinstance(val, str):  # YAML 1.1 reads "5e-4" (no dot) as a string
            try:
                val = float(val)
            except ValueError:
                pass
        d[parts[-1]] = val
    return out
