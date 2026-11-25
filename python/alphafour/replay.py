"""GPU-resident replay buffer with a KataGo-style growing window and optional transposition
deduplication (targets of repeated positions are blended instead of stored twice).

Stored per slot (canonical orientation): boards int64[2], policy target f16[7], opponent policy
f16[7] + flag, value target f16[3] (W/D/L, side to move), moves-left/42 f16.
"""

from __future__ import annotations

import numpy as np
import torch

from . import bitboard as bb
from .records import FLAG_FULL, FLAG_HAS_OPP, FLAG_PROVEN, SAMPLE_DTYPE


def katago_window(n_total: float, c: float, alpha: float, beta: float) -> float:
    if n_total <= c:
        return n_total
    return c * (1.0 + beta * ((n_total / c) ** alpha - 1.0) / alpha)


def targets_from_samples(s: np.ndarray, value_lambda: float):
    """Compute (cpos, cmask, key, pi, opp, has_opp, vt, ml) in canonical orientation."""
    cpos, cmask, key, mir = bb.canonical(s["pos"], s["mask"])
    vis = s["visits"].astype(np.float32)
    pi = vis / np.maximum(vis.sum(1, keepdims=True), 1.0)
    ovis = s["opp_visits"].astype(np.float32)
    opp = ovis / np.maximum(ovis.sum(1, keepdims=True), 1.0)
    has_opp = (s["flags"] & FLAG_HAS_OPP) != 0
    pi[mir] = pi[mir, ::-1]
    opp[mir] = opp[mir, ::-1]
    z = np.zeros((len(s), 3), np.float32)
    o = s["outcome"].astype(np.int64)
    z[o == 1, 0] = 1.0
    z[o == 0, 1] = 1.0
    z[o == -1, 2] = 1.0
    q = s["search_wdl"].astype(np.float32) / 65535.0
    q /= np.maximum(q.sum(1, keepdims=True), 1e-6)
    vt = (1.0 - value_lambda) * z + value_lambda * q
    proven = (s["flags"] & FLAG_PROVEN) != 0
    vt[proven] = q[proven]  # exact result
    ml = s["moves_left"].astype(np.float32) / 42.0
    return cpos, cmask, key, pi, opp, has_opp, vt, ml


class ReplayBuffer:
    def __init__(
        self,
        capacity: int,
        device: str | torch.device = "cuda",
        value_lambda: float = 0.5,
        dedup: bool = True,
        dedup_new_weight: float = 0.8,
        window: dict | None = None,
        seed: int = 0,
    ):
        self.cap = int(capacity)
        self.device = torch.device(device)
        self.value_lambda = value_lambda
        self.dedup = dedup
        self.w_new = dedup_new_weight
        self.window_cfg = dict(window or {"c": 150000, "alpha": 0.75, "beta": 0.4, "max": 3000000})
        d = self.device
        self.boards = torch.zeros(self.cap, 2, dtype=torch.int64, device=d)
        self.pi = torch.zeros(self.cap, 7, dtype=torch.float16, device=d)
        self.opp = torch.zeros(self.cap, 7, dtype=torch.float16, device=d)
        self.has_opp = torch.zeros(self.cap, dtype=torch.bool, device=d)
        self.vt = torch.zeros(self.cap, 3, dtype=torch.float16, device=d)
        self.ml = torch.zeros(self.cap, dtype=torch.float16, device=d)
        self.head = 0  # next slot to write
        self.size = 0
        self.total = 0  # samples ingested (counting duplicates)
        self.slot_key = np.full(self.cap, -1, dtype=np.int64)
        self.key_to_slot: dict[int, int] = {}
        self.gen = torch.Generator(device=d)
        self.gen.manual_seed(seed)

    # ------------------------------------------------------------------ ingest
    def window(self) -> int:
        w = katago_window(self.total, self.window_cfg["c"], self.window_cfg["alpha"], self.window_cfg["beta"])
        return int(max(1, min(w, self.window_cfg.get("max", self.cap), self.size)))

    def _age(self, slots: np.ndarray) -> np.ndarray:
        return (self.head - 1 - slots) % self.cap

    def add(self, samples: np.ndarray) -> int:
        """Ingest structured samples (SAMPLE_DTYPE). Returns the number of used samples."""
        assert samples.dtype == SAMPLE_DTYPE
        s = samples[(samples["flags"] & FLAG_FULL) != 0]
        n = len(s)
        if n == 0:
            return 0
        cpos, cmask, key, pi, opp, has_opp, vt, ml = targets_from_samples(s, self.value_lambda)
        key = key.astype(np.int64)
        if self.dedup:
            uniq, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
            m = len(uniq)
            first = np.zeros(m, dtype=np.int64)
            first[inv[::-1]] = np.arange(n)[::-1]

            def agg(x):
                out = np.zeros((m,) + x.shape[1:], np.float32)
                np.add.at(out, inv, x)
                return out / counts.reshape((-1,) + (1,) * (x.ndim - 1))

            pi_u, vt_u, ml_u = agg(pi), agg(vt), agg(ml)
            opp_cnt = np.zeros(m, np.float32)
            np.add.at(opp_cnt, inv, has_opp.astype(np.float32))
            opp_u = np.zeros((m, 7), np.float32)
            np.add.at(opp_u, inv, opp * has_opp[:, None])
            opp_u /= np.maximum(opp_cnt, 1.0)[:, None]
            has_opp_u = opp_cnt > 0
            cpos_u, cmask_u = cpos[first], cmask[first]
            # existing, still-in-window slots get blended; others get fresh slots
            win = self.window()
            slots = np.array([self.key_to_slot.get(int(k), -1) for k in uniq], dtype=np.int64)
            valid = slots >= 0
            if valid.any():
                vs = slots[valid]
                ok = (self.slot_key[vs] == uniq[valid]) & (self._age(vs) < win)
                idx_valid = np.nonzero(valid)[0]
                valid[idx_valid[~ok]] = False
            blend = np.nonzero(valid)[0]
            fresh = np.nonzero(~valid)[0]
            if len(blend):
                self._blend(slots[blend], pi_u[blend], opp_u[blend], has_opp_u[blend], vt_u[blend], ml_u[blend])
            if len(fresh):
                self._append(cpos_u[fresh], cmask_u[fresh], uniq[fresh], pi_u[fresh], opp_u[fresh], has_opp_u[fresh], vt_u[fresh], ml_u[fresh])
        else:
            self._append(cpos, cmask, key, pi, opp, has_opp, vt, ml)
        self.total += n
        return n

    def _t(self, x, dtype):
        return torch.as_tensor(np.ascontiguousarray(x)).to(self.device, dtype=dtype, non_blocking=False)

    def _blend(self, slots, pi, opp, has_opp, vt, ml):
        w = self.w_new
        idx = self._t(slots, torch.int64)
        self.pi[idx] = ((1 - w) * self.pi[idx].float() + w * self._t(pi, torch.float32)).half()
        self.vt[idx] = ((1 - w) * self.vt[idx].float() + w * self._t(vt, torch.float32)).half()
        self.ml[idx] = ((1 - w) * self.ml[idx].float() + w * self._t(ml, torch.float32)).half()
        ho = self._t(has_opp, torch.bool)
        old_ho = self.has_opp[idx]
        new_opp = torch.where(
            (ho & old_ho)[:, None],
            (1 - w) * self.opp[idx].float() + w * self._t(opp, torch.float32),
            torch.where(ho[:, None], self._t(opp, torch.float32), self.opp[idx].float()),
        )
        self.opp[idx] = new_opp.half()
        self.has_opp[idx] = ho | old_ho

    def _append(self, cpos, cmask, keys, pi, opp, has_opp, vt, ml):
        n = len(keys)
        if n > self.cap:
            sl = slice(n - self.cap, n)
            cpos, cmask, keys, pi, opp, has_opp, vt, ml = (a[sl] for a in (cpos, cmask, keys, pi, opp, has_opp, vt, ml))
            n = self.cap
        slots = (self.head + np.arange(n)) % self.cap
        if self.dedup:
            old = self.slot_key[slots]
            for s_, k in zip(slots[old >= 0], old[old >= 0]):
                if self.key_to_slot.get(int(k)) == int(s_):
                    del self.key_to_slot[int(k)]
            self.slot_key[slots] = keys
            for s_, k in zip(slots, keys):
                self.key_to_slot[int(k)] = int(s_)
        idx = self._t(slots, torch.int64)
        boards = np.stack([cpos.astype(np.int64), cmask.astype(np.int64)], 1)
        self.boards[idx] = self._t(boards, torch.int64)
        self.pi[idx] = self._t(pi, torch.float16)
        self.opp[idx] = self._t(opp, torch.float16)
        self.has_opp[idx] = self._t(has_opp, torch.bool)
        self.vt[idx] = self._t(vt, torch.float16)
        self.ml[idx] = self._t(ml, torch.float16)
        self.head = int((self.head + n) % self.cap)
        self.size = int(min(self.cap, self.size + n))

    # ------------------------------------------------------------------ sample
    def sample(self, batch: int) -> dict:
        w = self.window()
        off = torch.randint(0, w, (batch,), device=self.device, generator=self.gen)
        idx = (self.head - 1 - off) % self.cap
        return {
            "boards": self.boards[idx],
            "pi": self.pi[idx].float(),
            "opp": self.opp[idx].float(),
            "has_opp": self.has_opp[idx],
            "vt": self.vt[idx].float(),
            "ml": self.ml[idx].float(),
        }

    def state(self) -> dict:
        return {"total": self.total, "size": self.size, "head": self.head}
