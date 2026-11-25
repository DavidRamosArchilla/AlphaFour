"""GPU inference for the batched engines.

The engines emit canonical (pos, mask) int64 pairs; we copy them into a static device buffer,
replay a CUDA graph (encode → model → pack) captured for the matching batch bucket, and copy
the packed [n, 11] float32 rows back into a pinned host buffer. Everything is asynchronous on
one stream; `launch` returns a CUDA event to synchronise on. Weight updates are in-place copies
so captured graphs stay valid.
"""

from __future__ import annotations

import contextlib
import copy

import numpy as np
import torch
import torch._dynamo

from .encoding import encode
from .models.heads import pack_outputs

NN_OUT = 11


class InferenceRunner:
    def __init__(
        self,
        model: torch.nn.Module,
        device: str | torch.device = "cuda",
        max_batch: int = 1024,
        bucket: int = 128,
        use_graphs: bool = True,
        amp: bool = True,
        compile: bool = False,
    ):
        self.device = torch.device(device)
        self.model = copy.deepcopy(model).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.is_cuda = self.device.type == "cuda"
        self.amp = amp and self.is_cuda
        self.buckets = list(range(bucket, max_batch + 1, bucket)) or [max_batch]
        if self.buckets[-1] != max_batch:
            self.buckets.append(max_batch)
        self.max_batch = max_batch
        self.fwd = self._forward
        if compile:
            # one specialisation per batch bucket
            torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
            if hasattr(torch._dynamo.config, "recompile_limit"):
                torch._dynamo.config.recompile_limit = max(64, torch._dynamo.config.recompile_limit)
            self.fwd = torch.compile(self._forward, dynamic=False)
        self.static_in = {b: torch.zeros(b, 2, dtype=torch.int64, device=self.device) for b in self.buckets}
        self.static_out = {b: torch.zeros(b, NN_OUT, dtype=torch.float32, device=self.device) for b in self.buckets}
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.use_graphs = use_graphs and self.is_cuda
        if self.use_graphs:
            self._capture()

    @torch.no_grad()
    def _forward(self, boards: torch.Tensor) -> torch.Tensor:
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if self.amp else contextlib.nullcontext()
        with ctx:
            out = self.model(encode(boards))
        return pack_outputs(out)

    def _capture(self):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for b in self.buckets:
                x = self.static_in[b]
                x.zero_()
                for _ in range(3):
                    self.static_out[b].copy_(self.fwd(x))
        torch.cuda.current_stream().wait_stream(s)
        for b in self.buckets:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self.static_out[b].copy_(self.fwd(self.static_in[b]))
            self.graphs[b] = g
        torch.cuda.synchronize()

    def bucket_for(self, n: int) -> int:
        for b in self.buckets:
            if b >= n:
                return b
        raise ValueError(f"batch {n} exceeds max_batch {self.max_batch}")

    @torch.no_grad()
    def load_state_dict(self, sd: dict):
        """In-place weight update (keeps CUDA graphs valid)."""
        own = self.model.state_dict()
        for k, v in sd.items():
            if k in own:
                own[k].copy_(v)

    def launch(self, host_in: torch.Tensor, host_out: torch.Tensor, n: int):
        """Asynchronously evaluate rows [0, n) of pinned `host_in` into pinned `host_out`.
        Returns a CUDA event (or None on CPU, where the call is synchronous)."""
        if n == 0:
            return None
        if not self.is_cuda:
            host_out[:n].copy_(self.fwd(host_in[:n]))
            return None
        chunks = []
        start = 0
        while start < n:
            m = min(n - start, self.max_batch)
            chunks.append((start, m))
            start += m
        for start, m in chunks:
            b = self.bucket_for(m)
            self.static_in[b][:m].copy_(host_in[start : start + m], non_blocking=True)
            if self.use_graphs:
                self.graphs[b].replay()
            else:
                self.static_out[b].copy_(self.fwd(self.static_in[b]))
            host_out[start : start + m].copy_(self.static_out[b][:m], non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        return ev

    def evaluate(self, boards: np.ndarray) -> np.ndarray:
        """Synchronous helper: int64 [N, 2] → float32 [N, 11]."""
        n = len(boards)
        out = np.zeros((n, NN_OUT), dtype=np.float32)
        for s in range(0, n, self.max_batch):
            chunk = torch.from_numpy(np.ascontiguousarray(boards[s : s + self.max_batch], dtype=np.int64))
            m = len(chunk)
            if self.is_cuda:
                b = self.bucket_for(m)
                self.static_in[b][:m].copy_(chunk.to(self.device))
                if self.use_graphs:
                    self.graphs[b].replay()
                else:
                    self.static_out[b].copy_(self.fwd(self.static_in[b]))
                out[s : s + m] = self.static_out[b][:m].cpu().numpy()
            else:
                out[s : s + m] = self.fwd(chunk).numpy()
        return out


def pinned(shape, dtype, enabled: bool = True) -> torch.Tensor:
    return torch.zeros(shape, dtype=dtype, pin_memory=enabled and torch.cuda.is_available())
