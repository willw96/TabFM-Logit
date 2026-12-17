"""
Leave part of a Mac's GPU to the screen and other apps. macOS cannot reserve GPU
cores for a program, so this limits time instead: after each piece of GPU work the
program waits for it to finish and then pauses, so that the GPU works for it only
the given share of the time. Large attention calls are split into blocks of query
rows that take about ``piece`` seconds each, so that no single piece holds the GPU
for long. Predictions change only by rounding.
"""
import time

import torch
from torch.utils._python_dispatch import TorchDispatchMode

SDPA = torch.ops.aten.scaled_dot_product_attention.default


class GpuShare(TorchDispatchMode):
    def __init__(self, share, piece=0.04):
        super().__init__()
        self.share, self.piece = share, piece
        self.rate = 5e9     # attention cells per second, updated as it runs
        self.waiting = 0    # output elements since the last wait
        self.start = time.perf_counter()
        self.worst, self.worst_op, self.busy, self.paused = 0.0, "", 0.0, 0.0

    def settle(self, func):
        """Wait for the GPU, then pause in proportion to the time it worked."""
        torch.mps.synchronize()
        self.waiting = 0
        busy = time.perf_counter() - self.start
        # Copies of the weights onto the GPU wait for the disk, not for the GPU.
        if busy > self.worst and "copy" not in str(func):
            self.worst, self.worst_op = busy, str(func)
        if busy >= self.piece / 2:
            pause = busy * (1 - self.share) / self.share
            time.sleep(pause)
            self.busy += busy
            self.paused += pause
            self.start = time.perf_counter()

    def attention(self, func, q, k, v, kwargs):
        per_row = max(1, q[..., 0, 0].numel()) * k.shape[-2]
        out, i = [], 0
        while i < q.shape[-2]:
            rows = max(64, int(self.piece * self.rate / per_row))
            block = q.narrow(-2, i, min(rows, q.shape[-2] - i))
            torch.mps.synchronize()
            t = time.perf_counter()
            out.append(func(block, k, v, **kwargs))
            torch.mps.synchronize()
            rate = block.shape[-2] * per_row / (time.perf_counter() - t)
            self.rate = 0.7 * self.rate + 0.3 * min(rate, 4 * self.rate)
            i += block.shape[-2]
            self.settle(func)
        return out[0] if len(out) == 1 else torch.cat(out, dim=-2)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is SDPA and len(args) == 3 and args[0].device.type == "mps" and kwargs.get("attn_mask") is None \
                and not kwargs.get("is_causal") and not kwargs.get("dropout_p"):
            return self.attention(func, *args, kwargs)
        out = func(*args, **kwargs)
        if isinstance(out, torch.Tensor) and out.device.type == "mps":
            # Waiting after every small operation would cost more than the work itself.
            self.waiting += out.numel()
            if self.waiting >= 3e7:
                self.settle(func)
        return out
