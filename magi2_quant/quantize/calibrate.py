"""Multi-timestep activation statistics collector for MAGI-2 Preview & Refiner.

Attaches lightweight forward pre-hooks to linear / grouped-linear modules during
normal BF16 inference, records per-channel input absmax across denoising steps,
reduces across distributed ranks, and persists a compact `.pt` calibration file
consumed by `nvfp4-smooth-4over6` and `nvfp4-svdquant`.
"""

from __future__ import annotations

from typing import Iterable

import torch
import torch.distributed as dist
import torch.nn as nn


class ActivationCalibrator:
    """Collects per-input-channel activation absmax across forward passes."""

    def __init__(self, prefix: str = "") -> None:
        self.prefix = prefix
        self._stats: dict[str, torch.Tensor] = {}
        self._counts: dict[str, int] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def _record(self, key: str, x: torch.Tensor) -> None:
        if not isinstance(x, torch.Tensor) or x.numel() == 0:
            return
        k_in = x.shape[-1]
        cur = x.detach().reshape(-1, k_in).abs().amax(dim=0).float()
        if key not in self._stats:
            self._stats[key] = cur.clone()
            self._counts[key] = 1
        else:
            self._stats[key] = torch.maximum(self._stats[key], cur)
            self._counts[key] += 1

    def attach(
        self,
        model: nn.Module,
        target_class_names: Iterable[str] = ("GroupedLinearBase", "CustomGroupedLinear", "BaseLinear", "NativeMoELinear"),
    ) -> int:
        """Attach pre-hooks to all matching linear modules in `model`."""
        target_set = set(target_class_names)
        attached = 0
        for name, mod in model.named_modules():
            cls_names = {c.__name__ for c in type(mod).__mro__}
            if not (cls_names & target_set):
                continue
            weight_key = f"{self.prefix}{name}.weight"

            def _make_hook(k: str):
                def _hook(_module, args):
                    if args and isinstance(args[0], torch.Tensor):
                        self._record(k, args[0])
                return _hook

            self._handles.append(mod.register_forward_pre_hook(_make_hook(weight_key)))
            attached += 1
        return attached

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    @torch.no_grad()
    def finalize(self, reduce_distributed: bool = True) -> dict[str, torch.Tensor]:
        """All-reduce max across ranks and return CPU FP32 dict `{weight_key: absmax[K_in]}`."""
        out: dict[str, torch.Tensor] = {}
        keys = sorted(self._stats.keys())
        use_dist = reduce_distributed and dist.is_initialized() and dist.get_world_size() > 1
        for k in keys:
            t = self._stats[k]
            if use_dist:
                if not t.is_cuda:
                    t = t.cuda()
                dist.all_reduce(t, op=dist.ReduceOp.MAX)
            out[k] = t.cpu()
        return out

    def save(self, path: str, reduce_distributed: bool = True) -> dict[str, torch.Tensor]:
        stats = self.finalize(reduce_distributed=reduce_distributed)
        is_rank0 = (not dist.is_initialized()) or dist.get_rank() == 0
        if is_rank0:
            torch.save(stats, path)
        return stats
