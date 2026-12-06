"""Reference per-expert FP8 E4M3 quantization for hybrid-fp8-nvfp4."""

from __future__ import annotations

import torch


@torch.no_grad()
def quantize_fp8_moe_3d(weight_ekn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[E, K, N]` MoE weight tensor to per-expert FP8 E4M3.

    Returns:
        (weight_u8 `[E, K, N]` raw float8_e4m3fn bytes, scale `[E]` float32 = amax / 448).
    """
    assert weight_ekn.ndim == 3
    scale = weight_ekn.float().abs().amax(dim=(1, 2)).clamp_min_(1e-12).div_(448.0)
    q = (weight_ekn.float() / scale[:, None, None]).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.view(torch.uint8).contiguous(), scale.contiguous()
