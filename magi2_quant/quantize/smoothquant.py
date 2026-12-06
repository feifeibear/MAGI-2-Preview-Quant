"""Activation-aware SmoothQuant channel migration for NVFP4 DiT layers."""

from __future__ import annotations

import torch

from magi2_quant.quantize.nvfp4_ops import PackedNVFP4Tensor, quantize_nvfp4_2d


@torch.no_grad()
def compute_smooth_scales(
    weight: torch.Tensor,
    act_absmax: torch.Tensor | None,
    *,
    alpha: float = 0.5,
    clip_min: float = 1e-2,
    clip_max: float = 1e2,
) -> torch.Tensor:
    """Compute per-input-channel SmoothQuant scale vector `s` of shape `[K_in]`.

    Forward equivalence:
        y = x @ W^T = (x / s) @ (W * s)^T
    We store `inv_smooth_scale = (1.0 / s)` for runtime `nvfp4_quantize_smooth`,
    while offline weight packing multiplies `W_smooth = W * s[None, :]`.
    """
    k_in = weight.shape[-1]
    if alpha <= 0.0:
        return torch.ones(k_in, device=weight.device, dtype=torch.float32)
    w_col_max = weight.float().abs().amax(dim=0).clamp_min(1e-5)

    if act_absmax is None:
        # Weight-only balancing fallback when calibration stats are absent.
        # Equalizes extreme weight column norms modestly (alpha=0 -> s = 1/w_max^0.25).
        s = w_col_max.pow(-0.25)
    else:
        a_max = act_absmax.to(device=weight.device, dtype=torch.float32)
        if a_max.numel() != k_in:
            raise ValueError(f"act_absmax length {a_max.numel()} != K_in {k_in}")
        a_max = a_max.clamp_min(1e-5)
        s = a_max.pow(alpha) / w_col_max.pow(1.0 - alpha)

    # Normalize geometric mean to 1.0 to keep global scale well-conditioned.
    s = s.clamp(min=clip_min, max=clip_max)
    log_mean = s.log().mean()
    s = (s / log_mean.exp()).clamp(min=clip_min, max=clip_max)
    return s.to(torch.float32)


@torch.no_grad()
def apply_smoothquant_2d(
    weight: torch.Tensor,
    act_absmax: torch.Tensor | None = None,
    *,
    alpha: float = 0.5,
    use_4over6: bool = True,
    sf_layout: str = "128x4",
    pad_n_to: int = 16,
    pad_k_to: int = 16,
) -> tuple[PackedNVFP4Tensor, torch.Tensor]:
    """Apply SmoothQuant migration + NVFP4 quantization to a 2D weight `[N_out, K_in]`.

    Returns:
        (packed_nvfp4, inv_smooth_scale_bf16) where `inv_smooth_scale` has shape `[K_pad]`
        (padded channels set to 1.0) so runtime directly passes it to
        `flashinfer.nvfp4_quantize_smooth(x, inv_smooth_scale, x_gs)`.
    """
    s = compute_smooth_scales(weight, act_absmax, alpha=alpha)
    w_smooth = (weight.float() * s.unsqueeze(0)).to(torch.bfloat16)

    packed = quantize_nvfp4_2d(
        w_smooth,
        use_4over6=use_4over6,
        sf_layout=sf_layout,
        pad_n_to=pad_n_to,
        pad_k_to=pad_k_to,
    )

    inv_s = (1.0 / s).to(torch.bfloat16)
    if packed.pad_in > packed.orig_in:
        pad = torch.ones(packed.pad_in - packed.orig_in, device=inv_s.device, dtype=torch.bfloat16)
        inv_s = torch.cat([inv_s, pad], dim=0)
    return packed, inv_s.contiguous()
