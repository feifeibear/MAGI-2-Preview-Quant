"""Iterative SmoothQuant + Rank-r SVDQuant + 4/6 NVFP4 decomposition.

Inspired by Nunchaku / SVDQuant and tailored for FlashInfer SM120's fused
CuTe-DSL `svdquant_linear`:
    W_smooth = W * diag(s) ≈ Q_nvfp4_4over6(W_smooth - L1 @ L2^T) + L1 @ L2^T

With `n_iter=2`:
  - Iteration 1 extracts the dominant top-r singular subspace of `W_smooth`
    into `(L1, L2)` and quantizes the smoother residual `R = W_smooth - L1 @ L2^T`.
  - Iteration 2 refines `(L1, L2)` on `W_smooth - dequant(Q(R))` to absorb the
    largest remaining NVFP4 quantization error modes, then re-quantizes the final
    residual with 4/6 adaptive block scaling.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from magi2_quant.quantize.nvfp4_ops import (
    PackedNVFP4Tensor,
    dequantize_nvfp4_linear,
    quantize_nvfp4_2d,
)
from magi2_quant.quantize.smoothquant import compute_smooth_scales


@dataclass
class PackedSVDQuantTensor:
    packed: PackedNVFP4Tensor
    inv_smooth_scale: torch.Tensor  # [K_pad] bfloat16 (applied to input x)
    svd_l1: torch.Tensor            # [N_pad, rank] bfloat16 (output projection)
    svd_l2: torch.Tensor            # [K_pad, rank] bfloat16 (input projection)
    rank: int


@torch.no_grad()
def _top_r_svd(mat_f32: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute rank-r factor `(L1, L2)` such that `L1 @ L2.T ≈ mat_f32`."""
    n, k = mat_f32.shape
    r = min(rank, n, k)
    u, s, v = torch.svd_lowrank(mat_f32, q=min(r + 8, min(n, k)), niter=4)
    u = u[:, :r]
    s = s[:r].clamp_min(0.0)
    v = v[:, :r]
    sqrt_s = s.sqrt()
    l1 = u * sqrt_s.unsqueeze(0)  # [N, r]
    l2 = v * sqrt_s.unsqueeze(0)  # [K, r]
    return l1, l2


@torch.no_grad()
def quantize_svdquant_2d(
    weight: torch.Tensor,
    act_absmax: torch.Tensor | None = None,
    *,
    rank: int = 32,
    alpha: float = 0.5,
    n_iter: int = 2,
    use_4over6: bool = True,
    sf_layout: str = "128x4",
    pad_n_to: int = 32,
    pad_k_to: int = 32,
) -> PackedSVDQuantTensor:
    """Decompose `[N_out, K_in]` into SmoothQuant + NVFP4 residual + BF16 rank-r branch.

    Default alignment `(pad_n_to=32, pad_k_to=32)` satisfies FlashInfer SM120's
    native `svdquant_linear` (CuTe-DSL) contract across all MAGI-2 Preview and
    Refiner linear layers (including Refiner `down_proj K=10920 -> 10944` and
    `up_gate N=21840 -> 21856`).
    """
    orig_out, orig_in = weight.shape
    s = compute_smooth_scales(weight, act_absmax, alpha=alpha)
    w_smooth = weight.float() * s.unsqueeze(0)  # [orig_out, orig_in] FP32

    l1, l2 = _top_r_svd(w_smooth, rank)
    residual = w_smooth - l1 @ l2.T

    if n_iter >= 2:
        # Quantize residual in linear layout to measure actual NVFP4 quantization error
        # and let the rank-r branch absorb the dominant error singular directions.
        tmp_lin = quantize_nvfp4_2d(
            residual.to(torch.bfloat16),
            use_4over6=use_4over6,
            sf_layout="linear",
            pad_n_to=16,
            pad_k_to=16,
        )
        deq_res = dequantize_nvfp4_linear(
            tmp_lin.weight, tmp_lin.scale, tmp_lin.global_scale
        )[:orig_out, :orig_in]
        l1, l2 = _top_r_svd(w_smooth - deq_res, rank)
        residual = w_smooth - l1 @ l2.T

    packed = quantize_nvfp4_2d(
        residual.to(torch.bfloat16),
        use_4over6=use_4over6,
        sf_layout=sf_layout,
        pad_n_to=pad_n_to,
        pad_k_to=pad_k_to,
    )

    # Pad L1, L2, and inv_smooth_scale to match (pad_out, pad_in).
    inv_s = (1.0 / s).to(torch.bfloat16)
    if packed.pad_in > orig_in:
        inv_s = torch.cat(
            [inv_s, torch.ones(packed.pad_in - orig_in, device=inv_s.device, dtype=torch.bfloat16)],
            dim=0,
        )
    l1_bf16 = l1.to(torch.bfloat16)
    l2_bf16 = l2.to(torch.bfloat16)
    if packed.pad_out > orig_out:
        l1_bf16 = F.pad(l1_bf16, (0, 0, 0, packed.pad_out - orig_out), value=0.0)
    if packed.pad_in > orig_in:
        l2_bf16 = F.pad(l2_bf16, (0, 0, 0, packed.pad_in - orig_in), value=0.0)

    return PackedSVDQuantTensor(
        packed=packed,
        inv_smooth_scale=inv_s.contiguous(),
        svd_l1=l1_bf16.contiguous(),
        svd_l2=l2_bf16.contiguous(),
        rank=l1_bf16.shape[1],
    )
