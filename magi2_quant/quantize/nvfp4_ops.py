"""Core NVFP4 (FP4 E2M1 + FP8 E4M3 block-16 scales + FP32 global scale) operators.

Supports:
  - Standard RTN block-16 NVFP4 quantization
  - NVIDIA 4/6 Adaptive Block Scaling (minimizes per-block MSE between max=4 and max=6)
  - Automatic K-dimension and N-dimension zero-padding (e.g. Refiner down_proj K=10920 -> 10944)
  - Both `layout_128x4` (for FlashInfer mm_fp4 / svdquant_linear) and `layout_linear`
    (for fused Triton SM120 `tl.dot_scaled` MH-MoE)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

NVFP4_MAX_VAL = 6.0
FP8_E4M3_MAX_VAL = 448.0
NVFP4_GLOBAL_NUM = FP8_E4M3_MAX_VAL * NVFP4_MAX_VAL  # 2688.0

# Exact representable unsigned magnitudes in FP4 E2M1.
_E2M1_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


@dataclass
class PackedNVFP4Tensor:
    weight: torch.Tensor       # uint8 [..., N_pad, K_pad//2]
    scale: torch.Tensor        # uint8 (raw float8_e4m3fn bytes)
    global_scale: torch.Tensor # float32 scalar or [E] (inv_gs = 2688 / amax)
    orig_out: int
    orig_in: int
    pad_out: int
    pad_in: int
    sf_layout: str             # "128x4" or "linear"


def _round_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def _pad_2d(w: torch.Tensor, pad_n_to: int = 16, pad_k_to: int = 16) -> tuple[torch.Tensor, int, int]:
    n, k = w.shape
    n_pad = _round_up(n, pad_n_to)
    k_pad = _round_up(k, pad_k_to)
    if n_pad == n and k_pad == k:
        return w.contiguous(), n_pad, k_pad
    w_padded = F.pad(w, (0, k_pad - k, 0, n_pad - n), mode="constant", value=0.0)
    return w_padded.contiguous(), n_pad, k_pad


def _has_flashinfer_nvfp4() -> bool:
    try:
        import flashinfer
        return hasattr(flashinfer, "nvfp4_quantize")
    except ImportError:
        return False


def _quantize_nvfp4_2d_pytorch(
    w: torch.Tensor,
    inv_gs: torch.Tensor,
    use_4over6: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch linear-layout NVFP4 quantizer (reference & non-CUDA fallback)."""
    n, k = w.shape
    assert k % 16 == 0, f"K={k} must be divisible by 16"
    wf = w.float().view(n, k // 16, 16)
    bmax = wf.abs().amax(dim=-1)  # [N, K//16]

    lut = torch.tensor(_E2M1_LUT, device=w.device, dtype=torch.float32)

    def quant_with_target(target_max: float):
        s_raw = (bmax * (inv_gs / target_max)).clamp(max=FP8_E4M3_MAX_VAL)
        s_fp8 = s_raw.to(torch.float8_e4m3fn)
        s_f32 = s_fp8.float()
        inv_s = torch.where(s_f32 > 0, inv_gs / s_f32, torch.zeros_like(s_f32))
        norm = (wf * inv_s.unsqueeze(-1)).clamp(-6.0, 6.0)
        sign = (norm < 0).to(torch.uint8)
        abs_n = norm.abs()
        # Nearest representable E2M1 code (0..7)
        diffs = (abs_n.unsqueeze(-1) - lut).abs()
        code = diffs.argmin(dim=-1).to(torch.uint8)
        deq_mag = lut[code.long()]
        deq = torch.where(sign.bool(), -deq_mag, deq_mag) * (s_f32 / inv_gs).unsqueeze(-1)
        mse = (wf - deq).pow(2).mean(dim=-1)
        nibble = (sign << 3) | code
        return nibble, s_fp8, mse

    nib6, sf6, mse6 = quant_with_target(6.0)
    if use_4over6:
        nib4, sf4, mse4 = quant_with_target(4.0)
        pick4 = mse4 < mse6
        nibble = torch.where(pick4.unsqueeze(-1), nib4, nib6)
        sf_fp8 = torch.where(pick4, sf4, sf6)
    else:
        nibble, sf_fp8 = nib6, sf6

    nib_flat = nibble.view(n, k // 2, 2)
    packed = (nib_flat[..., 0] | (nib_flat[..., 1] << 4)).contiguous()
    return packed, sf_fp8.view(torch.uint8).contiguous()


@torch.no_grad()
def quantize_nvfp4_2d(
    weight: torch.Tensor,
    *,
    use_4over6: bool = True,
    sf_layout: str = "128x4",
    pad_n_to: int = 16,
    pad_k_to: int = 16,
) -> PackedNVFP4Tensor:
    """Quantize a 2D weight matrix [N_out, K_in] to NVFP4.

    Args:
        weight: 2D tensor [N_out, K_in] (BF16/FP16/FP32).
        use_4over6: Enable NVIDIA 4/6 Adaptive Block Scaling.
        sf_layout: `"128x4"` (for FlashInfer mm_fp4 / svdquant) or `"linear"`.
        pad_n_to: Align N_out upward to this multiple (16 for mm_fp4, 32 for svdquant).
        pad_k_to: Align K_in upward to this multiple (16 for mm_fp4, 32 for svdquant).
    """
    assert weight.ndim == 2, f"Expected 2D weight, got {tuple(weight.shape)}"
    orig_out, orig_in = weight.shape
    w_pad, pad_out, pad_in = _pad_2d(weight, pad_n_to=pad_n_to, pad_k_to=pad_k_to)

    amax = w_pad.abs().amax().float().clamp_min(1e-12)
    inv_gs = (NVFP4_GLOBAL_NUM / amax).to(device=w_pad.device, dtype=torch.float32)

    if w_pad.is_cuda and _has_flashinfer_nvfp4():
        import flashinfer

        w_bf16 = w_pad.to(torch.bfloat16) if w_pad.dtype != torch.bfloat16 else w_pad
        layout = (
            flashinfer.SfLayout.layout_128x4
            if sf_layout == "128x4"
            else flashinfer.SfLayout.layout_linear
        )
        cfg46 = flashinfer.NVFP44Over6Config() if use_4over6 else None
        q, sf = flashinfer.nvfp4_quantize(
            w_bf16, inv_gs, sfLayout=layout, nvfp4_4over6=cfg46
        )
        sf_u8 = sf.view(torch.uint8).contiguous()
        if sf_layout == "linear":
            sf_u8 = sf_u8.view(pad_out, pad_in // 16)
        return PackedNVFP4Tensor(
            weight=q.contiguous(),
            scale=sf_u8,
            global_scale=inv_gs.reshape(()),
            orig_out=orig_out,
            orig_in=orig_in,
            pad_out=pad_out,
            pad_in=pad_in,
            sf_layout=sf_layout,
        )

    q, sf_u8 = _quantize_nvfp4_2d_pytorch(w_pad, inv_gs, use_4over6=use_4over6)
    if sf_layout == "128x4":
        m, k_sf = sf_u8.shape
        m_pad = _round_up(m, 128)
        k_pad = _round_up(k_sf, 4)
        if m_pad != m or k_pad != k_sf:
            sf_pad = torch.zeros((m_pad, k_pad), dtype=torch.uint8, device=sf_u8.device)
            sf_pad[:m, :k_sf] = sf_u8
            sf_u8 = sf_pad
        sf_u8 = (
            sf_u8.view(m_pad // 128, 4, 32, k_pad // 4, 4)
            .permute(0, 3, 2, 1, 4)
            .contiguous()
            .view(-1)
        )
    elif sf_layout != "linear":
        raise ValueError(f"Unsupported sf_layout: {sf_layout!r}")
    return PackedNVFP4Tensor(
        weight=q,
        scale=sf_u8,
        global_scale=inv_gs.reshape(()),
        orig_out=orig_out,
        orig_in=orig_in,
        pad_out=pad_out,
        pad_in=pad_in,
        sf_layout=sf_layout,
    )


@torch.no_grad()
def quantize_nvfp4_moe_3d(
    weight_ekn: torch.Tensor,
    *,
    use_4over6: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a 3D MoE weight tensor `[E, K_in, N_out]` to per-expert linear NVFP4.

    Output layout matches our fused Triton SM120 `tl.dot_scaled` MH-MoE kernel:
      - `q`:  `[E, N_out, K_in // 2]` uint8
      - `sf`: `[E, N_out, K_in // 16]` uint8 (raw float8_e4m3fn bytes, linear layout)
      - `gs`: `[E]` float32 (per-expert inv_global_scale = 2688 / amax[e])
    """
    assert weight_ekn.ndim == 3, f"Expected 3D MoE tensor [E, K, N], got {tuple(weight_ekn.shape)}"
    e_cnt, k_in, n_out = weight_ekn.shape
    assert k_in % 16 == 0, f"MoE K_in={k_in} must be divisible by 16"

    w_nk = weight_ekn.transpose(1, 2).contiguous()  # [E, N_out, K_in]
    amax = w_nk.abs().amax(dim=(1, 2)).float().clamp_min(1e-12)
    inv_gs = (NVFP4_GLOBAL_NUM / amax).to(device=w_nk.device, dtype=torch.float32)

    if w_nk.is_cuda and _has_flashinfer_nvfp4():
        import flashinfer

        cfg46 = flashinfer.NVFP44Over6Config() if use_4over6 else None
        q_out = torch.empty((e_cnt, n_out, k_in // 2), device=w_nk.device, dtype=torch.uint8)
        sf_out = torch.empty((e_cnt, n_out, k_in // 16), device=w_nk.device, dtype=torch.uint8)
        for e in range(e_cnt):
            we = w_nk[e]
            if we.dtype != torch.bfloat16:
                we = we.to(torch.bfloat16)
            qe, sfe = flashinfer.nvfp4_quantize(
                we, inv_gs[e], sfLayout=flashinfer.SfLayout.layout_linear, nvfp4_4over6=cfg46
            )
            q_out[e].copy_(qe)
            sf_out[e].copy_(sfe.view(torch.uint8).view(n_out, k_in // 16))
        return q_out, sf_out, inv_gs

    q_list, sf_list = [], []
    for e in range(e_cnt):
        qe, sfe = _quantize_nvfp4_2d_pytorch(w_nk[e], inv_gs[e], use_4over6=use_4over6)
        q_list.append(qe)
        sf_list.append(sfe)
    return torch.stack(q_list, 0).contiguous(), torch.stack(sf_list, 0).contiguous(), inv_gs


@torch.no_grad()
def dequantize_nvfp4_linear(
    weight_q: torch.Tensor,
    scale_u8: torch.Tensor,
    inv_gs: torch.Tensor,
) -> torch.Tensor:
    """Dequantize a linear-layout NVFP4 tensor back to FP32 for verification or iterative SVD."""
    n, k_half = weight_q.shape
    k = k_half * 2
    lut = torch.tensor(_E2M1_LUT, device=weight_q.device, dtype=torch.float32)

    lo = weight_q & 0x0F
    hi = (weight_q >> 4) & 0x0F
    nibbles = torch.stack([lo, hi], dim=-1).view(n, k)
    sign = ((nibbles >> 3) & 1).bool()
    code = (nibbles & 0x07).long()
    vals = lut[code]
    vals = torch.where(sign, -vals, vals)

    sf_f32 = scale_u8.view(torch.float8_e4m3fn).float().view(n, k // 16)
    deq = vals.view(n, k // 16, 16) * (sf_f32 / inv_gs.float()).unsqueeze(-1)
    return deq.view(n, k)
