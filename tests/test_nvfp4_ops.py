"""Unit tests for NVFP4 quantization operators (RTN, 4/6, SmoothQuant, SVDQuant, K-padding)."""

import pytest
import torch

from magi2_quant.quantize.nvfp4_ops import (
    dequantize_nvfp4_linear,
    quantize_nvfp4_2d,
    quantize_nvfp4_moe_3d,
)
from magi2_quant.quantize.smoothquant import apply_smoothquant_2d
from magi2_quant.quantize.svdquant import quantize_svdquant_2d


def test_nvfp4_linear_4over6_improves_mse():
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    w = torch.randn(512, 1024, device=dev, dtype=torch.bfloat16) * 0.1
    p_rtn = quantize_nvfp4_2d(w, use_4over6=False, sf_layout="linear")
    p_46 = quantize_nvfp4_2d(w, use_4over6=True, sf_layout="linear")

    d_rtn = dequantize_nvfp4_linear(p_rtn.weight, p_rtn.scale, p_rtn.global_scale)
    d_46 = dequantize_nvfp4_linear(p_46.weight, p_46.scale, p_46.global_scale)

    mse_rtn = (w.float() - d_rtn).pow(2).mean().item()
    mse_46 = (w.float() - d_46).pow(2).mean().item()
    assert mse_46 <= mse_rtn * 1.01, f"4/6 MSE {mse_46} should not exceed RTN {mse_rtn}"


def test_refiner_unaligned_k_and_n_padding():
    # Refiner down_proj K=10920 (not div by 16) and up_gate N=21840 (not div by 32)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    w_down = torch.randn(128, 10920, device=dev, dtype=torch.bfloat16) * 0.05
    p = quantize_nvfp4_2d(w_down, use_4over6=True, sf_layout="linear", pad_n_to=16, pad_k_to=16)
    assert p.orig_in == 10920 and p.pad_in == 10928
    assert p.weight.shape == (128, 10928 // 2)

    p32 = quantize_nvfp4_2d(w_down, use_4over6=True, sf_layout="linear", pad_n_to=32, pad_k_to=32)
    assert p32.pad_in == 10944


def test_moe_3d_packing_shapes():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    w = torch.randn(12, 256, 1280, device=dev, dtype=torch.bfloat16) * 0.05
    q, sf, gs = quantize_nvfp4_moe_3d(w, use_4over6=True)
    assert q.shape == (12, 1280, 128)
    assert sf.shape == (12, 1280, 16)
    assert gs.shape == (12,)


def test_svdquant_beats_rtn_on_outlier_matrix_offline():
    torch.manual_seed(1)
    w = torch.randn(256, 256, dtype=torch.bfloat16) * 0.05
    u = torch.randn(256, 8) * 0.25
    v = torch.randn(256, 8) * 0.25
    w = (w.float() + u @ v.T).to(torch.bfloat16)
    x = torch.randn(64, 256, dtype=torch.bfloat16)
    ref = x.float() @ w.float().T

    p_rtn = quantize_nvfp4_2d(w, use_4over6=False, sf_layout="linear")
    w_rtn = dequantize_nvfp4_linear(p_rtn.weight, p_rtn.scale, p_rtn.global_scale)
    y_rtn = x.float() @ w_rtn.T

    p_svd = quantize_svdquant_2d(w, act_absmax=x.abs().amax(dim=0), rank=32, n_iter=2, sf_layout="linear")
    w_res = dequantize_nvfp4_linear(p_svd.packed.weight, p_svd.packed.scale, p_svd.packed.global_scale)
    x_sm = x.float() * p_svd.inv_smooth_scale.float()[None, :]
    y_svd = x_sm @ w_res.T + (x_sm @ p_svd.svd_l2.float()) @ p_svd.svd_l1.float().T

    err_rtn = (y_rtn - ref).norm() / ref.norm()
    err_svd = (y_svd - ref).norm() / ref.norm()
    assert err_svd < err_rtn * 0.5, f"SVDQuant err {err_svd:.4f} not <0.5x RTN {err_rtn:.4f}"
