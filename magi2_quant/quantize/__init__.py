"""Offline quantization algorithms for NVFP4 (RTN, 4/6, SmoothQuant, SVDQuant) and FP8."""

from magi2_quant.quantize.fp8_ops import quantize_fp8_moe_3d
from magi2_quant.quantize.nvfp4_ops import (
    dequantize_nvfp4_linear,
    quantize_nvfp4_2d,
    quantize_nvfp4_moe_3d,
)
from magi2_quant.quantize.smoothquant import apply_smoothquant_2d, compute_smooth_scales
from magi2_quant.quantize.svdquant import quantize_svdquant_2d

__all__ = [
    "quantize_nvfp4_2d",
    "quantize_nvfp4_moe_3d",
    "dequantize_nvfp4_linear",
    "compute_smooth_scales",
    "apply_smoothquant_2d",
    "quantize_svdquant_2d",
    "quantize_fp8_moe_3d",
]
