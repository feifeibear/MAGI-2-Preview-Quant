"""Quantization pipeline recipes and layer-level policy specifications."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

WeightFormat = Literal["bf16", "fp8", "nvfp4"]
QuantAlgorithm = Literal["none", "rtn", "4over6", "smooth_4over6", "svdquant_4over6", "fp8_per_expert"]
AttentionMode = Literal["fa2", "nvfp4-sm120"]


@dataclass
class ComponentPolicy:
    """Quantization policy for a logical group of weights."""

    weight_format: WeightFormat = "nvfp4"
    algorithm: QuantAlgorithm = "4over6"
    smooth_alpha: float = 0.5
    svd_rank: int = 32
    svd_iters: int = 2
    quantize_all_modalities: bool = True


@dataclass
class QuantRecipe:
    """End-to-end quantization recipe spanning all MAGI-2 components."""

    name: str
    description: str
    preview_moe: ComponentPolicy = field(default_factory=ComponentPolicy)
    preview_dense: ComponentPolicy = field(default_factory=ComponentPolicy)
    refiner_dense: ComponentPolicy = field(default_factory=ComponentPolicy)
    text_encoder: ComponentPolicy = field(default_factory=ComponentPolicy)
    default_attention: AttentionMode = "fa2"
    keep_bf16_patterns: tuple[str, ...] = (
        "norm",
        "router",
        ".gate",
        "mhc",
        "embed",
        "pre_adapter",
        "post_adapter",
        "final_linear",
        "time_embed",
        "cond",
        "bias",
        "sink",
        "rotary",
        "lm_head",
        "embed_tokens",
        "conv1d",
        "A_log",
        "dt_bias",
    )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["keep_bf16_patterns"] = list(self.keep_bf16_patterns)
        return d


BUILTIN_RECIPES: dict[str, QuantRecipe] = {
    "nvfp4-rtn": QuantRecipe(
        name="nvfp4-rtn",
        description=(
            "NVFP4-primary mixed precision RTN baseline (Preview MoE + Preview Dense + Refiner + Qwen3.5). "
            "Zero calibration, fastest offline packing, maximum compression (~3.6x)."
        ),
        preview_moe=ComponentPolicy(weight_format="nvfp4", algorithm="rtn"),
        preview_dense=ComponentPolicy(weight_format="nvfp4", algorithm="rtn"),
        refiner_dense=ComponentPolicy(weight_format="nvfp4", algorithm="rtn"),
        text_encoder=ComponentPolicy(weight_format="nvfp4", algorithm="rtn"),
        default_attention="fa2",
    ),
    "nvfp4-4over6": QuantRecipe(
        name="nvfp4-4over6",
        description=(
            "NVFP4-primary mixed precision with NVIDIA 4/6 Adaptive Block Scaling across all weights "
            "(Preview MoE + Preview Dense + Refiner + Qwen3.5). Zero calibration and zero "
            "inference overhead over RTN with strictly lower per-block MSE."
        ),
        preview_moe=ComponentPolicy(weight_format="nvfp4", algorithm="4over6"),
        preview_dense=ComponentPolicy(weight_format="nvfp4", algorithm="4over6"),
        refiner_dense=ComponentPolicy(weight_format="nvfp4", algorithm="4over6"),
        text_encoder=ComponentPolicy(weight_format="nvfp4", algorithm="4over6"),
        default_attention="fa2",
    ),
    "nvfp4-smooth-4over6": QuantRecipe(
        name="nvfp4-smooth-4over6",
        description=(
            "NVFP4-primary mixed precision with multi-timestep calibrated SmoothQuant channel migration "
            "+ 4/6 Adaptive Block Scaling on all DiT dense projections (Preview & Refiner) "
            "and 4/6 NVFP4 on Routed MoE + Qwen3.5."
        ),
        preview_moe=ComponentPolicy(weight_format="nvfp4", algorithm="4over6"),
        preview_dense=ComponentPolicy(weight_format="nvfp4", algorithm="smooth_4over6", smooth_alpha=0.5),
        refiner_dense=ComponentPolicy(weight_format="nvfp4", algorithm="smooth_4over6", smooth_alpha=0.5),
        text_encoder=ComponentPolicy(weight_format="nvfp4", algorithm="4over6"),
        default_attention="fa2",
    ),
    "nvfp4-svdquant": QuantRecipe(
        name="nvfp4-svdquant",
        description=(
            "Highest-fidelity full-model NVFP4 pipeline: Calibrated SmoothQuant + Rank-32 "
            "iterative SVDQuant low-rank BF16 residual + 4/6 NVFP4 (executed via native SM120 "
            "CuTe-DSL fused svdquant_linear) on all Preview & Refiner dense layers, paired with "
            "4/6 NVFP4 Routed MoE and 4/6 NVFP4 Qwen3.5."
        ),
        preview_moe=ComponentPolicy(weight_format="nvfp4", algorithm="4over6"),
        preview_dense=ComponentPolicy(
            weight_format="nvfp4",
            algorithm="svdquant_4over6",
            smooth_alpha=0.5,
            svd_rank=32,
            svd_iters=2,
        ),
        refiner_dense=ComponentPolicy(
            weight_format="nvfp4",
            algorithm="svdquant_4over6",
            smooth_alpha=0.5,
            svd_rank=32,
            svd_iters=2,
        ),
        text_encoder=ComponentPolicy(weight_format="nvfp4", algorithm="4over6"),
        default_attention="fa2",
    ),
    "nvfp4-svdquant-w": QuantRecipe(
        name="nvfp4-svdquant-w",
        description=(
            "Weight-space Rank-32 iterative SVDQuant + 4/6 NVFP4 (smooth_alpha=0.0, avoiding "
            "SmoothQuant block-16 distortion) on all Preview & Refiner dense layers, paired with "
            "4/6 NVFP4 Routed MoE and 4/6 NVFP4 Qwen3.5."
        ),
        preview_moe=ComponentPolicy(weight_format="nvfp4", algorithm="4over6"),
        preview_dense=ComponentPolicy(
            weight_format="nvfp4",
            algorithm="svdquant_4over6",
            smooth_alpha=0.0,
            svd_rank=32,
            svd_iters=2,
        ),
        refiner_dense=ComponentPolicy(
            weight_format="nvfp4",
            algorithm="svdquant_4over6",
            smooth_alpha=0.0,
            svd_rank=32,
            svd_iters=2,
        ),
        text_encoder=ComponentPolicy(weight_format="nvfp4", algorithm="4over6"),
        default_attention="fa2",
    ),
    "fp8-moe-bf16-dense": QuantRecipe(
        name="fp8-moe-bf16-dense",
        description=(
            "FP8 E4M3 per-expert Preview Routed MoE with Preview Dense, Refiner, and Qwen3.5 kept in exact BF16."
        ),
        preview_moe=ComponentPolicy(weight_format="fp8", algorithm="fp8_per_expert"),
        preview_dense=ComponentPolicy(weight_format="bf16", algorithm="none"),
        refiner_dense=ComponentPolicy(weight_format="bf16", algorithm="none"),
        text_encoder=ComponentPolicy(weight_format="bf16", algorithm="none"),
        default_attention="fa2",
    ),
    "hybrid-fp8-nvfp4": QuantRecipe(
        name="hybrid-fp8-nvfp4",
        description=(
            "Conservative quality reference: keeps Preview Routed MoE in per-expert FP8 E4M3 "
            "while accelerating Preview Dense, Refiner DiT (30 layers), and Qwen3.5 with "
            "calibrated SmoothQuant + 4/6 NVFP4."
        ),
        preview_moe=ComponentPolicy(weight_format="fp8", algorithm="fp8_per_expert"),
        preview_dense=ComponentPolicy(weight_format="nvfp4", algorithm="smooth_4over6", smooth_alpha=0.5),
        refiner_dense=ComponentPolicy(weight_format="nvfp4", algorithm="smooth_4over6", smooth_alpha=0.5),
        text_encoder=ComponentPolicy(weight_format="nvfp4", algorithm="4over6"),
        default_attention="fa2",
    ),
}


def get_recipe(name: str) -> QuantRecipe:
    if name not in BUILTIN_RECIPES:
        valid = ", ".join(sorted(BUILTIN_RECIPES))
        raise ValueError(f"Unknown quantization recipe {name!r}. Available: {valid}")
    return BUILTIN_RECIPES[name]
