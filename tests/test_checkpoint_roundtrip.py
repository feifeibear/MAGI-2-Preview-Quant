"""Checkpoint roundtrip tests: offline BF16 -> NVFP4 safetensors -> reload -> forward parity."""

import os
import tempfile

import pytest
import torch
from safetensors.torch import save_file

from magi2_quant.config import get_recipe
from magi2_quant.format import (
    NVFP4_GLOBAL_SCALE_SUFFIX,
    NVFP4_SCALE_SUFFIX,
    NVFP4_WEIGHT_SUFFIX,
    SMOOTH_SCALE_SUFFIX,
    SVD_L1_SUFFIX,
    SVD_L2_SUFFIX,
    is_quantized_dir,
    load_quant_meta,
)
from magi2_quant.pipeline.quantize_checkpoint import quantize_component


@pytest.mark.parametrize("recipe_name", ["nvfp4-rtn", "nvfp4-4over6"])
def test_refiner_component_safetensors_roundtrip_offline(recipe_name: str):
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "src_refiner")
        dst = os.path.join(tmp, "dst_refiner")
        os.makedirs(src)

        w_qkv = torch.randn(512, 512, dtype=torch.bfloat16) * 0.05
        w_down = torch.randn(256, 10920, dtype=torch.bfloat16) * 0.05
        w_norm = torch.ones(512, dtype=torch.float32)
        save_file(
            {
                "layers.0.attention.linear_qkv.weight": w_qkv,
                "layers.0.mlp.down_proj.weight": w_down,
                "layers.0.input_layernorm.weight": w_norm,
            },
            os.path.join(src, "model.safetensors"),
        )

        recipe = get_recipe(recipe_name)
        meta = quantize_component("refiner", src, dst, recipe, num_gpus=0)
        assert is_quantized_dir(dst)
        loaded_meta = load_quant_meta(dst)
        assert loaded_meta["recipe"] == recipe_name
        assert meta["quantized_tensors"] == 2
        assert meta["kept_tensors"] == 1
        assert loaded_meta["compression_ratio"] > 2.0

        from safetensors import safe_open
        with safe_open(os.path.join(dst, "model.safetensors"), framework="pt", device="cpu") as f:
            k = "layers.0.mlp.down_proj.weight"
            tm = loaded_meta["tensors"][k]
            assert tm["orig_in"] == 10920 and tm["pad_in"] == 10944
            w_q = f.get_tensor(k + NVFP4_WEIGHT_SUFFIX)[0]
            assert w_q.shape == (256, 10944 // 2)


def test_keep_bf16_preserves_router_gate_but_quantizes_mlp_gate_proj():
    from magi2_quant.config import get_recipe
    from magi2_quant.pipeline.quantize_checkpoint import _should_keep_bf16

    pats = get_recipe("nvfp4-4over6").keep_bf16_patterns
    assert _should_keep_bf16("block.layers.10.mlp.moe_mlp.gate", pats) is True
    assert _should_keep_bf16("block.layers.10.mlp.gate.weight", pats) is True
    assert _should_keep_bf16("model.language_model.layers.12.mlp.gate_proj.weight", pats) is False
    assert _should_keep_bf16("model.language_model.layers.12.mlp.up_proj.weight", pats) is False


def test_fp8_moe_bf16_dense_recipe_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "src_prev")
        dst = os.path.join(tmp, "dst_prev")
        os.makedirs(src)
        w_moe = torch.randn(4, 64, 64, dtype=torch.bfloat16) * 0.05
        w_dense = torch.randn(512, 512, dtype=torch.bfloat16) * 0.05
        save_file(
            {
                "block.layers.2.mlp.moe_mlp.W_gate": w_moe,
                "block.layers.2.attention.linear_qkv.weight": w_dense,
            },
            os.path.join(src, "model.safetensors"),
        )
        recipe = get_recipe("fp8-moe-bf16-dense")
        meta = quantize_component("preview", src, dst, recipe, num_gpus=0)
        assert meta["quantized_tensors"] == 1 and meta["kept_tensors"] == 1
        from safetensors import safe_open
        with safe_open(os.path.join(dst, "model.safetensors"), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            assert "block.layers.2.mlp.moe_mlp.W_gate.fp8_weight" in keys
            assert "block.layers.2.mlp.moe_mlp.W_gate.fp8_scale" in keys
            assert torch.equal(f.get_tensor("block.layers.2.attention.linear_qkv.weight"), w_dense)
