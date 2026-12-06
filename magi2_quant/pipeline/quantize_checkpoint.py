"""Offline multi-GPU BF16 -> NVFP4/FP8 sharded safetensors converter for MAGI-2.

Converts a raw BF16 MAGI-2 checkpoint root (`preview/`, `refiner/`, `text_encoder/`,
plus symlinked VAEs & configs) into a self-describing, pre-packed quantized checkpoint
directory that drops directly into `MAGI2_CKPT_ROOT`.

Supports multi-GPU shard parallelism (`--num-gpus 8`) so the entire ~149.6B-parameter
checkpoint quantizes in ~1–2 minutes on 8x SM120 GPUs.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from magi2_quant.config import ComponentPolicy, QuantRecipe, get_recipe
from magi2_quant.format import (
    FP8_SCALE_SUFFIX,
    FP8_WEIGHT_SUFFIX,
    NVFP4_GLOBAL_SCALE_SUFFIX,
    NVFP4_SCALE_SUFFIX,
    NVFP4_WEIGHT_SUFFIX,
    QUANT_FORMAT_VERSION,
    SMOOTH_SCALE_SUFFIX,
    SVD_L1_SUFFIX,
    SVD_L2_SUFFIX,
    save_quant_manifest,
    save_quant_meta,
)
from magi2_quant.quantize.fp8_ops import quantize_fp8_moe_3d
from magi2_quant.quantize.nvfp4_ops import quantize_nvfp4_2d, quantize_nvfp4_moe_3d
from magi2_quant.quantize.smoothquant import apply_smoothquant_2d
from magi2_quant.quantize.svdquant import quantize_svdquant_2d


def _should_keep_bf16(key: str, patterns: tuple[str, ...]) -> bool:
    low = key.lower()
    for p in patterns:
        pl = p.lower()
        if pl == ".gate":
            # Match exact MoE router gate segments (e.g. "moe_mlp.gate" or "moe.gate.weight"),
            # NEVER FFN gate projections like "mlp.gate_proj.weight".
            if low.endswith(".gate") or ".gate." in low:
                return True
        elif pl in low:
            return True
    return False


def _infer_num_experts_2d(component: str, key: str, tensor: torch.Tensor) -> int:
    """Infer modality/expert row multiplier `E` for Preview GroupedLinearBase weights.

    In MAGI-2 Preview:
      - Multimodal layers (`0, 1, 38, 39`) or `modality_shared_mlp` stack `E` modality
        experts vertically into `[E * out_features, in_features]`:
          - `linear_qkv`: video+audio+text (or video+text) with out_features = 9216 or 4096.
          - `linear_proj`, `linear_fc2`: out_features = 3072.
          - `linear_fc1` (mm_layers): out_features = 16384 or 2560.
      - Standard single-modality linear layers have `E = 1`.
    We read exact `num_experts` from the model config when available, or deduce cleanly
    from Preview's fixed `hidden_size = 3072` & `modality_count`.
    """
    out_dim, in_dim = tensor.shape
    if component == "refiner":
        # Exact MAGI-2 Refiner NativeMoELinear 3-modality expert layouts (4 multimodal layers):
        #   attention.linear_proj: (12288, 4096) -> E=3, out=4096
        #   attention.linear_qkv:  (18432, 4096) -> E=3, out=6144
        #   mlp.down_proj:         (12288, 10920) -> E=3, out=4096
        #   mlp.up_gate_proj:      (65520, 4096) -> E=3, out=21840
        if key.endswith((".attention.linear_proj.weight", ".mlp.down_proj.weight")):
            if out_dim > 4096 and out_dim % 4096 == 0:
                return out_dim // 4096
        if key.endswith(".attention.linear_qkv.weight"):
            if out_dim > 6144 and out_dim % 6144 == 0:
                return out_dim // 6144
        if key.endswith(".mlp.up_gate_proj.weight"):
            if out_dim > 21840 and out_dim % 21840 == 0:
                return out_dim // 21840
        return 1
    if component != "preview":
        return 1
    # Exact MAGI-2 Preview GroupedLinearBase 3-modality expert layouts:
    #   attention.linear_proj: (9216, 3072) -> E=3, out=3072
    #   attention.linear_qkv:  (27648, 3072) -> E=3, out=9216
    #   mlp.down_proj:         (9216, 8192) -> E=3, out=3072
    #   mlp.up_gate_proj:      (49152, 3072) -> E=3, out=16384
    #   mlp.modality_specific_shared_expert_fc1: (7680, 3072) -> E=3, out=2560
    #   mlp.modality_specific_shared_expert_fc2: (9216, 1280) -> E=3, out=3072
    if key.endswith((
        ".attention.linear_proj.weight",
        ".mlp.down_proj.weight",
        ".mlp.modality_specific_shared_expert_fc2.weight",
    )):
        if out_dim > 3072 and out_dim % 3072 == 0:
            return out_dim // 3072
    if key.endswith(".attention.linear_qkv.weight"):
        if out_dim > 9216 and out_dim % 9216 == 0:
            return out_dim // 9216
    if key.endswith(".mlp.up_gate_proj.weight"):
        if out_dim > 16384 and out_dim % 16384 == 0:
            return out_dim // 16384
    if key.endswith(".mlp.modality_specific_shared_expert_fc1.weight"):
        if out_dim > 2560 and out_dim % 2560 == 0:
            return out_dim // 2560
    return 1


def _quantize_2d_grouped(
    tensor: torch.Tensor,
    num_experts: int,
    policy: ComponentPolicy,
    act_absmax: torch.Tensor | None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Quantize a `[E * N_out, K_in]` dense/grouped linear weight into packed NVFP4 tensors."""
    total_out, orig_in = tensor.shape
    orig_out = total_out // num_experts
    w_3d = tensor.view(num_experts, orig_out, orig_in)

    alg = policy.algorithm
    use_4over6 = alg in ("4over6", "smooth_4over6", "svdquant_4over6")
    # SM120 CUTLASS mm_fp4 and CuTe-DSL svdquant_linear both require 32-element alignment on K/N
    pad_align = 32

    wq_list, wsf_list, wgs_list = [], [], []
    sm_list, l1_list, l2_list = [], [], []
    pad_out = pad_in = 0

    for e in range(num_experts):
        we = w_3d[e]
        if alg == "svdquant_4over6":
            res = quantize_svdquant_2d(
                we,
                act_absmax=act_absmax,
                rank=policy.svd_rank,
                alpha=policy.smooth_alpha,
                n_iter=policy.svd_iters,
                use_4over6=True,
                sf_layout="128x4",
                pad_n_to=pad_align,
                pad_k_to=pad_align,
            )
            p = res.packed
            wq_list.append(p.weight)
            wsf_list.append(p.scale)
            wgs_list.append(p.global_scale)
            sm_list.append(res.inv_smooth_scale)
            l1_list.append(res.svd_l1)
            l2_list.append(res.svd_l2)
            pad_out, pad_in = p.pad_out, p.pad_in
        elif alg == "smooth_4over6":
            p, inv_s = apply_smoothquant_2d(
                we,
                act_absmax=act_absmax,
                alpha=policy.smooth_alpha,
                use_4over6=True,
                sf_layout="128x4",
                pad_n_to=pad_align,
                pad_k_to=pad_align,
            )
            wq_list.append(p.weight)
            wsf_list.append(p.scale)
            wgs_list.append(p.global_scale)
            sm_list.append(inv_s)
            pad_out, pad_in = p.pad_out, p.pad_in
        else:
            p = quantize_nvfp4_2d(
                we,
                use_4over6=use_4over6,
                sf_layout="128x4",
                pad_n_to=pad_align,
                pad_k_to=pad_align,
            )
            wq_list.append(p.weight)
            wsf_list.append(p.scale)
            wgs_list.append(p.global_scale)
            pad_out, pad_in = p.pad_out, p.pad_in

    out_tensors = {
        NVFP4_WEIGHT_SUFFIX: torch.stack(wq_list, 0).cpu().contiguous(),
        NVFP4_SCALE_SUFFIX: torch.stack(wsf_list, 0).cpu().contiguous(),
        NVFP4_GLOBAL_SCALE_SUFFIX: torch.stack(wgs_list, 0).cpu().contiguous(),
    }
    if sm_list:
        out_tensors[SMOOTH_SCALE_SUFFIX] = torch.stack(sm_list, 0).cpu().contiguous()
    if l1_list:
        out_tensors[SVD_L1_SUFFIX] = torch.stack(l1_list, 0).cpu().contiguous()
        out_tensors[SVD_L2_SUFFIX] = torch.stack(l2_list, 0).cpu().contiguous()

    meta = {
        "format": "nvfp4_linear",
        "algorithm": alg,
        "num_experts": num_experts,
        "orig_shape": [total_out, orig_in],
        "orig_out": orig_out,
        "orig_in": orig_in,
        "pad_out": pad_out,
        "pad_in": pad_in,
        "sf_layout": "128x4",
        "has_smooth": bool(sm_list),
        "has_svd": bool(l1_list),
        "svd_rank": policy.svd_rank if l1_list else 0,
    }
    return out_tensors, meta


def _worker_quantize_shards(args: tuple) -> dict[str, Any]:
    """Worker process: quantizes assigned safetensors shards on one GPU."""
    (
        gpu_id,
        component,
        shard_list,
        src_dir,
        dst_dir,
        recipe_name,
        calib_path,
        expert_count_map,
    ) = args

    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    recipe = get_recipe(recipe_name)
    calib: dict[str, torch.Tensor] = {}
    if calib_path and os.path.isfile(calib_path):
        calib = torch.load(calib_path, map_location="cpu", weights_only=True)

    weight_map_part: dict[str, str] = {}
    tensor_meta_part: dict[str, dict[str, Any]] = {}
    stats = {"bf16_bytes": 0, "quant_bytes": 0, "quantized_tensors": 0, "kept_tensors": 0}

    for shard_name in shard_list:
        src_path = os.path.join(src_dir, shard_name)
        dst_path = os.path.join(dst_dir, shard_name)
        out_sd: dict[str, torch.Tensor] = {}

        with safe_open(src_path, framework="pt", device="cpu") as f:
            keys = list(f.keys())
            for key in keys:
                # For Qwen3.5 text_encoder, skip unused vision tower / mtp / lm_head tensors
                if component == "text_encoder" and not key.startswith("model.language_model."):
                    t_skip = f.get_tensor(key)
                    stats["bf16_bytes"] += t_skip.numel() * t_skip.element_size()
                    continue
                t = f.get_tensor(key)
                stats["bf16_bytes"] += t.numel() * t.element_size()

                is_moe_weight = (
                    component == "preview"
                    and ".moe_mlp." in key
                    and key.endswith((".W_gate", ".W_up", ".W_down"))
                    and t.ndim == 3
                )

                if is_moe_weight:
                    pol = recipe.preview_moe
                    t_dev = t.to(device)
                    if pol.weight_format == "nvfp4":
                        use_46 = pol.algorithm != "rtn"
                        q, sf, gs = quantize_nvfp4_moe_3d(t_dev, use_4over6=use_46)
                        out_sd[key + NVFP4_WEIGHT_SUFFIX] = q.cpu()
                        out_sd[key + NVFP4_SCALE_SUFFIX] = sf.cpu()
                        out_sd[key + NVFP4_GLOBAL_SCALE_SUFFIX] = gs.cpu()
                        tensor_meta_part[key] = {
                            "format": "nvfp4_moe",
                            "algorithm": pol.algorithm,
                            "orig_shape": list(t.shape),
                            "sf_layout": "linear",
                        }
                        stats["quantized_tensors"] += 1
                    elif pol.weight_format == "fp8":
                        q_u8, sc = quantize_fp8_moe_3d(t_dev)
                        out_sd[key + FP8_WEIGHT_SUFFIX] = q_u8.cpu()
                        out_sd[key + FP8_SCALE_SUFFIX] = sc.cpu()
                        tensor_meta_part[key] = {
                            "format": "fp8_moe",
                            "algorithm": pol.algorithm,
                            "orig_shape": list(t.shape),
                        }
                        stats["quantized_tensors"] += 1
                    else:
                        out_sd[key] = t
                        stats["kept_tensors"] += 1
                    del t_dev
                    continue

                # Dense 2D Linear weights across preview, refiner, text_encoder
                pol = (
                    recipe.preview_dense
                    if component == "preview"
                    else recipe.refiner_dense
                    if component == "refiner"
                    else recipe.text_encoder
                )
                can_quantize_2d = (
                    pol.weight_format == "nvfp4"
                    and t.ndim == 2
                    and key.endswith(".weight")
                    and not _should_keep_bf16(key, recipe.keep_bf16_patterns)
                    and min(t.shape) >= 256
                )
                if can_quantize_2d:
                    num_exp = expert_count_map.get(key) or _infer_num_experts_2d(component, key, t)
                    # Lookup calibration stat with component prefix or raw key
                    act_stat = calib.get(f"{component}.{key}")
                    if act_stat is None:
                        act_stat = calib.get(key)
                    t_dev = t.to(device)
                    packed_dict, meta = _quantize_2d_grouped(t_dev, num_exp, pol, act_stat)
                    for sfx, val in packed_dict.items():
                        out_sd[key + sfx] = val
                    tensor_meta_part[key] = meta
                    stats["quantized_tensors"] += 1
                    del t_dev
                else:
                    out_sd[key] = t
                    stats["kept_tensors"] += 1

        if out_sd:
            for k, v in out_sd.items():
                stats["quant_bytes"] += v.numel() * v.element_size()
                weight_map_part[k] = shard_name
            save_file(out_sd, dst_path)
        del out_sd
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "weight_map": weight_map_part,
        "tensor_meta": tensor_meta_part,
        "stats": stats,
    }


def _copy_non_weight_files(src_dir: str, dst_dir: str) -> None:
    os.makedirs(dst_dir, exist_ok=True)
    for entry in os.listdir(src_dir):
        if entry.endswith(".safetensors") or entry == "model.safetensors.index.json":
            continue
        s = os.path.join(src_dir, entry)
        d = os.path.join(dst_dir, entry)
        if os.path.isdir(s):
            if not os.path.exists(d):
                shutil.copytree(s, d)
        else:
            shutil.copy2(s, d)


def _list_shards(src_dir: str) -> tuple[list[str], bool]:
    idx_path = os.path.join(src_dir, "model.safetensors.index.json")
    if os.path.isfile(idx_path):
        with open(idx_path, "r", encoding="utf-8") as f:
            wm = json.load(f)["weight_map"]
        shards = sorted(set(wm.values()))
        return shards, True
    single = os.path.join(src_dir, "model.safetensors")
    if os.path.isfile(single):
        return ["model.safetensors"], False
    raise FileNotFoundError(f"No safetensors found in {src_dir}")


def quantize_component(
    component: str,
    src_dir: str,
    dst_dir: str,
    recipe: QuantRecipe,
    *,
    num_gpus: int = 1,
    calib_path: str | None = None,
    expert_count_map: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Quantize one MAGI-2 component directory (`preview`, `refiner`, or `text_encoder`)."""
    t0 = time.perf_counter()
    os.makedirs(dst_dir, exist_ok=True)
    _copy_non_weight_files(src_dir, dst_dir)

    shards, has_index = _list_shards(src_dir)
    n_workers = max(1, min(num_gpus, len(shards)))
    buckets: list[list[str]] = [[] for _ in range(n_workers)]
    for i, sh in enumerate(shards):
        buckets[i % n_workers].append(sh)

    expert_map = expert_count_map or {}
    tasks = [
        (wid, component, buckets[wid], src_dir, dst_dir, recipe.name, calib_path, expert_map)
        for wid in range(n_workers)
    ]

    if n_workers == 1:
        results = [_worker_quantize_shards(tasks[0])]
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            results = list(ex.map(_worker_quantize_shards, tasks))

    full_weight_map: dict[str, str] = {}
    full_tensor_meta: dict[str, dict[str, Any]] = {}
    agg = {"bf16_bytes": 0, "quant_bytes": 0, "quantized_tensors": 0, "kept_tensors": 0}
    for r in results:
        full_weight_map.update(r["weight_map"])
        full_tensor_meta.update(r["tensor_meta"])
        for k in agg:
            agg[k] += r["stats"][k]

    if has_index:
        index_obj = {
            "metadata": {"total_size": agg["quant_bytes"]},
            "weight_map": dict(sorted(full_weight_map.items())),
        }
        with open(os.path.join(dst_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
            json.dump(index_obj, f, indent=2)

    elapsed = time.perf_counter() - t0
    ratio = agg["bf16_bytes"] / max(agg["quant_bytes"], 1)
    comp_meta = {
        "format_version": QUANT_FORMAT_VERSION,
        "recipe": recipe.name,
        "component": component,
        "bf16_bytes": agg["bf16_bytes"],
        "quant_bytes": agg["quant_bytes"],
        "compression_ratio": round(ratio, 3),
        "quantized_tensors": agg["quantized_tensors"],
        "kept_tensors": agg["kept_tensors"],
        "elapsed_seconds": round(elapsed, 2),
        "tensors": full_tensor_meta,
    }
    save_quant_meta(dst_dir, comp_meta)
    print(
        f"[magi2-quant] {component:12s} ({recipe.name}): "
        f"{agg['bf16_bytes']/1e9:.2f} GB -> {agg['quant_bytes']/1e9:.2f} GB "
        f"({ratio:.2f}x), quantized={agg['quantized_tensors']} kept={agg['kept_tensors']} "
        f"in {elapsed:.1f}s",
        flush=True,
    )
    return comp_meta


def quantize_checkpoint_root(
    src_root: str,
    dst_root: str,
    recipe_name: str,
    *,
    components: tuple[str, ...] = ("preview", "refiner", "text_encoder"),
    num_gpus: int = 8,
    calib_path: str | None = None,
    symlink_unchanged: bool = True,
) -> dict[str, Any]:
    """Quantize a full MAGI-2 BF16 checkpoint root into a standalone quantized checkpoint."""
    recipe = get_recipe(recipe_name)
    os.makedirs(dst_root, exist_ok=True)

    manifest: dict[str, Any] = {
        "format_version": QUANT_FORMAT_VERSION,
        "recipe": recipe.to_dict(),
        "calibration_used": bool(calib_path and os.path.isfile(calib_path)),
        "components": {},
    }

    total_bf16 = 0
    total_quant = 0
    for comp in components:
        src_c = os.path.join(src_root, comp)
        dst_c = os.path.join(dst_root, comp)
        if not os.path.isdir(src_c):
            continue
        meta = quantize_component(
            comp, src_c, dst_c, recipe, num_gpus=num_gpus, calib_path=calib_path
        )
        manifest["components"][comp] = {
            "bf16_gb": round(meta["bf16_bytes"] / 1e9, 3),
            "quant_gb": round(meta["quant_bytes"] / 1e9, 3),
            "compression_ratio": meta["compression_ratio"],
            "quantized_tensors": meta["quantized_tensors"],
            "kept_tensors": meta["kept_tensors"],
            "elapsed_seconds": meta["elapsed_seconds"],
        }
        total_bf16 += meta["bf16_bytes"]
        total_quant += meta["quant_bytes"]

    # Symlink unchanged auxiliary directories (vae, turbo_vae, stable-audio-open-1.0, etc.)
    if symlink_unchanged:
        for entry in os.listdir(src_root):
            if entry in components:
                continue
            s = os.path.join(src_root, entry)
            d = os.path.join(dst_root, entry)
            if os.path.lexists(d):
                continue
            os.symlink(os.path.abspath(s), d)

    manifest["total_bf16_gb"] = round(total_bf16 / 1e9, 3)
    manifest["total_quant_gb"] = round(total_quant / 1e9, 3)
    manifest["total_compression_ratio"] = round(total_bf16 / max(total_quant, 1), 3)
    save_quant_manifest(dst_root, manifest)
    print(
        f"[magi2-quant] DONE {recipe_name}: {total_bf16/1e9:.2f} GB -> {total_quant/1e9:.2f} GB "
        f"({manifest['total_compression_ratio']:.2f}x total)",
        flush=True,
    )
    return manifest
