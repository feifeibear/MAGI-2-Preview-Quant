# MAGI-2-Preview-Quant (Offline Quantization & Checkpoint Packing Toolkit)

Offline low-precision quantization, calibration, and sharded checkpoint packing toolkit for the **native MAGI-2 Preview** (~149.6B parameters, 100-step / 200-NFE base model), targeting **NVIDIA Blackwell SM120** GPUs.

> **Repository Scope**
> 1. **`MAGI-2-Preview-Quant` (this repo)**: Offline weight quantization recipes (`nvfp4-4over6`, `nvfp4-rtn`, `fp8-moe-bf16-dense`, `hybrid-fp8-nvfp4`, SmoothQuant/SVDQuant variants), sharded `safetensors` packer (`QUANT_FORMAT_VERSION = "1.0"`), fail-closed weight manifest preflight, and offline CPU unit tests.
> 2. **[`MAGI-2-Preview-SM120`](https://github.com/feifeibear/MAGI-2-Preview-SM120)**: Online SM120 inference runtime (`balanced` FP8+Sage2, `usp-ep4-bf16` FA2+FP8 MoE, and online `QUANT_FORMAT_VERSION = "1.0"` NVFP4 loader in [PR #1](https://github.com/feifeibear/MAGI-2-Preview-SM120/pull/1)).

---

## Pure-Quantization Benchmarks on 8× NVIDIA RTX PRO 6000 Blackwell (SM120)

All measurements below evaluate **pure low-precision quantization on the unmodified native MAGI-2 Preview BF16 base model** (zero distillation, zero step reduction).

### 1. Controlled 540p / 15s Native 200-NFE Comparison (3 Scenes, Seed 1001, Non-Refiner)

Fixed 3 scenes (`face_hand`, `camera_move`, `text_sign`), `896×512`, `189` frames @ `12.5 fps` + `44.1 kHz` stereo audio, `100` batched CFG steps (`200` logical NFE, `video_cfg=5.0`, `audio_cfg=7.0`, `shift=7.0`), `U4×R2 cfg + replica4 EP4 + shared_overlap + fuse_qkv_exchange`:

| Quantization Configuration (Native 200-NFE) | Preview Weight Size | 8-GPU Load | 3-Scene Warm Mean | Speedup vs BF16 | Peak VRAM / GPU | Video PSNR / SSIM (vs BF16) | Visual Quality Assessment |
|---|---:|---:|---:|---:|---:|---:|---|
| **Native BF16 Baseline** (FA2 + BF16 MoE/Dense/Exch) | 228.11 GB | ~113 s | **639.56 s** | 1.00× | 55.8 GiB | Ref | Reference upper bound |
| **`FP8 Routed MoE + BF16 Dense + BF16 FA2`** (BF16 exchange) | 228.11 GB *(online FP8)* | 113.1 s | **534.15 s** | **1.20×** | 48.4 GiB | **26.91 dB / 0.906** (`face_hand`)<br>**25.36 dB / 0.859** (`camera_move`)<br>Mean 22.46 dB / 0.742 | **Visually near-lossless**: sharp neon text, zero surface grain, MP4 bitrate within 0.5% of BF16 |
| **`nvfp4-4over6` + BF16 FA2** (BF16 exchange) | **64.50 GB** *(3.54×)* | **24.4 s** | **518.04 s** | **1.23×** | **30.0 GiB** *(-25.8 GiB)* | 15.81 dB / 0.516 | Major VRAM & checkpoint compression; mild detail drift over 200 NFE from 4-bit weights |
| **`nvfp4-4over6` + `nvfp4-sm120` Attn** (FP8 exchange) | **64.50 GB** *(3.54×)* | **30.5 s** | **320.30 s** | **2.00×** | **32.0 GiB** *(-23.8 GiB)* | 16.57 dB / 0.543 | **Fastest pure-quantization point (2.00×)**, 3.54× smaller weights & -24 GiB/GPU; mild visible grain vs BF16 |

### 2. Full 1080p / 10s Audio+Video Pipeline (100+5 Steps, Preview + Refiner)

Evaluated on 8× SM120 with optimal `U4×R2 cfg + replica4 EP4 + shared_overlap + fuse_qkv_exchange + fp8 exchange`, `1920×1088`, `249` frames @ `25 fps`, `seed=42`:

| Pipeline (Native 100+5 Steps) | Total Ckpt Size | Model Load | Preview 100s | Total E2E Wall | Speedup vs BF16 | Preview / Refiner VRAM | Video PSNR / SSIM | Audio SpecCos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BF16 Ground-Truth** | 297.2 GB | 139.4 s | 605 s | **1,049 s** | 1.00× | ~72 GB / 16.3 GB | ∞ / 1.0000 | 1.000 |
| **FP8 MoE + FA2 Ref** | 297.2 GB | 161.2 s | 423 s | **887 s** | 1.18× | 40.1 GB / 16.3 GB | 19.06 dB / 0.7244 | 0.846 |
| **`nvfp4-4over6` + `nvfp4-sm120` Attn** | **92.9 GB** *(3.20×)* | **15.7 s** | **294 s** | **484 s** | **2.17×** | **20.9 GB / 7.4 GB** | **20.31 dB / 0.7390** | 0.785 |
| **`nvfp4-4over6` + FA2** | **92.9 GB** *(3.20×)* | **19.3 s** | **408 s** | **607 s** | **1.73×** | **20.9 GB / 7.4 GB** | **20.28 dB / 0.7383** | **0.846** |
| `nvfp4-rtn` + FA2 | 92.9 GB | 20.5 s | 408 s | 608 s | 1.73× | 20.9 GB / 7.4 GB | 19.09 dB / 0.7113 | 0.805 |
| `hybrid-fp8-nvfp4` + FA2 | 140.4 GB | 23.9 s | 412 s | 619 s | 1.69× | 31.9 GB / 7.4 GB | 19.19 dB / 0.7137 | 0.822 |

> For full-system 1080p speedups combining online FP8 MoE + Sage2 + chunked VAE + GPU Qwen (`329.87 s`, **3.51×** vs BF16 `1,158.25 s`, SSIM `0.8400`) or conservative BF16 Attention + FP8 MoE (`397.19 s`, **2.92×**, SSIM `0.8335`), see [`MAGI-2-Preview-SM120`](https://github.com/feifeibear/MAGI-2-Preview-SM120).

---

## Format Contract (`QUANT_FORMAT_VERSION = "1.0"`)

Offline quantization converts a standard BF16 MAGI-2 Preview checkpoint directory (`preview/`, `refiner/`, `text_encoder/`, plus symlinked VAEs & configs) into a self-describing sharded `safetensors` directory containing:
- `quant_manifest.json` (`format_version = "1.0"`, recipe name, per-component policies)
- Per-component `quant_meta.json` (tensor packing metadata, padding dimensions, scale layout)
- Exact packed tensor key suffixes defined in `magi2_quant/format.py`:
  - **NVFP4**: `*.nvfp4_weight`, `*.nvfp4_scale`, `*.nvfp4_global_scale`
  - **FP8 (per-expert MoE)**: `*.fp8_weight`, `*.fp8_scale`
  - **Optional SmoothQuant / SVDQuant**: `*.smooth_scale`, `*.svd_l1`, `*.svd_l2`

High-sensitivity parameters (norms, biases, embeddings, temporal/modulation projections, MoE router `.gate` weights, VAEs) remain in BF16/FP32.

---

## Registered Recipes (`BUILTIN_RECIPES`)

| Exact Registered Recipe | Preview MoE | Preview Dense | Refiner / Text Encoder | Calibration | Notes |
|---|---|---|---|---|---|
| `nvfp4-4over6` | NVFP4 (`4over6`) | NVFP4 (`4over6`) | Refiner: `4over6`<br>Text: `4over6` | None | Recommended full-NVFP4 recipe: zero calibration, 3.20×–3.54× size reduction, +1.19 dB over RTN |
| `nvfp4-rtn` | NVFP4 (`rtn`) | NVFP4 (`rtn`) | Refiner: `rtn`<br>Text: `rtn` | None | Pure RTN baseline |
| `fp8-moe-bf16-dense` | FP8 E4M3 (`fp8_per_expert`) | **BF16 (`none`)** | Refiner: **BF16**<br>Text: **BF16** | None | Highest-fidelity quantized checkpoint reference (visually near-lossless with BF16 Dense & FA2) |
| `hybrid-fp8-nvfp4` | FP8 E4M3 (`fp8_per_expert`) | NVFP4 (`smooth_4over6`) | Refiner: `smooth_4over6`<br>Text: `4over6` | Activation stats | Conservative hybrid reference |
| `nvfp4-smooth-4over6` | NVFP4 (`4over6`) | NVFP4 (`smooth_4over6`) | Refiner: `smooth_4over6`<br>Text: `4over6` | Activation stats | Calibrated SmoothQuant + 4/6 NVFP4 |
| `nvfp4-svdquant` | NVFP4 (`4over6`) | NVFP4 (`svdquant_4over6`, `alpha=0.5`) | Refiner: `svdquant_4over6`<br>Text: `4over6` | Activation stats | Calibrated SmoothQuant + Rank-32 BF16 SVD residual |
| `nvfp4-svdquant-w` | NVFP4 (`4over6`) | NVFP4 (`svdquant_4over6`, `alpha=0.0`) | Refiner: `svdquant_4over6`<br>Text: `4over6` | None | Weight-space Rank-32 SVD residual (`alpha=0.0`) |

---

## Quick Start: Offline Quantization

### 1. Prerequisites & Install

- Python 3.10+, PyTorch 2.8+, `safetensors`, `numpy`
- Optional for SM120 GPU-accelerated `128x4` packing: `flashinfer` (CPU pure-PyTorch fallback is supported for `linear` and `128x4` scale packing in unit tests)

```bash
git clone https://github.com/feifeibear/MAGI-2-Preview-Quant.git
cd MAGI-2-Preview-Quant
pip install -e .
```

### 2. Quantize a Standard BF16 MAGI-2 Preview Checkpoint

```bash
magi2-quant quantize \
  --src /path/to/MAGI-2-preview-bf16 \
  --dst /path/to/MAGI-2-preview-nvfp4-4over6 \
  --recipe nvfp4-4over6 \
  --num-gpus 8
```

### 3. Fail-Closed Weight Directory Manifest Preflight (CPU-Only)

Before offline quantization or checkpoint handoff, you can hash and validate a sharded (or single-file) `safetensors` directory read-only with `magi2_quant.tools.weight_manifest_preflight`:

```bash
# Standard HuggingFace-style directory (requires config.json by default):
python -m magi2_quant.tools.weight_manifest_preflight \
  --root /path/to/checkpoint_component \
  --out-json /path/to/output/component_manifest.json

# MAGI-2 preview/ directory (model config lives in the inference repo rather than preview/config.json):
python -m magi2_quant.tools.weight_manifest_preflight \
  --root /path/to/MAGI-2-preview-bf16/preview \
  --required-file model.safetensors.index.json \
  --out-json /path/to/output/preview_manifest.json
```

The tool rejects missing/empty/symlink roots, missing or 0-byte shards referenced by `model.safetensors.index.json`, malformed `weight_map` entries, path traversal, and `--out-json` paths colliding with `--root`. No real weight manifests, caches, or model shards are committed to this repository.

---

## Running Offline CPU Unit Tests

```bash
CUDA_VISIBLE_DEVICES="" pytest -v tests/
```

---

## Licenses & Upstream Attribution

- **Code in this repository**: Licensed under the **Apache License, Version 2.0** (see full `LICENSE` text).
- **Upstream Attribution & Model Weights**: This repository does **NOT** distribute any model weights. MAGI-2 Preview model weights and upstream inference architecture are published by [SandAI](https://huggingface.co/sand-ai/MAGI-2-preview); users must obtain weights independently and comply with upstream model license terms.
