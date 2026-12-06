# MAGI-2-Preview-Quant (Experimental Offline Quantization Toolkit)

Experimental offline low-precision quantization, calibration, and sharded checkpoint packing toolkit for **MAGI-2 Preview** (~149.6B parameters), targeting **NVIDIA Blackwell SM120** GPUs.

> **Two-Repository Architecture**
> - **`MAGI-2-Preview-Quant` (this repo)**: Offline weight quantization recipes, calibration utilities, sharded safetensors packer (`QUANT_FORMAT_VERSION = "1.0"`), and offline CPU unit tests.
> - **[`MAGI-2-Preview-SM120`](https://github.com/feifeibear/MAGI-2-Preview-SM120)**: Online SM120 inference runtime, NVFP4 / Triton MH-MoE / Attention kernels, multi-GPU optimizations, and end-to-end benchmarks.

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

## Exact Registered Recipes (`BUILTIN_RECIPES` in `magi2_quant/config.py`)

Please distinguish **implemented offline recipes** from **empirically verified end-to-end results**. This repository does **NOT** currently implement an all-dense FP8 recipe; `fp8-moe-bf16-dense` quantizes Preview Routed MoE to FP8 E4M3 while preserving Dense projections in exact BF16, and `hybrid-fp8-nvfp4` pairs FP8 MoE with NVFP4 Dense.

| Registered Recipe Name | Preview MoE | Preview Dense | Refiner & Text Encoder | Calibration | Status |
|---|---|---|---|---|---|
| `nvfp4-4over6` | NVFP4 (`4over6`) | NVFP4 (`4over6`) | NVFP4 (`4over6`) | None | **Experimental default** (offline packed & tested on base Preview; distilled joint quality gate tracked separately) |
| `nvfp4-rtn` | NVFP4 (`rtn`) | NVFP4 (`rtn`) | NVFP4 (`rtn`) | None | **Implemented & CPU-tested** |
| `fp8-moe-bf16-dense` | FP8 E4M3 (`fp8_per_expert`) | **BF16 (`none`)** | **BF16 (`none`)** | None | **Implemented & CPU-tested** (MoE FP8 + Dense BF16 ablation reference) |
| `hybrid-fp8-nvfp4` | FP8 E4M3 (`fp8_per_expert`) | NVFP4 (`smooth_4over6`) | NVFP4 (`4over6` / `smooth_4over6`) | Activation stats | **Implemented (experimental)** — note: Dense is NVFP4, NOT FP8 |
| `nvfp4-smooth-4over6` | NVFP4 (`4over6`) | NVFP4 (`smooth_4over6`) | NVFP4 (`smooth_4over6` / `4over6`) | Activation stats | **Implemented (experimental research recipe)** |
| `nvfp4-svdquant` | NVFP4 (`4over6`) | NVFP4 (`svdquant_4over6`, `alpha=0.5`) | NVFP4 (`svdquant_4over6` / `4over6`) | Activation stats | **Implemented (experimental research recipe)** |
| `nvfp4-svdquant-w` | NVFP4 (`4over6`) | NVFP4 (`svdquant_4over6`, `alpha=0.0`) | NVFP4 (`svdquant_4over6` / `4over6`) | None | **Implemented (experimental research recipe)** |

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

### 2. Quantize a BF16 MAGI-2 Preview Checkpoint

```bash
magi2-quant quantize \
  --src /path/to/MAGI-2-preview-bf16 \
  --dst /path/to/MAGI-2-preview-nvfp4-4over6 \
  --recipe nvfp4-4over6 \
  --num-gpus 8
```

### 3. Run Online Experimental Inference in `MAGI-2-Preview-SM120`

Pass the output directory to [`MAGI-2-Preview-SM120`](https://github.com/feifeibear/MAGI-2-Preview-SM120) (experimental NVFP4 branch):

```bash
MAGI2_QUANT_ENABLE=1 \
MAGI2_CKPT_ROOT=/path/to/MAGI-2-preview-nvfp4-4over6 \
MAGI2_SM120_SHARED_OVERLAP=0 \
torchrun --nproc_per_node=8 inference/pipeline/entry.py \
  --resolution 1080p --prompt "A red fox in snow" --output output/
```

---

## Running Offline CPU Unit Tests

```bash
CUDA_VISIBLE_DEVICES="" pytest -v tests/
```

Note: The CPU unit tests verify offline packing shapes, `.gate` router preservation, K/N padding, and synthetic safetensors roundtrip; they do not substitute for full online GPU quality/latency validation.

---

## Licenses & Upstream Attribution

- **Code in this repository**: Licensed under the **Apache License, Version 2.0** (see full `LICENSE` text).
- **Upstream Attribution & Model Weights**: This repository does **NOT** distribute any model weights. MAGI-2 Preview model weights and upstream inference architecture are published by [SandAI](https://huggingface.co/sand-ai/MAGI-2-preview); users must obtain weights independently and comply with upstream model license terms.
