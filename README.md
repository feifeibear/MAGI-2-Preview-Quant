# MAGI-2-Preview-Quant (Experimental Offline Quantization Toolkit)

Experimental offline low-precision quantization, calibration, and sharded checkpoint packing toolkit for **MAGI-2 Preview** (~149.6B parameters), targeting **NVIDIA Blackwell SM120** GPUs.

> **Three-Repository Integration Overview**
> 1. **[`MAGI-2-Preview-Distill`](https://github.com/feifeibear/MAGI-2-Preview-Distill)** & **[HuggingFace LoRA (`feifeibear/MAGI-2-Preview-Distill-LoRA`)](https://huggingface.co/feifeibear/MAGI-2-Preview-Distill-LoRA)**: 8-NFE step-distilled LoRA weights (`lora_v2_8nfe.pt`) and the **single official Python LoRA merge helper** (`magi2_distill.merge_lora`). Do not duplicate merge logic in downstream repositories.
> 2. **`MAGI-2-Preview-Quant` (this repo)**: Offline weight quantization recipes, calibration utilities, sharded safetensors packer (`QUANT_FORMAT_VERSION = "1.0"`), and offline CPU unit tests.
> 3. **[`MAGI-2-Preview-SM120`](https://github.com/feifeibear/MAGI-2-Preview-SM120)**: Online SM120 inference runtime and benchmarks. Loading offline-packed `QUANT_FORMAT_VERSION = "1.0"` checkpoints is staged in [Draft PR #1](https://github.com/feifeibear/MAGI-2-Preview-SM120/pull/1) pending full regression and quality sign-off; `main` provides standard SM120 runtime presets for BF16 checkpoints.

---

## Format Contract (`QUANT_FORMAT_VERSION = "1.0"`)

Offline quantization converts a standard BF16 (or LoRA-merged BF16) MAGI-2 Preview checkpoint directory (`preview/`, `refiner/`, `text_encoder/`, plus symlinked VAEs & configs) into a self-describing sharded `safetensors` directory containing:
- `quant_manifest.json` (`format_version = "1.0"`, recipe name, per-component policies)
- Per-component `quant_meta.json` (tensor packing metadata, padding dimensions, scale layout)
- Exact packed tensor key suffixes defined in `magi2_quant/format.py`:
  - **NVFP4**: `*.nvfp4_weight`, `*.nvfp4_scale`, `*.nvfp4_global_scale`
  - **FP8 (per-expert MoE)**: `*.fp8_weight`, `*.fp8_scale`
  - **Optional SmoothQuant / SVDQuant**: `*.smooth_scale`, `*.svd_l1`, `*.svd_l2`

High-sensitivity parameters (norms, biases, embeddings, temporal/modulation projections, MoE router `.gate` weights, VAEs) remain in BF16/FP32.

---

## Exact Registered Recipes & Three-Tier Verification Status

The table below lists all **7 exact registered recipe names** in `BUILTIN_RECIPES` (`magi2_quant/config.py`) and separates:
1. **Current Public Repo (`463a1da`) Scope**: offline CPU unit tests covering format metadata, `128x4` packing math, `.gate` router preservation, and synthetic safetensors roundtrip (**this does NOT constitute full 7-recipe real checkpoint roundtrip or GPU quality/latency validation**);
2. **Historical Base BF16 (100+5 step) Author-Reported GPU Notes**: earlier author-reported 1080p 10s single-prompt automatic-metric explorations run on prior prototype stages (different stages are not merged into one controlled table, and single-prompt automatic metrics do not substitute for human evaluation);
3. **Distilled 8-NFE Joint Pipeline GPU Status**: status when paired with merged 8-NFE distilled Preview weights.

This repository does **NOT** currently implement an all-dense FP8 recipe: `fp8-moe-bf16-dense` quantizes Preview Routed MoE to FP8 E4M3 while keeping Dense projections in exact BF16, and `hybrid-fp8-nvfp4` pairs FP8 MoE with NVFP4 Dense.

| Exact Registered Recipe | Preview MoE | Preview Dense | Refiner / Text Encoder | Calibration | Current Repo (`463a1da`) Scope | Historical Base 100+5 GPU (Author-Reported) | Distilled 8-NFE Joint GPU Status |
|---|---|---|---|---|---|---|---|
| `nvfp4-4over6` | NVFP4 (`4over6`) | NVFP4 (`4over6`) | Refiner: `4over6`<br>Text: `4over6` | None | Format/packing CPU unit tests (see scope note above) | Author-reported base 1080p 10s exploration (single-prompt automatic metrics; prior prototype stage) | Low-res (`448×256`, 10s) engineering run completed; full `272p/540p 15s` real-time & audio/visual quality validation in progress |
| `nvfp4-rtn` | NVFP4 (`rtn`) | NVFP4 (`rtn`) | Refiner: `rtn`<br>Text: `rtn` | None | Format/packing CPU unit tests (see scope note above) | Unconfirmed / pending controlled evidence | Not yet run |
| `fp8-moe-bf16-dense` | FP8 E4M3 (`fp8_per_expert`) | **BF16 (`none`)** | Refiner: **BF16**<br>Text: **BF16** | None | Format/packing CPU unit tests (see scope note above) | Unconfirmed / pending controlled evidence (new ablation reference recipe) | Low-res (`448×256`, 10s) engineering run completed; EP4 exchange-precision vs MoE-format audio isolation pending |
| `hybrid-fp8-nvfp4` | FP8 E4M3 (`fp8_per_expert`) | NVFP4 (`smooth_4over6`) | Refiner: `smooth_4over6`<br>Text: `4over6` | Activation stats | Format/packing CPU unit tests (see scope note above) | Unconfirmed / pending controlled evidence | Not yet run |
| `nvfp4-smooth-4over6` | NVFP4 (`4over6`) | NVFP4 (`smooth_4over6`) | Refiner: `smooth_4over6`<br>Text: `4over6` | Activation stats | Format/packing CPU unit tests (see scope note above) | Author-reported base single-prompt automatic-metric check (lower PSNR than zero-calibration `nvfp4-4over6` on that prompt) | Not yet run |
| `nvfp4-svdquant` | NVFP4 (`4over6`) | NVFP4 (`svdquant_4over6`, `alpha=0.5`) | Refiner: `svdquant_4over6`<br>Text: `4over6` | Activation stats | Format/packing CPU unit tests (see scope note above) | Author-reported base single-prompt automatic-metric check (lower PSNR than zero-calibration `nvfp4-4over6` on that prompt) | Not yet run |
| `nvfp4-svdquant-w` | NVFP4 (`4over6`) | NVFP4 (`svdquant_4over6`, `alpha=0.0`) | Refiner: `svdquant_4over6`<br>Text: `4over6` | None | Format/packing CPU unit tests (see scope note above) | Unconfirmed / pending controlled evidence | Not yet run |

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

### 3. Integration Workflow Overview: Pairing with 8-NFE Distilled LoRA & Online SM120 Runtime

> **Important Scope Notice**: There is **no standalone CLI entry point** in `magi2_distill/merge_lora.py`, and **merging the LoRA weights alone does NOT automatically switch `MAGI-2-Preview-SM120` presets to single-branch 8-NFE sampling**. The steps below describe the integration flow rather than a drop-in published 8-NFE CLI preset:

1. **Download & verify the 8-NFE LoRA** from [`feifeibear/MAGI-2-Preview-Distill-LoRA`](https://huggingface.co/feifeibear/MAGI-2-Preview-Distill-LoRA) (`lora_v2_8nfe.pt`).
2. **Merge via the official Python API in [`MAGI-2-Preview-Distill`](https://github.com/feifeibear/MAGI-2-Preview-Distill)** (see `MAGI-2-Preview-Distill/README.md` for full examples):
   ```python
   from magi2_distill.merge_lora import (
       get_8nfe_sigmas,
       merge_lora_into_state_dict,  # or merge_lora_into_base_model(model, ...)
       verify_sha256,
   )
   verify_sha256("./distill_lora/lora_v2_8nfe.pt")
   # Merges LoRA into an in-memory state_dict (returns metadata dict with pre_fp/post_fp/merged_layers).
   # Note: in-memory/state_dict merge does NOT automatically write a full sharded checkpoint directory.
   meta = merge_lora_into_state_dict(state_dict, "./distill_lora/lora_v2_8nfe.pt", manifest_path="merge_manifest.json")
   ```
   To run offline quantization on the merged weights, explicitly export the merged `preview` tensors into a standard sharded BF16 checkpoint directory (`preview/` + sibling `refiner/`, `text_encoder/`, `vae/`, `turbo_vae/`, `stable-audio-open-1.0/`) and pass that directory as `--src` to `magi2-quant quantize`.
3. **Online Inference Boundary**:
   - Running **8-NFE distilled generation** additionally requires a **single-branch (no-CFG) Euler sampler** using the exact 9-knot schedule from `get_8nfe_sigmas(shift=7.0)` (loading merged weights into standard `MAGI-2-Preview-SM120` 100-step CFG presets will NOT run single-branch 8-NFE).
   - Loading offline-packed `QUANT_FORMAT_VERSION = "1.0"` checkpoints in [`MAGI-2-Preview-SM120`](https://github.com/feifeibear/MAGI-2-Preview-SM120) is tracked on [Draft PR #1](https://github.com/feifeibear/MAGI-2-Preview-SM120/pull/1) pending full regression and quality sign-off.

---


### 4. Fail-Closed Weight Directory Manifest Preflight (CPU-Only)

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

The tool rejects missing/empty/symlink roots, missing or 0-byte shards referenced by `model.safetensors.index.json`, malformed `weight_map` entries, path traversal, and `--out-json` paths colliding with `--root`. Output writes use file `fsync` + `os.replace` (this does not guarantee directory-level `fsync` across power loss, and index completeness does not substitute for tensor numerical validation). No real weight manifests, caches, or model shards are committed to this repository.

---

## Running Offline CPU Unit Tests

```bash
CUDA_VISIBLE_DEVICES="" pytest -v tests/
```

Note: These CPU unit tests verify format metadata, packing shapes, `.gate` router preservation, K/N padding, and synthetic safetensors roundtrip; they do not verify full 7-recipe real checkpoint roundtrip or online GPU quality/latency.

---

## Licenses & Upstream Attribution

- **Code in this repository**: Licensed under the **Apache License, Version 2.0** (see full `LICENSE` text).
- **Upstream Attribution & Model Weights**: This repository does **NOT** distribute any model weights. MAGI-2 Preview model weights and upstream inference architecture are published by [SandAI](https://huggingface.co/sand-ai/MAGI-2-preview); users must obtain weights independently and comply with upstream model license terms.
