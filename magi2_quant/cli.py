"""Command-line interface for magi2-quant."""

from __future__ import annotations

import argparse
import json
import sys

from magi2_quant.config import BUILTIN_RECIPES


def cmd_list_recipes(_args: argparse.Namespace) -> None:
    for name, rec in BUILTIN_RECIPES.items():
        print(f"{name:22s} | MoE={rec.preview_moe.weight_format}/{rec.preview_moe.algorithm:14s} "
              f"| Dense={rec.preview_dense.algorithm:15s} | {rec.description}")


def cmd_quantize(args: argparse.Namespace) -> None:
    from magi2_quant.pipeline.quantize_checkpoint import quantize_checkpoint_root

    components = tuple(c.strip() for c in args.components.split(",") if c.strip())
    quantize_checkpoint_root(
        src_root=args.src,
        dst_root=args.dst,
        recipe_name=args.recipe,
        components=components,
        num_gpus=args.num_gpus,
        calib_path=args.calib,
        symlink_unchanged=not args.no_symlink,
    )


def cmd_eval(args: argparse.Namespace) -> None:
    from magi2_quant.eval.quality_metrics import compare_latents, compare_videos

    out = {}
    if args.cand_video and args.ref_video:
        out["video_audio"] = compare_videos(args.cand_video, args.ref_video, frame_stride=args.stride)
    if args.cand_latent and args.ref_latent:
        out["latents"] = compare_latents(args.cand_latent, args.ref_latent)
    print(json.dumps(out, indent=2))
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="magi2-quant", description="MAGI-2 SM120 NVFP4 Quantization Suite")
    sub = p.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("recipes", help="List built-in quantization recipes")
    p_list.set_defaults(func=cmd_list_recipes)

    p_q = sub.add_parser("quantize", help="Offline quantize a BF16 MAGI-2 checkpoint")
    p_q.add_argument("--src", required=True, help="Source BF16 MAGI-2 checkpoint root")
    p_q.add_argument("--dst", required=True, help="Destination quantized checkpoint root")
    p_q.add_argument("--recipe", required=True, choices=sorted(BUILTIN_RECIPES))
    p_q.add_argument("--components", default="preview,refiner,text_encoder")
    p_q.add_argument("--num-gpus", type=int, default=8)
    p_q.add_argument("--calib", default=None, help="Optional calibration_stats.pt for SmoothQuant/SVDQuant")
    p_q.add_argument("--no-symlink", action="store_true")
    p_q.set_defaults(func=cmd_quantize)

    p_e = sub.add_parser("eval", help="Evaluate quantized outputs against BF16 reference")
    p_e.add_argument("--cand-video", default=None)
    p_e.add_argument("--ref-video", default=None)
    p_e.add_argument("--cand-latent", default=None)
    p_e.add_argument("--ref-latent", default=None)
    p_e.add_argument("--stride", type=int, default=4)
    p_e.add_argument("--out-json", default=None)
    p_e.set_defaults(func=cmd_eval)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
