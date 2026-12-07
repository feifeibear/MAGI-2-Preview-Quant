#!/usr/bin/env python3
"""Fail-closed read-only weight directory manifest preflight tool.

Validates sharded or single-file safetensors checkpoint directories before offline quantization
or inference.

Scope notes:
  - Atomic write uses file fsync + os.replace; it does not guarantee directory-level fsync across
    power loss and assumes a trusted local filesystem.
  - Completeness is checked relative to model.safetensors.index.json; it does not inspect tensor
    values or verify upstream model provenance.


Rejects (rc=2 / ValueError):
  - Non-existent root, non-directory root, or symlink root (unless allow_symlink_root=True)
  - Empty directory (0 files)
  - Missing required files (e.g. config.json)
  - Missing weight payload (must contain EITHER model.safetensors.index.json + all referenced shards,
    OR a non-empty single model.safetensors file)
  - Corrupt / non-dict / empty weight_map in model.safetensors.index.json
  - Path traversal (../ or absolute paths) in weight_map shard filenames
  - Missing shard file, symlink shard escaping root, or 0-byte shard file
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_weight_manifest(
    root: Path,
    *,
    required_files: tuple[str, ...] = ("config.json",),
    allow_symlink_root: bool = False,
) -> dict[str, Any]:
    """Validate weight directory completeness and return canonical manifest dict, or raise ValueError."""
    if not isinstance(root, Path):
        root = Path(root)
    if not allow_symlink_root and root.is_symlink():
        raise ValueError(f"PREFLIGHT_MANIFEST_FAIL: root is a symlink: {root}")
    if not root.exists():
        raise ValueError(f"PREFLIGHT_MANIFEST_FAIL: root directory does not exist: {root}")
    if not root.is_dir():
        raise ValueError(f"PREFLIGHT_MANIFEST_FAIL: root is not a directory: {root}")

    root_resolved = root.resolve()
    all_files = sorted(p for p in root_resolved.rglob("*") if p.is_file() or p.is_symlink())
    if not all_files:
        raise ValueError(f"PREFLIGHT_MANIFEST_FAIL: directory is empty (0 files): {root_resolved}")

    # Check required metadata files (strict non-empty relative path inside root; no .., no absolute path,
    # no leaf or intermediate ancestor symlink, strict resolve() containment, regular non-empty file)
    for req_rel in required_files:
        if type(req_rel) is not str or not req_rel or not req_rel.strip():
            raise ValueError(f"PREFLIGHT_MANIFEST_FAIL: required file must be a non-empty relative path string, got {req_rel!r}")
        rp = Path(req_rel)
        if rp.is_absolute() or ".." in rp.parts or not rp.parts or all(pt == "." for pt in rp.parts):
            raise ValueError(f"PREFLIGHT_MANIFEST_FAIL: required file must be a relative path strictly inside root: {req_rel!r}")
        cur = root_resolved
        for part in rp.parts:
            cur = cur / part
            if cur.is_symlink():
                raise ValueError(f"PREFLIGHT_MANIFEST_FAIL: required file traverses symlink {cur} (from {req_rel!r})")
        req_p = root_resolved / rp
        req_resolved = req_p.resolve()
        if req_resolved == root_resolved:
            raise ValueError(f"PREFLIGHT_MANIFEST_FAIL: required file resolves to root directory: {req_rel!r}")
        try:
            req_resolved.relative_to(root_resolved)
        except ValueError as exc:
            raise ValueError(f"PREFLIGHT_MANIFEST_FAIL: required file escapes root: {req_rel!r}") from exc
        if not req_p.is_file():
            raise ValueError(f"PREFLIGHT_MANIFEST_FAIL: missing or non-regular required file {req_rel!r} under {root_resolved}")
        if req_p.stat().st_size <= 0:
            raise ValueError(f"PREFLIGHT_MANIFEST_FAIL: required file {req_rel!r} is empty (0 bytes)")

    # Check safetensors completeness: sharded index OR single model.safetensors
    index_p = root_resolved / "model.safetensors.index.json"
    single_p = root_resolved / "model.safetensors"
    verified_shards: list[str] = []

    if index_p.exists():
        if index_p.is_symlink() or not index_p.is_file() or index_p.stat().st_size <= 0:
            raise ValueError(f"PREFLIGHT_MANIFEST_FAIL: invalid or empty {index_p}")
        try:
            idx_obj = json.loads(index_p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"PREFLIGHT_MANIFEST_FAIL: corrupt index JSON: {type(exc).__name__}: {exc}") from exc
        if not isinstance(idx_obj, dict):
            raise ValueError("PREFLIGHT_MANIFEST_FAIL: index JSON must be an object")
        wmap = idx_obj.get("weight_map")
        if not isinstance(wmap, dict) or not wmap:
            raise ValueError("PREFLIGHT_MANIFEST_FAIL: index JSON missing non-empty weight_map")
        # Validate EVERY key & value BEFORE set()/sorted() so mixed/unhashable types fail cleanly with ValueError (rc=2), NEVER TypeError!
        raw_shards: list[str] = []
        for wk, sname in wmap.items():
            if type(wk) is not str or not wk.strip():
                raise ValueError(f"PREFLIGHT_MANIFEST_FAIL: invalid tensor key in weight_map: {wk!r}")
            if type(sname) is not str or not sname.strip():
                raise ValueError(
                    f"PREFLIGHT_MANIFEST_FAIL: invalid shard value for {wk!r}: {sname!r} (type={type(sname).__name__})"
                )
            raw_shards.append(sname)
        shard_names = sorted(set(raw_shards))
        for sname in shard_names:
            sp = Path(sname)
            if sp.is_absolute() or ".." in sp.parts:
                raise ValueError(f"PREFLIGHT_MANIFEST_FAIL: path traversal/absolute shard forbidden: {sname!r}")
            full_sp = root_resolved / sp
            if full_sp.is_symlink():
                raise ValueError(f"PREFLIGHT_MANIFEST_FAIL: symlink shard forbidden: {sname!r}")
            try:
                full_sp.resolve().relative_to(root_resolved)
            except ValueError as exc:
                raise ValueError(f"PREFLIGHT_MANIFEST_FAIL: shard escapes root: {sname!r}") from exc
            if not full_sp.is_file():
                raise ValueError(f"PREFLIGHT_MANIFEST_FAIL: missing shard referenced by index: {sname!r}")
            if full_sp.stat().st_size <= 0:
                raise ValueError(f"PREFLIGHT_MANIFEST_FAIL: 0-byte shard referenced by index: {sname!r}")
            verified_shards.append(sname)
    elif single_p.exists():
        if single_p.is_symlink() or not single_p.is_file() or single_p.stat().st_size <= 0:
            raise ValueError(f"PREFLIGHT_MANIFEST_FAIL: invalid or 0-byte single model.safetensors")
        verified_shards.append("model.safetensors")
    else:
        raise ValueError(
            f"PREFLIGHT_MANIFEST_FAIL: neither model.safetensors.index.json nor model.safetensors found in {root_resolved}"
        )

    entries: list[dict[str, Any]] = []
    canonical_lines: list[str] = []
    for p in all_files:
        if p.is_symlink():
            raise ValueError(f"PREFLIGHT_MANIFEST_FAIL: unexpected symlink inside weight dir: {p}")
        rel = p.relative_to(root_resolved).as_posix()
        sz = p.stat().st_size
        sha = _sha256_file(p)
        entries.append({"relpath": rel, "bytes": sz, "sha256": sha})
        canonical_lines.append(f"{sha}  {sz}  {rel}")

    manifest_sha = hashlib.sha256(("\n".join(canonical_lines) + "\n").encode("utf-8")).hexdigest()
    return {
        "schema": "weight_manifest_preflight_v1",
        "root": str(root_resolved),
        "file_count": len(entries),
        "shard_count": len(verified_shards),
        "verified_shards": verified_shards,
        "total_bytes": sum(e["bytes"] for e in entries),
        "manifest_sha256": manifest_sha,
        "files": entries,
    }


def _validate_out_json_path(root: Path, out_json: Path) -> Path:
    """Reject --out-json if it is a symlink, has a symlink parent escaping into root, or resolves inside/equal to root!"""
    if out_json.is_symlink():
        raise ValueError(f"PREFLIGHT_MANIFEST_FAIL: --out-json must not be a symlink: {out_json}")
    if out_json.exists() and out_json.is_dir():
        raise ValueError(f"PREFLIGHT_MANIFEST_FAIL: --out-json is a directory: {out_json}")
    parent = out_json.parent
    if parent.is_symlink():
        raise ValueError(f"PREFLIGHT_MANIFEST_FAIL: --out-json parent must not be a symlink: {parent}")
    if not parent.exists() or not parent.is_dir():
        raise ValueError(f"PREFLIGHT_MANIFEST_FAIL: --out-json parent directory does not exist: {parent}")
    root_res = root.resolve()
    out_res = (parent.resolve() / out_json.name).resolve()
    if out_res == root_res:
        raise ValueError(f"PREFLIGHT_MANIFEST_FAIL: --out-json resolves to input root: {out_res}")
    try:
        out_res.relative_to(root_res)
        raise ValueError(
            f"PREFLIGHT_MANIFEST_FAIL: --out-json ({out_res}) conflicts with input weight tree ({root_res}); refusing to overwrite/pollute input dir"
        )
    except ValueError as exc:
        if "conflicts with input weight tree" in str(exc):
            raise
    return out_res


def _atomic_write_text(path: Path, content: str) -> None:
    import os, tempfile
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.tmp.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fail-closed read-only safetensors weight directory manifest preflight")
    ap.add_argument("--root", required=True, help="Weight directory to hash (read-only)")
    ap.add_argument(
        "--required-file",
        action="append",
        dest="required_files",
        default=None,
        help="Required relative metadata file (repeatable; defaults to config.json; for MAGI-2 preview/ pass model.safetensors.index.json)",
    )
    ap.add_argument("--out-json", default=None, help="Optional output JSON path (must lie strictly OUTSIDE --root)")
    args = ap.parse_args(argv)
    try:
        root_p = Path(args.root)
        out_p = _validate_out_json_path(root_p, Path(args.out_json)) if args.out_json else None
        req_files = tuple(args.required_files) if args.required_files else ("config.json",)
        m = generate_weight_manifest(root_p, required_files=req_files)
        txt = json.dumps(m, indent=2) + "\n"
        if out_p is not None:
            _atomic_write_text(out_p, txt)
        else:
            sys.stdout.write(txt)
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
