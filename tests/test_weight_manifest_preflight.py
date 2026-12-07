#!/usr/bin/env python3
"""Pure-CPU unit tests for bf16_weight_manifest_preflight.py using synthetic tmpdirs only (zero real weights)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from magi2_quant.tools.weight_manifest_preflight import generate_weight_manifest, main


class TestBF16WeightManifestPreflight(unittest.TestCase):
    def test_01_nonexistent_dir_fails_closed_rc2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "does_not_exist"
            self.assertEqual(main(["--root", str(missing)]), 2)
            with self.assertRaises(ValueError):
                generate_weight_manifest(missing)

    def test_02_empty_dir_fails_closed_rc2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(main(["--root", td]), 2)

    def test_03_missing_required_config_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "model.safetensors").write_bytes(b"FAKE_TENSOR_BYTES")
            self.assertEqual(main(["--root", td]), 2)

    def test_04_missing_index_referenced_shard_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "config.json").write_text('{"arch": "mock"}')
            (p / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {"w0": "model-00001-of-00002.safetensors", "w1": "model-00002-of-00002.safetensors"}
            }))
            (p / "model-00001-of-00002.safetensors").write_bytes(b"SHARD1")
            # shard 2 missing!
            self.assertEqual(main(["--root", td]), 2)

    def test_05_zero_byte_shard_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "config.json").write_text('{"arch": "mock"}')
            (p / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {"w0": "model-00001-of-00001.safetensors"}
            }))
            (p / "model-00001-of-00001.safetensors").write_bytes(b"")
            self.assertEqual(main(["--root", td]), 2)

    def test_06_path_traversal_and_corrupt_index_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "config.json").write_text('{"arch": "mock"}')
            (p / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {"w0": "../escape.safetensors"}
            }))
            self.assertEqual(main(["--root", td]), 2)
            (p / "model.safetensors.index.json").write_text("{corrupt_json")
            self.assertEqual(main(["--root", td]), 2)

    def test_07_valid_sharded_and_single_file_succeed_deterministically(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sharded"
            p.mkdir()
            (p / "config.json").write_text('{"arch": "mock"}')
            (p / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {"a": "s1.safetensors", "b": "s2.safetensors"}
            }))
            (p / "s1.safetensors").write_bytes(b"DATA_S1")
            (p / "s2.safetensors").write_bytes(b"DATA_S2")
            out_j = Path(td) / "manifest.json"
            self.assertEqual(main(["--root", str(p), "--out-json", str(out_j)]), 0)
            m = json.loads(out_j.read_text())
            self.assertEqual(m["file_count"], 4)
            self.assertEqual(m["shard_count"], 2)
            self.assertEqual(len(m["manifest_sha256"]), 64)
            # Single-file valid checkpoint
            p2 = Path(td) / "single"
            p2.mkdir()
            (p2 / "config.json").write_text('{"arch": "mock"}')
            (p2 / "model.safetensors").write_bytes(b"SINGLE_WEIGHT")
            m2 = generate_weight_manifest(p2)
            self.assertEqual(m2["shard_count"], 1)
            self.assertEqual(m2["file_count"], 2)

    def test_08_out_json_inside_input_tree_or_symlink_refused_without_modifying_input(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ckpt"
            p.mkdir()
            orig_cfg = '{"arch": "mock"}'
            (p / "config.json").write_text(orig_cfg)
            (p / "model.safetensors").write_bytes(b"WEIGHT_DATA")
            # Exact auditor repro: --out-json=<root>/config.json MUST fail rc=2 and leave config.json UNTOUCHED!
            self.assertEqual(main(["--root", str(p), "--out-json", str(p / "config.json")]), 2)
            self.assertEqual((p / "config.json").read_text(), orig_cfg)
            # Also new file inside root tree forbidden!
            self.assertEqual(main(["--root", str(p), "--out-json", str(p / "manifest.json")]), 2)
            self.assertFalse((p / "manifest.json").exists())
            # Symlink pointing into root tree forbidden!
            sym = Path(td) / "link_cfg.json"
            sym.symlink_to(p / "config.json")
            self.assertEqual(main(["--root", str(p), "--out-json", str(sym)]), 2)
            self.assertEqual((p / "config.json").read_text(), orig_cfg)

    def test_09_mixed_or_unhashable_weight_map_values_fail_rc2_no_typeerror(self) -> None:
        for bad_wmap in (
            {"w0": "s1.safetensors", "w1": 123},
            {"w0": "s1.safetensors", "w1": None},
            {"w0": "s1.safetensors", "w1": ["unhashable_list"]},
        ):
            with tempfile.TemporaryDirectory() as td:
                p = Path(td)
                (p / "config.json").write_text('{"arch": "mock"}')
                (p / "model.safetensors.index.json").write_text(json.dumps({"weight_map": bad_wmap}))
                (p / "s1.safetensors").write_bytes(b"SHARD1")
                self.assertEqual(main(["--root", td]), 2)
                with self.assertRaises(ValueError):
                    generate_weight_manifest(p)


    def test_10_cli_custom_required_file_for_magi2_preview_layout(self) -> None:
        """Default CLI requires config.json (fails closed when absent); explicit --required-file
        model.safetensors.index.json adapts cleanly to MAGI-2 preview/ directories whose model config
        lives in the inference repo."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "preview"
            root.mkdir()
            (root / "model-00001-of-00001.safetensors").write_bytes(b"shard_payload")
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"w": "model-00001-of-00001.safetensors"}}), encoding="utf-8"
            )
            out_p = Path(td) / "preview_manifest.json"
            self.assertEqual(main(["--root", str(root), "--out-json", str(out_p)]), 2)
            self.assertEqual(
                main(["--root", str(root), "--required-file", "model.safetensors.index.json", "--out-json", str(out_p)]),
                0,
            )
            data = json.loads(out_p.read_text(encoding="utf-8"))
            self.assertEqual(data["shard_count"], 1)
            self.assertEqual(data["file_count"], 2)


    def test_11_required_file_rejects_absolute_traversal_and_invalid_in_clean_root(self) -> None:
        """Each external absolute path, ../ traversal, nested ../ escape, and invalid required-file
        case MUST run against a clean root containing ZERO unrelated symlinks so the rejection is
        guaranteed to come from required-file path boundary validation rather than tree-wide symlink checks."""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            outside = td_p / "outside_dir"
            outside.mkdir()
            ext_cfg = outside / "config.json"
            ext_cfg.write_text('{"ext": true}', encoding="utf-8")

            bad_cases = [
                ("ext_abs_path", str(ext_cfg.resolve()), False, False),
                ("parent_traversal", "../outside_dir/config.json", False, False),
                ("nested_traversal", "subdir/../../outside_dir/config.json", True, False),
                ("empty_string", "", False, False),
                ("whitespace_string", "   ", False, False),
                ("root_dot", ".", False, False),
                ("directory_target", "subdir", True, False),
                ("zero_byte_file", "empty.json", False, True),
            ]
            for idx, (label, bad_r, need_subdir, need_empty) in enumerate(bad_cases):
                with self.subTest(case=label, required_file=bad_r):
                    # Fresh clean root with ZERO symlinks anywhere inside!
                    root = td_p / f"clean_root_{idx}"
                    root.mkdir()
                    (root / "model.safetensors").write_bytes(b"weights_ok")
                    if need_subdir:
                        (root / "subdir").mkdir()
                    if need_empty:
                        (root / "empty.json").write_bytes(b"")
                    self.assertFalse(any(p.is_symlink() for p in root.rglob("*")))

                    out_p = td_p / f"bad_out_{idx}.json"
                    self.assertEqual(
                        main(["--root", str(root), "--required-file", bad_r, "--out-json", str(out_p)]),
                        2,
                        msg=f"CLI must fail closed (rc=2) in clean symlink-free root for {label}: {bad_r!r}",
                    )
                    self.assertFalse(out_p.exists())
                    with self.assertRaises(ValueError):
                        generate_weight_manifest(root, required_files=(bad_r,))

    def test_12_required_file_rejects_leaf_and_ancestor_symlinks_in_isolated_roots(self) -> None:
        """Leaf symlink and intermediate ancestor-directory symlink aliases escaping root are each
        tested in their own dedicated isolated root."""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            outside = td_p / "outside_dir"
            outside.mkdir()
            ext_cfg = outside / "config.json"
            ext_cfg.write_text('{"ext": true}', encoding="utf-8")

            # Isolated root A: leaf symlink only
            root_leaf = td_p / "root_leaf_symlink"
            root_leaf.mkdir()
            (root_leaf / "model.safetensors").write_bytes(b"weights_ok")
            (root_leaf / "link_cfg.json").symlink_to(ext_cfg)
            out_leaf = td_p / "out_leaf.json"
            self.assertEqual(main(["--root", str(root_leaf), "--required-file", "link_cfg.json", "--out-json", str(out_leaf)]), 2)
            self.assertFalse(out_leaf.exists())
            with self.assertRaises(ValueError):
                generate_weight_manifest(root_leaf, required_files=("link_cfg.json",))

            # Isolated root B: ancestor directory symlink only
            root_anc = td_p / "root_ancestor_symlink"
            root_anc.mkdir()
            (root_anc / "model.safetensors").write_bytes(b"weights_ok")
            (root_anc / "sym_ancestor").symlink_to(outside)
            out_anc = td_p / "out_anc.json"
            self.assertEqual(main(["--root", str(root_anc), "--required-file", "sym_ancestor/config.json", "--out-json", str(out_anc)]), 2)
            self.assertFalse(out_anc.exists())
            with self.assertRaises(ValueError):
                generate_weight_manifest(root_anc, required_files=("sym_ancestor/config.json",))

    def test_13_required_file_accepts_nested_repeated_and_index_only_inside_root(self) -> None:
        """Valid nested relative paths, repeated --required-file flags, and index-only layouts inside root pass cleanly."""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            root = td_p / "preview_nested"
            (root / "meta" / "sub").mkdir(parents=True)
            (root / "meta" / "sub" / "info.json").write_text('{"ok": 1}', encoding="utf-8")
            (root / "model-00001-of-00001.safetensors").write_bytes(b"shard_bytes")
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"w": "model-00001-of-00001.safetensors"}}), encoding="utf-8"
            )
            out1 = td_p / "out_nested_repeat.json"
            rc1 = main([
                "--root", str(root),
                "--required-file", "meta/sub/info.json",
                "--required-file", "model.safetensors.index.json",
                "--out-json", str(out1),
            ])
            self.assertEqual(rc1, 0)
            d1 = json.loads(out1.read_text(encoding="utf-8"))
            rels1 = {e["relpath"] for e in d1["files"]}
            self.assertEqual(rels1, {"meta/sub/info.json", "model-00001-of-00001.safetensors", "model.safetensors.index.json"})

            root2 = td_p / "preview_index_only"
            root2.mkdir()
            (root2 / "model-00001-of-00001.safetensors").write_bytes(b"shard_bytes")
            (root2 / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"w": "model-00001-of-00001.safetensors"}}), encoding="utf-8"
            )
            out2 = td_p / "out_index_only.json"
            self.assertEqual(
                main(["--root", str(root2), "--required-file", "model.safetensors.index.json", "--out-json", str(out2)]),
                0,
            )


if __name__ == "__main__":
    unittest.main()
