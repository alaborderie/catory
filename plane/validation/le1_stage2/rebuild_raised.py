#!/usr/bin/env python3
"""Rebuild the auxiliary stage-2 `plane` binary with raised input ceilings.

Copies the solver sources into a temporary directory, changes exactly two
constants in plane/src/input.blood, builds the binary there and reports the
patched source hash and built binary hash. With --binary-out it also writes an
adjacent `.provenance.json` sidecar (source hash, binary hash, exact patch)
required and verified by stage2.py for non-stock binaries. The repository
plane/src tree is never modified.

    python3 validation/le1_stage2/rebuild_raised.py
    python3 validation/le1_stage2/rebuild_raised.py --binary-out /tmp/plane_raised
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
VALIDATION = HERE.parent
REPO = HERE.parents[2]
for _path in (VALIDATION, HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
import bending  # noqa: E402
import stage2  # noqa: E402

PATCH_SPECS = stage2.raised_patch()
PATCHES = tuple((item["old"], item["new"]) for item in PATCH_SPECS)
COPY_DIRS = ("fem", "plane/src", "solid/src", "thermal/src")


def sidecar_path(binary):
    return Path(str(binary) + stage2.SIDECAR_SUFFIX)


def patched_input_text(text):
    result = text
    for old, new in PATCHES:
        if result.count(old) != 1:
            raise RuntimeError(f"expected exactly one {old!r} in plane/src/input.blood")
        result = result.replace(old, new)
    old_lines, new_lines = text.splitlines(), result.splitlines()
    if len(old_lines) != len(new_lines):
        raise RuntimeError("patch changed the line count")
    changed = [(a, b) for a, b in zip(old_lines, new_lines) if a != b]
    if changed != [(old, new) for old, new in PATCHES]:
        raise RuntimeError(f"unexpected patch lines: {changed}")
    return result


def build_auxiliary(temp_root, blood):
    root = Path(temp_root)
    shutil.copy2(REPO / "workspace.blood", root / "workspace.blood")
    ignore = shutil.ignore_patterns(".blood", "__pycache__")
    for relative in COPY_DIRS:
        shutil.copytree(REPO / relative, root / relative, ignore=ignore)
    input_path = root / "plane/src/input.blood"
    original = input_path.read_text()
    patched = patched_input_text(original)
    if (REPO / "plane/src/input.blood").read_text() != original:
        raise RuntimeError("repository input.blood changed unexpectedly")
    input_path.write_text(patched)
    build_dir = root / "plane/build"
    build_dir.mkdir(parents=True, exist_ok=True)
    binary = build_dir / "plane"
    done = subprocess.run(
        [blood, "build", "plane.main", "--opt", "2", "-o", str(binary)],
        cwd=root / "plane/src", capture_output=True, text=True,
    )
    if done.returncode != 0:
        raise RuntimeError(f"blood build failed: {done.stderr.strip() or done.stdout.strip()}")
    if not binary.is_file():
        raise RuntimeError("blood build produced no binary")
    return binary, patched.encode(), patched


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--binary-out", type=Path, help="copy the rebuilt binary here")
    parser.add_argument("--results", type=Path, default=HERE / "results.json")
    parser.add_argument("--no-check-results", action="store_true",
                        help="skip comparing hashes with results.json")
    args = parser.parse_args()
    blood = os.environ.get("BLOOD", str(Path.home() / ".local/bin/blood"))
    with tempfile.TemporaryDirectory(prefix="le1_stage2_raised_") as temporary:
        binary, patched_bytes, patched_text = build_auxiliary(temporary, blood)
        source_hash = bending.sources_sha256(
            replaced={"plane/src/input.blood": patched_bytes})
        binary_hash = hashlib.sha256(binary.read_bytes()).hexdigest()
        input_hash = hashlib.sha256(patched_bytes).hexdigest()
        stock_source_hash = bending.sources_sha256()
        sidecar = {
            "binary_kind": "raised_ceiling",
            "binary_sha256": binary_hash,
            "source_sha256": source_hash,
            "stock_source_sha256": stock_source_hash,
            "patched_input_sha256": input_hash,
            "patch": PATCH_SPECS,
        }
        sidecar_file = None
        if args.binary_out:
            args.binary_out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(binary, args.binary_out)
            sidecar_file = sidecar_path(args.binary_out)
            sidecar_file.write_text(json.dumps(sidecar, indent=2) + "\n")
        if not args.no_check_results and args.results.exists():
            report = json.loads(args.results.read_text())
            raised = report.get("raised_ceiling_binary", {})
            if raised.get("source_sha256") != source_hash:
                raise RuntimeError(
                    f"patched source hash {source_hash} != recorded {raised.get('source_sha256')}")
            if raised.get("binary_sha256") != binary_hash:
                raise RuntimeError(
                    f"rebuilt binary hash {binary_hash} != recorded {raised.get('binary_sha256')}")
            if raised.get("patched_input_sha256") != input_hash:
                raise RuntimeError(
                    f"patched input hash {input_hash} != recorded {raised.get('patched_input_sha256')}")
        print(json.dumps({
            "patched_input_sha256": input_hash,
            "source_sha256": source_hash,
            "binary_sha256": binary_hash,
            "stock_source_sha256": stock_source_hash,
            "patch": list(PATCHES),
            "sidecar_written": sidecar_file is not None,
            "sidecar_suffix": stage2.SIDECAR_SUFFIX,
        }, indent=2))


if __name__ == "__main__":
    main()
