#!/usr/bin/env python3
"""Generate the parallel Blood source from pinned 2c2c4fea9 reference sources.

The reference snapshots under reference/ are taken from commit
2c2c4fea9c17b8509d685f6e3676f296d11fb8a2 (pcg main, scale generator, scale
tail, scale preflight).  Each is SHA-256 checked before use; the exact scale
generated source is reproduced and checked, then its verified solver core is
reused byte-for-byte under the requested namespace, usage and the strict
parallel/profile/reference compute cap ny<=512 (dofs<=1051650).  The frozen
reference snapshots are never modified; only the bounded cap extension and
appended tail differ.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFERENCE_COMMIT = "2c2c4fea9c17b8509d685f6e3676f296d11fb8a2"
REF = HERE / "reference"
PCG_MAIN = REF / "pcg" / "main.blood"
SCALE_GEN = REF / "scale" / "gen_scale.py"
SCALE_TAIL = REF / "scale" / "src" / "command_tail.blood"

PCG_MAIN_SHA256 = "5054d80986b5169db1f624be91a33ad6db335c0515271885f336982dc29ec025"
SCALE_GEN_SHA256 = "2a31c0e890f7da9ec1b85d46e5cc9272e1d47e82f80a6bf9de188deebf3973f9"
SCALE_TAIL_SHA256 = "c308ba979b01f2aff53a55e3d1aa734e5e98f0d05a83a71a1c184c62d7ade733"
SCALE_GENERATED_SHA256 = "a99f1508c446f72f1e6afffaddde47c90ec828ad89a6cb15d0794a3679fb7624"
COMPUTE_MAX_NY = 512
COMPUTE_MAX_DOFS = 1051650
CAP_REPLACEMENTS = (
    ("const MAX_NY: u64 = 256", f"const MAX_NY: u64 = {COMPUTE_MAX_NY}"),
    ("const MAX_DOFS: u64 = 350000", f"const MAX_DOFS: u64 = {COMPUTE_MAX_DOFS}"),
    (
        '"ny \'$text\' must be an even integer in [2, 256]"',
        f'"ny \'$text\' must be an even integer in [2, {COMPUTE_MAX_NY}]"',
    ),
)
SPLIT_MARKER = "\nfn command(args: [str]) -> u8 needs { std.sys.Stdio } {"
REPLACEMENTS = (
    ("namespace p5pcg;", "namespace p5scale;"),
    ("const MAX_NY: u64 = 128", "const MAX_NY: u64 = 256"),
    ("const MAX_DOFS: u64 = 70000", "const MAX_DOFS: u64 = 350000"),
    (
        "const MAX_ITERATIONS: u64 = 1000000",
        "const MAX_ITERATIONS: u64 = 1000000\n"
        "const DRY_MAX_NY: u64 = 4096\n"
        "const VECTOR_COUNT: u64 = 5\n"
        "const BASE_BYTES: u64 = 33554432\n"
        "const SAFETY_FACTOR: u64 = 2\n"
        "const RESERVE_BYTES: u64 = 1073741824",
    ),
    (
        'const USAGE: str = "usage: p5pcg <witness|stencil> NY MAX_ITERATIONS"',
        'const USAGE: str = "usage: p5scale <witness|stencil> NY MAX_ITERATIONS | p5scale dry NY"',
    ),
    (
        '"ny \'$text\' must be an even integer in [2, 128]"',
        '"ny \'$text\' must be an even integer in [2, 256]"',
    ),
)
SCALE_TAIL_HEADER = (
    "\n// ---------------------------------------------------------------------------\n"
    "// Scale harness tail generated around the verified pcg/ solver core."
)
OLD_USAGE = (
    'const USAGE: str = "usage: p5scale <witness|stencil> NY MAX_ITERATIONS | '
    'p5scale dry NY"'
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_pinned():
    for path, expected in (
        (PCG_MAIN, PCG_MAIN_SHA256),
        (SCALE_GEN, SCALE_GEN_SHA256),
        (SCALE_TAIL, SCALE_TAIL_SHA256),
    ):
        digest = sha256_bytes(path.read_bytes())
        if digest != expected:
            raise ValueError(f"pinned reference {path} SHA-256 mismatch: {digest} != {expected}")


def scale_generated_full() -> str:
    verify_pinned()
    text = PCG_MAIN.read_text(encoding="utf-8")
    if text.count(SPLIT_MARKER) != 1:
        raise ValueError("pinned pcg command marker not found exactly once")
    core = text.split(SPLIT_MARKER, 1)[0]
    for old, new in REPLACEMENTS:
        if core.count(old) != 1:
            raise ValueError(f"expected one occurrence of {old!r} in pinned pcg core")
        core = core.replace(old, new)
    if "p5pcg" in core:
        raise ValueError("residual p5pcg reference left in pinned scale core")
    generated = core + "\n" + SCALE_TAIL.read_text(encoding="utf-8")
    if not generated.endswith("\n"):
        generated += "\n"
    digest = sha256_bytes(generated.encode("utf-8"))
    if digest != SCALE_GENERATED_SHA256:
        raise ValueError(
            f"scale generated source SHA-256 mismatch: {digest} != {SCALE_GENERATED_SHA256}"
        )
    return generated


def apply_compute_cap(source: str) -> str:
    """Extend the verified 256 cap to the bounded 512 tier without editing frozen sources."""
    updated = source
    for old, new in CAP_REPLACEMENTS:
        if updated.count(old) != 1:
            raise ValueError(f"expected one occurrence of {old!r} in scale core")
        updated = updated.replace(old, new, 1)
    for expected in (
        f"const MAX_NY: u64 = {COMPUTE_MAX_NY}",
        f"const MAX_DOFS: u64 = {COMPUTE_MAX_DOFS}",
        f'"ny \'$text\' must be an even integer in [2, {COMPUTE_MAX_NY}]"',
    ):
        if updated.count(expected) != 1:
            raise ValueError(
                f"expected one occurrence of {expected!r} after compute cap update")
    return updated


def scale_reference_generated() -> str:
    return apply_compute_cap(scale_generated_full())


def scale_generated() -> str:
    generated = scale_generated_full()
    if generated.count(SCALE_TAIL_HEADER) != 1:
        raise ValueError("scale tail marker not found exactly once")
    return generated.split(SCALE_TAIL_HEADER, 1)[0] + "\n"


def generate(tail: Path, namespace: str, usage: str) -> bytes:
    if not namespace.replace("_", "").isalnum() or namespace[0].isdigit():
        raise ValueError("invalid namespace")
    core = scale_generated()
    old_ns = "namespace p5scale;"
    if core.count(old_ns) != 1:
        raise ValueError("expected one scale namespace declaration in core")
    core = core.replace(old_ns, f"namespace {namespace};", 1)
    if core.count(OLD_USAGE) != 1:
        raise ValueError("expected one scale usage declaration in core")
    escaped_usage = usage.replace("\\", "\\\\").replace('"', '\\"')
    core = core.replace(OLD_USAGE, f'const USAGE: str = "{escaped_usage}"', 1)
    if "p5scale" in core:
        raise ValueError("residual p5scale reference left in generated core")
    # Extend the verified scale core cap coherently to ny<=512 (dofs<=1051650).
    core = apply_compute_cap(core)
    tail_text = tail.read_text(encoding="utf-8")
    generated = core + "\n" + tail_text
    if not generated.endswith("\n"):
        generated += "\n"
    return generated.encode("utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tail", type=Path)
    parser.add_argument("--namespace")
    parser.add_argument("--usage")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--scale-reference", action="store_true")
    args = parser.parse_args()
    try:
        if args.scale_reference:
            generated = scale_reference_generated().encode("utf-8")
        else:
            if not (args.tail and args.namespace and args.usage):
                raise ValueError("--tail, --namespace and --usage are required")
            generated = generate(args.tail, args.namespace, args.usage)
    except (OSError, ValueError) as error:
        print(f"gen_parallel: {error}", file=sys.stderr)
        return 1
    if args.check:
        if not args.out.is_file() or args.out.read_bytes() != generated:
            print("gen_parallel: generated source differs from --out", file=sys.stderr)
            return 1
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(generated)
    print(
        f"reference_commit={REFERENCE_COMMIT} pcg_source_sha256={PCG_MAIN_SHA256} "
        f"scale_source_sha256={SCALE_GENERATED_SHA256} "
        f"compute_max_ny={COMPUTE_MAX_NY} compute_max_dofs={COMPUTE_MAX_DOFS} "
        f"generated_source_sha256={sha256_bytes(generated)} bytes={len(generated)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
