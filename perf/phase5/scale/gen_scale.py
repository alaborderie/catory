#!/usr/bin/env python3
"""Generate the scale Blood source from the verified pcg/ solver core.

The pcg/src/main.blood file is immutable for this lot: its exact SHA-256 is
checked before any transformation.  Only the namespace, the two compute caps,
the usage text and the command/output tail differ; the tail's solve_scale_pcg
replaces the PCG solver entry point while the loads, Jacobi preparation and
apply/stencil operators remain reused byte-for-byte, adding bounded traced
passes with compensated true residual, stagnation refusal and a dry budget.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PCG_MAIN = HERE.parent / "pcg" / "src" / "main.blood"
PCG_MAIN_SHA256 = "5054d80986b5169db1f624be91a33ad6db335c0515271885f336982dc29ec025"
TAIL = HERE / "src" / "command_tail.blood"
SPLIT_MARKER = "\nfn command(args: [str]) -> u8 needs { std.sys.Stdio } {"

REPLACEMENTS = (
    ("namespace p5pcg;", "namespace p5scale;"),
    ("const MAX_NY: u64 = 128", "const MAX_NY: u64 = 1024"),
    ("const MAX_DOFS: u64 = 70000", "const MAX_DOFS: u64 = 4200450"),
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
        '"ny \'$text\' must be an even integer in [2, 1024]"',
    ),
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def generate(pcg_main: Path = PCG_MAIN, tail: Path = TAIL) -> bytes:
    source = pcg_main.read_bytes()
    digest = sha256_bytes(source)
    if digest != PCG_MAIN_SHA256:
        raise ValueError(
            f"pcg source SHA-256 mismatch: {digest} != {PCG_MAIN_SHA256}"
        )
    text = source.decode("utf-8")
    if text.count(SPLIT_MARKER) != 1:
        raise ValueError("pcg source command marker not found exactly once")
    core = text.split(SPLIT_MARKER, 1)[0]
    for old, new in REPLACEMENTS:
        if core.count(old) != 1:
            raise ValueError(f"expected one occurrence of {old!r} in pcg core")
        core = core.replace(old, new)
    if "p5pcg" in core:
        raise ValueError("residual p5pcg reference left in generated core")
    tail_text = tail.read_text(encoding="utf-8")
    generated = core + "\n" + tail_text
    if not generated.endswith("\n"):
        generated += "\n"
    return generated.encode("utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=PCG_MAIN)
    parser.add_argument("--tail", type=Path, default=TAIL)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    try:
        generated = generate(args.source, args.tail)
    except (OSError, ValueError) as error:
        print(f"gen_scale: {error}", file=sys.stderr)
        return 1
    if args.check:
        if not args.out.is_file() or args.out.read_bytes() != generated:
            print("gen_scale: generated source differs from --out", file=sys.stderr)
            return 1
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(generated)
    print(
        f"pcg_source_sha256={PCG_MAIN_SHA256} "
        f"generated_source_sha256={sha256_bytes(generated)} "
        f"bytes={len(generated)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
