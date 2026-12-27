#!/usr/bin/env python3
"""Loads near the f64 maximum on large meshes, sequential and parallel.

    make bar && python3 -I perf/validate_load.py [--base /path/to/other/bar]

With L = A = 1 and E = 1e300 the exact solution at node i is x = i / n,
u = (F / E) (i / n) and R(0) = -F; neither reference uses a printed value.
For |F| = 1e308 the numerator F + k u of the back substitution overflows near
the loaded end, so the large meshes take the solver's fallback branch. Every
thread count (and ``--base``) must give the bytes of one thread, and the values
of that reference must match the exact solution. Every check raises
``ValidationError``, never ``assert``, so ``python3 -O`` validates as much.
"""

import argparse
import hashlib
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
E = 1e300
SIZES = (2, 4096, 100_000, 1_000_000)


class ValidationError(Exception):
    pass


def require(condition, detail):
    if not condition:
        raise ValidationError(detail)


def run(binary, force, n, threads, out):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CATORY_", "BLOOD_"))}
    env.update(CATORY_THREADS=str(threads), CATORY_PARALLEL_MIN="0", BLOOD_THREADS="16")
    with open(out, "wb") as f:
        subprocess.run([str(binary), "1", "1", repr(E), repr(force), str(n)], stdout=f, env=env, check=True)
    h = hashlib.sha256()
    with open(out, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify(path, force, n):
    """Largest relative errors on u and on the force balance over all rows."""
    worst_u = worst_r = 0.0
    rows = 0
    with open(path) as lines:
        for line in lines:
            fields = line.split()
            try:
                require(len(fields) == 4 and int(fields[0]) == rows and rows <= n, f"bad row {rows}: {line!r}")
                x, u, r = map(float, fields[1:])
            except ValueError:
                raise ValidationError(f"bad row {rows}: {line!r}") from None
            require(all(map(math.isfinite, (x, u, r))), f"non finite value in row {rows}: {line!r}")
            require(abs(x - rows / n) <= 1e-12, f"row {rows}: x is not {rows}/{n}: {line!r}")
            exact = force / E * (rows / n)
            if exact:
                worst_u = max(worst_u, abs(u - exact) / abs(exact))
            else:
                require(u == 0.0, f"row {rows}: u is not zero: {line!r}")
            worst_r = max(worst_r, abs((r + force if rows == 0 else r) / force))
            rows += 1
    require(rows == n + 1, f"expected {n + 1} rows, got {rows}")
    require(worst_u <= 1e-9 and worst_r <= 1e-8, f"errors too large: u {worst_u:.1e}, balance {worst_r:.1e}")
    return worst_u, worst_r


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--binary", type=Path, default=ROOT / "build" / "bar")
    parser.add_argument("--base", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as scratch:
        reference_file, other = os.path.join(scratch, "reference"), os.path.join(scratch, "other")
        for n in args.sizes:
            for force in (1e308, -1e308):
                reference = run(args.binary.resolve(), force, n, 1, reference_file)
                worst_u, worst_r = verify(reference_file, force, n)
                others = [(args.binary, t) for t in (2, 4, 8, 16)]
                if args.base:
                    others.append((args.base, 1))
                for binary, threads in others:
                    digest = run(binary.resolve(), force, n, threads, other)
                    require(digest == reference, f"n={n} F={force:+.0e}: {binary} with {threads} threads differs")
                print(f"n={n} F={force:+.0e}: {len(others) + 1} runs identical, sha256 {reference[:16]}, "
                      f"max rel. error u {worst_u:.1e}, balance {worst_r:.1e}")


if __name__ == "__main__":
    try:
        main()
    except (ValidationError, subprocess.CalledProcessError) as error:
        sys.exit(f"validate_load: {error}")
