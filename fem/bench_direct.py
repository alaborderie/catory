"""PCG against the direct solver on cantilevers and heated boxes, 2D and 3D.

Wall time and peak resident memory are those of the whole solver process (input,
assembly, solve, output), measured by GNU time, median of `--repeat` runs.
Run `make bench`, or `python3 -I bench_direct.py --repeat 5` on built binaries.
"""

import argparse
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "tests"))
import meshes  # noqa: E402

CASES = (
    ("plane", (200, 20), (10.0, 1.0)),
    ("plane", (200, 200), (1.0, 1.0)),
    ("plane", (800, 40), (20.0, 1.0)),
    ("solid", (80, 4, 4), (20.0, 1.0, 1.0)),
    ("solid", (20, 20, 20), (1.0, 1.0, 1.0)),
    ("thermal", (300, 300), (1.0, 1.0)),
    ("thermal", (30, 30, 30), (1.0, 1.0, 1.0)),
)


def measure(solver, model, flags, folder):
    report, output = folder / "time.txt", folder / "out.txt"
    with open(output, "w") as out:
        done = subprocess.run(
            ["/usr/bin/time", "-o", str(report), "-f", "%e %M",
             str(meshes.BINARIES[solver]), *flags, str(model)],
            stdout=out, stderr=subprocess.PIPE, text=True, timeout=1800)
    if done.returncode:
        return None, done.stderr.strip()
    seconds, kib = report.read_text().split()
    return (float(seconds), int(kib) / 1024, output.read_text()), None


def main():
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--repeat", type=int, default=3)
    options.add_argument("--limit-mib", type=int, default=2048)
    args = options.parse_args()
    if args.repeat < 1:
        options.error("--repeat must be positive")
    print("| case | dofs | method | time s | peak RSS MiB | factor MiB | iterations "
          "| residual | max rel. diff. |")
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|")
    for solver, cells, sides in CASES:
        dim = len(cells)
        text = (meshes.heated if solver == "thermal" else meshes.cantilever)(cells, sides)
        name = f"{solver} {dim}D {'x'.join(map(str, cells))}"
        nodes = 1
        for c in cells:
            nodes *= c + 1
        dofs = nodes * (1 if solver == "thermal" else dim)
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            model = folder / "model.txt"
            model.write_text(text)
            reference = None
            for label, flags in (("PCG", ()), ("LDLt", (f"--direct={args.limit_mib}",))):
                runs, error = [], None
                for _ in range(args.repeat):
                    result, error = measure(solver, model, flags, folder)
                    if error is not None:
                        break
                    runs.append(result)
                if error is not None:
                    print(f"| {name} | {dofs} | {label} | refused: {error} |")
                    continue
                rows, info = meshes.parse(runs[0][2])
                field = meshes.primary(solver, rows, dim)
                if label == "PCG":
                    reference = field
                    gap = ""
                elif reference is None:
                    gap = "N/A"
                else:
                    gap = f"{meshes.difference(reference, field):.1e}"
                factor = f"{info['factor_bytes'] / 2**20:.1f}" if flags else ""
                print(f"| {name} | {dofs} | {label} | {statistics.median(r[0] for r in runs):.2f} "
                      f"| {statistics.median(r[1] for r in runs):.0f} | {factor} "
                      f"| {info['iterations']:.0f} | {info['relative_residual']:.1e} | {gap} |",
                      flush=True)


if __name__ == "__main__":
    main()
