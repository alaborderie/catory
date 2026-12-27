#!/usr/bin/env python3
"""Thread scaling of the conjugate gradient on the pure bending case.

    make -C plane plane
    python3 -I perf/pcg/bench.py --ny 256 --rounds 3 --witness /path/to/old/plane --out new.json

Every run is a whole `plane` process. Runs of one mesh are shuffled within each
round. Phases come from CATORY_TIMING, peak memory and CPU time from GNU time.
Each distinct output is judged by plane/validation/bending.py, which recomputes
the errors and the residual itself.
"""

import argparse
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY / "plane" / "validation"))
import bending  # noqa: E402

WITNESS = "witness"


def run(binary, model, folder, env):
    """One solver process: its output file and what it cost."""
    out, stats = folder / "out.txt", folder / "time.txt"
    load = os.getloadavg()[0]
    with open(out, "w") as stdout:
        done = subprocess.run(
            ["/usr/bin/time", "-f", "%e %U %S %M", "-o", str(stats), str(binary), str(model)],
            stdout=stdout, stderr=subprocess.PIPE, text=True, env={**os.environ, **env})
    if done.returncode != 0:
        raise RuntimeError(f"solver exit {done.returncode}: {done.stderr.strip()}")
    wall, user, system, rss = stats.read_text().split()
    sample = {"wall_s": float(wall), "cpu_s": round(float(user) + float(system), 2),
              "peak_rss_MiB": round(int(rss) / 1024, 1), "load_1min": round(load, 1)}
    for field in done.stderr.split()[1:] if done.stderr.startswith("timing ") else []:
        name, value = field.split("=")
        sample[name] = int(value)
    return out, sample


def largest_gap(witness, other):
    """Largest difference of each quantity, over its largest magnitude in the witness.
    Reactions of pure bending are zero up to rounding, so theirs are over the
    resultant of one half-edge load instead."""
    gaps = {}
    for name, a, b in zip(("displacement", "reaction", "stress"), witness, other):
        if name == "stress":
            a, b = [v for s in a for v in s], [v for s in b for v in s]
        if len(a) != len(b):
            raise RuntimeError(f"{name}: {len(b)} values, witness has {len(a)}")
        scale = (bending.THICKNESS * bending.SIGMA_MAX * bending.HEIGHT / 4
                 if name == "reaction" else max(abs(x) for x in a))
        gaps[name] = max(abs(x - y) for x, y in zip(a, b)) / scale
    return gaps


def measure(args, ny, folder):
    mesh = bending.Mesh(ny)
    model = folder / "model.txt"
    with open(model, "w") as f:
        bending.write_model(mesh, f)
    configurations = [str(t) for t in args.threads] + ([WITNESS] if args.witness else [])
    samples = {c: [] for c in configurations}
    digests = {}
    outputs = {}
    for round_number in range(args.rounds):
        order = random.sample(configurations, len(configurations))
        for c in order:
            if c == WITNESS:
                out, sample = run(args.witness, model, folder, {})
            else:
                out, sample = run(args.binary, model, folder, {
                    "CATORY_THREADS": c, "CATORY_PARALLEL_MIN": str(args.parallel_min),
                    "CATORY_TIMING": "1"})
            digest = hashlib.sha256(out.read_bytes()).hexdigest()
            digests.setdefault(c, set()).add(digest)
            if digest not in outputs:
                with open(out) as f:
                    outputs[digest] = bending.read_output(f)
            samples[c].append(sample)
            print(f"ny={ny} round={round_number} {c}: {sample['wall_s']}s "
                  f"load={sample['load_1min']}", file=sys.stderr, flush=True)

    current = sorted(set().union(*(digests[str(t)] for t in args.threads)))
    level = {**bending.counts(ny),
             "identical_output_across_threads_and_rounds": len(current) == 1, "outputs": {}}
    for digest, (u, reaction, stress, solver) in outputs.items():
        judged = bending.evaluate(mesh, u, reaction, stress)
        level["outputs"][digest] = {
            "configurations": [c for c in configurations if digest in digests[c]],
            "iterations": solver["iterations"],
            **{k: judged[k] for k in ("true_relative_residual", "l2_u_relative",
                                      "l2_stress_relative", "strain_energy_over_exact")},
        }
    if args.witness:
        (witness,) = digests[WITNESS]
        level["largest_gap_to_witness"] = largest_gap(outputs[witness][:3], outputs[current[0]][:3])
    level["configurations"] = {}
    for c in configurations:
        median = {k: statistics.median(s[k] for s in samples[c]) for k in samples[c][0]}
        spread = [min(s["wall_s"] for s in samples[c]), max(s["wall_s"] for s in samples[c])]
        level["configurations"][c] = {"median": median, "wall_min_max_s": spread,
                                      "samples": samples[c]}
    return level


def table(level):
    base = level["configurations"].get("1", {}).get("median")
    print(f"\nny={level['ny']}, {level['dofs']} dofs, median of each column, speedup against 1")
    print("| threads | tasks | assembly s | solve s | total wall s [min, max] | speedup solve | speedup wall | CPU s | peak RSS MiB |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, c in level["configurations"].items():
        m = c["median"]
        ns = lambda key: f"{m[key] / 1e9:.3f}" if key in m else "-"
        solve = f"{base['solve_ns'] / m['solve_ns']:.2f}" if base and "solve_ns" in m else "-"
        wall = f"{base['wall_s'] / m['wall_s']:.2f}" if base and m["wall_s"] else "-"
        low, high = c["wall_min_max_s"]
        print(f"| {name} | {m.get('tasks', '-')} | {ns('assembly_ns')} | {ns('solve_ns')} | "
              f"{m['wall_s']:.2f} [{low:.2f}, {high:.2f}] | {solve} | {wall} | "
              f"{m['cpu_s']:.1f} | {m['peak_rss_MiB']:.0f} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ny", type=int, nargs="+", default=[256])
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--parallel-min", type=int, default=0, help="CATORY_PARALLEL_MIN, in dofs")
    parser.add_argument("--binary", type=Path, default=REPOSITORY / "plane" / "build" / "plane")
    parser.add_argument("--witness", type=Path, help="another build to run and compare with")
    parser.add_argument("--out", type=Path, help="JSON report; an existing file is not replaced")
    args = parser.parse_args()
    args.binary = args.binary.resolve()
    if args.witness:
        args.witness = args.witness.resolve()
    if args.out and args.out.exists():
        parser.error(f"{args.out} exists")
    before = os.getloadavg()
    levels = []
    with tempfile.TemporaryDirectory() as folder:
        for ny in args.ny:
            levels.append(measure(args, ny, Path(folder)))
            table(levels[-1])
            sys.stdout.flush()
    environment = bending.environment(args.binary)
    if args.witness:
        environment["witness_binary_sha256"] = hashlib.sha256(args.witness.read_bytes()).hexdigest()
    report = {"environment": environment, "rounds": args.rounds, "parallel_min": args.parallel_min,
              "load_average_before_after": [[round(v, 1) for v in before],
                                            [round(v, 1) for v in os.getloadavg()]],
              "levels": levels}
    if args.out:
        with open(args.out, "x") as f:
            json.dump(report, f, indent=1, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    main()
