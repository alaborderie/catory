"""Run an illustrative spectral AT2 displacement path from the original archive."""

import argparse
import json
import math
from pathlib import Path

from animation import render
from comparison import compare
from extract import SPECIMENS, extract
from footprint import AT2, probe


def simulate(record, *, h, width, travel, steps, gc, binary, direct, timeout):
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if not all(math.isfinite(x) and x > 0 for x in (h, travel, gc, timeout)):
        raise ValueError("h, travel, Gc and timeout must be finite and positive")
    at2 = (gc, *AT2[1:])
    case = probe(record["geometry_m"], h, width, binary=binary, direct=direct,
                 spectral=True, fields=True, travel=travel, at2=at2,
                 fractions=tuple(i / steps for i in range(1, steps + 1)), timeout=timeout)
    history = case["history"]
    peak = max(range(steps), key=lambda k: history[k]["force_N"])
    for row in history:
        row["force_imbalance_N"] = math.fsum((row["left_N"], row["right_N"], -row["force_N"]))
        row["work_gap_J"] = math.fsum((row["work_trapezoid_J"], -row["elastic_J"],
                                       -row["fracture_J"]))
    case.update(specimen=record["specimen"], role=record["role"], source=record["source"],
                geometry_m=record["geometry_m"], h_m=h, spectral=True, at2=at2,
                method="direct" if direct else "pcg", peak_sample=peak + 1,
                peak_at_boundary=peak in (0, steps - 1),
                bilateral_loading=True, illustrative=True)
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path, help="simulation JSON, including nodal fields")
    parser.add_argument("--html", type=Path)
    parser.add_argument("--comparison", type=Path, help="local force-CMOD comparison JSON")
    parser.add_argument("--specimen", choices=SPECIMENS, default="Ep134")
    parser.add_argument("--binary")
    parser.add_argument("--pcg", action="store_true")
    parser.add_argument("--timeout", type=float, default=240.)
    parser.add_argument("--h", type=float, default=.01, help="mesh size in m")
    parser.add_argument("--width", type=float, default=.02, help="requested loading width in m")
    parser.add_argument("--travel", type=float, default=100e-6, help="final travel in m")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--gc", type=float, default=AT2[0], help="fracture energy in J/m²")
    args = parser.parse_args()
    paths = [p.resolve() for p in (args.archive, args.output, args.html, args.comparison) if p is not None]
    if len(set(paths)) != len(paths):
        parser.error("archive and output paths must be distinct")
    record = extract(args.archive, args.specimen)
    case = simulate(record, h=args.h, width=args.width, travel=args.travel, steps=args.steps,
                    gc=args.gc, binary=args.binary, direct=not args.pcg, timeout=args.timeout)
    args.output.write_text(json.dumps(case, allow_nan=False) + "\n", encoding="utf-8")
    if args.comparison:
        comparison = compare(record, case["history"])
        args.comparison.write_text(json.dumps(comparison, allow_nan=False) + "\n", encoding="utf-8")
    if args.html:
        args.html.write_text(render(case["points"], case["cells"], case["history"]),
                             encoding="utf-8")


if __name__ == "__main__":
    main()
