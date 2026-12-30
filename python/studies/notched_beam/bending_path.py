"""Run an illustrative spectral AT2 displacement path from the original archive."""

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

from animation import render
from comparison import compare
from extract import SPECIMENS, extract
from footprint import AT2, probe

_LOCK_PATH = None
_LOCK_MODULE = None


def _load_lock_module():
    global _LOCK_MODULE
    if _LOCK_MODULE is not None:
        return _LOCK_MODULE

    guard = Path(__file__).resolve().parent / "mesh_refinement" / "mesh_refinement.py"
    for module in tuple(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if isinstance(filename, (str, Path)) and Path(filename).resolve() == guard:
            _LOCK_MODULE = module
            return module

    spec = importlib.util.spec_from_file_location("_catory_mesh_refinement_lock", guard)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load study lock module from {guard}")
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(spec.name)
    saved_path = sys.path.copy()
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if previous is None:
            del sys.modules[spec.name]
        else:
            sys.modules[spec.name] = previous
        raise
    finally:
        sys.path[:] = saved_path
    _LOCK_MODULE = module
    return module


def _solver_lock_fds() -> tuple[int, ...]:
    guard = _load_lock_module()
    target = Path(_LOCK_PATH) if _LOCK_PATH is not None else guard.DEFAULT_LOCK_PATH
    state, fd = guard._checked_lock(target)
    if state is not guard._LockState.EXCLUSIVE or fd is None or fd < 3:
        raise RuntimeError("expected inherited exclusive study lock on a dedicated fd (>= 3)")
    return (fd,)


def simulate(record, *, h, width, travel, steps, gc, binary, direct, timeout,
             unilateral=False, extra_fractions=(), align_pad=False, pass_fds=()):
    pass_fds = tuple(pass_fds)
    if any(isinstance(fd, bool) or not isinstance(fd, int) or fd < 3 for fd in pass_fds):
        raise ValueError("pass_fds must contain dedicated file descriptors >= 3")
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if not all(math.isfinite(x) and x > 0 for x in (h, travel, gc, timeout)):
        raise ValueError("h, travel, Gc and timeout must be finite and positive")
    extra_fractions = tuple(extra_fractions)
    if any(not 0 < f < 1 for f in extra_fractions):
        raise ValueError("additional fractions must lie strictly between zero and one")
    fractions = sorted(set(extra_fractions).union(i / steps for i in range(1, steps + 1)))
    at2 = (gc, *AT2[1:])
    case = probe(record["geometry_m"], h, width, binary=binary, direct=direct,
                 spectral=True, fields=True, unilateral=unilateral, align_pad=align_pad,
                 travel=travel, at2=at2,
                 fractions=fractions, timeout=timeout, pass_fds=pass_fds)
    history = case["history"]
    peak = max(range(len(history)), key=lambda k: history[k]["force_N"])
    for row in history:
        row["force_imbalance_N"] = math.fsum((row["left_N"], row["right_N"], -row["force_N"]))
        row["work_gap_J"] = math.fsum((row["work_trapezoid_J"], -row["elastic_J"],
                                       -row["fracture_J"]))
    case.update(specimen=record["specimen"], role=record["role"], source=record["source"],
                geometry_m=record["geometry_m"], h_m=h, spectral=True, at2=at2,
                method="direct" if direct else "pcg", peak_sample=peak + 1,
                peak_at_boundary=peak in (0, len(history) - 1),
                bilateral_loading=not unilateral, illustrative=True)
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path, help="simulation JSON, including nodal fields")
    parser.add_argument("--html", type=Path)
    parser.add_argument("--comparison", type=Path, help="local force-CMOD comparison JSON")
    parser.add_argument("--specimen", choices=SPECIMENS, default="Ep134")
    parser.add_argument("--binary")
    parser.add_argument("--unilateral", action="store_true",
                        help="allow nodes to detach from the frictionless loading platen")
    parser.add_argument("--align-pad", action="store_true",
                        help="place mesh columns at both loading edges")
    parser.add_argument("--pcg", action="store_true")
    parser.add_argument("--timeout", type=float, default=240.)
    parser.add_argument("--h", type=float, default=.01, help="mesh size in m")
    parser.add_argument("--width", type=float, default=.02, help="requested loading width in m")
    parser.add_argument("--travel", type=float, default=100e-6, help="final travel in m")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--extra-fractions", type=float, nargs="+", default=(),
                        help="additional load fractions between zero and one")
    parser.add_argument("--gc", type=float, default=AT2[0], help="fracture energy in J/m²")
    parser.add_argument("--require-study-lock", action="store_true",
                        help="require and preserve the exclusive mesh-refinement lock")
    args = parser.parse_args()
    paths = [p.resolve() for p in (args.archive, args.output, args.html, args.comparison) if p is not None]
    if len(set(paths)) != len(paths):
        parser.error("archive and output paths must be distinct")
    pass_fds = _solver_lock_fds() if args.require_study_lock else ()
    record = extract(args.archive, args.specimen)
    case = simulate(record, h=args.h, width=args.width, travel=args.travel, steps=args.steps,
                    gc=args.gc, binary=args.binary, direct=not args.pcg, timeout=args.timeout,
                    unilateral=args.unilateral, extra_fractions=args.extra_fractions,
                    align_pad=args.align_pad, pass_fds=pass_fds)
    args.output.write_text(json.dumps(case, allow_nan=False) + "\n", encoding="utf-8")
    if args.comparison:
        comparison = compare(record, case["history"])
        args.comparison.write_text(json.dumps(comparison, allow_nan=False) + "\n", encoding="utf-8")
    if args.html:
        args.html.write_text(render(case["points"], case["cells"], case["history"]),
                             encoding="utf-8")


if __name__ == "__main__":
    main()
