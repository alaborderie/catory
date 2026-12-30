"""Audit one-step coupled T3 shared-edge runs against the rational solution."""

import argparse
from collections import namedtuple
import fcntl
from functools import lru_cache
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import time

if __package__:
    from . import reference
else:
    import reference


ROOT = Path(__file__).resolve().parents[4]
SOLVERS = ("dense", "sparse")
ORDERS = ("forward", "reversed")
SPARSE = "solver sparse_elastic_direct"
U = 4e-5
FORCE_TOL = float(reference.REACTION_REL_TOL) * 25200
ENERGY_TOL = float(reference.ENERGY_REL_TOL) * 0.504
BAR_TOL = float(reference.BAR_UM_REL_TOL) * 40
DISP_TOL = float(reference.SUPPORT_DISP_REL_TOL) * U
RESIDUAL_TOL = float(reference.FREE_RESIDUAL_REL_TOL)
solve = lru_cache(maxsize=12)(reference.solve_case)


class AuditDisagreementError(ValueError):
    """The solver output failed a required check."""


def require(condition, message):
    if not condition:
        raise AuditDisagreementError(message)


def driven_nodes(full):
    return range(2 if full else 14, 21, 3)


def _model(flip, full, owner_order, solver, fault=None):
    if (type(flip) is not bool or type(full) is not bool
            or owner_order not in ORDERS or solver not in SOLVERS):
        raise ValueError("invalid case parameters")
    nodes = [(f"{400*i/1000:g}", f"{25*j/1000:g}")
             for j in range(7) for i in range(3)]
    triangles = []
    for j in range(6):
        for i in range(2):
            a = 3*j + i
            b, c, d = a+1, a+3, a+4
            triangles.extend(((a, b, c), (b, d, c)) if flip else
                             ((a, b, d), (a, d, c)))
    if owner_order == "reversed":
        triangles.reverse()
    lines = ["concrete_elastic 30000000000 0.2",
             "steel 210000000000 500000000 2000000000",
             "thickness 0.1", "net_volume uniform_smeared_net"]
    if solver == "sparse":
        lines.append(SPARSE)
    lines.append("nodes 21")
    lines.extend(f"node {n} {x} {y}" for n, (x, y) in enumerate(nodes))
    lines.extend(f"element {n} {a} {b} {c}"
                 for n, (a, b, c) in enumerate(triangles))
    lines.append("bar 0.0003 0 0.075 0.8 0.075")
    for start in (9, 10):
        edge = {start, start+1}
        incident = [tri for tri in triangles if edge.issubset(tri)]
        strips = [{n//3 for n in tri} for tri in incident]
        expected = [{2, 3}, {3, 4}]
        require(strips == (expected if owner_order == "forward" else expected[::-1]),
                "incorrect edge incidence or owner order")
        owners = incident[:1]
        if start == 10 and fault == "omission_gap":
            continue
        if start == 9 and fault == "double_count_shared_edge":
            owners = incident
        if start == 9 and fault == "undeclared_owner":
            owners = [(9, 10, 12)]
        for tri in owners:
            ids = " ".join(map(str, tri))
            coords = " ".join(v for n in (*tri, start, start+1) for v in nodes[n])
            lines.append(f"segment {ids} {coords}")
    lines.extend(f"fix {n} x" for n in range(0, 21, 3))
    lines.append("fix 0 y")
    lines.extend(f"drive {n} x" for n in driven_nodes(full))
    lines.append("load 0.00004")
    return "\n".join(lines) + "\n"


def build_model_text(flip, full, owner_order, solver):
    return _model(flip, full, owner_order, solver)


def build_refusal_cases(solver="dense"):
    return {fault: _model(False, True, "forward", solver, fault)
            for fault in ("omission_gap", "double_count_shared_edge", "undeclared_owner")}


ROWS = {
    "node": namedtuple("Node", "ux uy fxc fyc fxs fys fx fy"),
    "concrete": namedtuple("Concrete", "area thickness volume exx eyy gxy sxx syy sxy "
                           "damage kappa tangent secant density stored_energy"),
    "steel": namedtuple("Steel", "length strain stress fy plastic alpha tangent diss "
                        "ddiss density regime axial_force energy diss_step"),
    "global": namedtuple("Global", "u free_dofs iterations predictor residual_max "
                         "residual_x residual_y tangent_condensed energy_concrete "
                         "energy_steel energy_total dc dc_cum ds ds_cum dt dt_cum "
                         "fixed_x driven_x fixed_y driven_y volume_concrete volume_steel"),
}
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def _parse(stdout_text, solver):
    require(solver in SOLVERS, "unknown solver")
    rows = {kind: [None]*size for kind, size in
            (("node", 21), ("concrete", 24), ("steel", 2), ("global", 1))}
    header = False
    for line in stdout_text.splitlines():
        if line.startswith("#"):
            if line[1:].lstrip().startswith("solver"):
                require(solver == "sparse" and not header and line.startswith("# "+SPARSE+":"),
                        "unexpected solver header")
                header = True
            continue
        fields = line.split()
        if not fields:
            continue
        kind = fields[0]
        require(kind in rows and fields[1:2] == ["0"], "unknown row or step")
        offset = 2 if kind == "global" else 3
        names = ROWS[kind]._fields
        require(len(fields) == offset + len(names), f"wrong {kind} field count")
        idx = 0
        if kind != "global":
            require(re.fullmatch("[0-9]{1,2}", fields[2]), "invalid row index")
            idx = int(fields[2])
        require(idx < len(rows[kind]) and rows[kind][idx] is None,
                f"duplicate or invalid {kind} index")
        values = []
        for name, token in zip(names, fields[offset:]):
            if name == "regime":
                require(token == "elastic", "inelastic steel")
                values.append(token)
            else:
                require(NUMBER.fullmatch(token) and math.isfinite(float(token)),
                        f"invalid {kind}.{name}")
                values.append(float(token))
        rows[kind][idx] = ROWS[kind](*values)
    require(header == (solver == "sparse"), "missing solver header")
    for kind, records in rows.items():
        require(None not in records, f"missing {kind} row")
    return rows


def close(label, actual, expected, tolerance):
    require(abs(actual - float(expected)) <= tolerance,
            f"{label} got {actual}, expected {float(expected)} ± {tolerance}")


def compare(actual, expected):
    close("R", actual["R"], expected["R"], FORCE_TOL)
    close("energy_total", actual["energy_total"], expected["energy_total"], ENERGY_TOL)
    for key, tol in (("bar_um", BAR_TOL), ("right_N", FORCE_TOL)):
        require(len(actual[key]) == len(expected[key]), f"wrong {key} size")
        for i, (a, b) in enumerate(zip(actual[key], expected[key])):
            close(f"{key}[{i}]", a, b, tol)


def audit_run(stdout_text, flip, full, solver, ref):
    rows = _parse(stdout_text, solver)
    nodes = rows["node"]
    g = rows["global"][0]
    driven = driven_nodes(full)
    close("load", g.u, U, DISP_TOL)
    require(g.free_dofs == 42-8-len(driven), "wrong free DOF count")
    free = []
    for n, row in enumerate(nodes):
        if n % 3 == 0 or n in driven:
            close(f"ux[{n}]", row.ux, U if n in driven else 0, DISP_TOL)
        else:
            free.append(abs(row.fx))
        if n == 0:
            close("uy[0]", row.uy, 0, DISP_TOL)
        else:
            free.append(abs(row.fy))
    residual = max(free)
    close("free residual", residual, 0, RESIDUAL_TOL * max(abs(g.driven_x), 1))
    right = [nodes[n].fx for n in driven]
    fixed_x = math.fsum(r.fx for r in nodes[::3])
    driven_x = math.fsum(right)
    balance_tol = RESIDUAL_TOL * 25200
    for name, force in (("fixed_x", fixed_x), ("driven_x", driven_x),
                        ("fixed_y", nodes[0].fy), ("driven_y", 0)):
        close(name, getattr(g, name), force, balance_tol)
    close("support x", fixed_x + driven_x, 0, balance_tol)
    close("support y", nodes[0].fy, 0, balance_tol)
    close("global support x", g.fixed_x + g.driven_x, 0, balance_tol)
    close("global support y", g.fixed_y, 0, balance_tol)
    close("sum fx", math.fsum(r.fx for r in nodes), 0, FORCE_TOL)
    close("sum fy", math.fsum(r.fy for r in nodes), 0, FORCE_TOL)
    moment = math.fsum(0.4*(n%3)*r.fy - 0.025*(n//3)*r.fx for n, r in enumerate(nodes))
    close("moment", moment, 0, FORCE_TOL)
    work = 0.5 * math.fsum(r.ux*r.fx + r.uy*r.fy for r in nodes)
    close("work", work, g.energy_total, ENERGY_TOL)
    close("energy sum", g.energy_concrete + g.energy_steel, g.energy_total, ENERGY_TOL)
    require(not any((g.dc, g.dc_cum, g.ds, g.ds_cum, g.dt, g.dt_cum)), "dissipation")
    bars = []
    for s, steel in enumerate(rows["steel"]):
        require(not any((steel.diss, steel.ddiss, steel.diss_step, steel.plastic,
                         steel.alpha)), "irreversible steel response")
        close("interval length", steel.length, 0.4, BAR_TOL/40 * 0.4)
        elongation = 1e6 * (nodes[10+s].ux - nodes[9+s].ux)
        measured = 1e6 * steel.length * steel.strain
        close("steel vs nodes", measured, elongation, BAR_TOL)
        bars.append(elongation)
    result = dict(R=g.driven_x, energy_total=g.energy_total, bar_um=bars,
                  right_N=right, max_free_residual=residual)
    compare(result, ref)
    for steel, expected in zip(rows["steel"], ref["bar_um"]):
        close("steel vs reference", 1e6 * steel.length * steel.strain, expected, BAR_TOL)
    error = abs(g.driven_x - float(ref["R"]))
    for count in (0, 2):
        distance = abs(g.driven_x - float(solve(count, flip, full)["R"]))
        require(distance > max(error, FORCE_TOL), f"ambiguous count {count}")
    if not full:
        other = solve(1, not flip, full)
        require(error < abs(g.driven_x - float(other["R"])), "ambiguous diagonal")
    return result


def remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("budget exhausted")
    return seconds


def invoke(binary, model, deadline, record, raw_dir):
    remaining(deadline)
    stdout = None
    proc = subprocess.Popen([str(binary), str(model)], start_new_session=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        stdout, stderr = proc.communicate(timeout=remaining(deadline))
    except BaseException:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = proc.communicate()
        raise
    finally:
        if stdout is not None:
            record.update(exit_code=proc.returncode, stderr_bytes=len(stderr),
                          stdout_sha256=hashlib.sha256(stdout).hexdigest())
            if raw_dir:
                filename = record["case"] + ".stdout"
                (raw_dir / filename).write_bytes(stdout)
                record["stdout_file"] = filename
    return proc.returncode, stdout, stderr


def matrix(args, report, deadline, folder):
    def run(name, source, refusal=False):
        record = {"case": name}
        report["runs"].append(record)
        model = folder / "tie.txt"
        model.write_text(source, encoding="ascii")
        code, stdout, stderr = invoke(args.binary, model, deadline, record, args.raw_dir)
        if refusal:
            record["stderr"] = stderr.decode("utf-8", "replace").strip()
            require(code == 2 and not stdout and stderr, "expected input refusal")
        else:
            require(code == 0, f"solver exited {code}")
        return record, stdout

    for full, flip in itertools.product((True, False), (False, True)):
        ref = solve(1, flip, full)
        results = {}
        for order, solver in itertools.product(ORDERS, SOLVERS):
            name = f"{'full' if full else 'partial'}_flip{int(flip)}_{order}_{solver}"
            record, stdout = run(name, build_model_text(flip, full, order, solver))
            result = audit_run(stdout.decode("ascii"), flip, full, solver, ref)
            record.update(result)
            if solver == "sparse":
                compare(result, results[order, "dense"])
            if order == "reversed":
                compare(result, results["forward", solver])
            results[order, solver] = result
            record["passed"] = True
    for solver in SOLVERS:
        for fault, source in build_refusal_cases(solver).items():
            record, _ = run(f"{fault}_{solver}", source, refusal=True)
            record["passed"] = True
    remaining(deadline)


def check_memory(minimum):
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            _, amount, unit = line.split()
            if unit == "kB" and int(amount) >= minimum * 1024**2:
                return
            break
    raise RuntimeError("insufficient or unknown MemAvailable")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "reinforced/build/reinforced")
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--min-mem-gib", type=float, default=4.0)
    parser.add_argument("--budget-seconds", type=float, default=45.0)
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not (0 <= args.min_mem_gib < math.inf and 0 < args.budget_seconds < math.inf):
        parser.error("invalid memory or time budget")
    args.binary = args.binary.resolve()
    if args.raw_dir:
        args.raw_dir = args.raw_dir.resolve()
        if args.raw_dir.is_relative_to(ROOT):
            parser.error("raw directory must be outside the repository")
    out = (args.out or (args.raw_dir or Path.cwd()) / "results.json").resolve()
    if out == args.binary or (args.lock and out == args.lock.resolve()):
        parser.error("report must be distinct from binary and lock")
    label = args.binary.relative_to(ROOT) if args.binary.is_relative_to(ROOT) else args.binary.name
    report = dict(binary=str(label), binary_sha256=None, passed=False, runs=[])
    deadline = time.monotonic() + args.budget_seconds
    lock = None
    try:
        if args.lock:
            lock = args.lock.open("a")
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as stream:
            try:
                if args.raw_dir:
                    args.raw_dir.mkdir(parents=True, exist_ok=True)
                check_memory(args.min_mem_gib)
                report["binary_sha256"] = hashlib.sha256(args.binary.read_bytes()).hexdigest()
                with tempfile.TemporaryDirectory() as folder:
                    matrix(args, report, deadline, Path(folder))
                report["passed"] = True
            except BaseException as exc:
                report["error"] = type(exc).__name__
                if isinstance(exc, AuditDisagreementError):
                    report["detail"] = str(exc)
                raise
            finally:
                json.dump(report, stream, indent=2, allow_nan=False)
                stream.write("\n")
    finally:
        if lock:
            lock.close()


if __name__ == "__main__":
    main()
