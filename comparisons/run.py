#!/usr/bin/python3
"""Run the Catory binaries on the comparison cases and write a JSON report.

    /usr/bin/python3 -B comparisons/run.py                 build, run, compare, write results.json
    /usr/bin/python3 -B comparisons/run.py --export DIR    write neutral model files
    /usr/bin/python3 -B comparisons/run.py --external DIR  compare another solver's fields
    /usr/bin/python3 -B comparisons/run.py --bending 12 16 20

Needs Linux, GNU /usr/bin/time, NumPy and Blood (BLOOD=/path to override).
"""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

import oracle
from cases import CASES

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BUILD = HERE / "build"
SOLVERS = ("plane", "solid", "thermal")
SOURCE_DIRS = ("fem", "plane/src", "solid/src", "thermal/src")

# Acceptance thresholds, stated in README.md.
FIELD_TOL = 1e-7  # Catory against oracle, relative to the largest magnitude
RESIDUAL_TOL = 1e-8
MIN_ORDER = {"primary": 1.5, "secondary": 0.8}


def blood():
    return os.environ.get("BLOOD", str(Path.home() / ".local/bin/blood"))


def source_files():
    files = [ROOT / "workspace.blood"]
    for d in SOURCE_DIRS:
        for p in (ROOT / d).rglob("*"):
            parents = p.relative_to(ROOT / d).parts[:-1]
            if p.is_file() and not {".blood", "__pycache__"}.intersection(parents) and p.suffix != ".pyc":
                files.append(p)
    return sorted(files)


def sources_sha256():
    digest = hashlib.sha256()
    for p in source_files():
        data = p.read_bytes()
        digest.update(f"{p.relative_to(ROOT).as_posix()}\0{len(data)}\0".encode() + data)
    return digest.hexdigest()


def build():
    """Build the three solvers from a copy of the sources, so nothing is written outside."""
    copy = BUILD / "src"
    shutil.rmtree(copy, ignore_errors=True)
    for p in source_files():
        target = copy / p.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(p, target)
    for name in SOLVERS:
        subprocess.run([blood(), "build", f"{name}.main", "--opt", "2", "-o", str(BUILD / name)],
                       cwd=copy / name / "src", check=True, stdout=subprocess.DEVNULL)


def parse(model, text):
    """Solver stdout -> nodal values, nodal reactions, element fields, diagnostics."""
    dim, thermal = model.dim, model.solver == "thermal"
    nodes, elements, notes = {}, {}, {}
    # fields per line, keyword and id included; an element line of a stress solver ends with von Mises
    width = {"node": 2 + dim + 2 * (1 if thermal else dim),
             "element": 2 + (dim if thermal else (4 if dim == 2 else 7))}
    for line in text.splitlines():
        fields = line.split()
        if line.startswith("#"):
            m = re.search(r"iterations (\d+) relative_residual (\S+)", line)
            if m:
                notes["iterations"], notes["relative_residual"] = int(m[1]), float(m[2])
            continue
        if not fields or fields[0] not in width:
            raise ValueError(f"unexpected output line: {line}")
        table = nodes if fields[0] == "node" else elements
        if len(fields) != width[fields[0]] or not re.fullmatch(r"[1-9][0-9]*", fields[1]):
            raise ValueError(f"malformed output line: {line}")
        index = int(fields[1]) - 1
        values = [float(v) for v in fields[2:]]
        if index in table:
            raise ValueError(f"duplicate id: {line}")
        if not all(map(math.isfinite, values)):
            raise ValueError(f"non-finite output: {line}")
        table[index] = values[dim:] if fields[0] == "node" else values
    if sorted(nodes) != list(range(len(model.nodes))) or sorted(elements) != list(range(len(model.elements))):
        raise ValueError("incomplete output")
    ncomp = 1 if thermal else dim
    table = np.array([nodes[i] for i in range(len(model.nodes))])
    secondary = np.array([elements[i] for i in range(len(model.elements))])
    if not thermal:
        secondary = secondary[:, :-1]  # drop von Mises
    return table[:, :ncomp], table[:, ncomp:], secondary, notes


def run_binary(model, repeat):
    """Run the binary `repeat` times: fields, wall times in s, peak resident set in KiB."""
    with tempfile.TemporaryDirectory() as tmp:
        path, rss = Path(tmp, "model.txt"), Path(tmp, "time.txt")
        path.write_text(model.to_text())
        walls, peaks, outputs = [], [], set()
        for _ in range(repeat):
            start = time.perf_counter()
            done = subprocess.run(["/usr/bin/time", "-o", str(rss), "-f", "%M",
                                   str(BUILD / model.solver), str(path)],
                                  capture_output=True, text=True)
            walls.append(time.perf_counter() - start)
            if done.returncode != 0:
                raise RuntimeError(f"{model.solver} exit {done.returncode}: {done.stderr.strip()}")
            peaks.append(int(rss.read_text().split()[-1]))
            outputs.add(done.stdout)
    if len(outputs) != 1:
        raise RuntimeError("output differs between runs")
    return parse(model, outputs.pop()), walls, peaks


def relative(a, b):
    """Largest absolute gap over the largest magnitude of the reference b."""
    return float(np.abs(np.asarray(a) - np.asarray(b)).max() / np.abs(np.asarray(b)).max())


def analytic_errors(case, model, primary, secondary):
    """Relative RMS errors: nodal values, and element values against the exact centroid value."""
    exact = np.array([case.primary(x) for x in model.nodes])
    centroids = [tuple(np.mean([model.nodes[n] for n in e], axis=0)) for e in model.elements]
    exact_s = np.array([case.secondary(x) for x in centroids])
    weight = np.array([oracle.gradients(model, e)[1] for e in model.elements])[:, None]
    return {
        "primary_nodal_rms": float(np.sqrt(((primary - exact) ** 2).sum() / (exact**2).sum())),
        "primary_nodal_max_abs": float(np.abs(primary - exact).max()),
        "secondary_centroid_rms": float(np.sqrt((weight * (secondary - exact_s) ** 2).sum()
                                                / (weight * exact_s**2).sum())),
    }


def compare_fields(model, ours, other):
    """ours, other: (primary, reaction or None, secondary)."""
    out = {"primary": relative(ours[0], other[0]), "secondary": relative(ours[2], other[2])}
    if other[1] is not None:
        # reactions are K u - f: compare on prescribed dofs, scaled by their largest value
        index = tuple(np.array(sorted(model.fixes)).T)
        scale = max(np.abs(other[1][index]).max(), max(map(abs, model.loads.values()), default=0.0))
        out["reaction"] = float(np.abs(ours[1][index] - other[1][index]).max() / scale)
    return out


def measure(case, level, repeat):
    model = case.build(level)
    (u, reaction, secondary, notes), walls, peaks = run_binary(model, repeat)
    reference = oracle.solve(model)
    row = {
        "level": level,
        "h_m": case.h(level),
        "nodes": len(model.nodes),
        "elements": len(model.elements),
        "dofs": u.size,
        "against_analytic": analytic_errors(case, model, u, secondary),
        "oracle_against_analytic": analytic_errors(case, model, reference[0], reference[2]),
        "against_oracle": compare_fields(model, (u, reaction, secondary), reference),
        "residual_independent": oracle.free_residual(model, u),
        "solver_relative_residual": notes["relative_residual"],
        "solver_iterations": notes["iterations"],
        "wall_s": {"median": statistics.median(walls), "min": min(walls), "max": max(walls)},
        "peak_rss_KiB": max(peaks),
    }
    if case.heat_in is not None:
        total = sum(reaction[n, c] for n, c in model.fixes if case.heat_nodes(model.nodes[n]))
        row["support_heat"] = {"computed_W": float(total), "exact_W": case.heat_in,
                               "relative_error": abs(total / case.heat_in - 1)}
    return row


def bending_refinement(levels):
    """Catory alone against the closed form, on meshes too large for the dense oracle."""
    case, rows = CASES["bending_solid"], []
    for level in levels:
        model = case.build(level)
        (u, _, secondary, notes), _, _ = run_binary(model, 1)
        errors = analytic_errors(case, model, u, secondary)
        rows.append({"level": level, "dofs": u.size, "solver_relative_residual": notes["relative_residual"],
                     "primary_nodal_rms": errors["primary_nodal_rms"],
                     "secondary_centroid_rms": errors["secondary_centroid_rms"]})
    return rows


def orders(rows, key):
    a, b = rows[-2], rows[-1]
    return math.log(a["against_analytic"][key] / b["against_analytic"][key]) / math.log(a["h_m"] / b["h_m"])


def judge(result):
    """Return the list of failed criteria of one case."""
    failures = []
    for row in result["levels"]:
        for name, value in row["against_oracle"].items():
            if not value <= FIELD_TOL:
                failures.append(f"level {row['level']}: {name} differs from oracle by {value:.3e}")
        if not row["residual_independent"] <= RESIDUAL_TOL:
            failures.append(f"level {row['level']}: residual {row['residual_independent']:.3e}")
    for label, key in (("primary", "primary_nodal_rms"), ("secondary", "secondary_centroid_rms")):
        errors = [row["against_analytic"][key] for row in result["levels"]]
        if not all(b < a for a, b in zip(errors, errors[1:])):
            failures.append(f"{label} error does not decrease: {errors}")
        if not result["observed_order"][label] >= MIN_ORDER[label]:
            failures.append(f"{label} order {result['observed_order'][label]:.2f}")
    return failures


def environment():
    def out(*command):
        return subprocess.run(command, capture_output=True, text=True).stdout.strip().splitlines()[0]

    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), "unknown")
    lapack = np.show_config(mode="dicts")["Build Dependencies"]["lapack"]
    return {
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "system": f"{platform.system()} {platform.release()} {platform.machine()}",
        "blood": out(blood(), "--version"),
        "clang": out("clang", "--version"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "lapack": {"name": lapack.get("name"), "version": lapack.get("version")},
        "gnu_time": out("/usr/bin/time", "--version"),
    }


def report(names, repeat):
    build()
    load_before = os.getloadavg()[0]
    cases = {}
    for name in names:
        case = CASES[name]
        rows = [measure(case, level, repeat) for level in case.levels]
        result = {
            "title": case.title,
            "units": dict(zip(("primary", "secondary", "reaction"), case.units)),
            "levels": rows,
            "observed_order": {"primary": orders(rows, "primary_nodal_rms"),
                               "secondary": orders(rows, "secondary_centroid_rms")},
        }
        result["failures"] = judge(result)
        cases[name] = result
        print(name, "PASS" if not result["failures"] else result["failures"], flush=True)
    return {
        "command": f"/usr/bin/python3 -B comparisons/run.py --repeat {repeat}",
        "solver_build": "blood build <name>.main --opt 2, from a copy of fem/, */src/ and workspace.blood",
        "sources_sha256": sources_sha256(),
        "binary_sha256": {s: hashlib.sha256((BUILD / s).read_bytes()).hexdigest() for s in SOLVERS},
        "environment": environment(),
        "load_average_1min": {"before": load_before, "after": os.getloadavg()[0]},
        "runs_per_mesh": repeat,
        "thresholds": {"field_against_oracle": FIELD_TOL, "residual": RESIDUAL_TOL, "min_order": MIN_ORDER},
        "cases": cases,
    }


# --- black-box comparison with an external solver -------------------------------

def export(directory):
    for case in CASES.values():
        for level in case.levels:
            model = case.build(level)
            d = Path(directory, case.name, str(level))
            d.mkdir(parents=True, exist_ok=True)
            (d / "model.txt").write_text(model.to_text())


def read_table(path, count, columns):
    """CSV with header id,c1..cN; ids 1..count in any order."""
    with open(path, newline="") as stream:
        rows = list(csv.reader(stream))
    table = {}
    for row in rows[1:]:
        if len(row) != columns + 1 or int(row[0]) in table:
            raise ValueError(f"{path.name}: bad row {row}")
        table[int(row[0])] = [float(v) for v in row[1:]]
    if sorted(table) != list(range(1, count + 1)):
        raise ValueError(f"{path.name}: expected ids 1..{count}")
    values = np.array([table[i] for i in range(1, count + 1)])
    if not np.isfinite(values).all():
        raise ValueError(f"{path.name}: non-finite value")
    return values


def external(directory, repeat=1):
    """Compare DIR/<case>/<level>/{nodes,elements}.csv with Catory. No timing."""
    found = {}
    for case in CASES.values():
        for level in case.levels:
            d = Path(directory, case.name, str(level))
            if not d.joinpath("nodes.csv").exists():
                continue
            model = case.build(level)
            (u, reaction, secondary, _), _, _ = run_binary(model, repeat)
            other = (read_table(d / "nodes.csv", len(u), u.shape[1]), None,
                     read_table(d / "elements.csv", len(secondary), secondary.shape[1]))
            found[f"{case.name}/{level}"] = {
                "catory_against_external": compare_fields(model, (u, reaction, secondary), other),
                "external_against_analytic": analytic_errors(case, model, other[0], other[2]),
            }
    if not found:
        raise ValueError("no <case>/<level>/nodes.csv found")
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", default=str(HERE / "results.json"))
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--export", metavar="DIR")
    parser.add_argument("--external", metavar="DIR")
    parser.add_argument("--bending", metavar="N", type=int, nargs="+",
                        help="finer bending meshes, Catory only, printed; results.json is not touched")
    args = parser.parse_args()
    if args.bending:
        build()
        print(json.dumps(bending_refinement(args.bending), indent=2))
    elif args.export:
        export(args.export)
    elif args.external:
        build()
        print(json.dumps(external(args.external), indent=2))
    else:
        data = report(list(CASES), args.repeat)
        Path(args.json).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        return 1 if any(c["failures"] for c in data["cases"].values()) else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
