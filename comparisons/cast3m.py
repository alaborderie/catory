#!/usr/bin/python3
"""Run Cast3M, as a black box, on the meshes of the comparison and compare with Catory.

    CAST3M=/path/to/launcher /usr/bin/python3 -B comparisons/cast3m.py run
    /usr/bin/python3 -B comparisons/cast3m.py verify [--data DIR]   all cases, writes no result
    /usr/bin/python3 -B comparisons/cast3m.py compare [--data DIR]  writes cast3m_results.json

`run` needs Cast3M, which is optional and not provided; it writes cast3m_data/ (not published).
`verify` and `compare` need Blood and the outputs of every case, and fail otherwise.

The Gibiane input is generated here from the model data. Cast3M is reached only
through its command line, `$CAST3M file.dgibi`, and its standard output is read.
No time is recorded.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

import oracle
import run
from cases import AXES, CASES, Case, Model, quad_grid

HERE = Path(__file__).resolve().parent
DATA = HERE / "cast3m_data"
RESULTS = HERE / "cast3m_results.json"
EXACT_TOL = 1e-8  # cases whose exact field lies in the T3 space
COORD_TOL = 1e-14  # m, printed coordinates against the model

STRESS = {2: ("SMXX", "SMYY", "SMXY"), 3: ("SMXX", "SMYY", "SMZZ", "SMXY", "SMYZ", "SMXZ")}


# --- cases whose exact solution a linear triangle represents ---------------------

E, NU, THICKNESS = 210e9, 0.3, 0.01


def distorted(nx, ny, width, height):
    """Triangles on a grid whose interior nodes are moved by a fixed pseudo-random offset."""
    rng = random.Random(1)

    def point(i, j):
        x, y = width * i / nx, height * j / ny
        if 0 < i < nx and 0 < j < ny:
            x += 0.3 * width / nx * (2 * rng.random() - 1)
            y += 0.3 * height / ny * (2 * rng.random() - 1)
        return (x, y)

    return quad_grid(nx, ny, point)


BAR = dict(L=1.0, H=0.1, s=100e6)


def bar_model(n):
    nodes, elements = distorted(4 * n, n, BAR["L"], BAR["H"])
    m = Model("plane", 2, nodes, elements, {"E": E, "nu": NU, "thickness": THICKNESS})
    row = 4 * n + 1
    for j in range(n + 1):
        m.fixes[(j * row, 0)] = 0.0
    m.fixes[(0, 1)] = 0.0
    for j in range(n):
        for node in (j * row + 4 * n, (j + 1) * row + 4 * n):
            m.add_load(node, 0, 0.5 * BAR["s"] * THICKNESS * BAR["H"] / n)
    return m


def patch_displacement(x):
    return (1e-3 * (x[0] + 0.5 * x[1]), 1e-3 * (0.25 * x[0] - 0.75 * x[1]))


def patch_stress(x):
    exx, eyy, gxy = 1e-3, -0.75e-3, 0.75e-3
    c = E / (1 - NU * NU)
    return (c * (exx + NU * eyy), c * (NU * exx + eyy), E / (2 * (1 + NU)) * gxy)


def patch_model(n):
    nodes, elements = distorted(n, n, 1.0, 1.0)
    m = Model("plane", 2, nodes, elements, {"E": E, "nu": NU, "thickness": THICKNESS})
    for k, x in enumerate(nodes):
        i, j = k % (n + 1), k // (n + 1)
        if i in (0, n) or j in (0, n):
            for c, v in enumerate(patch_displacement(x)):
                m.fixes[(k, c)] = v
    return m


EXACT_CASES = {
    "bar_tension": Case("bar_tension", "Bar in uniaxial tension, distorted T3, plane stress", [2, 4],
                        bar_model, lambda x: (BAR["s"] * x[0] / E, -NU * BAR["s"] * x[1] / E),
                        lambda x: (BAR["s"], 0.0, 0.0), ("m", "Pa", "N"), lambda n: BAR["H"] / n),
    "patch_t3": Case("patch_t3", "Patch test, distorted T3, linear boundary displacement", [4],
                     patch_model, patch_displacement, patch_stress, ("m", "Pa", "N"), lambda n: 1.0 / n),
}

# bending levels 8 and 10 are left out: level 8 exceeds the launcher's 600 s limit in emulation
LEVELS = {"bar_tension": [2, 4], "patch_t3": [4], "lame_plane": [8, 16, 32], "bending_solid": [2, 4],
          "annulus_thermal2d": [8, 16, 32], "slab_thermal3d": [2, 4, 8]}
ALL = {**EXACT_CASES, **CASES}


def build_model(name, level):
    return ALL[name].build(level)


# --- Gibiane input ----------------------------------------------------------------

def num(v):
    return f"{v:.17E}"


def thickness_2d_thermal(model):
    """Cast3M's plane conduction has no thickness here: it works per metre of depth."""
    return model.params["thickness"] if model.solver == "thermal" and model.dim == 2 else 1.0


def load_vector(model):
    """Consistent nodal loads (forces, sources and fluxes) given to Cast3M."""
    per_node = 1 if model.solver == "thermal" else model.dim
    _, f, _ = oracle.assemble(model)
    f = f / thickness_2d_thermal(model)
    return {(i // per_node, i % per_node): float(v) for i, v in enumerate(f) if v != 0.0}


BLOCK = 32


def merge(out, target, items):
    """`target = item1 ET item2 ...`, grouped in blocks so the guest does not run out of memory.

    Each item is (statements, name of the object they define).
    """
    for k, (statements, name) in enumerate(items):
        out += statements
        out.append(f"C = {name} ;" if k % BLOCK == 0 else f"C = C 'ET' {name} ;")
        if k % BLOCK == BLOCK - 1 or k == len(items) - 1:
            out.append(f"{target} = C ;" if k < BLOCK else f"{target} = {target} 'ET' C ;")


def gibiane(model):
    """One self-contained program that prints every number with a `@` tag."""
    dim, thermal = model.dim, model.solver == "thermal"
    kind = "TRI3" if dim == 2 else "TET4"
    mode = "'PLAN' 'CONT'" if dim == 2 else "'TRID'"
    out = ["* Catory comparison, generated by comparisons/cast3m.py",
           "'OPTI' 'ECHO' 0 ;",
           f"'OPTI' 'DIME' {dim} 'ELEM' '{kind}' 'MODE' {mode} ;",
           "PT = 'TABL' ;"]
    for i, x in enumerate(model.nodes):
        out += [f"PT . {i + 1} ="] + [f"  {num(c)}" for c in x] + ["  ;"]
    merge(out, "MA", [([f"E = 'MANU' '{kind}'"] + [f"  (PT . {n + 1})" for n in element] + ["  ;"], "E")
                      for element in model.elements])

    if thermal:
        out += ["MOD = 'MODE' MA 'THERMIQUE' 'ISOTROPE' ;",
                f"MAT = 'MATE' MOD 'K' {num(model.params['k'])} ;",
                "RIG = 'COND' MOD MAT ;"]
    else:
        thick = f" 'DIM3' {num(model.params['thickness'])}" if dim == 2 else ""
        out += ["MOD = 'MODE' MA 'MECANIQUE' 'ELASTIQUE' ;",
                "MAT = 'MATE' MOD",
                f"  'YOUN' {num(model.params['E'])}",
                f"  'NU' {num(model.params['nu'])}{thick} ;",
                "RIG = 'RIGI' MOD MAT ;"]

    names = ["T"] if thermal else ["U" + a.upper() for a in AXES[:dim]]
    components = ["Q"] if thermal else ["F" + a.upper() for a in AXES[:dim]]
    blockings, loads = [], []
    for (n, c), v in sorted(model.fixes.items()):
        statements = [f"B = 'BLOQ' '{names[c]}' (PT . {n + 1}) ;"]
        if v != 0.0:  # DEPI must follow its own BLOQ
            statements.append(f"D = 'DEPI' B {num(v)} ;")
            loads.append(([], f"D{len(loads)}"))
            statements.append(f"{loads[-1][1]} = D ;")
        blockings.append((statements, "B"))
    merge(out, "CL", blockings)
    for (n, c), v in sorted(load_vector(model).items()):
        if thermal:
            statements = [f"P = 'MANU' 'CHPO' (PT . {n + 1}) 1 'Q'", f"  {num(v)} 'NATURE' 'DISCRET' ;"]
        else:
            statements = [f"P = 'FORC' '{components[c]}' {num(v)} (PT . {n + 1}) ;"]
        loads.append((statements, "P"))
    merge(out, "F", loads)
    out.append("SOL = 'RESO' (RIG 'ET' CL) F ;")
    out.append("REA = 'REAC' CL SOL ;")

    def emit(tag, expression):
        out.extend([f"V = {expression} ;",
                    f"'MESS' ('CHAI' '@{tag}:' I ':' 'FORMAT' '(E23.16)' V) ;"])

    nn, ne = len(model.nodes), len(model.elements)
    out.append("'MESS' ('CHAI' '@NBNO:' ('NBNO' MA)) ;")
    out.append("'MESS' ('CHAI' '@NBEL:' ('NBEL' MA)) ;")
    out += [f"'REPE' LN {nn} ;", "I = &LN ;"]
    for c in range(dim):
        emit(f"X{c}", f"'COOR' {c + 1} (PT . I)")
    for c, name in enumerate(names):
        emit(f"U{c}", f"'EXTR' SOL '{name}' (PT . I)")
    out.append("'FIN' LN ;")
    for n, c in sorted(model.fixes):
        out.append(f"I = {n + 1} ;")
        emit(f"R{c}", f"'EXTR' REA '{components[c]}' (PT . I)")

    if thermal:
        out.append("SEC = 'GRAD' MOD SOL ;")
        fields = [f"T,{a.upper()}" for a in AXES[:dim]]
    else:
        out.append("SEC = 'SIGM' MOD MAT SOL ;")
        fields = STRESS[dim]
    out += [f"'REPE' LE {ne} ;", "I = &LE ;", "B = 'BARY' (MA 'ELEM' I) ;"]
    for c in range(dim):
        emit(f"G{c}", f"'COOR' {c + 1} B")
    for c, name in enumerate(fields):
        emit(f"S{c}", f"'EXTR' SEC '{name}' 1 I 1")
    out += ["'FIN' LE ;", "'MESS' '@END' ;", "'FIN' ;"]
    text = "\n".join(out) + "\n"
    if max(map(len, out)) > 72:
        raise ValueError("Gibiane line longer than 72 columns")
    return text


# --- Cast3M output -----------------------------------------------------------------

class CastError(ValueError):
    pass


LINE = re.compile(r"@([A-Z]\d):\s*(\d+)\s*:\s*(\S+)$")


def parse_output(model, text, returncode):
    """Standard output of Cast3M -> nodal values, reactions, element fields.

    Anything short of a normal end with every expected number exactly once, on
    the same mesh as the model, raises CastError.
    """
    if returncode != 0:
        raise CastError(f"exit status {returncode}")
    lines = [line.strip() for line in text.splitlines()]
    if any("ERREUR" in line for line in lines):
        raise CastError("Cast3M reported an error")
    ends = [m[1] for line in lines if (m := re.search(r"Arret du programme Cast3M\. Niveau d'erreur:\s*(\d+)", line))]
    if ends != ["0"] or "@END" not in lines:
        raise CastError("no normal end")
    dim, thermal = model.dim, model.solver == "thermal"
    nn, ne = len(model.nodes), len(model.elements)
    for tag, count in (("@NBNO:", nn), ("@NBEL:", ne)):
        found = [line[len(tag):].strip() for line in lines if line.startswith(tag)]
        if found != [str(count)]:
            raise CastError(f"{tag} {found}, expected {count}")

    values = {}
    for line in lines:
        if not line.startswith("@") or line == "@END" or line.startswith("@NB"):
            continue
        m = LINE.match(line)
        if not m:
            raise CastError(f"unreadable line: {line}")
        key = (m[1], int(m[2]))
        value = float(m[3])
        if key in values:
            raise CastError(f"duplicate: {line}")
        if not math.isfinite(value):
            raise CastError(f"non-finite: {line}")
        values[key] = value

    ncomp = 1 if thermal else dim
    nsec = dim if thermal else len(STRESS[dim])
    wanted = {(f"X{c}", i) for c in range(dim) for i in range(1, nn + 1)}
    wanted |= {(f"U{c}", i) for c in range(ncomp) for i in range(1, nn + 1)}
    wanted |= {(f"R{c}", n + 1) for n, c in model.fixes}
    wanted |= {(f"G{c}", i) for c in range(dim) for i in range(1, ne + 1)}
    wanted |= {(f"S{c}", i) for c in range(nsec) for i in range(1, ne + 1)}
    if wanted != set(values):
        raise CastError(f"{len(wanted - set(values))} values missing, {len(set(values) - wanted)} unexpected")

    def table(tag, count, columns):
        return np.array([[values[(f"{tag}{c}", i)] for c in range(columns)] for i in range(1, count + 1)])

    x = np.array(model.nodes)
    if np.abs(table("X", nn, dim) - x).max() > COORD_TOL:
        raise CastError("node coordinates differ from the model")
    centroids = np.array([x[list(e)].mean(axis=0) for e in model.elements])
    if np.abs(table("G", ne, dim) - centroids).max() > COORD_TOL:
        raise CastError("element order or connectivity differs from the model")

    primary = table("U", nn, ncomp)
    reaction = np.zeros((nn, ncomp))
    for n, c in model.fixes:
        reaction[n, c] = values[(f"R{c}", n + 1)] * thickness_2d_thermal(model)
    secondary = table("S", ne, nsec)
    if thermal:
        secondary = -model.params["k"] * secondary  # flux from the temperature gradient
    return primary, reaction, secondary


# --- run and compare ---------------------------------------------------------------

OUTPUTS = ("nodes.csv", "elements.csv", "reactions.csv")


def write_csv(path, header, ids, table):
    with open(path, "w", newline="") as stream:
        out = csv.writer(stream, lineterminator="\n")
        out.writerow(["id", *header])
        out.writerows([i, *(repr(float(v)) for v in row)] for i, row in zip(ids, table))


def valid_version(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9]{2,4}(?:[.][0-9]{1,3}){1,2}", value) is not None


def run_one(name, level, launcher, timeout, data):
    model = build_model(name, level)
    program = gibiane(model)
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "case.dgibi").write_text(program)
        done = subprocess.run([launcher, "case.dgibi"], cwd=tmp, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, errors="replace", timeout=timeout)
    try:
        primary, reaction, secondary = parse_output(model, done.stdout, done.returncode)
    except CastError:
        # kept outside the repository, for diagnosis only
        log = Path(tempfile.gettempdir(), f"cast3m-{name}-{level}.log")
        log.write_text(done.stdout + done.stderr)
        raise
    version = re.search(r"VERSION ANNUELLE\s+(\S+)", done.stdout)
    if not version or not valid_version(version[1]):
        raise CastError("missing or invalid cast3m_version")
    d = data / name / str(level)
    d.mkdir(parents=True, exist_ok=True)
    thermal = model.solver == "thermal"
    axes = AXES[: model.dim]
    primary_header = ["T_degC"] if thermal else [f"u{a}_m" for a in axes]
    secondary_header = ([f"q{a}_W_m2" for a in axes] if thermal else
                        [f"{s}_Pa" for s in (("sxx", "syy", "sxy") if model.dim == 2 else
                                             ("sxx", "syy", "szz", "sxy", "syz", "szx"))])
    write_csv(d / "nodes.csv", primary_header, range(1, len(model.nodes) + 1), primary)
    write_csv(d / "elements.csv", secondary_header, range(1, len(model.elements) + 1), secondary)
    fixed = sorted(model.fixes)
    write_csv(d / "reactions.csv", ["component", "value_W" if thermal else "value_N"],
              [n + 1 for n, _ in fixed], [(c, reaction[n, c]) for n, c in fixed])
    meta = {"cast3m_version": version[1], "exit_status": 0, "error_level": 0,
            "gibiane_sha256": hashlib.sha256(program.encode()).hexdigest(),
            # what is known of this run only: never a default taken from another machine
            "launcher": Path(launcher).name, "platform": os.environ.get("CAST3M_PLATFORM")}
    (d / "run.json").write_text(json.dumps(meta, indent=2) + "\n")


def read_reactions(path, model):
    ncomp = 1 if model.solver == "thermal" else model.dim
    out = np.zeros((len(model.nodes), ncomp))
    seen = set()
    with open(path, newline="") as stream:
        for row in list(csv.reader(stream))[1:]:
            if len(row) != 3 or not re.fullmatch(r"[0-9]+(?:[.]0+)?", row[1]):
                raise ValueError(f"{path.name}: bad row {row}")
            key = (int(row[0]) - 1, int(row[1].partition(".")[0]))
            if key in seen or key not in model.fixes:
                raise ValueError(f"{path.name}: bad row {row}")
            seen.add(key)
            out[key] = float(row[2])
    if seen != set(model.fixes) or not np.isfinite(out).all():
        raise ValueError(f"{path.name}: missing or non-finite reaction")
    return out


def compare_one(name, level, data=None):
    case, model = ALL[name], build_model(name, level)
    d = (data or DATA) / name / str(level)
    meta = json.loads((d / "run.json").read_text())
    if not isinstance(meta, dict):
        raise ValueError(f"{name}/{level}: invalid run.json")
    for field in ("exit_status", "error_level"):
        if type(meta.get(field)) is not int or meta[field] != 0:
            raise ValueError(f"{name}/{level}: invalid Cast3M {field}")
    if not valid_version(meta.get("cast3m_version")):
        raise ValueError(f"{name}/{level}: missing or invalid cast3m_version")
    if meta.get("gibiane_sha256") != hashlib.sha256(gibiane(model).encode()).hexdigest():
        raise ValueError(f"{name}/{level}: stored data belongs to another input, run again")
    (u, reaction, secondary, notes), _, _ = run.run_binary(model, 1)
    other = (run.read_table(d / "nodes.csv", len(u), u.shape[1]),
             read_reactions(d / "reactions.csv", model),
             run.read_table(d / "elements.csv", len(secondary), secondary.shape[1]))
    return {
        "nodes": len(model.nodes),
        "elements": len(model.elements),
        "catory_against_cast3m": run.compare_fields(model, (u, reaction, secondary), other),
        "catory_against_analytic": run.analytic_errors(case, model, u, secondary),
        "cast3m_against_analytic": run.analytic_errors(case, model, other[0], other[2]),
        "cast3m": {key: meta[key] for key in
                   ("cast3m_version", "exit_status", "error_level", "gibiane_sha256")},
        "data_sha256": {f: hashlib.sha256((d / f).read_bytes()).hexdigest() for f in OUTPUTS},
    }


def judge(name, row):
    failures = [f"{k} gap {v:.3e}" for k, v in row["catory_against_cast3m"].items() if not v <= run.FIELD_TOL]
    if name in EXACT_CASES:
        for solver in ("catory", "cast3m"):
            errors = row[f"{solver}_against_analytic"]
            for key in ("primary_nodal_rms", "secondary_centroid_rms"):
                if not errors[key] <= EXACT_TOL:
                    failures.append(f"{solver} {key} {errors[key]:.3e}")
    return failures


def missing_files(data):
    """Every file a complete verification needs and `data` does not hold."""
    return [f"{name}/{level}/{f}" for name, levels in LEVELS.items() for level in levels
            for f in ("run.json", *OUTPUTS) if not (data / name / str(level) / f).is_file()]


def evaluate(data):
    """Build Catory and compare every case and level with the outputs stored in `data`."""
    run.build()
    cases = {}
    for name, levels in LEVELS.items():
        cases[name] = {"title": ALL[name].title, "units": list(ALL[name].units), "levels": {}}
        for level in levels:
            row = compare_one(name, level, data)
            row["failures"] = judge(name, row)
            cases[name]["levels"][str(level)] = row
            print(name, level, "PASS" if not row["failures"] else row["failures"], flush=True)
    return cases


def passed(cases):
    return not any(r["failures"] for c in cases.values() for r in c["levels"].values())


def synthesis(cases):
    """Numbers only. The environment is that of this comparison, not of the Cast3M run."""
    return {
        "regeneration_commands": ["CAST3M=/path/to/launcher /usr/bin/python3 -B comparisons/cast3m.py run",
                                  "/usr/bin/python3 -B comparisons/cast3m.py compare"],
        "catory_sources_sha256": run.sources_sha256(),
        "catory_environment": run.environment(),
        "thresholds": {"field_gap": run.FIELD_TOL, "exact_cases_analytic": EXACT_TOL},
        "cases": cases,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("run", "verify", "compare"))
    parser.add_argument("--data", type=Path, default=DATA, help="Cast3M outputs (default: %(default)s)")
    parser.add_argument("--only", action="append", metavar="CASE/LEVEL", help="run only")
    parser.add_argument("--jobs", type=int, default=2, help="Cast3M guests run at once")
    parser.add_argument("--timeout", type=float, default=3600)
    args = parser.parse_args(argv)
    if args.action != "run":
        if args.only:
            parser.error("--only applies to run: a verification always covers every case")
        absent = missing_files(args.data)
        if absent:
            print(f"cast3m.py: {len(absent)} files missing under {args.data}, nothing verified, "
                  f"first: {absent[0]}", file=sys.stderr)
            return 2
        try:
            cases = evaluate(args.data)
        except (ValueError, OSError) as exc:
            print(f"cast3m.py: {exc}", file=sys.stderr)
            return 2
        if args.action == "compare":
            RESULTS.write_text(json.dumps(synthesis(cases), indent=2, allow_nan=False) + "\n")
        return 0 if passed(cases) else 1
    launcher = os.environ.get("CAST3M")
    if not launcher:
        parser.error("run needs CAST3M=/path/to/launcher")
    known = {f"{n}/{lv}": (n, lv) for n, levels in LEVELS.items() for lv in levels}
    unknown = sorted(set(args.only or ()) - set(known))
    if unknown:
        parser.error(f"no such case/level: {', '.join(unknown)}")
    wanted = [known[k] for k in known if not args.only or k in args.only]
    failed = 0
    with ThreadPoolExecutor(args.jobs) as pool:
        jobs = {pool.submit(run_one, n, lv, launcher, args.timeout, args.data): f"{n}/{lv}" for n, lv in wanted}
        for job in as_completed(jobs):
            try:
                job.result()
                print(jobs[job], "ran", flush=True)
            except (CastError, subprocess.TimeoutExpired) as error:
                failed = 1
                print(jobs[job], "FAILED", error, flush=True)
    return failed


if __name__ == "__main__":
    sys.exit(main())
