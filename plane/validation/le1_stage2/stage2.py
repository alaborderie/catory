#!/usr/bin/env python3
"""Stage 2 NAFEMS LE1 study: preregistered diag_cross mesh + E0 estimator.

Reuses plane/validation/le1/le1.py (geometry, loads, supports, output
evaluation, observed orders and verdict) and plane/validation/bending.py
(solver runner and output parser) through imports. Only the crossed-cell mesh
connectivity and stage-2 estimator glue are defined here.

    python3 validation/le1_stage2/stage2.py --json validation/le1_stage2/results.json
    python3 validation/le1_stage2/stage2.py --n 4 8 16 --pattern diag_cross
"""

import argparse
import hashlib
import json
import math
import os
import resource
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
VALIDATION = HERE.parent
LE1_DIR = VALIDATION / "le1"
DIAG_DIR = VALIDATION / "le1_diagnostic"
for _path in (VALIDATION, LE1_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import bending  # noqa: E402
import le1  # noqa: E402

PATTERNS = ("diag_cross", "diag_NE", "diag_alt")
LEVELS = (4, 8, 16, 32, 64, 128, 256, 512)
MEMORY_CAP_MIB = 8192
MAX_DOFS = 10_000_000
CROSSCHECK_LIMIT = 1e-8
SIDECAR_SUFFIX = ".provenance.json"
# Tiny behavior probe: at2_crack is checked against MAX_NODES during input
# parsing. The stock binary (MAX_NODES = 1,000,000) refuses node 1,000,001 on
# the ceiling; the raised binary accepts it and reaches the mesh check.
PROBE_INPUT = "thickness 1\nmaterial 210000000000 0.3\nat2_crack 1000001\n"
PROBE_STOCK_REFUSAL = "invalid or repeated at2_crack node 1000001"
PROBE_RAISED_REFUSAL = "plane: the mesh has no element"


def raised_patch():
    """The exact two-line patch that defines the auxiliary raised-ceiling build."""
    return [
        {"file": "plane/src/input.blood", "line": 3,
         "old": "const MAX_NODES: u64 = 1000000",
         "new": "const MAX_NODES: u64 = 1200000"},
        {"file": "plane/src/input.blood", "line": 4,
         "old": "const MAX_ELEMENTS: u64 = 2000000",
         "new": "const MAX_ELEMENTS: u64 = 2400000"},
    ]


def apply_raised_patch():
    """Apply the exact two-line patch to the repository input source in memory."""
    original = (bending.REPOSITORY / "plane/src/input.blood").read_text()
    patched = original
    for item in raised_patch():
        if patched.count(item["old"]) != 1:
            raise ValueError("repository input.blood does not contain the expected patch line")
        patched = patched.replace(item["old"], item["new"])
    return patched.encode()


def probe_binary(binary):
    """Probe whether a solver binary enforces the stock node/element ceilings.

    A tiny input declares at2_crack node 1,000,001 (one above the stock node
    limit). Stock behavior refuses it on the ceiling; raised-ceiling behavior
    gets past it and fails later because the mesh has no element.
    """
    binary = Path(binary)
    with tempfile.TemporaryDirectory() as temporary:
        probe = Path(temporary) / "probe.txt"
        probe.write_text(PROBE_INPUT)
        try:
            done = subprocess.run([str(binary), str(probe)],
                                  capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ValueError(f"cannot probe solver binary: {exc}") from None
    output = f"{done.stdout}\n{done.stderr}"
    if PROBE_STOCK_REFUSAL in output:
        return "stock", done.returncode, output.strip()
    if PROBE_RAISED_REFUSAL in output:
        return "raised_ceiling", done.returncode, output.strip()
    raise ValueError(
        f"unrecognized binary behavior on ceiling probe (exit {done.returncode}): "
        f"{output.strip()[:200]!r}")


def binary_environment(binary):
    """Return solver environment provenance from a behavior probe and sidecar.

    The binary behavior decides its kind, not its path or sidecar. Stock
    behavior (ceiling refused) rejects any adjacent sidecar; raised-ceiling
    behavior (ceiling passed) requires a matching adjacent
    `<binary>.provenance.json` whose `binary_kind` agrees with the probe.
    """
    binary = Path(binary).resolve()
    if not binary.is_file():
        raise ValueError(f"solver binary not found: {binary}")
    kind, _, _ = probe_binary(binary)
    actual_hash = hashlib.sha256(binary.read_bytes()).hexdigest()
    env = bending.environment(binary)
    sidecar_file = Path(str(binary) + SIDECAR_SUFFIX)
    if kind == "stock":
        if sidecar_file.exists():
            raise ValueError("sidecar beside a stock-behavior binary is refused")
        env["binary_provenance"] = {
            "kind": "stock",
            "binary_sha256": actual_hash,
            "probe": "ceiling_refused",
        }
        return env
    if not sidecar_file.is_file():
        raise ValueError(
            f"raised-behavior binary requires a valid sidecar {sidecar_file.name}")
    try:
        sidecar = json.loads(sidecar_file.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid binary sidecar {sidecar_file.name}: {exc}") from None
    if not isinstance(sidecar, dict):
        raise ValueError("invalid binary sidecar: expected a JSON object")
    if sidecar.get("binary_kind") != kind:
        raise ValueError("binary sidecar binary_kind does not agree with the ceiling probe")
    expected_patch = raised_patch()
    if sidecar.get("patch") != expected_patch:
        raise ValueError("binary sidecar patch does not match the exact two-line patch")
    if sidecar.get("binary_sha256") != actual_hash:
        raise ValueError("binary SHA-256 does not match its sidecar")
    patched = apply_raised_patch()
    patched_hash = hashlib.sha256(patched).hexdigest()
    if sidecar.get("patched_input_sha256") != patched_hash:
        raise ValueError("patched input SHA-256 does not match the sidecar")
    source_hash = bending.sources_sha256(
        replaced={"plane/src/input.blood": patched})
    if sidecar.get("source_sha256") != source_hash:
        raise ValueError("patched source SHA-256 does not match the sidecar")
    stock_hash = bending.sources_sha256()
    if sidecar.get("stock_source_sha256") != stock_hash:
        raise ValueError("stock source SHA-256 does not match the sidecar")
    env["solver_sources_sha256"] = source_hash
    env["solver_binary_sha256"] = actual_hash
    env["binary_provenance"] = {
        "kind": "raised_ceiling",
        "sidecar_verified": True,
        "sidecar_suffix": SIDECAR_SUFFIX,
        "patched_input_sha256": patched_hash,
        "stock_source_sha256": stock_hash,
        "patch": expected_patch,
        "probe": "ceiling_passed",
    }
    return env


class Stage2Mesh:
    """Structured LE1 mesh with selectable diagonal pattern.

    Grid node coordinates and ordering are those of `le1.Mesh`. For
    `diag_cross`, cell-center nodes are inserted row by row immediately after
    each grid row to keep the matrix bandwidth bounded, and each cell becomes
    four triangles around its center node.
    """

    def __init__(self, n, pattern="diag_cross"):
        le1.check_n(n)
        if pattern not in PATTERNS:
            raise ValueError(f"unknown pattern: {pattern}")
        self.n, self.m = n, 2 * n
        self.pattern = pattern
        base = le1.Mesh(n)

        def grid_point(i, j):
            return base.nodes[j * (n + 1) + i]

        self._grid_id = {}
        self._center_id = {}
        elements = []
        cell_elements = {}

        if pattern == "diag_cross":
            nodes = []
            for j in range(self.m + 1):
                for i in range(n + 1):
                    self._grid_id[(i, j)] = len(nodes)
                    nodes.append(grid_point(i, j))
                if j < self.m:
                    for i in range(n):
                        self._center_id[(i, j)] = len(nodes)
                        p00, p10 = grid_point(i, j), grid_point(i + 1, j)
                        p11, p01 = grid_point(i + 1, j + 1), grid_point(i, j + 1)
                        nodes.append((0.25 * (p00[0] + p10[0] + p11[0] + p01[0]),
                                      0.25 * (p00[1] + p10[1] + p11[1] + p01[1])))
            for j in range(self.m):
                for i in range(n):
                    a = self._grid_id[(i, j)]
                    b = self._grid_id[(i + 1, j)]
                    c = self._grid_id[(i + 1, j + 1)]
                    d = self._grid_id[(i, j + 1)]
                    o = self._center_id[(i, j)]
                    k = len(elements)
                    elements.extend([(a, b, o), (b, c, o), (c, d, o), (d, a, o)])
                    cell_elements[(i, j)] = (k, k + 1, k + 2, k + 3)
            self.nodes = nodes
        else:
            self.nodes = list(base.nodes)
            for j in range(self.m + 1):
                for i in range(n + 1):
                    self._grid_id[(i, j)] = j * (n + 1) + i
            for j in range(self.m):
                for i in range(n):
                    a = self._grid_id[(i, j)]
                    b = self._grid_id[(i + 1, j)]
                    c = self._grid_id[(i + 1, j + 1)]
                    d = self._grid_id[(i, j + 1)]
                    use_ne = (pattern == "diag_NE"
                              or (pattern == "diag_alt" and (i + j) % 2 == 0))
                    k = len(elements)
                    if use_ne:
                        elements.extend([(a, b, c), (a, c, d)])
                    else:
                        elements.extend([(a, b, d), (b, c, d)])
                    cell_elements[(i, j)] = (k, k + 1)

        self.elements = elements
        self.cell_elements = cell_elements

    def node(self, i, j):
        return self._grid_id[(i, j)]


def counts(n, pattern="diag_cross"):
    le1.check_n(n)
    if pattern not in PATTERNS:
        raise ValueError(f"unknown pattern: {pattern}")
    grid_nodes = (n + 1) * (2 * n + 1)
    nodes = grid_nodes + (2 * n * n if pattern == "diag_cross" else 0)
    elements = (8 * n * n if pattern == "diag_cross" else 4 * n * n)
    dofs = 2 * nodes
    return {
        "n_across": n,
        "pattern": pattern,
        "n_around": 2 * n,
        "nodes": nodes,
        "elements": elements,
        "dofs": dofs,
        "free_dofs": dofs - 2 * (n + 1),
    }


def estimates(mesh, stress):
    """sigma_yy at D = (2, 0) in Pa. `extrapolated` is E0 and `corner_cell`
    is the plain mean of the triangles of cell (0, 0). For the crossed cell the
    cell mean covers all four triangles."""
    if mesh.pattern != "diag_cross":
        return le1.estimates(mesh, stress)

    def cell(i):
        tris = mesh.cell_elements[(i, 0)]
        return math.fsum(stress[e][1] for e in tris) / len(tris)

    return {"extrapolated": 1.5 * cell(0) - 0.5 * cell(1), "corner_cell": cell(0)}


def evaluate(mesh, u, reaction, stress):
    """Reuse le1.evaluate for all physical diagnostics, then replace only the
    reported quantities that depend on the triangle-to-cell grouping."""
    result = le1.evaluate(mesh, u, reaction, stress)
    reported = estimates(mesh, stress)
    result["sigma_yy_D_Pa"] = reported["extrapolated"]
    result["error_vs_reference"] = reported["extrapolated"] / le1.REFERENCE - 1
    result["sigma_yy_D_corner_cell_Pa"] = reported["corner_cell"]
    result["corner_cell_error_vs_reference"] = reported["corner_cell"] / le1.REFERENCE - 1
    return result


def available_memory_mib():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return None


def memory_preflight(n, pattern="diag_cross"):
    """Check the DOF cap and a conservative lane memory budget before a run."""
    c = counts(n, pattern)
    if c["dofs"] >= MAX_DOFS:
        raise RuntimeError(f"{c['dofs']} DOF reaches the {MAX_DOFS} limit")
    # Conservative lane budget: 1.5 KiB per DOF for the Python harness plus
    # the solver process, below the hard 8 GiB cap.
    estimated_mib = math.ceil(c["dofs"] * 1.5 / 1024.0)
    if estimated_mib > MEMORY_CAP_MIB:
        raise RuntimeError(f"estimated {estimated_mib} MiB exceeds {MEMORY_CAP_MIB} MiB cap")
    available = available_memory_mib()
    if available is not None and available < estimated_mib:
        raise RuntimeError(
            f"available memory {available:.0f} MiB below estimated {estimated_mib} MiB")
    return {
        "counts": c,
        "estimated_peak_mib": estimated_mib,
        "available_memory_mib": None if available is None else round(available, 1),
        "memory_cap_mib": MEMORY_CAP_MIB,
    }


def measure(binary, n, repeat=1, pattern="diag_cross", preflight=None):
    if repeat < 1:
        raise ValueError("repeat must be at least 1")
    preflight = preflight or memory_preflight(n, pattern)
    mesh = Stage2Mesh(n, pattern)
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        model = folder / "model.txt"
        with open(model, "w") as f:
            le1.write_model(mesh, f)
        runs, digests = [], set()
        for _ in range(repeat):
            out, cost = bending.run_solver(binary, model, folder)
            runs.append(cost)
            digests.add(hashlib.sha256(out.read_bytes()).hexdigest())
        with open(out) as f:
            u, reaction, stress, solver = bending.read_output(f)
        level = {**counts(n, pattern), **evaluate(mesh, u, reaction, stress)}
        if (solver["dofs_total"], solver["dofs_free"]) != (level["dofs"], level["free_dofs"]):
            raise RuntimeError(f"solver reports other dof counts: {solver}")
        level["solver_iterations"] = solver["iterations"]
        level["solver_reported_residual"] = solver["relative_residual"]
        level["identical_output_across_runs"] = len(digests) == 1
        for key in ("wall_s", "cpu_s", "peak_rss_MiB"):
            values = sorted(r[key] for r in runs)
            level[key] = {"median": values[len(values) // 2], "min": values[0], "max": values[-1]}
        if max(r["peak_rss_MiB"] for r in runs) > MEMORY_CAP_MIB:
            raise RuntimeError(f"solver peak RSS exceeded {MEMORY_CAP_MIB} MiB")
        level["model_bytes"] = model.stat().st_size
        level["preflight"] = preflight
    return level


def run_ladder(binary, ns, repeat=1, pattern="diag_cross", progress=True):
    if sorted(set(ns)) != list(ns) or any(n < 2 for n in ns):
        raise ValueError("n values must be strictly increasing and at least 2")
    levels = []
    for n in ns:
        if n >= 128:
            preflight = memory_preflight(n, pattern)
            if progress:
                print(f"preflight n={n} {pattern}: estimated_peak={preflight['estimated_peak_mib']} MiB "
                      f"available={preflight['available_memory_mib']} MiB cap={MEMORY_CAP_MIB} MiB",
                      file=sys.stderr, flush=True)
            level = measure(binary, n, repeat, pattern, preflight=preflight)
        else:
            level = measure(binary, n, repeat, pattern)
        levels.append(level)
        le1.add_orders(levels)
        if progress:
            last = levels[-1]
            order = last.get("estimate_order")
            print(f"n={n} pattern={pattern} dofs={last['dofs']} "
                  f"sigma_yy_D={last['sigma_yy_D_Pa'] / 1e6:.4f} MPa "
                  f"error={last['error_vs_reference']:+.3%} "
                  f"order={order} wall={last['wall_s']['median']}s",
                  file=sys.stderr, flush=True)
    return levels


def _solve3(matrix, rhs):
    """Small dense linear solve by Gaussian elimination with pivoting."""
    a = [list(map(float, row)) + [float(value)] for row, value in zip(matrix, rhs)]
    n = len(a)
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if a[pivot][col] == 0.0:
            raise ValueError("singular fit matrix")
        a[col], a[pivot] = a[pivot], a[col]
        for row in range(col + 1, n):
            factor = a[row][col] / a[col][col]
            for k in range(col, n + 1):
                a[row][k] -= factor * a[col][k]
    x = [0.0] * n
    for row in range(n - 1, -1, -1):
        total = a[row][n] - sum(a[row][k] * x[k] for k in range(row + 1, n))
        x[row] = total / a[row][row]
    return x


def fit_last_three(levels):
    """Fit s(n) = s0 + c1*(1/n) + c2*(1/n)^2 on the three finest levels, MPa."""
    if len(levels) < 3:
        return None
    chosen = levels[-3:]
    hs = [1.0 / row["n_across"] for row in chosen]
    values = [row["sigma_yy_D_Pa"] / 1e6 for row in chosen]
    matrix = [[1.0, h, h * h] for h in hs]
    s0, c1, c2 = _solve3(matrix, values)
    return {
        "n_across": [row["n_across"] for row in chosen],
        "sigma0_MPa": s0,
        "c1_MPa": c1,
        "c2_MPa": c2,
    }


def archive_control():
    """Read the archived historical diag_NE + E0 control from replay.json."""
    path = LE1_DIR / "replay.json"
    data = json.loads(path.read_text())
    return {
        "source": "plane/validation/le1/replay.json",
        "pattern": "diag_NE",
        "estimator": "E0",
        "passed": data["passed"],
        "failures": data["failures"],
        "levels": [
            {
                "n_across": row["n_across"],
                "dofs": row["dofs"],
                "sigma_yy_D_Pa": row["sigma_yy_D_Pa"],
                "error_vs_reference": row["error_vs_reference"],
                "estimate_order": row.get("estimate_order"),
                "strain_energy_J": row["strain_energy_J"],
                "true_relative_residual": row["true_relative_residual"],
            }
            for row in data["levels"]
        ],
    }


def crosscheck(levels, ns=(4, 8, 16, 32, 64), pattern="diag_cross"):
    """Compare plane stage-2 levels with the independent le1_diagnostic solver."""
    if str(DIAG_DIR) not in sys.path:
        sys.path.insert(0, str(DIAG_DIR))
    import benchmarks  # noqa: E402
    import estimators  # noqa: E402

    by_n = {(row["n_across"], row["pattern"]): row for row in levels}
    rows = []
    max_relative = 0.0
    for n in ns:
        key = (n, pattern)
        if key not in by_n:
            raise ValueError(f"missing stage-2 level for cross-check: n={n} {pattern}")
        level = by_n[key]
        sol = benchmarks.run_le1(n, pattern=pattern)
        est = estimators.evaluate_all_estimators(sol["mesh"], sol["u"], sol["stress"])
        rel_e0 = abs(level["sigma_yy_D_Pa"] - est["E0"]) / abs(est["E0"])
        rel_corner = (abs(level["sigma_yy_D_corner_cell_Pa"] - est["corner_cell"])
                      / abs(est["corner_cell"]))
        rel_energy = (abs(level["strain_energy_J"] - sol["strain_energy_J"])
                      / abs(sol["strain_energy_J"]))
        worst = max(rel_e0, rel_corner, rel_energy)
        max_relative = max(max_relative, worst)
        rows.append({
            "n": n,
            "rel_diff_E0": rel_e0,
            "rel_diff_corner_cell": rel_corner,
            "rel_diff_strain_energy": rel_energy,
            "max_relative": worst,
            "independent_true_relative_residual": sol["true_relative_residual"],
            "passed": worst <= CROSSCHECK_LIMIT,
        })
    return {
        "pattern": pattern,
        "solver": "plane/validation/le1_diagnostic solver.py (NumPy banded Cholesky)",
        "limit_relative": CROSSCHECK_LIMIT,
        "levels": rows,
        "max_relative": max_relative,
        "passed": all(row["passed"] for row in rows),
    }


def assess(levels, crosscheck_result=None):
    """Stage-2 verdict; PASS requires the exact ladder and the n <= 64 cross-check."""
    failures = list(le1.verdict(levels))
    level_numbers = [row.get("n_across") for row in levels]
    expected_levels = list(LEVELS)
    incomplete = []
    if level_numbers != expected_levels:
        incomplete.append(
            f"incomplete ladder: expected n = {expected_levels}, got {level_numbers}")
    expected_cross = [n for n in LEVELS if n <= 64]
    if crosscheck_result is None:
        incomplete.append("independent solver cross-check missing")
    else:
        check_levels = [row.get("n") for row in crosscheck_result.get("levels", [])]
        if check_levels != expected_cross:
            incomplete.append(
                f"incomplete independent solver cross-check: expected n = {expected_cross}, "
                f"got {check_levels}")
        if not crosscheck_result.get("passed"):
            incomplete.append(
                f"independent solver cross-check failed: max relative "
                f"{crosscheck_result.get('max_relative')}")
    failures += incomplete
    passed = not failures
    if incomplete:
        verdict = "INCOMPLETE"
    else:
        verdict = "PASS" if passed else "FAIL"
    return {
        "failures": failures,
        "passed": passed,
        "verdict": verdict,
        "incomplete": bool(incomplete),
    }


def make_report(levels, binary, repeat, pattern="diag_cross", exploratory=False,
                environment=None, crosscheck_result=None):
    case = {
        "name": "NAFEMS LE1, elliptic membrane, plane stress, T3, stage 2",
        "mesh_pattern": pattern,
        "estimator": "E0 = 1.5 * cell(0) - 0.5 * cell(1)",
        "inner_semi_axes_m": le1.INNER,
        "outer_semi_axes_m": le1.OUTER,
        "thickness_m": le1.THICKNESS,
        "young_Pa": le1.YOUNG,
        "poisson": le1.POISSON,
        "outward_pressure_Pa": le1.PRESSURE,
        "reference_sigma_yy_D_Pa": le1.REFERENCE,
    }
    limits = {
        "max_residual": le1.MAX_RESIDUAL,
        "max_error_vs_reference": le1.MAX_ERROR,
        "estimate_order": list(le1.ORDER),
    }
    report = {
        "case": case,
        "limits": limits,
        "environment": environment if environment is not None else bending.environment(binary),
        "repeat": repeat,
        "python_peak_rss_MiB": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
        "levels": levels,
    }
    if crosscheck_result is not None:
        report["crosscheck"] = crosscheck_result
    fits = fit_last_three(levels)
    if fits is not None:
        report["fits_last_three"] = fits
    if exploratory:
        report["exploratory"] = True
        report["verdict"] = "exploratory only, no verdict"
        report["passed"] = None
        report["failures"] = []
        return report
    report.update(assess(levels, crosscheck_result))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, nargs="+", default=list(LEVELS),
                        help="cells across the membrane (2 n around)")
    parser.add_argument("--pattern", choices=PATTERNS, default="diag_cross")
    parser.add_argument("--repeat", type=int, default=1, help="solver runs per mesh")
    parser.add_argument("--binary", type=Path, default=bending.ROOT / "build" / "plane")
    parser.add_argument("--json", type=Path, help="also write the report to this file")
    parser.add_argument("--crosscheck", action="store_true",
                        help="cross-check n <= 64 against le1_diagnostic direct solver")
    parser.add_argument("--crosscheck-max", type=int, default=64)
    parser.add_argument("--exploratory", action="store_true",
                        help="mark diag_alt report exploratory, without verdict")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    if sorted(set(args.n)) != args.n or args.n[0] < 2:
        parser.error("--n must be strictly increasing, at least 2")
    binary = args.binary.resolve()
    try:
        environment = binary_environment(binary)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    load_before = os.getloadavg()
    levels = run_ladder(binary, args.n, args.repeat, args.pattern)
    crosscheck_result = None
    if args.crosscheck:
        chosen = [n for n in args.n if n <= args.crosscheck_max]
        crosscheck_result = crosscheck(levels, chosen, args.pattern)
    report = make_report(levels, binary, args.repeat, args.pattern, args.exploratory,
                         environment=environment, crosscheck_result=crosscheck_result)
    report["load_average_before_after"] = [
        [round(v, 1) for v in load_before],
        [round(v, 1) for v in os.getloadavg()],
    ]
    if args.pattern == "diag_cross" and not args.exploratory:
        report["control_diag_NE"] = archive_control()
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.json:
        args.json.write_text(text)
    print(text, end="")
    if args.exploratory:
        return 0
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
