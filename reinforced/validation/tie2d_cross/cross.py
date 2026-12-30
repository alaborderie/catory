"""Sparse crossed-grid diagnostics for the upper-third elastic tie."""
import argparse
from contextlib import ExitStack
import fcntl
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "validation" / "tie2d_nested"))
try:
    import nested
finally:
    sys.path.pop(0)

tie = nested.tie
require = nested.require
display_binary = nested.display_binary
ORIENTATIONS = ("standard", "flipped")
GRIDS = dict(A=(12, 9), B=(36, 9), C=(12, 27), D=(36, 27))
CROSSED = ((36, 9), (12, 27))
COUNTS = {
    (12, 9): (6, 130, 216, 24, 260, 245),
    (36, 9): (6, 370, 648, 72, 740, 725),
    (12, 27): (18, 364, 648, 24, 728, 689),
    (36, 27): (18, 1036, 1944, 72, 2072, 2033),
}
FIELDS = ("driven_x", "fixed_x", "right_mz", "energy_concrete", "energy_steel",
          "energy_total")
RESIDUALS = ("free_residual", "relative_free_residual", "printed_free_residual",
             "reported_residual", "work_mismatch")
E0, FORCE = 5e-5, 25200.0
EC, ES, NU = tie.EC, tie.ES, 0.2


def level(nx, ny):
    start, nodes, elements, segments, dofs, free = COUNTS[nx, ny]
    return dict(nx=nx, ny=ny, j_start=start, nodes=nodes, elements=elements,
                segments=segments, dofs=dofs, free_dofs=free)


class ProvenanceError(ValueError):
    """Lot 2 cannot be reused for this binary."""


def load_lot2_references(lot2_path, binary_path):
    try:
        digest = nested.file_sha256(Path(binary_path))
        raw = Path(lot2_path).read_bytes()
        report = json.loads(raw)
        if report["binary_sha256"] != digest:
            raise ProvenanceError("binary SHA-256 mismatch; measurements suspended")
        if report["binary"] not in ("reinforced/build/reinforced", display_binary(binary_path)):
            raise ProvenanceError("unexpected Lot 2 binary")
        runs = report["runs"]
        if (report["status"] != "complete" or report["dry_run"] is not False
                or not isinstance(runs, list) or len(runs) != 3):
            raise ProvenanceError("expected three completed Lot 2 measurements")
        refs = {name: {} for name in ORIENTATIONS}
        for label in ("A", "D"):
            nx, ny = GRIDS[label]
            matches = [item for item in report["levels"]
                       if (item["nx"], item["ny"]) == (nx, ny)]
            if matches != [level(nx, ny)]:
                raise ProvenanceError(f"invalid Lot 2 level {label}")
            for name in ORIENTATIONS:
                key = f"{name}_{nx}x{ny}"
                rows = [run["solved"][key]["sparse"] for run in runs]
                for field in FIELDS + RESIDUALS:
                    values = [row[field] for row in rows]
                    if any(type(x) not in (int, float) or not math.isfinite(x) for x in values):
                        raise ProvenanceError(f"invalid {key} {field}")
                    if field in FIELDS and len(set(values)) != 1:
                        raise ProvenanceError(f"non-identical {key} {field}")
                refs[name][label] = {field: rows[0][field] for field in FIELDS}
                refs[name][label]["residuals"] = [
                    {field: row[field] for field in RESIDUALS} for row in rows]
        return dict(binary=report["binary"], binary_sha256=digest,
                    lot2_sha256=hashlib.sha256(raw).hexdigest(), references=refs)
    except ProvenanceError:
        raise
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ProvenanceError("unreadable binary or invalid Lot 2 evidence") from exc


def legs(k, flip):
    # Horizontal leg at row j+k, vertical leg at column i+right.
    return k if flip else 1-k


def audit_sections(nx, ny, flip, step, tol=1e-11):
    require((nx, ny) in COUNTS or (nx, ny) == (4, 3), "unsupported mesh")
    nodes, concrete, steel = (step[key] for key in ("node", "concrete", "steel"))
    stride = nx+1
    require((len(nodes), len(concrete), len(steel)) ==
            (stride*(ny+1), 2*nx*ny, 2*nx), "field sizes")
    dx, dy = 0.8/nx, 0.15/ny
    moment = math.fsum((0.075-j*dy)*nodes[j*stride+nx].fx
                       for j in range(2*ny//3, ny+1))
    worst = {}

    def check(name, value, target, scale):
        error = abs(value-target)/scale
        require(error <= tol, f"{name}: {error}")
        worst[name] = max(worst.get(name, 0.), error)

    for i in range(nx):
        axial, shear, bending = [], [], []
        for j in range(ny):
            for k in (0, 1):
                right = legs(k, flip)
                h = (j+k)*stride+i
                v = j*stride+i+right
                xx = (nodes[h+1].ux-nodes[h].ux)/dx
                yy = (nodes[v+stride].uy-nodes[v].uy)/dy
                gamma = ((nodes[h+1].uy-nodes[h].uy)/dx
                         + (nodes[v+stride].ux-nodes[v].ux)/dy)
                sx = EC*(xx+NU*yy)/(1-NU**2)
                sy = EC*(yy+NU*xx)/(1-NU**2)
                tau = EC*gamma/(2*(1+NU))
                e = concrete[2*(j*nx+i)+k]
                for name, value in (("exx", xx), ("eyy", yy), ("gxy", gamma),
                                    ("sxx", sx), ("syy", sy), ("sxy", tau)):
                    check(name, getattr(e, name), value, EC*E0 if name[0] == "s" else E0)
                arm = 0.075-(j+k)*dy
                weight = 0.098*dy/2
                axial.append(weight*sx)
                shear.append(weight*tau)
                bending.append(weight*(arm*sx+dx*(0.5-right)*tau))
                if j == ny//2:
                    s = steel[2*i+right]
                    check("steel_strain", s.strain, xx, E0)
                    check("steel_stress", s.stress, ES*xx, ES*E0)
                    force = 0.0003*ES*xx/2
                    axial.append(force)
                    bending.append(arm*force)
        check("section_N", math.fsum(axial), step["global"][0].driven_x, FORCE)
        check("section_V", math.fsum(shear), 0., FORCE)
        check("section_M", math.fsum(bending), moment, 0.8*FORCE)
    return worst


def audit_signed_reactions(nx, ny, step, tol=1e-11):
    case = nested.case_for(nx, ny, False)
    metrics = tie.metrics(case, step)
    free, right_mz = metrics["free_residual"], metrics["right_mz"]
    driven = step["global"][0].driven_x
    start, dy = 2*ny//3, 0.15/ny
    forces = [step["node"][n].fx for n in case.right[start:]]
    pos = math.fsum(max(f, 0.) for f in forces)
    neg = math.fsum(max(-f, 0.) for f in forces)
    require(abs((pos-neg)-driven) <= tol*FORCE, "signed_balance")
    mz = math.fsum((0.075-j*dy)*f for j, f in enumerate(forces, start))
    eps = 0.075*start*free+1e-8
    lower = (0.025*driven+right_mz-eps)/0.05
    require(neg >= lower-1e-8, "negative_lower_bound")
    return dict(driven_x_pos=pos, driven_x_neg=neg, driven_mz=mz,
                free_right_mz=right_mz-mz, right_mz=right_mz, free_residual=free,
                eps=eps, neg_lower_bound=lower)


def audit_bending_mode(nx, ny, flip):
    require((nx, ny) in COUNTS, "unsupported bending grid")
    L, H, nu = tie.L, tie.H, Fraction(1, 5)
    dx, dy = L/nx, H/ny
    kc, ks = EC*(tie.T*H-tie.AS), ES*tie.AS
    case = nested.case_for(nx, ny, flip)
    triangles, segments = tie.mesh(case)
    field = {}
    for n, (x, y) in enumerate(case.nodes):
        z = y-H/2
        field[n] = (x*z/L, -(x*x+nu*(z*z-H*H/4))/(2*L))
    rigidity = axial = shear = Fraction(0)
    strains = {}
    for tri in triangles:
        a, b, _ = sorted(tri)
        h = a if b == a+1 else b
        v = a if a+nx+1 in tri else b
        xx = L*(field[h+1][0]-field[h][0])/dx
        yy = L*(field[v+nx+1][1]-field[v][1])/dy
        gamma = L*((field[h+1][1]-field[h][1])/dx
                   + (field[v+nx+1][0]-field[v][0])/dy)
        strains[tri] = xx
        weight = kc/(2*nx*ny)
        axial += weight*(xx+nu*yy)/(1-nu**2)
        rigidity += weight*(xx**2+2*nu*xx*yy+yy**2)/(1-nu**2)
        shear += weight*gamma**2/(2*(1+nu))
    for owner, x0, x1 in segments:
        weight = ks*(x1-x0)/L
        axial += weight*strains[owner]
        rigidity += weight*strains[owner]**2
    rigidity += shear
    exact = kc*H**2/12
    excess = kc*(dy**2/6+nu**2*dy**2/(4*(1-nu**2))+dx**2/(8*(1+nu))) + ks*dy**2/4
    require(axial == 0 and rigidity-exact == excess, "exact bending identity")
    return dict(excess_ratio=float(excess/exact), shear_share=float(shear/excess),
                exact=dict(D=str(exact), D_h=str(rigidity), excess=str(excess),
                           axial=str(axial), shear=str(shear), excess_ratio=str(excess/exact),
                           shear_share=str(shear/excess)))


def evaluate_factorial(by_orientation):
    results = {}
    for name in ORIENTATIONS:
        values = by_orientation[name]
        a, b, c, d = (values[key] for key in "ABCD") if isinstance(values, dict) else values
        ab, cd, ac, bd, ad = a-b, c-d, a-c, b-d, a-d
        x, y = (ab+cd)/2, (ac+bd)/2
        require(abs(x+y-ad) <= 1e-11*max(abs(ad), 1.), "factorial closure")
        results[name] = dict(A=a, B=b, C=c, D=d, ab=ab, cd=cd, ac=ac, bd=bd,
                             ad=ad, X=x, Y=y, I=a-b-c+d)

    def dominant(axis, other, first, second):
        return all(o[axis] >= 2*abs(o[other]) and o[axis] > 0
                   and o[first] > 0 and o[second] > 0
                   and abs(o["I"]) <= 0.25*abs(o["ad"]) for o in results.values())

    x_dom = dominant("X", "Y", "ab", "cd")
    y_dom = dominant("Y", "X", "ac", "bd")
    label = "X_dominant" if x_dom else "Y_dominant" if y_dom else "mixed_or_indeterminate"
    return dict(by_orientation=results, classification=label, x_dominant=x_dom,
                y_dominant=y_dom, summary=f"{label} for these four grids only. "
                "No physical causality, convergence rate or continuum error follows.")


def guard_solve(nx, ny, sparse):
    require(sparse is True and (nx, ny) in CROSSED, "only sparse B and C permitted")


def verify_partial(case, step):
    require(case.partial and case.driven == [(n, 0) for n in case.right[2*case.ny//3:]],
            "partial drive")
    require(all(abs(step["node"][n].ux-4e-5) <= tie.TOL*4e-5
                for n, _ in case.driven), "partial displacement")


def solve(args, path, deadline, case, sparse, record):
    nx, ny = case.nx, case.ny
    guard_solve(nx, ny, sparse)
    # Lot 2 checks MemAvailable and the deadline before Popen, kills the
    # process group on BaseException, runs tie.verify and audit_betti.
    step = nested.solve(args, path, deadline, case, True, record)
    verify_partial(case, step)
    record["sections"] = audit_sections(nx, ny, case.flipped, step)
    record["signed"] = audit_signed_reactions(nx, ny, step)


def geometry(report):
    report["levels"] = []
    report["bending_mode"] = {}
    for label, (nx, ny) in GRIDS.items():
        expected = level(nx, ny)
        modes = []
        for flip in (False, True):
            case = nested.case_for(nx, ny, flip)
            triangles, segments = tie.mesh(case)
            require(dict(nx=nx, ny=ny, j_start=2*ny//3, **case.counts()) == expected,
                    "grid counts")
            require(len(triangles) == expected["elements"] and len(segments) == 2*nx
                    and len(case.nodes) == expected["nodes"], "mesh counts")
            require(case.driven == [(n, 0) for n in case.right[expected["j_start"]:]],
                    "driven nodes")
            modes.append(audit_bending_mode(nx, ny, flip))
        require(modes[0] == modes[1], "bending orientation mismatch")
        report["levels"].append(expected)
        report["bending_mode"][label] = modes[0]


def study(args, folder, report):
    deadline = time.monotonic()+args.budget_seconds
    for _ in range(args.repeat):
        run = dict(solved={}, reactions={})
        report["runs"].append(run)
        for name in ORIENTATIONS:
            refs = report["references"][name]
            values = run["reactions"][name] = {k: refs[k]["driven_x"] for k in ("A", "D")}
            for label in ("B", "C"):
                nx, ny = GRIDS[label]
                case = nested.case_for(nx, ny, name == "flipped")
                record = run["solved"][f"{name}_{nx}x{ny}"] = {}
                solve(args, folder/"model.txt", deadline, case, True, record)
                values[label] = record["driven_x"]
                if time.monotonic() >= deadline:
                    raise TimeoutError("study budget exhausted")
        run["factorial"] = evaluate_factorial(run["reactions"])
    if nested.file_sha256(args.binary) != report["binary_sha256"]:
        raise ProvenanceError("binary changed during measurements")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT/"build/reinforced")
    parser.add_argument("--lot2-results", type=Path,
                        default=ROOT/"validation/tie2d_nested/results.json")
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--min-mem-gib", type=float, default=6.)
    parser.add_argument("--budget-seconds", type=float, default=45.)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if (args.repeat < 1 or not math.isfinite(args.min_mem_gib) or args.min_mem_gib < 0
            or not math.isfinite(args.budget_seconds) or args.budget_seconds <= 0):
        parser.error("invalid repetition count, memory threshold or budget")
    args.binary = args.binary.resolve()
    report = dict(status="partial", dry_run=args.dry_run, binary=display_binary(args.binary),
                  repeat=args.repeat, budget_seconds=args.budget_seconds,
                  min_mem_gib=args.min_mem_gib, runs=[])
    with ExitStack() as stack:
        if args.lock:
            lock = stack.enter_context(args.lock.open("a"))
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        output = sys.stdout
        if args.out:
            for source in (args.binary, args.lot2_results, args.lock):
                if source and (args.out.resolve() == source.resolve() or
                               (source.exists() and args.out.exists() and args.out.samefile(source))):
                    parser.error("output overlaps an input or lock")
            output = stack.enter_context(args.out.open("w", encoding="utf-8"))
        try:
            if not args.dry_run or args.lot2_results.exists():
                provenance = load_lot2_references(args.lot2_results, args.binary)
                report["lot2_binary"] = provenance.pop("binary")
                report.update(provenance)
            geometry(report)
            if not args.dry_run:
                folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
                study(args, folder, report)
            report["status"] = "geometry_verified" if args.dry_run else "complete"
        except BaseException as exc:
            if isinstance(exc, subprocess.TimeoutExpired):
                message = "solver exceeded remaining study budget"
            elif isinstance(exc, OSError):
                message = exc.strerror or "I/O failure"
            else:
                message = str(exc).replace(str(args.binary), report["binary"])
            report["error"] = dict(type=type(exc).__name__, message=message)
            raise
        finally:
            json.dump(report, output, indent=2, allow_nan=False)
            output.write("\n")


if __name__ == "__main__":
    main()
