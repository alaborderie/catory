"""Audit nested elastic tie refinements with the upper third of the end driven."""
import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
try:
    import test_tie2d_coupled_sparse as tie
finally:
    sys.path.pop(0)

LEVELS = ((4, 3), (12, 9), (36, 27))
ORIENTATIONS = ("standard", "flipped")
L, H, AS, U = map(float, (tie.L, tie.H, tie.AS, tie.U))
EC, ES = tie.EC, tie.ES
NU = 0.2
NET = float(tie.T - tie.AS / tie.H)
AFFINE_ENERGY = 0.504


class NestedCase(tie.Case):
    @property
    def driven(self):
        return [(node, 0) for j, node in enumerate(self.right) if 3*j >= 2*self.ny]


def case_for(nx, ny, flip):
    return NestedCase(nx, ny, tie.UNIFORM, nu=Fraction(1, 5), partial=True, flipped=flip)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def children(nx, ny, flip):
    """Return coarse owners in fine element order, in integer fine-grid units."""
    coarse, _ = tie.mesh(case_for(nx, ny, flip))
    fine, _ = tie.mesh(case_for(3*nx, 3*ny, flip))

    def inside(vertex, triangle):
        x, y = vertex
        for (a, b), (c, d) in zip(triangle, triangle[1:] + triangle[:1]):
            if (c-a)*(y-b) < (d-b)*(x-a):
                return False
        return True

    parents = []
    for tri in fine:
        vertices = [(n % (3*nx+1), n // (3*nx+1)) for n in tri]
        # The centroid is strictly interior. Only its cell's two T3 can own it.
        i = sum(x for x, _ in vertices) // 9
        j = sum(y for _, y in vertices) // 9
        base = 2*(j*nx+i)
        owners = []
        for p in (base, base+1):
            parent = [(3*(n % (nx+1)), 3*(n // (nx+1))) for n in coarse[p]]
            if all(inside(v, parent) for v in vertices):
                owners.append(p)
        require(len(owners) == 1, f"ambiguous or missing parent for {tri}")
        parents.append(owners[0])
    require(Counter(parents) == {p: 9 for p in range(2*nx*ny)}, "invalid child counts")
    return parents


def verify_geometry():
    levels = []
    for (nx, ny), counts in zip(LEVELS, ((20, 24, 8, 33), (130, 216, 24, 245),
                                        (1036, 1944, 72, 2033)), strict=True):
        start, row = 2*ny//3, ny//2
        require(ny % 3 == 0 and ny % 2 == 1, "invalid row count")
        require(Fraction(start, ny) == Fraction(2, 3) and
                Fraction(ny-start, ny) == Fraction(1, 3), "drive moved")
        require((row + Fraction(1, 2))*tie.H/ny == tie.H/2, "bar moved")
        for flip in (False, True):
            case = case_for(nx, ny, flip)
            triangles, segments = tie.mesh(case)
            actual = (len(case.nodes), len(triangles), len(segments), case.counts()["free_dofs"])
            require(actual == counts, f"unexpected mesh counts {actual}")
            require(case.driven == [(n, 0) for n in case.right[start:]], "driven nodes")
            require(case.height == tie.H/2, "wrong bar height")
            if (nx, ny) == LEVELS[-1]:
                continue
            parents = children(nx, ny, flip)
            fine, pieces = tie.mesh(case_for(3*nx, 3*ny, flip))
            coarse_ids = {tri: i for i, tri in enumerate(triangles)}
            fine_ids = {tri: i for i, tri in enumerate(fine)}
            require(len(pieces) == 3*len(segments), "steel piece count")
            for k, (owner, x0, x1) in enumerate(pieces):
                tri, a, b = segments[k//3]
                dx = (b-a)/3
                require((x0, x1) == (a+(k%3)*dx, a+(k%3+1)*dx), "steel subdivision")
                require(parents[fine_ids[owner]] == coarse_ids[tri], "steel parent")
        levels.append(dict(nx=nx, ny=ny, j_start=start, **case.counts()))
    return levels


def audit_betti(nx, ny, step, u=4e-5, tol=1e-11):
    g = step["global"][0]
    right = [step["node"][j*(nx+1)+nx].ux for j in range(ny+1)]
    require(all(abs(q-u) <= tol*u for q in right[2*ny//3:]), "prescribed displacement")
    row = ny//2
    bar_ux = 0.5*(right[row]+right[row+1])
    first = H/ny * math.fsum((a+b)/2 for a, b in zip(right, right[1:]))
    second = H/ny * math.fsum((a*a+a*b+b*b)/3 for a, b in zip(right, right[1:]))
    expected = (EC*NET*first + ES*AS*bar_ux)/L
    scale = (EC*NET*H + ES*AS)*u/L
    elongation = math.fsum(s.length*s.strain for s in step["steel"])
    floor_c = EC*NET*second/(2*L)
    floor_s = ES*AS*bar_ux**2/(2*L)
    require(abs(g.driven_x-expected) <= tol*scale, "Betti reaction")
    require(abs(elongation-bar_ux) <= tol*u, "steel elongation")
    require(g.energy_concrete + tol*scale*u >= floor_c, "concrete floor")
    require(g.energy_steel + tol*scale*u >= floor_s, "steel floor")
    require(g.energy_total <= (0.5+tol)*scale*u, "affine ceiling")
    return dict(expected_driven_x=expected, betti_residual=g.driven_x-expected,
                relative_betti_residual=abs(g.driven_x-expected)/scale,
                bar_ux=bar_ux, steel_elongation=elongation,
                elongation_residual=elongation-bar_ux, floor_c=floor_c, floor_s=floor_s)


def audit_galerkin(nx, ny, flip, coarse_step, fine_step):
    wc = coarse_step["global"][0].energy_total
    wf = fine_step["global"][0].energy_total
    require(0 < wf <= wc + 1e-10*AFFINE_ENERGY, "energy monotonicity")
    parents = children(nx, ny, flip)

    def density(a, b):
        dx, dy, dg = a.exx-b.exx, a.eyy-b.eyy, a.gxy-b.gxy
        return EC/(2*(1-NU**2)) * (dx*dx+dy*dy+2*NU*dx*dy+0.5*(1-NU)*dg*dg)

    dc = L*H*NET/(18*nx*ny) * math.fsum(
        density(e, coarse_step["concrete"][p])
        for e, p in zip(fine_step["concrete"], parents, strict=True))
    require(len(fine_step["steel"]) == 6*nx and len(coarse_step["steel"]) == 2*nx,
            "steel segment counts")
    ds = ES*AS*L/(12*nx) * math.fsum(
        (s.strain-coarse_step["steel"][i//3].strain)**2
        for i, s in enumerate(fine_step["steel"]))
    total = dc+ds
    mismatch = (wc-wf)-total
    require(math.isfinite(total) and abs(mismatch) <= 1e-9*AFFINE_ENERGY,
            f"Galerkin mismatch {mismatch}")
    return dict(energy_coarse=wc, energy_fine=wf, energy_drop=wc-wf,
                dw_concrete=dc, dw_steel=ds, dw_total=total,
                galerkin_mismatch=mismatch, rel_energy_norm=math.sqrt(total/wf))


def evaluate_frozen_criteria(series_by_flip):
    """Each orientation supplies the three signed reactions in LEVELS order."""
    result = {}
    for name in ORIENTATIONS:
        a, b, c = series_by_flip[name]
        require(all(map(math.isfinite, (a, b, c))) and c != 0, "invalid reactions")
        d1, d2 = abs(b-a), abs(c-b)
        rel = d2/abs(c)
        result[name] = dict(d1=d1, d2=d2, rel_last=rel, last_step_le_1pct=rel <= 0.01,
                            diffs_decreasing=d2 < d1)
    x, y = (series_by_flip[name][-1] for name in ORIENTATIONS)
    mean = (abs(x)+abs(y))/2
    gap = abs(x-y)/mean
    passed = gap <= 0.01 and all(r["last_step_le_1pct"] and r["diffs_decreasing"]
                                 for r in result.values())
    conclusion = ("Exploratory 1% global-force criterion passed. No continuum error bound, "
                  "no local stress convergence claim and no experimental validation."
                  if passed else "1% stabilization is NOT established for the global force.")
    return dict(**result, mean_final=mean, orientation_rel_diff=gap,
                orientation_le_1pct=gap <= 0.01, stabilized_1pct=passed, conclusion=conclusion)


def display_binary(path):
    path = Path(path).resolve()
    if path.is_relative_to(ROOT.parent):
        relative = path.relative_to(ROOT.parent)
        if ".t3" not in relative.parts:
            return str(relative)
    return f"<external>/{path.name}"


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_memory(minimum):
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            _, value, unit = line.split()
            available = int(value)/2**20
            if unit != "kB" or available < minimum:
                raise RuntimeError(f"insufficient or unknown MemAvailable ({value} {unit})")
            return available
    raise RuntimeError("missing MemAvailable")


def solve(args, path, deadline, case, sparse, record):
    require(sparse or (case.nx, case.ny) in LEVELS[:2], "dense mesh limit")
    path.write_text(tie.model(case, tie.SPARSE if sparse else None))
    record["mem_available_gib"] = check_memory(args.min_mem_gib)
    start = time.monotonic()
    if start >= deadline:
        raise TimeoutError("study budget exhausted")
    with subprocess.Popen([str(args.binary), str(path)], text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, start_new_session=True,
                          env={**os.environ, "LC_ALL": "C"}) as proc:
        try:
            stdout, stderr = proc.communicate(timeout=max(0., deadline-time.monotonic()))
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            raise
    record.update(exit_code=proc.returncode, wall_seconds=time.monotonic()-start)
    if proc.returncode:
        raise RuntimeError(f"solver exit {proc.returncode}: {stderr.strip()}")
    step, = tie.parse(stdout, case, sparse)
    m = tie.verify(case, step)
    record.update(m)
    require(m["relative_free_residual"] <= tie.TOL, "free residual")
    require(abs(m["work_mismatch"]) <= tie.TOL*AFFINE_ENERGY, "work mismatch")
    g = step["global"][0]
    require(abs(g.fixed_x+g.driven_x) <= tie.TOL*m["reaction_scale"], "support balance")
    require(abs(g.energy_total-0.5*U*g.driven_x) <= tie.TOL*AFFINE_ENERGY, "drive work")
    record["betti"] = audit_betti(case.nx, case.ny, step)
    return step


def study(args, folder, report, deadline):
    for _ in range(args.repeat):
        series = {name: [] for name in ORIENTATIONS}
        run = dict(solved={}, galerkin={}, reactions=series)
        report["runs"].append(run)
        for flip, name in zip((False, True), ORIENTATIONS):
            previous = None
            for nx, ny in LEVELS:
                key = f"{name}_{nx}x{ny}"
                case = case_for(nx, ny, flip)
                record = run["solved"][key] = {"sparse": {}}
                sparse = solve(args, folder/"model.txt", deadline, case, True, record["sparse"])
                series[name].append(sparse["global"][0].driven_x)
                if previous is not None:
                    run["galerkin"][key] = audit_galerkin(nx//3, ny//3, flip, previous, sparse)
                previous = sparse
                if (nx, ny) in LEVELS[:2]:
                    record["dense"] = {}
                    dense = solve(args, folder/"model.txt", deadline, case, False, record["dense"])
                    scaled, field, absolute = max(tie.differences(dense, sparse, partial=True))
                    record["dense_vs_sparse"] = dict(max_scaled=scaled, field=field,
                                                     absolute_at_max=absolute)
                    require(scaled <= tie.TOL, f"{key} dense mismatch {field}: {scaled}")
        run["criteria"] = evaluate_frozen_criteria(series)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT/"build/reinforced")
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--min-mem-gib", type=float, default=6.)
    parser.add_argument("--budget-seconds", type=float, default=90.)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.dry_run and not args.out:
        parser.error("--out is required for measurement")
    if (args.repeat < 1 or not math.isfinite(args.min_mem_gib) or args.min_mem_gib < 0
            or not math.isfinite(args.budget_seconds) or args.budget_seconds <= 0):
        parser.error("use positive repeat and finite positive budget, finite nonnegative memory")
    report = dict(status="partial", dry_run=args.dry_run)
    with ExitStack() as stack:
        try:
            report["levels"] = verify_geometry()
            if not args.dry_run:
                args.binary = args.binary.resolve()
                report.update(binary=display_binary(args.binary), repeat=args.repeat,
                              min_mem_gib=args.min_mem_gib, budget_seconds=args.budget_seconds,
                              runs=[])
                if args.lock:
                    lock = stack.enter_context(args.lock.open("a"))
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                deadline = time.monotonic()+args.budget_seconds
                report["binary_sha256"] = file_sha256(args.binary)
                folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
                study(args, folder, report, deadline)
            report["status"] = "geometry_verified" if args.dry_run else "complete"
        except BaseException as exc:
            if isinstance(exc, subprocess.TimeoutExpired):
                message = "solver exceeded remaining study budget"
            elif isinstance(exc, OSError) and exc.strerror:
                message = exc.strerror
            else:
                message = str(exc).replace(str(args.binary), display_binary(args.binary))
            report["error"] = dict(type=type(exc).__name__, message=message)
            raise
        finally:
            data = json.dumps(report, indent=2, allow_nan=False)+"\n"
            if args.out:
                args.out.write_text(data)
            else:
                print(data, end="")


if __name__ == "__main__":
    main()
