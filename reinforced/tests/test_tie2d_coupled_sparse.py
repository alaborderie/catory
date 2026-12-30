"""Independent raw CLI witnesses for the sparse elastic coupled tie."""
import math
import os
import subprocess
import tempfile
import unittest
from collections import namedtuple
from dataclasses import dataclass
from fractions import Fraction as Q
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BINARY = Path(os.environ.get("REINFORCED_BINARY", ROOT / "build/reinforced"))
L, H, T, AS = Q(4, 5), Q(3, 20), Q(1, 10), Q(3, 10000)
EC, ES = 30_000_000_000, 210_000_000_000
U = Q(1, 25000)
LOCAL, UNIFORM = "local_net_volume", "uniform_smeared_net"
SPARSE = "solver sparse_elastic_direct"
SMALL, LARGE = (4, 3), (32, 9)
TOL = 1e-11


@dataclass(frozen=True)
class Case:
    nx: int = 4
    ny: int = 3
    formulation: str = LOCAL
    height: Q = H / 2
    nu: Q = Q(0)
    partial: bool = False
    flipped: bool = False

    @property
    def nodes(self):
        return [(L*i/self.nx, H*j/self.ny)
                for j in range(self.ny+1) for i in range(self.nx+1)]

    @property
    def right(self):
        return [(j+1)*(self.nx+1)-1 for j in range(self.ny+1)]

    @property
    def fixed(self):
        return [(n-self.nx, 0) for n in self.right] + [(0, 1)]

    @property
    def driven(self):
        return [(n, 0) for j, n in enumerate(self.right)
                if not self.partial or 2*j >= self.ny]

    def counts(self):
        n = (self.nx+1)*(self.ny+1)
        return dict(nodes=n, elements=2*self.nx*self.ny, segments=2*self.nx,
                    dofs=2*n, free_dofs=2*n-len(self.fixed)-len(self.driven))


def witnesses(size):
    yield "local", Case(*size)
    if size == SMALL:
        yield "uniform", Case(*size, UNIFORM)
    yield "eccentric", Case(*size, UNIFORM, 5*H/12, Q(1, 5))
    yield "non_affine", Case(*size, UNIFORM, nu=Q(1, 5), partial=True)


def mesh(case):
    nx, ny = case.nx, case.ny
    row, eta = divmod(case.height * ny / H, 1)
    if not (0 <= row < ny and 0 < eta < 1):
        raise ValueError("bar must lie strictly inside a horizontal strip")
    triangles, segments = [], []
    for j in range(ny):
        for i in range(nx):
            a = j*(nx+1)+i
            b, c, d = a+1, a+nx+1, a+nx+2
            if case.flipped:
                left, right = (a, b, c), (b, d, c)
                triangles.extend((left, right))
                cut = 1-eta
            else:
                left, right = (a, d, c), (a, b, d)
                triangles.extend((right, left))
                cut = eta
            if j == row:
                mid = L*(i+cut)/nx
                segments.extend(((left, L*i/nx, mid), (right, mid, L*(i+1)/nx)))
    return triangles, segments


def model(case, solver=SPARSE, loads=(U,), mazars=False):
    def fmt(x):
        return format(float(x), ".17g")

    nodes = case.nodes
    triangles, segments = mesh(case)
    lines = ["concrete_mazars 30000000000 0 0.0001 0.8 10000" if mazars
             else f"concrete_elastic {EC} {fmt(case.nu)}",
             f"steel {ES} 500000000 2000000000", f"thickness {fmt(T)}",
             f"net_volume {case.formulation}"]
    if solver:
        lines.append(solver)
    lines.append(f"nodes {len(nodes)}")
    lines.extend(f"node {i} {fmt(x)} {fmt(y)}" for i, (x, y) in enumerate(nodes))
    lines.extend(f"element {i} {a} {b} {c}" for i, (a, b, c) in enumerate(triangles))
    y = fmt(case.height)
    lines.append(f"bar {fmt(AS)} 0 {y} {fmt(L)} {y}")
    for tri, start, end in segments:
        ids = " ".join(map(str, tri))
        coords = " ".join(fmt(v) for i in tri for v in nodes[i])
        lines.append(f"segment {ids} {coords} {fmt(start)} {y} {fmt(end)} {y}")
    for op, constraints in (("fix", case.fixed), ("drive", case.driven)):
        lines.extend(f"{op} {n} {'xy'[axis]}" for n, axis in constraints)
    lines.extend(f"load {fmt(u)}" for u in loads)
    return "\n".join(lines) + "\n"


def patch(case, u=U):
    """Integrate edge traction and distribute bar end force by linear weights."""
    if case.partial:
        raise ValueError("partial drive has no affine solution")
    dy = H/case.ny
    row, eta = divmod(case.height/dy, 1)
    eps = u/L
    concrete = [EC*eps*T*dy*(1 if j in (0, case.ny) else 2)/2
                for j in range(case.ny+1)]
    weights = [Q(0)]*(case.ny+1)
    weights[row:row+2] = [1-eta, eta]
    steel = [ES*eps*AS*w for w in weights]
    if case.formulation == LOCAL:
        concrete = [f-EC*eps*AS*w for f, w in zip(concrete, weights)]
    else:
        concrete = [f*(1-AS/(T*H)) for f in concrete]
    fc, fs = sum(concrete), sum(steel)
    mz = sum((H/2-j*dy)*(c+s) for j, (c, s) in enumerate(zip(concrete, steel)))
    return dict(concrete=concrete, steel=steel, concrete_x=fc, steel_x=fs,
                driven_x=fc+fs, fixed_x=-fc-fs, right_mz=mz,
                energy_concrete=fc*u/2, energy_steel=fs*u/2,
                energy_total=(fc+fs)*u/2, tangent_condensed=(EC*(H*T-AS)+ES*AS)/L)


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


def parse(stdout, case, sparse, loads=(U,)):
    header = any(line.startswith("# " + SPARSE + ":") for line in stdout.splitlines())
    if header != sparse:
        raise AssertionError("incorrect sparse solver header")
    counts = case.counts()
    sizes = dict(node=counts["nodes"], concrete=counts["elements"],
                 steel=counts["segments"], **{"global": 1})
    steps = [{key: [None]*n for key, n in sizes.items()} for _ in loads]
    for line in stdout.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        kind, step, *fields = line.split()
        step = int(step)
        idx = 0 if kind == "global" else int(fields.pop(0))
        if not (0 <= step < len(steps) and 0 <= idx < sizes[kind]):
            raise AssertionError(line)
        rows = steps[step][kind]
        if rows[idx] is not None:
            raise AssertionError("duplicate row " + line)
        if kind == "steel" and fields[10] != "elastic":
            raise AssertionError(line)
        row = ROWS[kind](*(v if name == "regime" else float(v)
                           for name, v in zip(ROWS[kind]._fields, fields, strict=True)))
        if any(not math.isfinite(v) for v in row if isinstance(v, float)):
            raise AssertionError(line)
        rows[idx] = row
    for step, u in zip(steps, loads):
        for kind, rows in step.items():
            if None in rows:
                raise AssertionError(f"missing {kind} row")
        g = step["global"][0]
        if g.free_dofs != counts["free_dofs"] or not math.isclose(g.u, float(u), rel_tol=TOL):
            raise AssertionError(g)
    return steps


def run_raw(source):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/"tie.txt"
        path.write_text(source)
        return subprocess.run([str(BINARY), str(path)], text=True,
                              capture_output=True, timeout=60)


def metrics(case, step):
    nodes, g = step["node"], step["global"][0]
    prescribed = set(case.fixed + case.driven)
    forces = {(i, axis): f for i, n in enumerate(nodes)
              for axis, f in enumerate((n.fxc+n.fxs, n.fyc+n.fys))}
    free = max(abs(f) for dof, f in forces.items() if dof not in prescribed)
    printed_free = max(abs(f) for i, n in enumerate(nodes)
                       for axis, f in enumerate((n.fx, n.fy)) if (i, axis) not in prescribed)
    reactions = {f"{name}_{axis}": math.fsum(forces[i, a] for i, a in group if a == k)
                 for name, group in (("fixed", case.fixed), ("driven", case.driven))
                 for k, axis in enumerate("xy")}
    scale = max(1., *(abs(f) for f in reactions.values()))
    coords = [(float(x), float(y)) for x, y in case.nodes]
    work = math.fsum(n.ux*forces[i, 0]+n.uy*forces[i, 1]
                     for i, n in enumerate(nodes))/2
    return dict(**reactions, reaction_scale=scale, free_residual=free,
                printed_free_residual=printed_free,
                relative_free_residual=free/scale, reported_residual=g.residual_max,
                concrete_x=math.fsum(nodes[i].fxc for i in case.right),
                steel_x=math.fsum(nodes[i].fxs for i in case.right),
                right_mz=math.fsum((float(H/2)-coords[i][1])*forces[i, 0]
                                   for i in case.right),
                sum_fx=math.fsum(forces[i, 0] for i in range(len(nodes))),
                sum_fy=math.fsum(forces[i, 1] for i in range(len(nodes))),
                sum_mz=math.fsum(x*forces[i, 1]-y*forces[i, 0]
                                 for i, (x, y) in enumerate(coords)),
                energy_concrete=g.energy_concrete, energy_steel=g.energy_steel,
                energy_total=g.energy_total, half_ut_f=work,
                work_mismatch=work-(g.energy_concrete+g.energy_steel),
                tangent_condensed=g.tangent_condensed)


# Characteristic scales for components that can vanish by symmetry or equilibrium.
SCALES = dict.fromkeys("fxc fyc fxs fys fx fy fixed_x driven_x fixed_y driven_y "
                       "residual_max residual_x residual_y".split(), 25200.)
SCALES.update(ux=float(U), uy=float(U), exx=5e-5, eyy=5e-5, gxy=5e-5,
              sxx=1.5e6, syy=1.5e6, sxy=1.5e6)


def differences(dense, sparse, *, partial=False):
    for kind, rows in dense.items():
        scales = SCALES.copy()
        if partial:
            # Use dense reference peaks separately for each material and field.
            for name in rows[0]._fields:
                if name in ("density", "stored_energy", "strain", "stress",
                            "axial_force", "energy", "ux", "uy", "fxc", "fyc",
                            "fxs", "fys", "fx", "fy"):
                    peak = max(abs(getattr(row, name)) for row in rows)
                    scales[name] = max(scales.get(name, 0.), peak)
        for i, (a, b) in enumerate(zip(rows, sparse[kind], strict=True)):
            for name, x, y in zip(a._fields, a, b):
                if name in ("iterations", "predictor", "regime"):
                    continue
                scale = max(abs(x), abs(y), scales.get(name, 0.))
                yield abs(x-y)/(scale or 1.), f"{kind}[{i}].{name}", abs(x-y)


def refusals():
    big = Case(*LARGE)
    yield "dense_cap", big, model(big, None), 2, "256"
    yield "factor_limit", big, model(big, SPARSE+" 1KiB"), 1, "memory|limit|bytes"
    yield "mazars", Case(), model(Case(), mazars=True), 2, "mazars|elastic"
    yield "yield", Case(), model(Case(), loads=(Q(3, 1000),)), 1, "yield|plastic"


def verify(case, step, u=U):
    """Check mechanics on each solve, including timed repetitions."""
    m = metrics(case, step)
    g = step["global"][0]
    scale = m["reaction_scale"]

    def close(name, actual, expected, reference=0.):
        if not math.isclose(actual, float(expected), rel_tol=TOL,
                            abs_tol=TOL*float(reference)):
            raise AssertionError((name, actual, float(expected)))

    for name in ("fixed_x", "fixed_y", "driven_x", "driven_y"):
        close(name, getattr(g, name), m[name], scale)
    for name in ("sum_fx", "sum_fy", "free_residual", "printed_free_residual",
                 "reported_residual"):
        close(name, m[name], 0, scale)
    close("sum_mz", m["sum_mz"], 0, scale*float(L))
    close("work", m["half_ut_f"], g.energy_concrete+g.energy_steel)
    close("energy", g.energy_total, g.energy_concrete+g.energy_steel)
    close("concrete energy", math.fsum(e.stored_energy for e in step["concrete"]),
          g.energy_concrete)
    close("steel energy", math.fsum(s.energy for s in step["steel"]), g.energy_steel)
    close("volume concrete", g.volume_concrete, L*(H*T-AS))
    close("volume steel", g.volume_steel, L*AS)
    close("linear response", g.tangent_condensed*float(u), g.driven_x, scale)
    for i, n in enumerate(step["node"]):
        close((i, "fx"), n.fx, n.fxc+n.fxs, scale)
        close((i, "fy"), n.fy, n.fyc+n.fys, scale)
    for i, axis in case.fixed + case.driven:
        close((i, axis), step["node"][i][axis],
              u if (i, axis) in case.driven else 0, U)
    if case.partial:
        strains = [s.strain for s in step["steel"]]
        if max(strains)-min(strains) <= 1e-3*float(U/L) or g.energy_steel <= 0:
            raise AssertionError("missing non-uniform steel response")
    else:
        exact = patch(case, u)
        for key in ("fixed_x", "driven_x", "concrete_x", "steel_x", "energy_concrete",
                    "energy_steel", "energy_total", "tangent_condensed", "right_mz"):
            close(key, m[key], exact[key], scale*float(H) if key == "right_mz" else 0)
        for j, i in enumerate(case.right):
            n = step["node"][i]
            close((i, "concrete"), n.fxc, exact["concrete"][j])
            close((i, "steel"), n.fxs, exact["steel"][j])
        for i, (x, y) in enumerate(case.nodes):
            n = step["node"][i]
            close((i, "ux"), n.ux, u*x/L, U)
            close((i, "uy"), n.uy, -case.nu*u*y/L, U)
    return m


class SparseTieTests(unittest.TestCase):
    def solve(self, case, solver=SPARSE, loads=(U,)):
        proc = run_raw(model(case, solver, loads))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        steps = parse(proc.stdout, case, bool(solver), loads)
        for step, u in zip(steps, loads):
            verify(case, step, u)
        return steps

    def refused(self, source, code, pattern):
        proc = run_raw(source)
        self.assertEqual(proc.returncode, code, proc.stderr)
        self.assertEqual(proc.stdout, "")
        self.assertRegex(proc.stderr.lower(), pattern)

    def test_exact_patch(self):
        self.assertEqual(U/L, Q(1, 20000))
        for name, case in witnesses(SMALL):
            if case.partial:
                continue
            p = patch(case)
            self.assertEqual((p["concrete_x"], p["steel_x"], p["driven_x"]),
                             (22050, 3150, 25200))
            self.assertEqual((p["energy_concrete"], p["energy_steel"], p["energy_total"]),
                             (Q(441, 1000), Q(63, 1000), Q(504, 1000)))
            self.assertEqual(p["tangent_condensed"], 630000000)
            self.assertEqual(p["right_mz"], Q(315, 8) if name == "eccentric" else 0)
        with self.assertRaises(ValueError):
            mesh(Case(4, 4))

    def test_small_dense_sparse(self):
        edge = {}
        cases = list(witnesses(SMALL))
        cases.append(("eccentric_nu_zero", Case(*SMALL, UNIFORM, 5*H/12)))
        for name, case in cases:
            with self.subTest(case=name):
                loads = (Q(0), U/2, U, -U/2, U) if name == "local" else (U,)
                dense = self.solve(case, None, loads)
                sparse = self.solve(case, SPARSE, loads)
                for k, (a, b) in enumerate(zip(dense, sparse)):
                    worst = max(differences(a, b, partial=case.partial))
                    self.assertLessEqual(worst[0], TOL, (k, worst))
                edge[name] = [sparse[-1]["node"][i].fx for i in case.right]
        if "local" in edge and "uniform" in edge:
            self.assertGreater(abs(edge["local"][0]-edge["uniform"][0]), 1.)
            for name in ("local", "uniform"):
                self.assertAlmostEqual(math.fsum(edge[name]), 25200., delta=TOL*25200)

    def test_large(self):
        self.refused(model(Case(*LARGE), None), 2, "256")
        for name, case in witnesses(LARGE):
            with self.subTest(case=name):
                self.solve(case)
        self.solve(Case(*LARGE, flipped=True))

    def test_explicit_limits(self):
        for limit in ("1", "4096", "4194304KiB"):
            with self.subTest(limit=limit):
                self.solve(Case(), SPARSE+" "+limit)

    def test_refusals(self):
        for name, _, source, code, pattern in refusals():
            with self.subTest(case=name):
                self.refused(source, code, pattern)
        source = model(Case()).replace("fix 0 y\n", "")
        self.refused(source, 1, "singular|spd|positive definite|pivot|mechanism")

    def test_bad_options(self):
        for suffix in (" 0", " 0KiB", " 4097", " 4194305KiB", " 99999999", " foo",
                       "\n"+SPARSE, "\nsolver experimental_line_search"):
            with self.subTest(suffix=suffix):
                self.refused(model(Case(), SPARSE+suffix), 2, r"\S")

    def test_spatial_validation(self):
        good = model(Case(*LARGE))
        for xy, pattern in (("0 0", "duplicate node|coincident"),
                            ("0.01 0.003", "nonconforming|inside|hanging")):
            with self.subTest(xy=xy):
                source = good.replace("nodes 330", "nodes 331").replace(
                    "element 0 ", f"node 330 {xy}\nelement 0 ", 1)
                self.refused(source, 2, pattern)


if __name__ == "__main__":
    unittest.main()
