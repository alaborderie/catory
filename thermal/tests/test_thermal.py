"""Tests of the built binary, standard library only.

Expected values are closed-form solutions. On uniform right-triangle grids and
Kuhn tetrahedra, linear elements with a constant source reduce to the 5- and
7-point Laplacian, so quadratic solutions are exact at the nodes.
"""

import itertools
import math
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINARY = Path(os.environ.get("THERMAL_BINARY", ROOT / "build" / "thermal"))


def run(text, *args):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.txt"
        path.write_text(text)
        return subprocess.run([str(BINARY), *args, str(path)], capture_output=True, text=True, timeout=120)


def model_text(nodes, elements, temperatures, k=3.0, t=0.2, sources=None, fluxes=(), element_k=None,
               convections=()):
    """Indices from 0 here, from 1 in the file."""
    dim = len(nodes[0])
    lines = [f"dimension {dim}", f"conductivity {k!r}"]
    if dim == 2:
        lines.append(f"thickness {t!r}")
    lines += [f"node {i + 1} " + " ".join(repr(v) for v in p) for i, p in enumerate(nodes)]
    lines += [f"element {i + 1} " + " ".join(str(n + 1) for n in e) for i, e in enumerate(elements)]
    lines += [f"conductivity_element {e + 1} {value!r}" for e, value in (element_k or {}).items()]
    lines += [f"temperature {n + 1} {v!r}" for n, v in temperatures.items()]
    lines += [f"source {e + 1} {q!r}" for e, q in (sources or {}).items()]
    lines += [f"flux {' '.join(str(n + 1) for n in face)} {q!r}" for face, q in fluxes]
    lines += [f"convection {' '.join(str(n + 1) for n in face)} {h!r} {ambient!r}"
              for face, h, ambient in convections]
    return "\n".join(lines) + "\n"


def parse(output, dim):
    T, reaction, flux, info = [], [], [], {}
    for line in output.splitlines():
        f = line.split()
        if f[0] == "node":
            assert int(f[1]) == len(T) + 1
            T.append(float(f[2 + dim]))
            reaction.append(float(f[3 + dim]))
        elif f[0] == "element":
            assert int(f[1]) == len(flux) + 1
            flux.append([float(v) for v in f[2:]])
        elif f[1] == "convection":
            assert len(f) == 8 and f[2::2] == ["heat_W", "neumann_flux_W", "facets"]
            info.update(convection_heat_W=float(f[3]), neumann_flux_W=float(f[5]),
                        convection_facets=int(f[7]))
        elif f[1] == "energy":
            assert f[2::2] == ["source_W", "boundary_flux_W", "reaction_W", "imbalance_W"]
            info.update({f[i]: float(f[i + 1]) for i in range(2, len(f), 2)})
        elif f[1] == "catory":
            info["parts"] = int(f[-1])
        elif f[1] == "solver":
            info["solver"] = f[2]
    return T, reaction, flux, info


def grid(counts, size, distort=0.0):
    """Two triangles per rectangle, or six tetrahedra around the diagonal of each
    box. Interior nodes are moved by `distort` cell sizes."""
    dim = len(counts)
    nodes, index = [], {}
    for reversed_cell in itertools.product(*(range(n + 1) for n in reversed(counts))):
        cell = reversed_cell[::-1]
        point = [size[a] * cell[a] / counts[a] for a in range(dim)]
        if all(0 < cell[a] < counts[a] for a in range(dim)):
            for a in range(dim):
                phase = sum((3 + 2 * b) * cell[b] for b in range(dim)) + 2 * a + 1
                point[a] += distort * size[a] / counts[a] * math.sin(phase)
        index[cell] = len(nodes)
        nodes.append(tuple(point))
    elements = []
    for reversed_cell in itertools.product(*(range(n) for n in reversed(counts))):
        for order in itertools.permutations(range(dim)):
            at = list(reversed_cell[::-1])
            element = [index[tuple(at)]]
            for axis in order:
                at[axis] += 1
                element.append(index[tuple(at)])
            elements.append(tuple(element))
    return nodes, elements


def on_boundary(p, size):
    return any(abs(p[a]) < 1e-12 or abs(p[a] - size[a]) < 1e-12 for a in range(len(p)))


def measure(nodes, element):
    p = [nodes[i] for i in element]
    e = [[b - a for a, b in zip(p[0], q)] for q in p[1:]]
    if len(e) == 2:
        return abs(e[0][0] * e[1][1] - e[0][1] * e[1][0]) / 2
    a, b, c = e
    return abs(
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    ) / 6


def face_area(nodes, face):
    p = [nodes[i] for i in face]
    if len(face) == 2:
        return math.dist(p[0], p[1])
    a = [y - x for x, y in zip(p[0], p[1])]
    b = [y - x for x, y in zip(p[0], p[2])]
    c = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    return math.hypot(*c) / 2


def boundary_facets(elements):
    count = {}
    for e in elements:
        for face in itertools.combinations(e, len(e) - 1):
            key = frozenset(face)
            count[key] = count.get(key, 0) + 1
    return [tuple(sorted(key)) for key, n in count.items() if n == 1]


class Base(unittest.TestCase):
    def solve(self, dim, text, args=()):
        result = run(text, *args)
        self.assertEqual(result.returncode, 0, result.stderr)
        return parse(result.stdout, dim)

    def close(self, got, want, tol):
        self.assertEqual(len(got), len(want))
        for i, (g, w) in enumerate(zip(got, want)):
            self.assertAlmostEqual(g, w, delta=tol, msg=f"index {i}")

    def balanced(self, info, reaction, fixed, scale):
        self.assertAlmostEqual(info["reaction_W"], sum(reaction[i] for i in fixed), delta=1e-7 * scale)
        total = info["source_W"] + info["boundary_flux_W"] + info["reaction_W"]
        self.assertAlmostEqual(total, 0.0, delta=1e-7 * scale)
        self.assertAlmostEqual(info["imbalance_W"], 0.0, delta=1e-7 * scale)


class Robin(Base):
    def cases(self):
        for dim, args in itertools.product((2, 3), ((), ("--direct",))):
            with self.subTest(dim=dim, args=args):
                yield dim, args

    def side(self, nodes, elements, axis, value):
        return [f for f in boundary_facets(elements) if all(nodes[i][axis] == value for i in f)]

    def check_heat(self, info, reaction, fixed, heat, count, scale, neumann=0.0):
        self.assertEqual(info["convection_facets"], count)
        self.close([info["convection_heat_W"], info["neumann_flux_W"], info["boundary_flux_W"]],
                   [heat, neumann, heat + neumann], 1e-8 * scale)
        self.assertAlmostEqual(info["boundary_flux_W"], info["convection_heat_W"]
                               + info["neumann_flux_W"], delta=1e-13 * scale)
        if not fixed:
            self.assertEqual(info["reaction_W"], 0.0)
        self.balanced(info, reaction, fixed, scale)

    def wall(self, dim, args, biot, offset=0.0, pure=False, layered=False):
        length, k, t = 2.0, 4.0, 0.25
        nodes, elements = grid((6, 3, 2)[:dim], (length, 1.0, 0.5)[:dim],
                               distort=0.0 if layered else 0.18)
        area = t if dim == 2 else 0.5
        h = biot * k / length
        fixed = {}
        films = [(f, h, offset + 60) for f in self.side(nodes, elements, 0, length)]
        if pure:
            films += [(f, 8.0, offset) for f in self.side(nodes, elements, 0, 0)]
        else:
            fixed = {i: offset for i, p in enumerate(nodes) if p[0] == 0}
        overrides = {e: 1.0 for e, cell in enumerate(elements)
                     if layered and all(nodes[i][0] >= 1 for i in cell)}

        def resistance(x):
            return (1 / 8 if pure else 0) + x / k + (0.75 * max(x - 1, 0) if layered else 0)

        density = 60 / (resistance(length) + 1 / h)
        T, reaction, flux, info = self.solve(dim, model_text(
            nodes, elements, fixed, k=k, t=t, element_k=overrides, convections=films), args)
        self.close([v - offset for v in T], [density * resistance(p[0]) for p in nodes],
                   2e-7 if offset else 1e-7)
        for q in flux:
            self.close(q, [-density] + [0.0] * (dim - 1), 2e-6)
        heat = 0.0 if pure else area * density
        self.check_heat(info, reaction, fixed, heat, len(films), area * density)
        self.assertAlmostEqual(info["reaction_W"], -heat, delta=1e-7 * area * density)

    def test_biot_numbers(self):
        for dim, args in self.cases():
            for biot in (0.01, 1, 100):
                with self.subTest(biot=biot):
                    self.wall(dim, args, biot)

    def test_pure_robin(self):
        for dim, args in self.cases():
            self.wall(dim, args, 1, pure=True)

    def test_bilayer(self):
        for dim, args in self.cases():
            self.wall(dim, args, 1, layered=True)

    def test_large_offset(self):
        for dim, args in self.cases():
            self.wall(dim, args, 1, offset=1e9)

    def test_generated_heat_between_two_films(self):
        # The slab hat functions depend only on x. Testing with them gives
        # the exact quadratic at each section in area mean. Corner nodes
        # individually see unequal source shares on the Kuhn mesh.
        for dim, args in self.cases():
            errors = []
            for n in (3, 6):
                nodes, elements = grid((n,) * dim, (1.0,) * dim)
                films = [(f, 4.0, 10.0) for x in (0, 1)
                         for f in self.side(nodes, elements, 0, x)]
                sources = dict.fromkeys(range(len(elements)), 80.0)
                T, reaction, _, info = self.solve(dim, model_text(
                    nodes, elements, {}, k=2.0, t=1.0, sources=sources, convections=films), args)
                self.assertAlmostEqual(info["source_W"], 80.0, delta=1e-11)
                self.check_heat(info, reaction, {}, -80.0, len(films), 80)
                exact = [20 + 20 * x * (1 - x) for x, *_ in nodes]
                errors.append(max(abs(a - b) for a, b in zip(T, exact)))
                # Each x plane repeats the triangulation at x = 0.
                section = self.side(nodes, elements, 0, 0)
                for j in range(n + 1):
                    mean = sum(face_area(nodes, f) * sum(T[i + j] for i in f) / dim
                               for f in section)
                    self.assertAlmostEqual(mean, exact[j], delta=1e-7)
            self.assertLess(errors[1], errors[0])

    def test_consistent_film_matrix(self):
        # Unit right simplex. Only e1 is free. Its conduction row is
        # (T1 - T0) / dim!, and its film row is c (2 T1 + T0 + ...).
        for dim, args in self.cases():
            nodes = [(0,) * dim] + [tuple(int(i == j) for i in range(dim)) for j in range(dim)]
            face = tuple(range(dim))
            fixed = {i: 12.0 for i in range(dim + 1) if i != 1}
            h = 6.0
            c = h * face_area(nodes, face) / (dim * (dim + 1))
            g = 1 / math.factorial(dim)
            want = (g * 12 - c * (dim - 1) * 12) / (g + 2 * c)
            T, reaction, _, info = self.solve(dim, model_text(
                nodes, [tuple(range(dim + 1))], fixed, k=1, t=1,
                convections=[(face, h, 0)]), args)
            self.assertAlmostEqual(T[1], want, delta=1e-12)
            heat = -h * face_area(nodes, face) * (want + (dim - 1) * 12) / dim
            self.check_heat(info, reaction, fixed, heat, 1, abs(heat))

    def test_harmonic_refinement(self):
        for dim, args in self.cases():
            waves = (1.0,) if dim == 2 else (0.8, 0.7)
            nu = math.hypot(*waves)

            def exact(p):
                return math.prod(math.cos(w * x) for w, x in zip(waves, p)) * math.cosh(nu * p[-1])

            errors, flow_errors = [], []
            for n in ((8, 16) if dim == 2 else (4, 8)):
                nodes, elements = grid((n,) * dim, (1.0,) * dim)
                fixed = {i: exact(p) for i, p in enumerate(nodes) if p[-1] == 1}
                films = [(f, w * math.tan(w), 0.0) for axis, w in enumerate(waves)
                         for f in self.side(nodes, elements, axis, 1)]
                T, reaction, flux, info = self.solve(dim, model_text(
                    nodes, elements, fixed, k=1, t=1, convections=films), args)
                heat = -sum(h * face_area(nodes, f) * sum(T[i] for i in f) / dim
                            for f, h, _ in films)
                self.check_heat(info, reaction, fixed, heat, len(films), 1)
                # Symmetric degree-two simplex quadrature for both L2 norms.
                a = 1 / math.sqrt(dim + 2)
                temp_error = flow_error = 0.0
                for cell, q in zip(elements, flux):
                    weight = measure(nodes, cell) / (dim + 1)
                    center = [sum(nodes[i][j] for i in cell) / (dim + 1) for j in range(dim)]
                    mean = sum(T[i] for i in cell) / (dim + 1)
                    for i in cell:
                        p = [(1 - a) * x + a * y for x, y in zip(center, nodes[i])]
                        value = exact(p)
                        temp_error += weight * ((1 - a) * mean + a * T[i] - value)**2
                        target = [value * w * math.tan(w * x) for w, x in zip(waves, p)]
                        target.append(-value * nu * math.tanh(nu * p[-1]))
                        flow_error += weight * math.dist(q, target)**2
                errors.append(math.sqrt(temp_error))
                flow_errors.append(math.sqrt(flow_error))
            self.assertGreater(math.log2(errors[0] / errors[1]), 1.7 if dim == 2 else 1.5, errors)
            if dim == 2:
                self.assertGreater(math.log2(flow_errors[0] / flow_errors[1]), 0.85, flow_errors)

    def test_additive_films_and_flux_in_any_order(self):
        for dim, args in self.cases():
            nodes, elements = grid((1,) * dim, (1.0,) * dim)
            fixed = {i: 0.0 for i, p in enumerate(nodes) if p[0] == 0}
            faces = self.side(nodes, elements, 0, 1)
            base = model_text(nodes, elements, fixed, k=2, t=1)
            outputs = set()
            for order in itertools.permutations(faces[0]):
                loads = []
                for f in faces:
                    ids = " ".join(str(i + 1) for i in f)
                    other = " ".join(str(i + 1) for i in (order if f == faces[0] else f[::-1]))
                    loads.append([f"convection {ids} 2 10", f"convection {other} 4 5", f"flux {ids} 8"])
                for perm in itertools.permutations(range(3)):
                    text = base + "".join(lines[j] + "\n" for j in perm for lines in loads)
                    result = run(text, *args)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    outputs.add(result.stdout)
            self.assertEqual(len(outputs), 1)
            output = outputs.pop()
            self.assertRegex(output, r"# energy [^\n]+\n# convection heat_W ")
            T, reaction, _, info = parse(output, dim)
            # 2 T = 2 (10 - T) + 4 (5 - T) + 8 at x = 1.
            self.close(T, [6 * p[0] for p in nodes], 1e-10)
            self.check_heat(info, reaction, fixed, 4, len(faces), 12, neumann=8)

    def test_film_on_prescribed_nodes(self):
        for dim, args in self.cases():
            nodes, elements = grid((1,) * dim, (1.0,) * dim)
            fixed = dict.fromkeys(range(len(nodes)), 10.0)
            films = [(f, 6, 12) for f in self.side(nodes, elements, 0, 1)]
            T, reaction, _, info = self.solve(dim, model_text(
                nodes, elements, fixed, t=1, convections=films), args)
            self.assertEqual(T, list(fixed.values()))
            self.check_heat(info, reaction, fixed, 12, len(films), 12)
            self.assertEqual(info["convection_heat_W"], 12)
            self.assertEqual(info["reaction_W"], -12)
            self.assertEqual(info["imbalance_W"], 0)

    def test_prescribed_node_reaction_distribution(self):
        # Zero net convective flux with non-uniform prescribed temperatures on the
        # Robin facet: exact consistent nodal reaction shifts are [-6, 6, 0] W (2D)
        # and [-4, 1, 3, 0] W (3D), distinguishing consistent assembly from lumped,
        # isothermal, or permuted distributions that share the same zero sum.
        for dim, args in self.cases():
            delta = (-6.0, 6.0) if dim == 2 else (-8.0, 2.0, 6.0)
            expected = (-6.0, 6.0, 0.0) if dim == 2 else (-4.0, 1.0, 3.0, 0.0)
            nodes = [(0.0,) * dim] + [tuple(float(i == j) for i in range(dim)) for j in range(dim)]
            fixed = dict(enumerate([20.0 + t for t in delta] + [20.0]))
            base = model_text(nodes, [tuple(range(dim + 1))], fixed, k=1.0, t=0.5)
            _, before, _, _ = self.solve(dim, base, args)
            for perm in itertools.permutations(range(1, dim + 1)):
                with self.subTest(face=perm):
                    film = "convection " + " ".join(map(str, perm)) + " 12 20\n"
                    _, after, _, info = self.solve(dim, base + film, args)
                    self.assertAlmostEqual(info["convection_heat_W"], 0.0, delta=1e-10)
                    self.assertAlmostEqual(info["imbalance_W"], 0.0, delta=1e-10)
                    for a, b, want in zip(after, before, expected):
                        self.assertAlmostEqual(a - b, want, delta=1e-10)

    def test_separate_references(self):
        for dim, args in self.cases():
            nodes, elements = grid((1,) * dim, (1.0,) * dim)
            size = len(nodes)
            face = self.side(nodes, elements, 0, 0)[0]
            nodes += [(x + 2, *rest) for x, *rest in nodes]
            elements += [tuple(i + size for i in cell) for cell in elements]
            films = [(tuple(i + size for i in face), 2, 15)]
            T, _, _, info = self.solve(dim, model_text(nodes, elements, {0: 5}, convections=films), args)
            self.assertEqual(info["parts"], 2)
            self.close(T, [5] * size + [15] * size, 1e-10)
            self.rejected(model_text(nodes, elements, {}, convections=films), args,
                          r"no temperature reference: the connected part containing node 1 .*"
                          r"has no prescribed temperature or convection")

    def test_no_film_record_without_convection(self):
        for dim, args in self.cases():
            nodes, elements = grid((1,) * dim, (1.0,) * dim)
            result = run(model_text(nodes, elements, {0: 5}), *args)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("# convection", result.stdout)

    def rejected(self, text, args, pattern):
        result = run(text, *args)
        self.assertEqual((result.returncode, result.stdout), (2, ""), result.stderr)
        self.assertRegex(result.stderr, pattern)

    def test_invalid_films(self):
        for dim, args in self.cases():
            nodes, elements = grid((1,) * dim, (100.0,) * dim)
            base = model_text(nodes, elements, {0: 0}, k=1, t=1)
            ids = "1 2" if dim == 2 else "1 2 4"
            prefix = f"convection {ids}"
            self.rejected(prefix + " 1 0\n" + base, args,
                          "'dimension' must come before nodes, elements, fluxes and convections")
            fields = "n1 n2" if dim == 2 else "n1 n2 n3"
            for tail in (" 1", " 1 0 0"):
                self.rejected(base + prefix + tail + "\n", args,
                              f"expected: convection {fields} h_W_per_m2K T_ambient")
            for value, message in (("nan", "not finite"), ("inf", "not finite"),
                                   ("bad", "is not a number"), ("1e-310", "normal f64 range")):
                for pair in (f"{value} 0", f"1 {value}"):
                    with self.subTest(pair=pair):
                        self.rejected(base + f"{prefix} {pair}\n", args, message)
            invalid = r"these nodes are not an edge \(2D\) or face \(3D\) of any element"
            for face, pattern in (
                ("1 99" if dim == 2 else "1 2 99", "node does not exist"),
                ("1 1" if dim == 2 else "1 2 2", invalid),
                ("2 3" if dim == 2 else "1 2 3", invalid),
                ("1 4" if dim == 2 else "1 2 8",
                 "convection on an interior edge or face; only the boundary is allowed"),
            ):
                with self.subTest(face=face):
                    self.rejected(base + f"convection {face} 1 0\n", args, pattern)
            for h in (0, -1):
                self.rejected(base + f"{prefix} {h} 0\n", args,
                              "convection coefficient must be greater than zero")
            self.rejected(base + f"{prefix} 1e308 0\n", args, "outside the f64 range")

    def test_convection_range_in_assembly(self):
        # Each single film passes load validation (h * A = 5e307), while the
        # summed film coefficient h1 + h2 = 2e308 overflows f64 in assembly.
        for dim, args in self.cases():
            nodes = ([(0, 0), (0.5, 0), (0, 1)] if dim == 2 else
                     [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)])
            face = "1 2" if dim == 2 else "1 2 3"
            text = model_text(nodes, [tuple(range(dim + 1))], {0: 0}, k=1, t=1)
            text += f"convection {face} 1e308 0\nconvection {face} 1e308 0\n"
            self.rejected(text, args, "outside the f64 range")

    def test_resolved_exact_offdiag_cancellation_with_tiny_source(self):
        # k_cond[na, nb] + K_R[na, nb] == 0 between two free nodes splits them
        # into separate components; resolved() must still close cleanly.
        for dim, args in self.cases():
            nodes = ([(0, 0), (1, 0), (0, 1)] if dim == 2 else
                     [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)])
            fixed = {dim: 0.0}
            # Edge (0,1) in 2D: k_cond[0,1] = -0.5, off = h*L/6 = -k_cond -> h = 3.
            # Face (0,1,2) in 3D: k_cond[0,1] = -1/6, A = 0.5, off = h*A/12 = h/24 -> h = 4.
            face = tuple(range(dim))
            h = 3.0 if dim == 2 else 4.0
            flux_face = (0, 2) if dim == 2 else (0, 1, 3)
            text = model_text(nodes, [tuple(range(dim + 1))], fixed, k=1.0, t=1.0,
                              sources={0: 1e-12}, fluxes=[(flux_face, 1000.0)],
                              convections=[(face, h, 100.0)])
            T, reaction, _, info = self.solve(dim, text, args)
            self.balanced(info, reaction, fixed, 1000.0)
            if dim == 2:
                self.assertAlmostEqual(T[0], 325.0, delta=1e-9)
                self.assertAlmostEqual(T[1], 100.0, delta=1e-9)
            else:
                self.assertGreater(T[0], 100.0)

    def test_resolved_rejects_source_hidden_by_strong_film_to_support(self):
        # Strong film touches a prescribed node with ambient == reference (0):
        # the film-to-support drive must still trigger Unresolved (status 1).
        for dim, args in self.cases():
            nodes = ([(0, 0), (1, 0), (0, 1)] if dim == 2 else
                     [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)])
            fixed = {0: 100.0}
            strong = (0, 1) if dim == 2 else (0, 1, 2)
            weak = (1, 2) if dim == 2 else (1, 2, 3)
            text = model_text(nodes, [tuple(range(dim + 1))], fixed, k=1.0, t=1.0,
                              sources={0: 6.0},
                              convections=[(strong, 1e15, 0.0), (weak, 1.0, -100.0)])
            result = run(text, *args)
            self.assertEqual((result.returncode, result.stdout), (1, ""), result.stderr)
            self.assertIn("not resolved in f64", result.stderr)


class Analytic(Base):
    def linear(self, counts, offset):
        size = (2.0, 1.0, 0.5)[: len(counts)]
        slope = (7.0, -3.0, 11.0)[: len(counts)]
        k = 3.0
        nodes, elements = grid(counts, size, distort=0.2)
        exact = [offset + sum(s * x for s, x in zip(slope, p)) for p in nodes]
        fixed = {i: exact[i] for i, p in enumerate(nodes) if on_boundary(p, size)}
        self.assertLess(len(fixed), len(nodes))
        T, reaction, flux, info = self.solve(len(counts), model_text(nodes, elements, fixed, k=k))
        self.close(T, exact, 1e-8 + 1e-14 * abs(offset))
        for q in flux:
            self.close(q, [-k * s for s in slope], 1e-6 + 1e-13 * abs(offset))
        self.balanced(info, reaction, fixed, 100.0)

    def test_linear_patch_2d(self):
        self.linear((6, 5), 20.0)

    def test_linear_patch_3d(self):
        self.linear((4, 3, 3), 20.0)

    def test_large_common_offset_keeps_the_flux(self):
        self.linear((6, 5), 1e9)

    def flux_bar(self, counts):
        """T fixed at x = 0, q entering at x = L: T = T0 + q x / k."""
        dim = len(counts)
        size = (2.0, 1.0, 0.5)[:dim]
        k, q, t = 4.0, 500.0, 0.2
        nodes, elements = grid(counts, size, distort=0.2)
        fixed = {i: 10.0 for i, p in enumerate(nodes) if p[0] == 0}
        faces = [f for f in boundary_facets(elements) if all(abs(nodes[i][0] - size[0]) < 1e-12 for i in f)]
        area = size[1] * (t if dim == 2 else size[2])
        T, reaction, flux, info = self.solve(dim, model_text(
            nodes, elements, fixed, k=k, t=t, fluxes=[(f, q) for f in faces]))
        self.close(T, [10.0 + q * p[0] / k for p in nodes], 1e-7)
        for value in flux:
            self.close(value, [-q] + [0.0] * (dim - 1), 1e-6)
        self.assertAlmostEqual(info["boundary_flux_W"], q * area, delta=1e-9)
        self.assertAlmostEqual(info["reaction_W"], -q * area, delta=1e-6)
        self.balanced(info, reaction, fixed, q * area)

    def test_boundary_flux_2d(self):
        self.flux_bar((5, 4))

    def test_boundary_flux_3d(self):
        self.flux_bar((3, 3, 2))

    def quadratic(self, counts):
        """T = T0 - Q |x|^2 / (2 d k), prescribed on the whole boundary."""
        dim = len(counts)
        size = tuple(0.25 * n for n in counts)
        k, q, t = 2.0, 800.0, 0.2
        nodes, elements = grid(counts, size)
        exact = [100.0 - q * sum(x * x for x in p) / (2 * dim * k) for p in nodes]
        fixed = {i: exact[i] for i, p in enumerate(nodes) if on_boundary(p, size)}
        T, reaction, _, info = self.solve(dim, model_text(
            nodes, elements, fixed, k=k, t=t, sources={e: q for e in range(len(elements))}))
        self.close(T, exact, 1e-7)
        volume = math.prod(size) * (t if dim == 2 else 1.0)
        self.assertAlmostEqual(info["source_W"], q * volume, delta=1e-9)
        self.balanced(info, reaction, fixed, q * volume)

    def test_quadratic_with_source_2d(self):
        self.quadratic((8, 6))

    def test_quadratic_with_source_3d(self):
        self.quadratic((5, 4, 3))

    def convergence(self, dim, divisions, floor):
        """T = prod sin(pi x_a) with the matching source, on distorted meshes.
        The source is sampled at element centroids."""
        errors = []
        for n in divisions:
            nodes, elements = grid((n,) * dim, (1.0,) * dim, distort=0.15)
            exact = [math.prod(math.sin(math.pi * x) for x in p) for p in nodes]
            fixed = {i: 0.0 for i, p in enumerate(nodes) if on_boundary(p, (1.0,) * dim)}
            sources = {}
            for e, element in enumerate(elements):
                c = [sum(nodes[i][a] for i in element) / (dim + 1) for a in range(dim)]
                sources[e] = dim * math.pi**2 * math.prod(math.sin(math.pi * x) for x in c)
            T = self.solve(dim, model_text(nodes, elements, fixed, k=1.0, sources=sources))[0]
            errors.append(math.sqrt(sum((a - b) ** 2 for a, b in zip(T, exact)) / len(nodes)))
        order = math.log(errors[0] / errors[1]) / math.log(divisions[1] / divisions[0])
        self.assertGreater(order, floor, errors)

    def test_refinement_converges_2d(self):
        self.convergence(2, (8, 24), 1.7)

    def test_refinement_converges_3d(self):
        self.convergence(3, (5, 10), 1.5)

    def test_heat_balance_with_mixed_loads(self):
        """Distorted mesh, sources on some elements, fluxes in and out."""
        for counts in ((5, 4), (3, 3, 3)):
            dim = len(counts)
            size = (1.0,) * dim
            nodes, elements = grid(counts, size, distort=0.2)
            sources = {e: 1000.0 + 10 * e for e in range(0, len(elements), 3)}
            faces = [f for f in boundary_facets(elements) if not all(nodes[i][0] == 0 for i in f)]
            fluxes = [(f, 50.0 * math.cos(j)) for j, f in enumerate(faces)]
            fixed = {i: 5.0 * p[1] for i, p in enumerate(nodes) if p[0] == 0}
            t = 0.3
            thickness = t if dim == 2 else 1.0
            _, reaction, _, info = self.solve(dim, model_text(
                nodes, elements, fixed, t=t, sources=sources, fluxes=fluxes))
            want = sum(q * measure(nodes, elements[e]) * thickness for e, q in sources.items())
            self.assertAlmostEqual(info["source_W"], want, delta=1e-9 * want)
            want = sum(q * face_area(nodes, f) * thickness for f, q in fluxes)
            self.assertAlmostEqual(info["boundary_flux_W"], want, delta=1e-9 * 100)
            self.balanced(info, reaction, fixed, info["source_W"])

    def test_separate_parts_each_use_their_reference(self):
        nodes = [(0, 0), (1, 0), (0, 1), (5, 0), (6, 0), (5, 1)]
        T, _, _, info = self.solve(2, model_text(nodes, [(0, 1, 2), (3, 4, 5)], {0: 1e12, 3: -4.0}))
        self.assertEqual(info["parts"], 2)
        self.close(T, [1e12] * 3 + [-4.0] * 3, 0.0)

    def test_extreme_scales(self):
        for scale, k in ((1e-150, 1e100), (1e150, 1e-100)):
            nodes, elements = grid((3, 3, 3), (scale,) * 3)
            fixed = {i: p[0] / scale for i, p in enumerate(nodes) if p[0] in (0, scale)}
            T, _, flux, _ = self.solve(3, model_text(nodes, elements, fixed, k=k))
            self.close(T, [p[0] / scale for p in nodes], 1e-7)
            for q in flux:
                self.assertAlmostEqual(q[0] / (-k / scale), 1.0, delta=1e-7)

    def test_examples(self):
        plate = self.solve(2, (ROOT / "examples" / "plate.txt").read_text())
        self.close(plate[0], [100, 104, 108, 100, 104, 108], 1e-8)
        for q in plate[2]:
            self.close(q, [-2000, 0], 1e-6)
        _, _, _, info = self.solve(3, (ROOT / "examples" / "bar.txt").read_text())
        self.assertAlmostEqual(info["source_W"], 1000.0, delta=1e-9)
        self.assertAlmostEqual(info["reaction_W"], -1000.0, delta=1e-6)


class MultiMaterial(Base):
    def series_bar(self, dim, args):
        counts = (4, 2) if dim == 2 else (4, 2, 2)
        size = (2.0, 1.0) if dim == 2 else (2.0, 1.0, 1.0)
        nodes, elements = grid(counts, size)
        k1, k2, q, t, t0 = 2.0, 7.0, 30.0, 0.3, 280.0
        fixed = {i: t0 for i, p in enumerate(nodes) if p[0] == 0.0}
        faces = [f for f in boundary_facets(elements)
                 if all(abs(nodes[i][0] - size[0]) < 1e-12 for i in f)]
        k_element = {}
        for e, element in enumerate(elements):
            center = sum(nodes[i][0] for i in element) / len(element)
            k_element[e] = k1 if center < 1.0 else k2
        text = model_text(nodes, elements, fixed, k=1.0, t=t,
                          fluxes=[(f, q) for f in faces], element_k=k_element)
        T, reaction, flux, info = self.solve(dim, text, args)
        self.assertEqual(info["solver"], "ldlt" if args else "cg")

        def exact(x):
            if x <= 1.0:
                return t0 + q * x / k1
            return t0 + q * (1.0 / k1 + (x - 1.0) / k2)

        interface = t0 + q / k1
        self.close(T, [exact(p[0]) for p in nodes], 1e-9 + 1e-12 * t0)
        self.close([T[i] for i, p in enumerate(nodes) if abs(p[0] - 1.0) < 1e-12],
                   [interface] * sum(abs(p[0] - 1.0) < 1e-12 for p in nodes), 1e-9)
        for values in flux:
            self.close(values, [-q] + [0.0] * (dim - 1), 1e-8)
        area = size[1] * (t if dim == 2 else size[2])
        self.assertAlmostEqual(info["boundary_flux_W"], q * area, delta=1e-9 * q * area)
        self.assertEqual(info["source_W"], 0.0)
        self.assertAlmostEqual(info["reaction_W"], -q * area, delta=1e-7 * q * area)
        self.balanced(info, reaction, fixed, q * area)

    def test_series_layers_t3_pcg_and_ldlt(self):
        for args in ((), ("--direct",)):
            with self.subTest(args=args):
                self.series_bar(2, args)

    def test_series_layers_t4_pcg_and_ldlt(self):
        for args in ((), ("--direct",)):
            with self.subTest(args=args):
                self.series_bar(3, args)

    def test_unresolved_temperature_drop_is_rejected(self):
        for dim in (2, 3):
            nodes, elements = grid((2,) + (1,) * (dim - 1), (2.,) + (1.,) * (dim - 1))
            fixed = {i: p[0] / 2 for i, p in enumerate(nodes) if p[0] != 1}
            local = {i: 1e20 for i, cell in enumerate(elements)
                     if min(nodes[j][0] for j in cell) == 1}
            text = model_text(nodes, elements, fixed, k=1, t=1, element_k=local)
            for args in ((), ("--direct",)):
                with self.subTest(dim=dim, args=args):
                    result = run(text, *args)
                    self.assertEqual((result.returncode, result.stdout), (1, ""), result.stderr)
                    self.assertIn("balance", result.stderr)

    def test_element_conductivity_order_and_uniform_override(self):
        extra = "conductivity_element 2 4\n"
        uniform = "conductivity 1\nconductivity_element 1 1\nconductivity_element 2 1\n"
        driven = TRIANGLE + "temperature 4 1\n"
        base = run(driven)
        same = run(driven.replace("conductivity 1\n", uniform))
        self.assertEqual(base.returncode, 0, base.stderr)
        self.assertEqual(same.returncode, 0, same.stderr)
        self.assertEqual(base.stdout, same.stdout)
        outputs = []
        for text in (extra + driven, driven + extra,
                     driven.replace("conductivity 1\n", extra + "conductivity 1\n")):
            result = run(text)
            self.assertEqual(result.returncode, 0, result.stderr)
            outputs.append(result.stdout)
        self.assertEqual(len(set(outputs)), 1)
        self.assertNotEqual(base.stdout, outputs[0])

    def test_all_overridden_elements_ignore_the_unused_global_scale(self):
        base = TRIANGLE.replace("conductivity 1\n", "conductivity 2\n")
        huge = TRIANGLE.replace(
            "conductivity 1\n",
            "conductivity 1e300\nconductivity_element 1 2\nconductivity_element 2 2\n")
        tiny = TRIANGLE.replace(
            "conductivity 1\n",
            "conductivity 1e-300\nconductivity_element 1 2\nconductivity_element 2 2\n")
        expected = run(base)
        self.assertEqual(expected.returncode, 0, expected.stderr)
        for text in (huge, tiny):
            result = run(text)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, expected.stdout)


TRIANGLE = """dimension 2
conductivity 1
thickness 1
node 1 0 0
node 2 1 0
node 3 0 1
node 4 1 1
element 1 1 2 3
element 2 2 4 3
temperature 1 0
"""


class Rejected(Base):
    def refused(self, text, message, status=2):
        result = run(text)
        self.assertEqual((result.returncode, result.stdout), (status, ""), result.stderr)
        self.assertIn(message, result.stderr)

    def test_base_model_is_valid(self):
        self.solve(2, TRIANGLE)

    def test_statements(self):
        cases = [
            ("conductivity 1\n", "conductivity 0\n", "greater than zero"),
            ("conductivity 1\n", "conductivity -2\n", "greater than zero"),
            ("conductivity 1\n", "conductivity nan\n", "not finite"),
            ("conductivity 1\n", "", "missing 'conductivity'"),
            ("conductivity 1\n", "conductivity 1\nconductivity 1\n", "given twice"),
            ("conductivity 1\n", "conductivity 1\nconductivity_element 1\n",
             "expected: conductivity_element element k_W_per_mK"),
            ("conductivity 1\n", "conductivity 1\nconductivity_element 1 2 3\n",
             "expected: conductivity_element element k_W_per_mK"),
            ("conductivity 1\n", "conductivity 1\nconductivity_element 1 0\n", "greater than zero"),
            ("conductivity 1\n", "conductivity 1\nconductivity_element 1 -2\n", "greater than zero"),
            ("conductivity 1\n", "conductivity 1\nconductivity_element 1 nan\n", "not finite"),
            ("conductivity 1\n", "conductivity 1\nconductivity_element 1 2\nconductivity_element 1 3\n",
             "given twice"),
            ("conductivity 1\n", "conductivity 1\nconductivity_element 3 2\n", "element does not exist"),
            ("conductivity 1\n", "conductivity 1\nconductivity_element 0 2\n", "identifiers start at 1"),
            ("conductivity 1\n", "conductivity 1\nconductivity_element x 2\n", "positive integer"),
            ("conductivity 1\n", "conductivity_element 1 2\n", "missing 'conductivity'"),
            ("thickness 1\n", "", "missing 'thickness'"),
            ("thickness 1\n", "thickness 0\n", "greater than zero"),
            ("dimension 2\n", "", "'dimension' must come before"),
            ("dimension 2\n", "dimension 4\n", "dimension must be 2 or 3"),
            ("node 4 1 1\n", "node 5 1 1\n", "expected 4"),
            ("node 4 1 1\n", "node 4 1 1 0\n", "expected: node id x_m y_m"),
            ("node 4 1 1\n", "node 4 1 x\n", "is not a number"),
            ("element 2 2 4 3", "element 2 2 9 3", "node 9 does not exist"),
            ("element 2 2 4 3", "element 2 2 4 4", "element 2 is degenerate"),
            ("temperature 1 0\n", "temperature 9 0\n", "node does not exist"),
            ("temperature 1 0\n", "temperature 1 0\ntemperature 1 1\n", "already given"),
            ("temperature 1 0\n", "", "no temperature reference"),
            ("temperature 1 0\n", "temperature 1 0\nsource 3 1\n", "element does not exist"),
            ("temperature 1 0\n", "temperature 1 0\nsource 1 1e999\n", "not finite"),
            ("temperature 1 0\n", "temperature 1 0\nflux 2 3 1\n", "interior"),
            ("temperature 1 0\n", "temperature 1 0\nflux 1 4 1\n", "not an edge"),
            ("temperature 1 0\n", "temperature 1 0\nflux 1 1 1\n", "not an edge"),
            ("temperature 1 0\n", "temperature 1 0\nflux 1 9 1\n", "node does not exist"),
            ("temperature 1 0\n", "temperature 1 0\nforce 1 x 1\n", "unknown keyword"),
        ]
        for old, new, message in cases:
            with self.subTest(new=new, message=message):
                self.assertIn(old, TRIANGLE)
                self.refused(TRIANGLE.replace(old, new), message)

    def test_thickness_in_3d(self):
        self.refused("dimension 3\nconductivity 1\nthickness 1\n", "only valid in 2D")

    def test_flat_tetrahedron(self):
        nodes = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)]
        self.refused(model_text(nodes, [(0, 1, 2, 3)], {0: 0.0}), "degenerate")

    def test_part_without_reference(self):
        nodes = [(0, 0), (1, 0), (0, 1), (5, 0), (6, 0), (5, 1)]
        text = model_text(nodes, [(0, 1, 2), (3, 4, 5)], {0: 1.0})
        self.refused(text, "part containing node 4 (3 node(s), mesh has 2 part(s))")

    def test_orphan_node(self):
        self.refused(TRIANGLE + "node 5 2 2\ntemperature 5 0\n", "node 5 belongs to no element")

    def test_heat_outside_f64(self):
        self.refused(TRIANGLE.replace("thickness 1", "thickness 1e200") + "source 1 1e200\n", "outside the f64 range")

    def test_unrepresentable_result(self):
        text = TRIANGLE.replace("conductivity 1", "conductivity 1e-300") + "source 1 1e300\n"
        self.refused(text, "f64 range", status=1)

    def test_unrepresentable_local_conductivity_contrast(self):
        text = TRIANGLE.replace(
            "conductivity 1\n", "conductivity 1\nconductivity_element 2 1e308\n")
        self.refused(text, "f64 range")

    def test_unrepresentable_local_conductivity_result(self):
        text = TRIANGLE.replace(
            "conductivity 1\n", "conductivity 1\nconductivity_element 1 1e-300\n")
        self.refused(text + "source 1 1e300\n", "f64", status=1)

    def test_usage(self):
        result = subprocess.run([str(BINARY)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("usage", result.stderr)


def corner(dim, first, sign=1, h=1, shared=None):
    """Right simplex at the origin, legs of length h along sign * axis. Nodes
    are numbered from `first`; `shared` replaces the corner node."""
    lines, ids = [], []
    for i in range(dim + 1):
        if i == 0 and shared:
            ids.append(shared)
            continue
        ids.append(first + len(lines))
        point = " ".join(repr(sign * h if i == a + 1 else 0) for a in range(dim))
        lines.append(f"node {ids[-1]} {point}")
    return lines, ids


def header(dim):
    return [f"dimension {dim}", "conductivity 1"] + (["thickness 1"] if dim == 2 else [])


class Regressions(Base):
    def test_small_temperature_beside_a_huge_one(self):
        """A free node at 1e-200 K scale in a model that also holds 1e100 K."""
        text = "\n".join(header(3) + [
            "node 1 0 0 0", "node 2 1 0 0", "node 3 0 1 0", "node 4 0 0 1", "element 1 1 2 3 4",
            "node 5 -1e-80 0 0", "node 6 -2e-80 0 0", "node 7 -1e-80 -1e-80 0", "node 8 -1e-80 0 -1e-80",
            "element 2 5 6 7 8",
            "temperature 1 0", "temperature 2 1e100", "temperature 3 0", "temperature 4 0",
            "temperature 6 1e-200", "temperature 7 0", "temperature 8 0"]) + "\n"
        T, reaction, flux, info = self.solve(3, text)
        self.assertAlmostEqual(T[4] / (1e-200 / 3), 1.0, delta=1e-12)
        for q, want in zip(flux[1], (2, -1, -1)):
            self.assertAlmostEqual(q / (want * 1e-120 / 3), 1.0, delta=1e-12)
        self.assertAlmostEqual(reaction[1] / (1e100 / 6), 1.0, delta=1e-12)
        self.assertAlmostEqual(reaction[0] / (-1e100 / 6), 1.0, delta=1e-12)
        self.assertLess(abs(info["imbalance_W"]), 1e-292)

    def test_source_behind_a_prescribed_node(self):
        """Two elements share only a prescribed node. The other one holds 1e17 K."""
        for dim in (2, 3):
            with self.subTest(dim=dim):
                lines, ids = corner(dim, 1)
                other, far = corner(dim, dim + 2, sign=-1, shared=1)
                text = "\n".join(header(dim) + lines + other + [
                    "element 1 " + " ".join(map(str, ids)),
                    "element 2 " + " ".join(map(str, far)),
                    "temperature 1 0", "temperature 2 1e17",
                    *[f"temperature {n} 0" for n in ids[2:]],
                    f"source 2 {dim + 1}"]) + "\n"
                T, reaction, flux, info = self.solve(dim, text)
                self.close([T[n - 1] for n in far[1:]], [1.0] * dim, 1e-12)
                self.close(flux[1], [1.0] * dim, 1e-12)
                self.assertEqual(flux[0], [-1e17] + [0.0] * (dim - 1))
                source = (dim + 1) / math.factorial(dim)
                self.assertAlmostEqual(info["source_W"], source, delta=1e-15)
                self.assertAlmostEqual(info["reaction_W"], -source, delta=1e-15)
                self.assertEqual(info["imbalance_W"], 0.0)
                self.assertEqual(reaction[1], -reaction[0])

    def cancelling(self, dim, statements, watts):
        lines, ids = corner(dim, 1)
        outputs = set()
        for order in itertools.permutations(statements):
            text = "\n".join(header(dim) + lines + [
                "element 1 " + " ".join(map(str, ids)), "temperature 1 0", *order]) + "\n"
            result = run(text)
            self.assertEqual(result.returncode, 0, result.stderr)
            outputs.add(result.stdout)
        self.assertEqual(len(outputs), 1)
        return parse(outputs.pop(), dim)

    def test_cancelling_sources_in_any_order(self):
        for dim in (2, 3):
            for big in ("1e20", "1e308"):
                with self.subTest(dim=dim, big=big):
                    watts = 1 / math.factorial(dim)
                    statements = [f"source 1 {big}", f"source 1 {big}", "source 1 1",
                                  f"source 1 -{big}", f"source 1 -{big}"]
                    T, reaction, _, info = self.cancelling(dim, statements, watts)
                    self.assertAlmostEqual(info["source_W"], watts, delta=1e-15)
                    self.assertAlmostEqual(info["reaction_W"], -watts, delta=1e-15)
                    self.assertAlmostEqual(reaction[0], -watts, delta=1e-15)
                    self.assertEqual(info["imbalance_W"], 0.0)
                    self.close(T[1:], [T[1]] * dim, 1e-12)
                    self.assertGreater(T[1], 0.1)

    def test_cancelling_fluxes_in_any_order(self):
        for dim in (2, 3):
            with self.subTest(dim=dim):
                face = " ".join(str(n) for n in range(2, dim + 2))
                area = math.sqrt(2) if dim == 2 else math.sqrt(3) / 2
                statements = [f"flux {face} 1e20", f"flux {face} 1", f"flux {face} -1e20", "source 1 1"]
                _, _, _, info = self.cancelling(dim, statements, area)
                self.assertAlmostEqual(info["boundary_flux_W"], area, delta=1e-15)
                self.assertAlmostEqual(info["source_W"], 1 / math.factorial(dim), delta=1e-15)
                self.assertAlmostEqual(info["reaction_W"], -area - 1 / math.factorial(dim), delta=1e-14)

    def test_nodal_heat_is_the_correctly_rounded_sum(self):
        """Terms spread over the whole exponent range, against math.fsum."""
        values = [3e300, 1.0, 2.0**-53, 2.0**-105, -3e300, 7e-310 * 1e10, -1e17, 1e17]
        lines, ids = corner(2, 1)
        text = "\n".join(header(2) + lines + [
            "element 1 1 2 3", "temperature 1 0", *[f"source 1 {v!r}" for v in values]]) + "\n"
        info = self.solve(2, text)[3]
        # The densities are summed exactly first, into f64 terms that add up to them.
        terms, rest = [], list(values)
        while term := math.fsum(rest):
            terms.append(term)
            rest.append(-term)
        share = [v * 0.5 / 3 for v in terms]
        self.assertEqual(info["source_W"], math.fsum(share * 3))

    def test_temperature_offset_with_small_source(self):
        for dim in (2, 3):
            with self.subTest(dim=dim):
                lines, ids = corner(dim, 1)
                text = "\n".join(header(dim) + lines + [
                    "element 1 " + " ".join(map(str, ids)), "temperature 1 0",
                    "temperature 2 1000", "source 1 1e-14"]) + "\n"
                T, _, _, info = self.solve(dim, text)
                want = 1e-14 / (dim + 1)
                self.assertAlmostEqual(T[2] / want, 1.0, delta=1e-12)


    def orders(self, dim, temperatures, source):
        """One corner element, its nodes listed in every order."""
        lines, ids = corner(dim, 1)
        for order in itertools.permutations(ids):
            text = "\n".join(header(dim) + lines + [
                "element 1 " + " ".join(map(str, order)),
                *[f"temperature {n} {t}" for n, t in temperatures.items()],
                f"source 1 {source!r}"]) + "\n"
            with self.subTest(dim=dim, temperatures=temperatures, order=order):
                yield self.solve(dim, text)

    def test_flux_does_not_depend_on_the_node_order(self):
        """Node 3 (and 4) sit 1 K above node 1, or 1e-14 K above it, beside a much
        hotter node 2."""
        for dim in (2, 3):
            share = (dim + 1) * math.factorial(dim)
            for cold, hot, rise in ((0.0, 1e17, 1.0), (300.0, 1000.0, 1e-14)):
                # The free corners have conductance 1 / dim! and receive Q / share.
                source = rise * share / math.factorial(dim)
                for _, _, flux, _ in self.orders(dim, {1: cold, 2: hot}, source):
                    self.close([flux[0][0] / (cold - hot)], [1.0], 1e-12)
                    self.close([v / -rise for v in flux[0][1:]], [1.0] * (dim - 1), 1e-12)

    def refused(self, text):
        result = run(text)
        self.assertEqual((result.returncode, result.stdout), (1, ""), result.stderr)
        self.assertIn("not resolved in f64", result.stderr)

    def test_heat_lost_in_free_nodal_loads_is_refused(self):
        """Opposed loads on free nodes round the source away, whether the free
        nodes form one system or several meeting at a support."""
        for dim in (2, 3):
            lines, ids = corner(dim, 1)
            faces = ["1 2", "1 3"] if dim == 2 else ["1 2 3", "1 2 4"]
            opposed = [f"flux {faces[0]} 1e20", f"flux {faces[1]} -1e20", "source 1 1"]
            for order in itertools.permutations(ids):
                with self.subTest(dim=dim, order=order):
                    self.refused("\n".join(header(dim) + lines + [
                        "element 1 " + " ".join(map(str, order)), "temperature 1 0", *opposed]) + "\n")
        nodes, elements = grid((1, 1), (1.0, 1.0))
        for name, extra in (
            ("fluxes", dict(sources={0: 1.0, 1: 1.0}, fluxes=[((1, 3), 1e20), ((3, 2), -1e20)])),
            ("sources", dict(sources={0: 1e20, 1: -1e20}, fluxes=[((1, 3), 1.0)])),
        ):
            with self.subTest(coupled=name):
                self.refused(model_text(nodes, elements, {0: 0.0}, **extra))

    def test_source_lost_beside_prescribed_temperatures_is_refused(self):
        nodes, elements = grid((1, 1), (1.0, 1.0))
        self.refused(model_text(nodes, elements, {0: 0.0, 3: 1e20}, sources={0: 1.0}))

    def test_resolved_balances_are_accepted(self):
        nodes, elements = grid((4, 4), (1.0, 1.0), distort=0.2)
        left = {i: 0.0 for i, p in enumerate(nodes) if p[0] == 0}
        right = {i: 1000.0 for i, p in enumerate(nodes) if p[0] == 1}
        every = {e: 1.0 for e in range(len(elements))}
        half = {e: (1e5 if e < 16 else -1e5) for e in every}
        for name, temperatures, sources in (
            ("zero source", left, {0: 0.0}),
            ("pure gradient", {**left, **right}, None),
            ("offset", {i: 1e16 for i in left}, every),
            ("opposed sources", left, half),
            ("small source in a gradient", {**left, **right}, {0: 1e-6}),
        ):
            with self.subTest(name):
                *_, info = self.solve(2, model_text(nodes, elements, temperatures, sources=sources))
                flows = info["source_W"] + info["reaction_W"]
                self.assertAlmostEqual(flows, 0.0, delta=1e-9 * (1 + abs(info["source_W"])))

    def test_opposed_fluxes_cannot_hide_a_source_on_supports(self):
        for dim in (2, 3):
            lines, ids = corner(dim, 1)
            if dim == 2:
                faces = ["1 2", "1 3"]
            else:
                faces = ["1 2 3", "1 2 4"]
            statements = ["source 1 1", f"flux {faces[0]} 1e20", f"flux {faces[1]} -1e20"]
            for order in itertools.permutations(statements):
                with self.subTest(dim=dim, order=order):
                    text = "\n".join(header(dim) + lines + [
                        "element 1 " + " ".join(map(str, ids)),
                        *[f"temperature {n} 0" for n in ids], *order]) + "\n"
                    _, reaction, _, info = self.solve(dim, text)
                    source = 1 / math.factorial(dim)
                    self.assertAlmostEqual(info["source_W"], source, delta=1e-15)
                    self.assertEqual(info["boundary_flux_W"], 0.0)
                    self.assertAlmostEqual(info["reaction_W"], -source, delta=1e-15)
                    self.assertEqual(info["imbalance_W"], 0.0)
                    # Nodal reactions are those of the rounded nodal loads.
                    self.assertGreater(max(map(abs, reaction)), 1e18)
    def test_heat_lost_beside_three_scales_is_refused(self):
        """A source beside opposed fluxes of two further magnitudes: the rounded
        nodal load and its rounding error cannot hold all three."""
        for dim in (2, 3):
            lines, ids = corner(dim, 1)
            faces = ["1 2", "1 3"] if dim == 2 else ["1 2 3", "1 2 4"]
            loads = ["source 1 1"] + [f"flux {face} {sign}{big}" for big in ("1e20", "1e40")
                                      for face, sign in zip(faces, ("", "-"))]
            model = header(dim) + lines
            for order in itertools.permutations(ids):
                with self.subTest(dim=dim, vertices=order):
                    self.refused("\n".join(model + [
                        "element 1 " + " ".join(map(str, order)), "temperature 1 0", *loads]) + "\n")
            for order in itertools.permutations(loads):
                with self.subTest(dim=dim, loads=order):
                    self.refused("\n".join(model + [
                        "element 1 " + " ".join(map(str, ids)), "temperature 1 0", *order]) + "\n")

    def test_heat_dropped_by_nodal_rounding_alone_is_refused(self):
        """No share is tiny beside the largest load, yet 512 W of 3e8 W are lost."""
        lines, _ = corner(2, 1)
        self.refused("\n".join(header(2) + lines + [
            "element 1 1 2 3", "temperature 1 0", "source 1 6e8",
            "flux 1 2 1e20", "flux 1 3 -1e20"]) + "\n")

    def test_opposed_fluxes_on_one_face_cancel_in_any_node_order(self):
        cases = {2: (["node 1 0 0", "node 2 1.2 0.3", "node 3 0.1 1.7"], (1, 2, 3), (1, 2)),
                 3: (["node 1 0 0 0", "node 2 1 1 0", "node 3 -1 4 1", "node 4 0 0 1"],
                     (1, 2, 3, 4), (1, 2, 3))}
        for dim, (nodes, element, face) in cases.items():
            outputs = set()
            for first, second in itertools.product(itertools.permutations(face), repeat=2):
                text = "\n".join(header(dim) + nodes + [
                    "element 1 " + " ".join(map(str, element)),
                    *[f"temperature {n} 0" for n in element], "source 1 1",
                    "flux " + " ".join(map(str, first)) + " 1e20",
                    "flux " + " ".join(map(str, second)) + " -1e20"]) + "\n"
                result = run(text)
                self.assertEqual(result.returncode, 0, result.stderr)
                outputs.add(result.stdout)
            with self.subTest(dim=dim):
                self.assertEqual(len(outputs), 1)
                info = parse(outputs.pop(), dim)[3]
                self.assertEqual(info["boundary_flux_W"], 0.0)
                self.assertEqual(info["imbalance_W"], 0.0)

    def test_cancelling_sources_on_one_element_leave_nothing(self):
        for dim in (2, 3):
            nodes = (["node 1 0 0", "node 2 1.3 0", "node 3 0 1.7"] if dim == 2 else
                     ["node 1 0 0 0", "node 2 1.3 0 0", "node 3 0 1.7 0", "node 4 0 0 1.1"])
            ids = range(1, dim + 2)
            for a, b in itertools.product(range(1, 10), (3, 8)):
                with self.subTest(dim=dim, a=a, b=b):
                    info = self.solve(dim, "\n".join(header(dim) + nodes + [
                        "element 1 " + " ".join(map(str, ids)),
                        *[f"temperature {n} 0" for n in ids], f"source 1 {a}e20",
                        f"source 1 {b}e20", f"source 1 -{a + b}e20"]) + "\n")[3]
                    self.assertEqual(info["source_W"], 0.0)

    def test_ordinary_fluxes_are_accepted(self):
        """Heat in on one side and out on the other, with and without a small net
        source, and densities whose sum is not exact in binary."""
        nodes, elements = grid((4, 4), (1.0, 1.0), distort=0.2)
        held = {i: 0.0 for i, p in enumerate(nodes) if p[1] == 0}

        def side(x):
            return [face for face in boundary_facets(elements)
                    if all(nodes[i][0] == x for i in face)]

        for name, loads, sources in (
            ("net zero", [(1000.0, side(0)), (-1000.0, side(1))], None),
            ("small source", [(1000.0, side(0)), (-1000.0, side(1))], {0: 1.0}),
            ("inexact sum", [(0.1, side(0)), (0.2, side(0)), (-0.3, side(1))], None),
        ):
            with self.subTest(name):
                fluxes = [(face, q) for q, faces in loads for face in faces]
                info = self.solve(2, model_text(nodes, elements, held, sources=sources,
                                                fluxes=fluxes))[3]
                self.assertAlmostEqual(info["source_W"] + info["boundary_flux_W"]
                                       + info["reaction_W"], 0.0, delta=1e-8)


if __name__ == "__main__":
    unittest.main()
