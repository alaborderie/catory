"""Independent rational nodal balance for the source-40 Robin Kuhn wall.

Explains the 0.567492 K maximum corner deviation observed at 3D n=2 against the
sampled continuum parabola T(x) = 15 + 10 x (1 - x): on a Kuhn triangulation,
the sampled continuum profile has zero global sum but a non-zero discrete nodal
power imbalance of (5/12) * (2/n)**dim W on the Robin boundary (5/12 W at n=2
in 2D/3D, 5/48 W at n=4 in 2D, 5/96 W at n=4 in 3D, with gap[0] == -expected).

The solved temperatures (CG and direct LDLt) satisfy this independent weak-form
balance at every node to solver precision while converging to the continuum
parabola under mesh refinement.

Only `TestSolvedRobinBalance` invokes the real `thermal` binary.
"""

from fractions import Fraction as Q
from itertools import permutations, product
from math import factorial
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import catory  # noqa: E402


def residual(dim, n, temperatures, source=40, ambient=(10, 10)):
    """Exact rational nodal residual K_cond T + K_robin (T - T_amb) - F_Q (W).

    Built solely from orthogonal Kuhn edges and consistent Robin facet
    integration on the unit-length grid (spacing 1/n, depth 1/2 in 2D,
    z-extent 1/2 in 3D, conductivity k=2, film h=4 on x=0 and x=1).
    """
    counts = (n, n) if dim == 2 else (n, n, n // 2)
    if dim not in (2, 3) or n not in (2, 4):
        raise ValueError(f"unsupported (dim, n) = ({dim}, {n})")
    h = Q(1, n)
    depth = Q(1, 2) if dim == 2 else Q(1)
    volume = depth * h**dim / factorial(dim)
    area = depth * h**(dim - 1) / factorial(dim - 1)
    expected_nodes = (n + 1) ** 2 * (counts[-1] + 1 if dim == 3 else 1)
    if len(temperatures) != expected_nodes:
        raise ValueError(f"expected {expected_nodes} temperatures, got {len(temperatures)}")
    balance = [Q(0)] * len(temperatures)

    def vertices(base, order):
        idx = sum(v * (n + 1) ** axis for axis, v in enumerate(base))
        yield idx
        for axis in order:
            idx += (n + 1) ** axis
            yield idx

    for base in product(*(range(v) for v in counts)):
        for order in permutations(range(dim)):
            nodes = list(vertices(base, order))
            for i in nodes:
                balance[i] -= source * volume / (dim + 1)
            # Successive edges in the Kuhn chain are mutually orthogonal; each
            # gives one component of the constant element gradient directly.
            for i, j in zip(nodes, nodes[1:]):
                flux = 2 * volume * (temperatures[i] - temperatures[j]) / h**2
                balance[i] += flux
                balance[j] -= flux

    for side, ta in zip((0, n), ambient):
        for base in product(*(range(v) for v in counts[1:])):
            for order in permutations(range(1, dim)):
                face = list(vertices((side,) + base, order))
                excess = sum(temperatures[j] - ta for j in face)
                for i in face:
                    balance[i] += 4 * area * (excess + temperatures[i] - ta) / (dim * (dim + 1))

    return balance


def _build_wall(dim, n):
    if dim == 2:
        mesh = catory.rectangle(1.0, 1.0, n, n)
        model = catory.ThermalModel(mesh, 2.0, thickness=0.5)
    else:
        mesh = catory.box(1.0, 1.0, 0.5, n, n, n // 2)
        model = catory.ThermalModel(mesh, 2.0)
    model.source(40.0)
    model.convection("xmin", 4.0, 10.0)
    model.convection("xmax", 4.0, 10.0)
    return mesh, model


class TestIndependentBalance(unittest.TestCase):
    def test_patch_and_mutations(self):
        for dim, n in product((2, 3), (2, 4)):
            with self.subTest(dim=dim, n=n):
                count = (n + 1) ** 2 * (n // 2 + 1 if dim == 3 else 1)
                affine = [10 + 2 * Q(i % (n + 1), n) for i in range(count)]
                self.assertEqual(residual(dim, n, affine, 0, (9, 13)), [0] * count)
                # Symmetric perturbation keeps global sum zero but breaks nodal balance.
                perturbed = list(affine)
                perturbed[1] += Q(1, 100)
                perturbed[-2] -= Q(1, 100)
                wrong = residual(dim, n, perturbed, 0, (9, 13))
                self.assertEqual(sum(wrong), 0)
                self.assertGreater(max(map(abs, wrong)), Q(1, 1000))

    def test_continuum_is_not_nodally_exact(self):
        for dim, n in product((2, 3), (2, 4)):
            with self.subTest(dim=dim, n=n):
                count = (n + 1) ** 2 * (n // 2 + 1 if dim == 3 else 1)
                values = [15 + 10 * x * (1 - x) for x in (Q(i % (n + 1), n) for i in range(count))]
                gap = residual(dim, n, values)
                self.assertEqual(sum(gap), 0)
                expected = Q(5, 12) * (Q(2, n) ** dim)
                self.assertEqual(max(map(abs, gap)), expected)
                self.assertEqual(gap[0], -expected)

    def test_zero_sum_permutation_negative_witness(self):
        # Swapping two opposite corners (0,0[,0]) and (1,1[,0.5]), which have
        # equal Robin weights by central symmetry, leaves global heat balance
        # invariant while violating the independent nodal weak-form residual.
        for dim, n in product((2, 3), (2, 4)):
            with self.subTest(dim=dim, n=n):
                count = (n + 1) ** 2 * (n // 2 + 1 if dim == 3 else 1)
                affine = [10 + 2 * Q(i % (n + 1), n) for i in range(count)]
                swapped = list(affine)
                # Swap corner (x=0, y=0) with opposite corner (x=1, y=1[, z=0.5]):
                # their temperatures differ by 2 K, global film sum is unchanged.
                swapped[0], swapped[-1] = swapped[-1], swapped[0]
                wrong = residual(dim, n, swapped, 0, (9, 13))
                self.assertEqual(sum(wrong), 0)
                self.assertGreater(max(map(abs, wrong)), Q(1, 2))


class TestSolvedRobinBalance(unittest.TestCase):
    # Max nodal deviations |T_FE - T_continuum| (K) measured on the Kuhn meshes
    # (identical for CG and direct LDLt):
    # - 2D n=2: 0.312500 K (5/16 K), 2D n=4: 0.114789 K
    # - 3D n=2: 0.567492 K (> 0.5 K, explaining the initial 0.5 K rejection),
    #   3D n=4: 0.213867 K
    def test_solved_temperatures_satisfy_independent_nodal_balance(self):
        for dim in (2, 3):
            max_deviations = {}
            for n in (2, 4):
                mesh, model = _build_wall(dim, n)
                solved = {}
                for direct in (False, True):
                    with self.subTest(dim=dim, n=n, direct=direct):
                        result = model.solve(direct=direct)
                        solved[direct] = result.temperature
                        expected_facets = 2 * n if dim == 2 else 4 * n * (n // 2)
                        self.assertEqual(result.convection.facets, expected_facets)
                        self.assertAlmostEqual(result.energy["source_W"], 20.0, delta=1e-7)
                        self.assertAlmostEqual(result.convection.heat_W, -20.0, delta=1e-7)
                        self.assertEqual(result.energy["reaction_W"], 0.0)
                        self.assertAlmostEqual(result.energy["imbalance_W"], 0.0, delta=1e-7)

                        # Independent rational weak-form balance on every solved node.
                        exact_temps = [Q.from_float(t) for t in result.temperature]
                        nodal = residual(dim, n, exact_temps)
                        max_res = max(abs(float(r)) for r in nodal)
                        self.assertLess(max_res, 1e-8)
                        self.assertAlmostEqual(float(sum(nodal)), 0.0, delta=1e-8)

                        # Negative witness: opposite perturbation on two non-film nodes
                        # preserves global sum while breaking nodal balance.
                        perturbed = list(exact_temps)
                        i_a, i_b = 1, len(perturbed) - 2
                        perturbed[i_a] += Q(1, 20)
                        perturbed[i_b] -= Q(1, 20)
                        bad = residual(dim, n, perturbed)
                        self.assertAlmostEqual(float(sum(bad)), float(sum(nodal)), delta=1e-12)
                        self.assertGreater(max(abs(float(r)) for r in bad), 1e-2)

                        # Negative witness: permuting node 0 (on x=0) with node 1
                        # (on x=1/n) breaks nodal balance.
                        swapped = list(exact_temps)
                        swapped[0], swapped[1] = swapped[1], swapped[0]
                        bad_swap = residual(dim, n, swapped)
                        self.assertGreater(max(abs(float(r)) for r in bad_swap), 1e-1)

                        # Record max deviation from the sampled continuum parabola.
                        dev = max(
                            abs(t - (15.0 + 10.0 * p[0] * (1.0 - p[0])))
                            for p, t in zip(mesh.points, result.temperature)
                        )
                        max_deviations[(n, direct)] = dev

                # CG and direct agree nodally within the solver stopping tolerance.
                gap_solvers = max(abs(a - b) for a, b in zip(solved[False], solved[True]))
                self.assertLess(gap_solvers, 1e-8)

            # Refinement convergence preserved for both CG and direct.
            for direct in (False, True):
                self.assertLess(max_deviations[(4, direct)], max_deviations[(2, direct)])
                self.assertLess(max_deviations[(4, direct)], 0.25)
                if dim == 3:
                    # Confirms the documented > 0.5 K corner deviation at 3D n=2
                    # despite exact discrete nodal balance (< 1e-8 W).
                    self.assertGreater(max_deviations[(2, direct)], 0.5)


if __name__ == "__main__":
    unittest.main()
