"""Black-box tests of the finite_strain 1D hyperelastic bar solver.

The binary under test is `build/finite_strain MODEL_FILE`. References are
closed-form formulas for a single element and an independent scalar common-
force bisection for heterogeneous chains. Python standard library only.
"""

import json
import math
import os
import random
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINARY = Path(
    os.environ.get("FINITE_STRAIN_BINARY", ROOT / "build" / "finite_strain")
)

MACHINE_EPS = 2.220446049250313e-16


def build_input(materials, elements, displacements):
    lines = []
    for name, young in materials:
        lines.append(f"material {name} {young!r}")
    for length, area, material in elements:
        lines.append(f"element {length!r} {area!r} {material}")
    for displacement in displacements:
        lines.append(f"displacement {displacement!r}")
    return "\n".join(lines) + "\n"


def run_raw(args, timeout=120):
    return subprocess.run(
        [str(BINARY), *args], capture_output=True, text=True, timeout=timeout
    )


def run_text(text):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.txt"
        path.write_text(text)
        result = run_raw([str(path)])
        if result.returncode != 0:
            raise AssertionError(
                f"exit {result.returncode}: {result.stderr!r}"
            )
        return parse_output(result.stdout)


def parse_output(output):
    steps = []
    for line in output.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split()
        kind = fields[0]
        if kind == "step":
            assert len(fields) == 10, fields
            record = {
                "step": int(fields[1]),
                "displacement_m": float(fields[2]),
                "iterations": int(fields[3]),
                "residual_N": float(fields[4]),
                "force_N": float(fields[5]),
                "reaction_left_N": float(fields[6]),
                "tangent_stiffness_N_m": float(fields[7]),
                "stored_energy_J": float(fields[8]),
                "trapezoid_work_J": float(fields[9]),
                "nodes": [],
                "elements": [],
            }
            for key in (
                "displacement_m", "residual_N", "force_N",
                "reaction_left_N", "tangent_stiffness_N_m",
                "stored_energy_J", "trapezoid_work_J",
            ):
                assert math.isfinite(record[key]), (key, fields)
            steps.append(record)
        elif kind == "node":
            assert len(fields) == 6, fields
            step = int(fields[1])
            node = {
                "node": int(fields[2]),
                "x_m": float(fields[3]),
                "u_m": float(fields[4]),
                "residual_N": float(fields[5]),
            }
            for key in ("x_m", "u_m", "residual_N"):
                assert math.isfinite(node[key]), (key, fields)
            steps[step - 1]["nodes"].append(node)
        elif kind == "element":
            assert len(fields) == 12, fields
            step = int(fields[1])
            element = {
                "element": int(fields[2]),
                "stretch": float(fields[3]),
                "strain": float(fields[4]),
                "nominal_stress_Pa": float(fields[5]),
                "tangent_Pa": float(fields[6]),
                "stiffness_N_m": float(fields[7]),
                "force_N": float(fields[8]),
                "current_length_m": float(fields[9]),
                "energy_density_J_m3": float(fields[10]),
                "energy_J": float(fields[11]),
            }
            for key in (
                "stretch", "strain", "nominal_stress_Pa", "tangent_Pa",
                "stiffness_N_m", "force_N", "current_length_m",
                "energy_density_J_m3", "energy_J",
            ):
                assert math.isfinite(element[key]), (key, fields)
            steps[step - 1]["elements"].append(element)
        else:
            raise AssertionError(f"unknown record: {fields}")
    for number, step in enumerate(steps, 1):
        assert step["step"] == number, step
        assert [n["node"] for n in step["nodes"]] == list(
            range(len(step["nodes"]))
        ), (number, step["nodes"])
        assert [e["element"] for e in step["elements"]] == list(
            range(len(step["elements"]))
        ), (number, step["elements"])
    return steps


def reference_P(young, strain):
    return 0.5 * young * strain * (2.0 + strain) / (1.0 + strain)


def reference_C(young, strain):
    stretch = 1.0 + strain
    return 0.5 * young * (1.0 + 1.0 / (stretch * stretch))


def reference_W(young, strain):
    if abs(strain) <= 0.01:
        term = strain * strain
        value = 2.0 * term
        for k in range(3, 30):
            term *= strain
            value += 2.0 * (-1.0) ** k / k * term
        return 0.25 * young * value
    return 0.25 * young * (
        strain * (2.0 + strain) - 2.0 * math.log1p(strain)
    )


def stretch_from_force(force, area, young):
    return math.exp(math.asinh(force / (area * young)))


def solve_common_force(elements, target):
    if target == 0.0:
        return 0.0

    def extension(force):
        total = 0.0
        for length, area, young in elements:
            total += length * (stretch_from_force(force, area, young) - 1.0)
        return total

    low, high = -1.0, 1.0
    while extension(low) > target:
        low *= 2.0
    while extension(high) < target:
        high *= 2.0
    for _ in range(120):
        mid = 0.5 * (low + high)
        if mid == low or mid == high:
            break
        if extension(mid) < target:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


class Base(unittest.TestCase):
    def assertClose(self, got, want, rel=1e-9, absolute=0.0, label=""):
        limit = rel * max(abs(got), abs(want)) + absolute
        self.assertLessEqual(
            abs(got - want), limit,
            f"{label}: got {got!r}, want {want!r}, limit {limit!r}",
        )

    def assertRejected(self, text, code=2, needle=None):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.txt"
            path.write_text(text)
            result = run_raw([str(path)])
        self.assertEqual(result.returncode, code, result)
        self.assertEqual(result.stdout, "")
        self.assertTrue(
            result.stderr.startswith("finite_strain: "), result.stderr
        )
        if needle is not None:
            self.assertIn(needle, result.stderr)
        return result

    def assertNodalEquilibrium(self, step, label=""):
        elements = step["elements"]
        nodes = step["nodes"]
        scale = max((abs(e["force_N"]) for e in elements), default=0.0)
        for j in range(1, len(elements)):
            left = elements[j - 1]
            right = elements[j]
            roundoff = MACHINE_EPS * (
                left["stiffness_N_m"]
                * (abs(nodes[j]["u_m"]) + abs(nodes[j - 1]["u_m"]))
                + right["stiffness_N_m"]
                * (abs(nodes[j + 1]["u_m"]) + abs(nodes[j]["u_m"]))
                + abs(left["force_N"])
                + abs(right["force_N"])
            )
            limit = 1e-13 * scale + roundoff
            self.assertLessEqual(
                abs(nodes[j]["residual_N"]), limit,
                f"{label}: node {j} residual {nodes[j]['residual_N']!r} "
                f"exceeds nodal precision limit {limit!r}",
            )


class TestSingleElementAnalytic(Base):
    def check_single(self, step, length, area, young, displacement, tol=1e-11):
        stretch = 1.0 + displacement / length
        strain = stretch - 1.0
        nominal = reference_P(young, strain)
        tangent = reference_C(young, strain)
        density = reference_W(young, strain)
        force = area * nominal
        stiffness = area * tangent / length
        energy = area * length * density

        self.assertClose(step["force_N"], force, rel=tol, label="force")
        self.assertClose(
            step["reaction_left_N"], -force, rel=tol, label="reaction"
        )
        self.assertEqual(step["residual_N"], 0.0)
        self.assertEqual(step["iterations"], 0)
        self.assertClose(
            step["tangent_stiffness_N_m"], stiffness, rel=tol,
            label="tangent stiffness",
        )
        self.assertClose(
            step["stored_energy_J"], energy, rel=tol, label="energy"
        )
        self.assertEqual(len(step["nodes"]), 2)
        self.assertEqual(step["nodes"][0]["node"], 0)
        self.assertEqual(step["nodes"][0]["x_m"], 0.0)
        self.assertEqual(step["nodes"][0]["u_m"], 0.0)
        self.assertClose(
            step["nodes"][0]["residual_N"], -force, rel=tol, label="left R"
        )
        self.assertEqual(step["nodes"][1]["x_m"], length)
        self.assertClose(
            step["nodes"][1]["u_m"], displacement, rel=tol, absolute=1e-15,
            label="right u",
        )
        self.assertClose(
            step["nodes"][1]["residual_N"], force, rel=tol, label="right R"
        )
        self.assertEqual(len(step["elements"]), 1)
        element = step["elements"][0]
        self.assertClose(element["stretch"], stretch, rel=tol, label="F")
        self.assertClose(element["strain"], strain, rel=tol, label="F-1")
        self.assertClose(
            element["nominal_stress_Pa"], nominal, rel=tol, label="P"
        )
        self.assertClose(
            element["tangent_Pa"], tangent, rel=tol, label="C"
        )
        self.assertClose(
            element["stiffness_N_m"], stiffness, rel=tol, label="k"
        )
        self.assertClose(element["force_N"], force, rel=tol, label="N")
        self.assertClose(
            element["current_length_m"], length * stretch, rel=tol,
            label="current length",
        )
        self.assertClose(
            element["energy_density_J_m3"], density, rel=tol, label="W"
        )
        self.assertClose(element["energy_J"], energy, rel=tol, label="U")

    def test_tension_large_stretch(self):
        steps = run_text(build_input(
            [("steel", 200e9)],
            [(2.0, 1e-4, "steel")],
            [0.0, 2.0],
        ))
        self.assertEqual(len(steps), 2)
        self.check_single(steps[0], 2.0, 1e-4, 200e9, 0.0)
        self.check_single(steps[1], 2.0, 1e-4, 200e9, 2.0)
        self.assertClose(steps[1]["elements"][0]["stretch"], 2.0, rel=1e-14)
        self.assertClose(
            steps[1]["elements"][0]["nominal_stress_Pa"],
            1.5e11, rel=1e-13,
        )
        self.assertClose(steps[1]["trapezoid_work_J"], 15e6, rel=1e-12)
        self.assertGreater(
            steps[1]["stored_energy_J"], steps[1]["trapezoid_work_J"]
        )

    def test_compression_large_strain_and_negative_force(self):
        steps = run_text(build_input(
            [("steel", 200e9)],
            [(2.0, 1e-4, "steel")],
            [-0.5],
        ))
        self.assertEqual(len(steps), 1)
        step = steps[0]
        self.check_single(step, 2.0, 1e-4, 200e9, -0.5)
        self.assertAlmostEqual(step["force_N"] / 1e6, -5.833333333333334, 12)
        self.assertGreater(step["reaction_left_N"], 0.0)
        self.assertGreater(step["stored_energy_J"], 0.0)
        # Since D decreases from zero and N is negative, N*dD is positive.
        expected_work = 0.5 * step["force_N"] * (-0.5)
        self.assertGreater(step["trapezoid_work_J"], 0.0)
        self.assertClose(
            step["trapezoid_work_J"], expected_work, rel=1e-13
        )

    def test_traction_compression_history(self):
        history = [0.0, 1.0, 2.0, 0.5, -1.0, -0.5, 0.0]
        steps = run_text(build_input(
            [("steel", 200e9)],
            [(2.0, 1e-4, "steel")],
            history,
        ))
        self.assertEqual(len(steps), len(history))
        for step, displacement in zip(steps, history):
            self.assertClose(step["displacement_m"], displacement, rel=1e-14)
            self.check_single(step, 2.0, 1e-4, 200e9, displacement)
        self.assertEqual(steps[-1]["force_N"], 0.0)
        self.assertEqual(steps[-1]["stored_energy_J"], 0.0)
        # Stretch stays positive and force keeps the sign of the stretch-1.
        for step in steps[1:]:
            stretch = step["elements"][0]["stretch"]
            self.assertGreater(stretch, 0.0)
            if stretch == 1.0:
                self.assertEqual(step["force_N"], 0.0)
            else:
                sign = 1 if stretch > 1.0 else -1
                self.assertEqual(
                    math.copysign(1.0, step["force_N"]), sign
                )

    def test_analytic_law_identities(self):
        young = 210e9
        for strain in (-0.75, -0.2, 0.0, 0.1, 1.0, 3.0):
            stretch = 1.0 + strain
            p = reference_P(young, strain)
            c = reference_C(young, strain)
            w = reference_W(young, strain)
            self.assertClose(
                p, 0.5 * young * (stretch - 1.0 / stretch), rel=1e-13
            )
            self.assertClose(
                c, 0.5 * young * (1.0 + 1.0 / stretch ** 2), rel=1e-13
            )
            self.assertClose(
                w, 0.25 * young * (stretch ** 2 - 1.0 - 2.0 * math.log(stretch)),
                rel=1e-13,
            )
            self.assertGreater(c, 0.0)
            self.assertGreaterEqual(w, 0.0)


class TestLinearLimit(Base):
    def test_small_strain_expansions_single_element(self):
        young = 200e9
        for eps in (1e-4, 1e-6, 1e-8):
            step = run_text(build_input(
                [("m", young)], [(1.0, 1.0, "m")], [eps]
            ))[0]
            # Exact small-strain series through fourth order in eps.
            p_ref = young * (
                eps - eps ** 2 / 2.0 + eps ** 3 / 2.0 - eps ** 4 / 2.0
            )
            c_ref = young * (
                1.0 - eps + 1.5 * eps ** 2 - 2.0 * eps ** 3
            )
            w_ref = young * (
                eps ** 2 / 2.0 - eps ** 3 / 6.0 + eps ** 4 / 8.0
                - eps ** 5 / 10.0
            )
            element = step["elements"][0]
            self.assertClose(element["nominal_stress_Pa"], p_ref, rel=1e-12)
            self.assertClose(element["tangent_Pa"], c_ref, rel=1e-12)
            self.assertClose(
                element["energy_density_J_m3"], w_ref, rel=1e-12
            )
            self.assertClose(element["stretch"], 1.0 + eps, rel=1e-15)
            self.assertClose(element["force_N"], p_ref, rel=1e-12)
            self.assertClose(element["energy_J"], w_ref, rel=1e-12)
            self.assertClose(
                element["stiffness_N_m"], c_ref, rel=1e-12
            )
            # Leading relative deviation from linear elasticity is eps/2.
            rel_force = abs(element["force_N"] - young * eps) / (young * eps)
            self.assertLess(rel_force, 0.6 * eps)
            self.assertGreater(rel_force, 0.4 * eps)

    def test_small_strain_heterogeneous_converges_to_linear_bar(self):
        materials = [("soft", 100e9), ("stiff", 200e9)]
        elements = [
            (1.0, 1e-4, "soft"),
            (0.5, 2e-4, "stiff"),
            (1.5, 0.7e-4, "soft"),
        ]
        total = sum(e[0] for e in elements)
        compliance = sum(
            length / (area * dict(materials)[name])
            for length, area, name in elements
        )
        errors = []
        for scale in (1e-6, 1e-8):
            target = scale * total
            step = run_text(build_input(materials, elements, [target]))[0]
            linear_force = target / compliance
            rel = abs(step["force_N"] - linear_force) / abs(linear_force)
            errors.append(rel)
            self.assertLess(rel, 0.01)
            self.assertLessEqual(
                step["residual_N"], 1e-12 * max(abs(step["force_N"]), 1.0)
            )
            # Linearized internal displacement profile from bar equilibrium.
            expected_u = 0.0
            for index, (length, area, name) in enumerate(elements):
                young = dict(materials)[name]
                expected_u += linear_force * length / (area * young)
                node = step["nodes"][index + 1]
                self.assertClose(
                    node["u_m"], expected_u, rel=1e-4, absolute=1e-15
                )
        # First-order relative error in strain scales by 100 when scaled.
        self.assertLess(errors[1], 0.05 * errors[0])


class TestHeterogeneousCommonForce(Base):
    def check_against_common_force(self, materials, elements, history, tol=1e-8):
        material_map = dict(materials)
        steps = run_text(build_input(materials, elements, history))
        self.assertEqual(len(steps), len(history))
        total_length = sum(e[0] for e in elements)
        for step, target in zip(steps, history):
            self.assertClose(
                step["displacement_m"], target, rel=1e-14, absolute=1e-15
            )
            force = solve_common_force(
                [
                    (length, area, material_map[name])
                    for length, area, name in elements
                ],
                target,
            )
            self.assertClose(
                step["force_N"], force, rel=tol,
                absolute=1e-8, label="common force",
            )
            self.assertClose(
                step["reaction_left_N"], -force, rel=tol,
                absolute=1e-8, label="reaction",
            )
            scale = max(abs(force), 1.0)
            self.assertLessEqual(
                step["residual_N"], 1e-9 * scale, (target, step["residual_N"])
            )
            self.assertNodalEquilibrium(step, f"common force target {target}")
            self.assertEqual(len(step["nodes"]), len(elements) + 1)
            self.assertEqual(len(step["elements"]), len(elements))
            self.assertClose(
                step["nodes"][0]["x_m"], 0.0, absolute=1e-15
            )
            self.assertClose(
                step["nodes"][0]["u_m"], 0.0, absolute=1e-15
            )
            self.assertClose(
                step["nodes"][-1]["x_m"], total_length, rel=1e-14
            )
            self.assertClose(
                step["nodes"][-1]["u_m"], target, rel=1e-13, absolute=1e-14
            )
            self.assertClose(
                step["nodes"][0]["residual_N"], -force, rel=tol,
                absolute=1e-8, label="left node residual",
            )
            self.assertClose(
                step["nodes"][-1]["residual_N"], force, rel=tol,
                absolute=1e-8, label="right node residual",
            )
            for node in step["nodes"][1:-1]:
                self.assertLessEqual(
                    abs(node["residual_N"]), 1e-9 * scale,
                    (target, node),
                )

            position = 0.0
            extension = 0.0
            expected_energy = 0.0
            compliance = 0.0
            for index, (length, area, name) in enumerate(elements):
                young = material_map[name]
                stretch = stretch_from_force(force, area, young)
                strain = stretch - 1.0
                p_ref = reference_P(young, strain)
                c_ref = reference_C(young, strain)
                w_ref = reference_W(young, strain)
                n_ref = area * p_ref
                k_ref = area * c_ref / length
                u_ref = area * length * w_ref
                position += length
                extension += length * strain
                expected_energy += u_ref
                compliance += 1.0 / k_ref
                element = step["elements"][index]
                self.assertClose(element["stretch"], stretch, rel=tol, label="F")
                self.assertClose(element["strain"], strain, rel=tol, absolute=1e-12, label="F-1")
                self.assertClose(
                    element["nominal_stress_Pa"], p_ref, rel=tol, label="P"
                )
                self.assertClose(
                    element["tangent_Pa"], c_ref, rel=tol, label="C"
                )
                self.assertClose(
                    element["stiffness_N_m"], k_ref, rel=tol, label="k"
                )
                self.assertClose(
                    element["force_N"], n_ref, rel=tol,
                    absolute=1e-8, label="N",
                )
                self.assertClose(
                    element["current_length_m"], length * stretch,
                    rel=tol, label="current length",
                )
                self.assertClose(
                    element["energy_density_J_m3"], w_ref, rel=tol, label="W"
                )
                self.assertClose(
                    element["energy_J"], u_ref, rel=tol, absolute=1e-9,
                    label="U",
                )
                node = step["nodes"][index + 1]
                self.assertClose(
                    node["x_m"], position, rel=1e-14, label="x"
                )
                self.assertClose(
                    node["u_m"], extension, rel=tol, absolute=1e-9,
                    label="u",
                )
            self.assertClose(
                step["nodes"][-1]["u_m"], target, rel=1e-12, absolute=1e-12
            )
            self.assertClose(
                step["tangent_stiffness_N_m"], 1.0 / compliance,
                rel=tol, label="series tangent",
            )
            self.assertClose(
                step["stored_energy_J"], expected_energy,
                rel=tol, absolute=1e-8, label="stored energy",
            )
        return steps

    def test_two_element_common_effort_and_stretch_distribution(self):
        materials = [("soft", 100e9), ("stiff", 200e9)]
        elements = [
            (1.0, 2e-4, "soft"),
            (1.5, 0.5e-4, "stiff"),
        ]
        steps = self.check_against_common_force(
            materials, elements, [0.0, 0.4, -0.3, 0.0]
        )
        step = steps[1]
        left, right = step["elements"]
        # Different moduli and areas give different stretches, not D/2.
        self.assertNotAlmostEqual(left["stretch"], right["stretch"], places=3)
        self.assertAlmostEqual(left["force_N"], right["force_N"], delta=1e-6)
        self.assertGreater(step["nodes"][1]["u_m"], 0.0)
        self.assertNotAlmostEqual(step["nodes"][1]["u_m"], 0.2, places=3)

    def test_near_collapse_heterogeneous_stretches_stay_positive(self):
        materials = [("soft", 100e9), ("stiff", 200e9)]
        elements = [(1.0, 1e-4, "soft"), (1.0, 2e-4, "stiff")]
        # Total current length is 0.01 m (mean stretch 0.005): the Newton
        # trial must keep both stretches strictly positive.
        steps = self.check_against_common_force(
            materials, elements, [-1.99], tol=1e-7
        )
        for element in steps[0]["elements"]:
            self.assertGreater(element["stretch"], 0.0)
            self.assertLess(element["stretch"], 0.02)
        self.assertGreater(steps[0]["iterations"], 0)

    def test_random_heterogeneous_histories_against_bisection(self):
        rng = random.Random(20261227)
        for case in range(20):
            n = rng.randrange(2, 8)
            materials = [
                (f"m{i}", rng.uniform(80e9, 210e9)) for i in range(n)
            ]
            elements = [
                (
                    rng.uniform(0.5, 1.5),
                    rng.uniform(0.8e-4, 2.0e-4),
                    f"m{i}",
                )
                for i in range(n)
            ]
            total = sum(e[0] for e in elements)
            fractions = [0.0, 0.6, -0.25, 0.0, 0.4, -0.4, 0.7, 0.0]
            history = [f * total for f in fractions]
            with self.subTest(case=case):
                self.check_against_common_force(
                    materials, elements, history, tol=1e-8
                )


class TestReversibilityAndContract(Base):
    def test_no_hysteresis_on_repeated_displacements(self):
        materials = [("a", 90e9), ("b", 160e9), ("c", 210e9)]
        elements = [
            (1.0, 1.2e-4, "a"),
            (0.8, 0.7e-4, "b"),
            (1.4, 1.8e-4, "c"),
        ]
        history = [0.0, 0.8, 0.2, -0.4, 0.8, 0.0, -0.4, 0.0, 0.2, 0.8]
        steps = run_text(build_input(materials, elements, history))
        by_target = {}
        for step, target in zip(steps, history):
            if target not in by_target:
                by_target[target] = step
                continue
            first = by_target[target]
            self.assertClose(step["force_N"], first["force_N"], rel=1e-10, absolute=1e-8)
            self.assertClose(
                step["reaction_left_N"], first["reaction_left_N"],
                rel=1e-10, absolute=1e-8,
            )
            self.assertClose(
                step["tangent_stiffness_N_m"], first["tangent_stiffness_N_m"],
                rel=1e-10,
            )
            self.assertClose(
                step["stored_energy_J"], first["stored_energy_J"],
                rel=1e-10, absolute=1e-9,
            )
            for node_a, node_b in zip(first["nodes"], step["nodes"]):
                self.assertClose(node_a["u_m"], node_b["u_m"], rel=1e-10, absolute=1e-12)
                self.assertClose(
                    node_a["residual_N"], node_b["residual_N"],
                    rel=1e-9, absolute=1e-7,
                )
            for elem_a, elem_b in zip(first["elements"], step["elements"]):
                for key in (
                    "stretch", "strain", "nominal_stress_Pa", "tangent_Pa",
                    "stiffness_N_m", "force_N", "current_length_m",
                    "energy_density_J_m3", "energy_J",
                ):
                    self.assertClose(
                        elem_a[key], elem_b[key], rel=1e-9,
                        absolute=1e-7 if "Pa" in key or key == "force_N" else 1e-12,
                    )
        zero = by_target[0.0]
        self.assertEqual(zero["force_N"], 0.0)
        self.assertEqual(zero["stored_energy_J"], 0.0)
        for node in zero["nodes"]:
            self.assertEqual(node["u_m"], 0.0)
        for elem in zero["elements"]:
            self.assertEqual(elem["stretch"], 1.0)
            self.assertEqual(elem["nominal_stress_Pa"], 0.0)
            self.assertEqual(elem["energy_density_J_m3"], 0.0)
        # Monotone force sign for positive/negative end displacement.
        for target, step in by_target.items():
            if target > 0.0:
                self.assertGreater(step["force_N"], 0.0)
            elif target < 0.0:
                self.assertLess(step["force_N"], 0.0)

    def test_output_contract_consistency(self):
        materials = [("a", 100e9), ("b", 200e9)]
        elements = [(1.0, 1.5e-4, "a"), (0.75, 0.5e-4, "b")]
        history = [0.0, 0.3, -0.2, 0.5]
        text = build_input(materials, elements, history)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "m.txt"
            path.write_text(text)
            result = run_raw([str(path)])
        self.assertEqual(result.returncode, 0, result.stderr)
        header_lines = [
            line for line in result.stdout.splitlines() if line.startswith("#")
        ]
        self.assertGreaterEqual(len(header_lines), 5)
        self.assertIn("finite_strain", header_lines[0])
        self.assertTrue(any("W(F)" in line for line in header_lines))
        steps = parse_output(result.stdout)
        self.assertEqual(len(steps), len(history))
        positions = [0.0]
        for length, _, _ in elements:
            positions.append(positions[-1] + length)
        previous_force = 0.0
        previous_displacement = 0.0
        work = 0.0
        for step, target in zip(steps, history):
            n = len(elements)
            self.assertEqual(len(step["nodes"]), n + 1)
            self.assertEqual(len(step["elements"]), n)
            self.assertGreaterEqual(step["iterations"], 0)
            self.assertLessEqual(step["iterations"], 60)
            for i, node in enumerate(step["nodes"]):
                self.assertClose(node["x_m"], positions[i], rel=1e-15, absolute=1e-15)
            self.assertEqual(step["nodes"][0]["u_m"], 0.0)
            self.assertClose(step["nodes"][-1]["u_m"], target, rel=1e-14, absolute=1e-15)
            force = step["force_N"]
            self.assertClose(
                step["reaction_left_N"], -force, rel=1e-9, absolute=1e-8
            )
            self.assertClose(
                step["nodes"][0]["residual_N"], step["reaction_left_N"],
                rel=1e-12, absolute=1e-8,
            )
            self.assertClose(
                step["nodes"][-1]["residual_N"], force,
                rel=1e-12, absolute=1e-8,
            )
            free_residuals = [
                abs(node["residual_N"]) for node in step["nodes"][1:-1]
            ]
            expected_residual = max(free_residuals) if free_residuals else 0.0
            self.assertClose(
                step["residual_N"], expected_residual,
                rel=1e-12, absolute=1e-10,
            )
            self.assertClose(
                step["elements"][-1]["force_N"], force,
                rel=1e-14, absolute=1e-9,
            )
            self.assertClose(
                step["elements"][0]["force_N"], -step["reaction_left_N"],
                rel=1e-14, absolute=1e-9,
            )
            compliance = sum(
                1.0 / element["stiffness_N_m"] for element in step["elements"]
            )
            self.assertClose(
                step["tangent_stiffness_N_m"], 1.0 / compliance,
                rel=1e-12,
            )
            total_energy = sum(
                element["energy_J"] for element in step["elements"]
            )
            self.assertClose(
                step["stored_energy_J"], total_energy, rel=1e-12, absolute=1e-12
            )
            for element, (length, _, _) in zip(step["elements"], elements):
                self.assertAlmostEqual(
                    element["stretch"] - 1.0, element["strain"], delta=1e-14
                )
                self.assertClose(
                    element["current_length_m"],
                    length * element["stretch"], rel=1e-13,
                )
                self.assertClose(
                    element["force_N"],
                    material_area(elements, element) * element["nominal_stress_Pa"],
                    rel=1e-13,
                )
                self.assertClose(
                    element["energy_J"],
                    material_area(elements, element) * length
                    * element["energy_density_J_m3"],
                    rel=1e-13,
                )
            increment = 0.5 * (previous_force + force) * (
                target - previous_displacement
            )
            work += increment
            self.assertClose(step["trapezoid_work_J"], work, rel=1e-12, absolute=1e-9)
            previous_force = force
            previous_displacement = target

    def test_accepts_comments_tabs_crlf_and_any_order(self):
        text = (
            "# comment line\r\n"
            "element\t1.0\t1e-4\tsteel  # inline\r\n"
            "displacement 0.25\r\n"
            "material steel 200e9\r\n"
            "\r\n"
        )
        steps = run_text(text)
        self.assertEqual(len(steps), 1)
        self.assertGreater(steps[0]["force_N"], 0.0)
        self.assertClose(
            steps[0]["elements"][0]["stretch"], 1.25, rel=1e-14
        )

    def test_attached_comment_after_fields(self):
        text = (
            "material m 1#comment\n"
            "element 1 1 m#comment\n"
            "displacement 0.1#hi\n"
        )
        steps = run_text(text)
        self.assertEqual(len(steps), 1)
        self.assertGreater(steps[0]["force_N"], 0.0)
        self.assertClose(
            steps[0]["elements"][0]["stretch"], 1.1, rel=1e-14
        )

    def test_python_client_example_on_both_examples(self):
        for name in ("traction_compression.txt", "heterogeneous_bar.txt"):
            model = ROOT / "examples" / name
            result = subprocess.run(
                [
                    "python3", "-I", str(ROOT / "examples" / "python_client.py"),
                    str(BINARY), str(model),
                ],
                capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads(result.stdout)
            self.assertIn("steps", data)
            self.assertGreater(len(data["steps"]), 0)
            direct = run_raw([str(model)])
            self.assertEqual(direct.returncode, 0, direct.stderr)
            parsed = parse_output(direct.stdout)
            self.assertEqual(len(data["steps"]), len(parsed))
            for summary, step in zip(data["steps"], parsed):
                self.assertEqual(summary["step"], step["step"])
                self.assertClose(summary["force_N"], step["force_N"], rel=1e-15)


class TestNodalPrecisionAndUnderflow(Base):
    def test_newton_converges_with_nodal_precision_on_contrast(self):
        materials = [("m", 1.0)]
        elements = [(1.0, 1.0, "m"), (1.0, 10000.0, "m")]
        steps = run_text(build_input(materials, elements, [0.1]))
        step = steps[0]
        force = solve_common_force(
            [(1.0, 1.0, 1.0), (1.0, 10000.0, 1.0)], 0.1
        )
        self.assertClose(step["force_N"], force, rel=1e-12, label="force")
        self.assertClose(
            step["reaction_left_N"], -force, rel=1e-12, label="reaction"
        )
        self.assertLessEqual(
            step["residual_N"], 1e-12 * abs(force), step["residual_N"]
        )
        self.assertNodalEquilibrium(step, "contrast 10000")

    def test_newton_converges_with_nodal_precision_on_uniform_chain(self):
        materials = [("m", 1.0)]
        elements = [(1.0, 1.0, "m")] * 1000
        steps = run_text(build_input(materials, elements, [1.0]))
        step = steps[0]
        stretch = 1.0 + 1.0 / 1000.0
        force = 0.5 * (stretch - 1.0 / stretch)
        self.assertEqual(len(step["nodes"]), 1001)
        self.assertEqual(len(step["elements"]), 1000)
        self.assertClose(step["force_N"], force, rel=1e-12, label="force")
        self.assertClose(
            step["reaction_left_N"], -force, rel=1e-12, label="reaction"
        )
        self.assertLessEqual(
            step["residual_N"], 1e-12 * abs(force), step["residual_N"]
        )
        self.assertNodalEquilibrium(step, "uniform 1000")

    def test_tiny_strain_energy_avoids_intermediate_underflow(self):
        for young, displacement, expected in (
            (1e200, 1e-170, 5e-141),
            (1e300, 1e-200, 5e-101),
        ):
            with self.subTest(young=young, displacement=displacement):
                step = run_text(build_input(
                    [("m", young)],
                    [(1.0, 1.0, "m")],
                    [displacement],
                ))[0]
                element = step["elements"][0]
                self.assertGreater(step["stored_energy_J"], 0.0)
                self.assertClose(
                    step["stored_energy_J"], expected, rel=1e-12,
                    label="stored energy",
                )
                self.assertClose(
                    element["energy_density_J_m3"], expected, rel=1e-12,
                    label="energy density",
                )
                self.assertClose(
                    element["energy_J"], expected, rel=1e-12,
                    label="element energy",
                )
                self.assertClose(
                    element["force_N"], young * displacement, rel=1e-12,
                    label="force",
                )


def material_area(elements, element):
    # Kept as a helper for readability: element index maps to its model area.
    return elements[element["element"]][1]


class TestRejections(Base):
    def test_usage_and_missing_file(self):
        for args in ([], ["a", "b"]):
            result = run_raw(args)
            self.assertEqual(result.returncode, 2, result)
            self.assertEqual(result.stdout, "")
            self.assertTrue(result.stderr.startswith("finite_strain: "))
        result = run_raw(["/tmp/opencode/does-not-exist-finite-strain.txt"])
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertTrue(result.stderr.startswith("finite_strain: "))

    def test_non_utf8_input(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.txt"
            path.write_bytes(b"\xff\xfe\x00")
            result = run_raw([str(path)])
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertIn("UTF-8", result.stderr)
        self.assertTrue(result.stderr.startswith("finite_strain: "))

    def test_malformed_inputs_rejected(self):
        good_material = "material steel 200e9\n"
        good_element = "element 1.0 1e-4 steel\n"
        good_displacement = "displacement 0.0\n"
        cases = {
            "empty": "",
            "missing_material": good_element + good_displacement,
            "missing_element": good_material + good_displacement,
            "missing_displacement": good_material + good_element,
            "duplicate_material": good_material
            + "material steel 100e9\n" + good_element + good_displacement,
            "unknown_material": good_material
            + "element 1.0 1e-4 other\n" + good_displacement,
            "unknown_keyword": good_material + good_element
            + "force 10\n" + good_displacement,
            "material_fields": "material steel\n" + good_element + good_displacement,
            "element_fields": good_material + "element 1.0 steel\n" + good_displacement,
            "displacement_fields": good_material + good_element + "displacement\n",
            "material_E_zero": "material steel 0\n" + good_element + good_displacement,
            "material_E_negative": "material steel -1\n" + good_element + good_displacement,
            "element_L_zero": good_material + "element 0 1e-4 steel\n" + good_displacement,
            "element_L_negative": good_material + "element -1 1e-4 steel\n" + good_displacement,
            "element_A_zero": good_material + "element 1 0 steel\n" + good_displacement,
            "element_A_negative": good_material + "element 1 -1e-4 steel\n" + good_displacement,
            "material_nan": "material steel nan\n" + good_element + good_displacement,
            "material_inf": "material steel inf\n" + good_element + good_displacement,
            "material_overflow": "material steel 1e400\n" + good_element + good_displacement,
            "material_underflow": "material steel 1e-400\n" + good_element + good_displacement,
            "displacement_nan": good_material + good_element + "displacement nan\n",
            "displacement_inf": good_material + good_element + "displacement inf\n",
            "displacement_underflow": good_material + good_element + "displacement 1e-400\n",
            "element_underflow": good_material + "element 1.0 1e-400 steel\n" + good_displacement,
        }
        for name, text in cases.items():
            with self.subTest(name=name):
                self.assertRejected(text, code=2)

    def test_impossible_displacement_rejected(self):
        for text in (
            "material m 200e9\nelement 1.0 1e-4 m\ndisplacement -1.0\n",
            "material m 200e9\nelement 1.0 1e-4 m\ndisplacement -1.5\n",
            "material m 200e9\nelement 1.0 1e-4 m\n"
            "element 2.0 1e-4 m\ndisplacement -3.0\n",
        ):
            with self.subTest(text=text):
                result = self.assertRejected(text, code=2)
                self.assertIn("line", result.stderr)

    def test_geometry_range_rejections(self):
        overflow_total = (
            "material m 200e9\n"
            "element 1e308 1e-4 m\n"
            "element 1e308 1e-4 m\n"
            "displacement 0.0\n"
        )
        self.assertRejected(overflow_total, code=2)
        overflow_current = (
            "material m 200e9\n"
            "element 1e308 1e-4 m\n"
            "displacement 1e308\n"
        )
        self.assertRejected(overflow_current, code=2)

    def test_computed_failures_exit_one_with_empty_stdout(self):
        for displacement in ("1e150", "1e200"):
            text = (
                "material m 200e9\n"
                "element 1.0 1e-4 m\n"
                f"displacement {displacement}\n"
            )
            with self.subTest(displacement=displacement):
                result = self.assertRejected(text, code=1, needle="range")
                self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
