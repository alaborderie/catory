"""End-to-end tests of the Python wrapper around the Blood dynamics binary.

Positive tests always run the real Blood binary. The Newmark reference below
is an independent dense implementation from the documented equations and
imports nothing from Blood. Malformed-output and status tests use stand-in
executables only to produce invalid replies.
"""

import math
import os
import stat
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402

REL = 1e-9


class HarmonicTimeConvergence(unittest.TestCase):
    """Fixed spatial model of dynamic_bar.py, continuous in time."""

    @staticmethod
    def reference(t):
        # Tip flexibility in Laplace space: (a s² + k+h)/det(M s²+K).
        # Invert the two partial fractions for a sinusoid from rest.
        k, h = 21e6, 14e6/1.2
        a, b, c = .476, .108, .216
        determinant = a*c-b*b
        trace = ((k+h)*c+h*(a+2*b))/determinant
        gap = math.sqrt(trace**2-4*k*h/determinant)
        low, high = (trace-gap)/2, (trace+gap)/2
        omega = 2000*math.pi
        disp = vel = acc = 0.
        for value, other in ((low, high), (high, low)):
            w = math.sqrt(value)
            residue = (k+h-a*value)/(determinant*(other-value))
            factor = 500*residue/(value-omega**2)
            disp += factor*(math.sin(omega*t)-omega/w*math.sin(w*t))
            vel += factor*omega*(math.cos(omega*t)-math.cos(w*t))
            acc += factor*omega*(w*math.sin(w*t)-omega*math.sin(omega*t))
        return disp, vel, acc

    def test_harmonic_time_convergence(self):
        bar = catory.DynamicBar([(1., 1e-4, 210e9, 7800.), (1.2, 2e-4, 70e9, 2700.)])
        exact = list(zip(*(self.reference(i*5e-5) for i in range(41))))
        fields = ("displacement_m", "velocity_m_s", "acceleration_m_s2")
        previous = None
        for refinement in (1, 2, 4, 8):
            n = 40*refinement
            forces = [500*math.sin(4*math.pi*i/n) for i in range(n+1)]
            history = bar.history(forces, .002/n)
            self.assertEqual(len(history), n+1)
            for i, step in enumerate(history):
                self.assertAlmostEqual(step.time_s, .002*i/n, delta=1e-14)
                self.assertAlmostEqual(step.kinetic_energy_j+step.elastic_energy_j,
                                       step.external_work_j, delta=1e-10)
            errors = []
            for j, field in enumerate(fields):
                # Compare the same physical times, normalized by field peak.
                error = max(abs(getattr(history[i*refinement].nodes[-1], field)-target)
                            for i, target in enumerate(exact[j]))/max(map(abs, exact[j]))
                errors.append(error)
                with self.subTest(field=field, refinement=refinement):
                    self.assertGreater(error, 0.)
                    if refinement >= 4:
                        order = math.log2(previous[j]/error)
                        self.assertGreater(order, 1.9)
                        self.assertLess(order, 2.1)
                    if refinement == 8:
                        self.assertLess(error, .005)
            previous = errors


class ReturnToRest(unittest.TestCase):
    def test_work_cancellation(self):
        bar = catory.DynamicBar([(2., 1e-4, 2e11, 8000.)])
        history = bar.history([0., 1., 0., 1., 0.], 0.0004618802153517006)
        self.assertAlmostEqual(max(step.external_work_j for step in history), 5e-8, delta=1e-20)
        final = history.final_step
        self.assertLess(abs(final.external_work_j), 1e-21)
        self.assertLess(final.kinetic_energy_j + final.elastic_energy_j, 1e-21)


def _solve_dense(matrix, rhs):
    n = len(rhs)
    a = [list(row) + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(a[row][col]))
        if a[pivot][col] == 0.0:
            raise AssertionError("singular dense reference matrix")
        a[col], a[pivot] = a[pivot], a[col]
        for row in range(col + 1, n):
            factor = a[row][col] / a[col][col]
            for index in range(col, n + 1):
                a[row][index] -= factor * a[col][index]
    x = [0.0] * n
    for row in range(n - 1, -1, -1):
        value = a[row][n] - sum(a[row][col] * x[col]
                                for col in range(row + 1, n))
        x[row] = value / a[row][row]
    return x


def _matvec(matrix, vector):
    return [sum(row[col] * vector[col] for col in range(len(vector)))
            for row in matrix]


def _geometry_scale(bar):
    return max(abs(position) for position in bar.node_positions_m) or 1e-30


def _newmark_reference(elements, forces, dt_s, initial_u, initial_v):
    """Dense independent Newmark reference for a fixed-free bar."""
    n = len(elements)
    stiffness = [[0.0] * n for _ in range(n)]
    mass = [[0.0] * n for _ in range(n)]
    stiffnesses = []
    masses = []
    positions = [0.0]
    for element, (length, area, young, density) in enumerate(elements):
        ke = young * area / length
        me = density * area * length
        stiffnesses.append(ke)
        masses.append(me)
        positions.append(positions[-1] + length)
        for local_a, node_a in enumerate((element, element + 1)):
            if node_a == 0:
                continue
            for local_b, node_b in enumerate((element, element + 1)):
                if node_b == 0:
                    continue
                row, col = node_a - 1, node_b - 1
                stiffness[row][col] += ke * (1.0 if local_a == local_b else -1.0)
                mass[row][col] += me / 6.0 * (2.0 if local_a == local_b else 1.0)
    beta = 0.25
    gamma = 0.5
    c = 1.0 / (beta * dt_s * dt_s)
    effective = [[stiffness[i][j] + c * mass[i][j] for j in range(n)]
                 for i in range(n)]
    u = list(initial_u[1:])
    v = list(initial_v[1:])
    rhs0 = []
    ku = _matvec(stiffness, u)
    for index in range(n):
        applied = forces[0] if index == n - 1 else 0.0
        rhs0.append(applied - ku[index])
    a = _solve_dense(mass, rhs0)
    steps = []
    work = 0.0
    previous_force = 0.0
    previous_right = 0.0
    for step_index, force in enumerate(forces):
        if step_index > 0:
            predictor = [
                u[i] + dt_s * v[i] + (0.5 - beta) * dt_s * dt_s * a[i]
                for i in range(n)]
            mupred = _matvec(mass, predictor)
            rhs = []
            for index in range(n):
                applied = force if index == n - 1 else 0.0
                rhs.append(applied + c * mupred[index])
            new_u = _solve_dense(effective, rhs)
            new_a = [c * (new_u[i] - predictor[i]) for i in range(n)]
            new_v = [
                v[i] + dt_s * ((1.0 - gamma) * a[i] + gamma * new_a[i])
                for i in range(n)]
            u, v, a = new_u, new_v, new_a
        full_u = [0.0] + u
        full_v = [0.0] + v
        full_a = [0.0] + a
        time = step_index * dt_s
        if step_index > 0:
            work += 0.5 * (previous_force + force) * (full_u[-1] - previous_right)
        reaction = (masses[0] / 6.0) * full_a[1] - stiffnesses[0] * full_u[1]
        kinetic = 0.0
        elastic = 0.0
        element_rows = []
        for element, (length, area, young, density) in enumerate(elements):
            strain = (full_u[element + 1] - full_u[element]) / length
            stress = young * strain
            element_rows.append({
                "index": element, "strain": strain, "stress_pa": stress,
            })
            kinetic += (masses[element] / 6.0) * (
                full_v[element] * full_v[element]
                + full_v[element] * full_v[element + 1]
                + full_v[element + 1] * full_v[element + 1])
            elastic += 0.5 * stiffnesses[element] * (
                full_u[element + 1] - full_u[element]) ** 2
        residual = 0.0
        for j in range(n):
            r = sum(stiffness[j][k] * u[k] + mass[j][k] * a[k]
                    for k in range(n))
            applied = force if j == n - 1 else 0.0
            residual = max(residual, abs(r - applied))
        node_rows = [
            {
                "index": index, "x_m": positions[index],
                "displacement_m": full_u[index],
                "velocity_m_s": full_v[index],
                "acceleration_m_s2": full_a[index],
            }
            for index in range(n + 1)
        ]
        steps.append({
            "number": step_index, "time_s": time, "force_right_n": force,
            "reaction_left_n": reaction, "residual_max_n": residual,
            "kinetic_energy_j": kinetic, "elastic_energy_j": elastic,
            "external_work_j": work, "nodes": node_rows,
            "elements": element_rows,
        })
        previous_force = force
        previous_right = full_u[-1]
    return steps


class Case(unittest.TestCase):
    def assertClose(self, got, expected, scale, label=""):
        self.assertTrue(
            abs(got - expected) <= REL * max(abs(scale), abs(expected)),
            f"{label}: got {got!r}, expected {expected!r}, scale {scale!r}")

    def assertStepMatchesOracle(self, step, expected, scales):
        self.assertEqual(step.number, expected["number"])
        for name in ("time_s", "force_right_n", "reaction_left_n",
                     "kinetic_energy_j", "elastic_energy_j", "external_work_j"):
            self.assertClose(getattr(step, name), expected[name],
                             scales[name], name)
        self.assertEqual(len(step.nodes), len(expected["nodes"]))
        for got, want in zip(step.nodes, expected["nodes"]):
            self.assertEqual(got.index, want["index"])
            for name in ("x_m", "displacement_m", "velocity_m_s",
                         "acceleration_m_s2"):
                self.assertClose(getattr(got, name), want[name],
                                 scales[f"node.{name}"],
                                 f"node {got.index} {name}")
        self.assertEqual(len(step.elements), len(expected["elements"]))
        for got, want in zip(step.elements, expected["elements"]):
            self.assertEqual(got.index, want["index"])
            for name in ("strain", "stress_pa"):
                self.assertClose(getattr(got, name), want[name],
                                 scales[f"element.{name}"],
                                 f"element {got.index} {name}")

    def _fake(self, folder, body):
        path = Path(folder) / "fake-dynamics"
        path.write_text(f"#!{sys.executable}\n{body}")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return path

    def _reply_fake(self, folder, output, status=0, stderr=""):
        body = (f"import sys\nsys.stdout.write({output!r})\n"
                f"sys.stderr.write({stderr!r})\nsys.exit({status})\n")
        return self._fake(folder, body)


class Physics(Case):
    def test_matches_independent_dense_newmark_history(self):
        elements = [(0.8, 1.2e-4, 190e9, 7800.0),
                    (1.1, 2.5e-4, 70e9, 2700.0)]
        bar = catory.DynamicBar(elements)
        forces = [0.0, 350.0, -125.0, 700.0, 0.0]
        dt_s = 2.0e-5
        initial_u = (0.0, 1.0e-6, -2.0e-6)
        initial_v = (0.0, 0.02, -0.01)
        history = bar.history(
            forces, dt_s,
            initial_displacements=initial_u,
            initial_velocities=initial_v)
        expected = _newmark_reference(elements, forces, dt_s, initial_u, initial_v)
        scales = {}
        for name in ("time_s", "force_right_n", "reaction_left_n",
                     "kinetic_energy_j", "elastic_energy_j", "external_work_j"):
            scales[name] = max(
                [abs(step[name]) for step in expected] + [1e-30])
        for name in ("x_m", "displacement_m", "velocity_m_s",
                     "acceleration_m_s2"):
            scales[f"node.{name}"] = max(
                [abs(node[name]) for step in expected for node in step["nodes"]]
                + [1e-30])
        for name in ("strain", "stress_pa"):
            scales[f"element.{name}"] = max(
                [abs(element[name]) for step in expected
                 for element in step["elements"]] + [1e-30])
        self.assertEqual(len(history), len(forces))
        for step, want in zip(history, expected):
            self.assertStepMatchesOracle(step, want, scales)
        self.assertEqual(history.times_s,
                         tuple(step.time_s for step in history))
        self.assertEqual(history.initial_step, history[0])
        self.assertEqual(history.final_step, history[-1])
        self.assertEqual(history.forces, tuple(forces))
        self.assertEqual(history.initial_displacements_m, initial_u)
        self.assertEqual(history.initial_velocities_m_s, initial_v)

    def test_single_element_initial_equilibrium_and_reaction(self):
        length, area, young, density = 2.0, 1.5e-3, 210e9, 7800.0
        bar = catory.DynamicBar([(length, area, young, density)])
        force = 120.0
        u0 = 2.0e-6
        stiffness = young * area / length
        mass = density * area * length
        acceleration = (force - stiffness * u0) / (mass / 3.0)
        reaction = (mass / 6.0) * acceleration - stiffness * u0
        step = bar.history(
            [force], 1.0e-4,
            initial_displacements={1: u0}).final_step
        self.assertEqual(step.number, 0)
        self.assertEqual(step.time_s, 0.0)
        self.assertEqual(step.force_right_n, force)
        self.assertClose(step.nodes[1].displacement_m, u0, abs(u0),
                         "initial displacement echo")
        self.assertClose(step.nodes[1].acceleration_m_s2, acceleration,
                         abs(acceleration), "initial acceleration")
        self.assertClose(step.reaction_left_n, reaction, abs(reaction),
                         "left reaction")
        self.assertClose(step.kinetic_energy_j, 0.0, 1.0, "kinetic energy")
        expected_elastic = 0.5 * stiffness * u0 * u0
        self.assertClose(step.elastic_energy_j, expected_elastic,
                         expected_elastic, "elastic energy")
        self.assertEqual(step.external_work_j, 0.0)
        self.assertEqual(step.nodes[0].displacement_m, 0.0)
        self.assertEqual(step.nodes[0].velocity_m_s, 0.0)
        self.assertEqual(step.nodes[0].acceleration_m_s2, 0.0)

    def test_resume_mid_history_reproduces_the_tail(self):
        elements = [(0.8, 1.2e-4, 190e9, 7800.0),
                    (1.1, 2.5e-4, 70e9, 2700.0)]
        bar = catory.DynamicBar(elements)
        forces = [0.0, 350.0, -125.0, 700.0, 260.0, -80.0, 0.0]
        dt_s = 2.0e-5
        full = bar.history(
            forces, dt_s,
            initial_displacements=[1.0e-6, -2.0e-6],
            initial_velocities=[0.02, -0.01])
        scales = {
            "reaction": max(abs(step.reaction_left_n) for step in full) or 1e-30,
            "kinetic": max(abs(step.kinetic_energy_j) for step in full) or 1e-30,
            "elastic": max(abs(step.elastic_energy_j) for step in full) or 1e-30,
            "displacement": max(
                abs(value) for step in full
                for value in step.node_displacements_m) or 1e-30,
            "velocity": max(
                abs(value) for step in full
                for value in step.node_velocities_m_s) or 1e-30,
            "acceleration": max(
                abs(value) for step in full
                for value in step.node_accelerations_m_s2) or 1e-30,
            "strain": max(
                abs(value) for step in full
                for value in step.element_strains) or 1e-30,
            "stress": max(
                abs(value) for step in full
                for value in step.element_stresses_pa) or 1e-30,
            "work": max(abs(step.external_work_j) for step in full) or 1e-30,
            "time": max(step.time_s for step in full) or 1e-30,
            "force": max(abs(step.force_right_n) for step in full) or 1e-30,
        }
        for resume_index in (1, 3, len(forces) - 2):
            with self.subTest(resume_index=resume_index):
                resumed = full.resume(resume_index)
                manual = bar.history(
                    forces[resume_index:], dt_s,
                    initial_displacements=full[resume_index].node_displacements_m,
                    initial_velocities=full[resume_index].node_velocities_m_s)
                self.assertEqual(len(resumed), len(forces) - resume_index)
                self.assertEqual(len(manual), len(resumed))
                for new_step, old_step in zip(resumed,
                                              full[resume_index:]):
                    self.assertEqual(new_step.number,
                                     old_step.number - resume_index)
                    self.assertClose(new_step.time_s,
                                     old_step.time_s
                                     - full[resume_index].time_s,
                                     scales["time"], "resumed time")
                    self.assertClose(new_step.force_right_n,
                                     old_step.force_right_n,
                                     scales["force"], "resumed force")
                    for name, scale in (
                            ("reaction_left_n", scales["reaction"]),
                            ("kinetic_energy_j", scales["kinetic"]),
                            ("elastic_energy_j", scales["elastic"])):
                        self.assertClose(getattr(new_step, name),
                                         getattr(old_step, name), scale,
                                         f"resumed {name}")
                    for new_node, old_node in zip(new_step.nodes,
                                                  old_step.nodes):
                        for name, scale in (
                                ("x_m", _geometry_scale(bar)),
                                ("displacement_m", scales["displacement"]),
                                ("velocity_m_s", scales["velocity"]),
                                ("acceleration_m_s2", scales["acceleration"])):
                            self.assertClose(getattr(new_node, name),
                                             getattr(old_node, name), scale,
                                             f"resumed node {new_node.index} {name}")
                    for new_element, old_element in zip(new_step.elements,
                                                        old_step.elements):
                        for name, scale in (
                                ("strain", scales["strain"]),
                                ("stress_pa", scales["stress"])):
                            self.assertClose(getattr(new_element, name),
                                             getattr(old_element, name), scale,
                                             f"resumed element {name}")
                    expected_work = (
                        old_step.external_work_j
                        - full[resume_index].external_work_j)
                    self.assertClose(new_step.external_work_j,
                                     expected_work, scales["work"],
                                     "resumed work")
                self.assertEqual(resumed[0].external_work_j, 0.0)
                self.assertEqual(resumed[0].time_s, 0.0)
                self.assertEqual(len(full), len(forces))
                with self.assertRaises(catory.ModelError):
                    full.resume(-1)
                with self.assertRaises(catory.ModelError):
                    full.resume(len(full))
                with self.assertRaises(catory.ModelError):
                    full.resume(True)

    def test_force_history_and_initial_field_forms(self):
        bar = catory.DynamicBar([(1.0, 1.0e-4, 210e9, 7800.0),
                                 (1.2, 2.0e-4, 70e9, 2700.0)])
        forces = (0.0, 250.0, -50.0)
        dt_s = 1.0e-4
        base = bar.history(
            (value for value in forces), dt_s,
            initial_displacements=(0.0, 1.0e-6, -2.0e-6),
            initial_velocities=(0.0, 0.01, -0.02))
        by_free = bar.history(
            forces, dt_s,
            initial_displacements=[1.0e-6, -2.0e-6],
            initial_velocities=[0.01, -0.02])
        by_mapping = bar.history(
            forces, dt_s,
            initial_displacements={2: -2.0e-6, 1: 1.0e-6, 0: 0.0},
            initial_velocities={2: -0.02, 1: 0.01})
        for other in (by_free, by_mapping):
            self.assertEqual(len(other), len(base))
            for left, right in zip(base, other):
                self.assertEqual(left, right)
        single = bar.history([100.0], dt_s)
        self.assertEqual(len(single), 1)
        self.assertEqual(single.final_step.external_work_j, 0.0)
        self.assertEqual(single.final_step.time_s, 0.0)
        self.assertEqual(single.initial_displacements_m, (0.0, 0.0, 0.0))
        with tempfile.TemporaryDirectory() as folder:
            written = bar.history(
                forces, dt_s,
                initial_displacements=[1.0e-6, -2.0e-6],
                workdir=folder)
            self.assertEqual(
                (Path(folder) / "model.txt").read_text(),
                bar.to_text(forces, dt_s,
                            initial_displacements=[1.0e-6, -2.0e-6]))
            self.assertTrue((Path(folder) / "results.txt").read_text().endswith("\n"))
            self.assertEqual(len(written), 3)

    def test_model_text_has_documented_lines(self):
        bar = catory.DynamicBar([(1.0, 1.0, 2.0, 3.0)])
        text = bar.to_text(
            (0.0, 5.0), 0.1,
            initial_displacements={1: 1.0e-6},
            initial_velocities=[2.0e-6])
        self.assertEqual(
            text,
            "dt 0.1\n"
            "element 1.0 1.0 2.0 3.0\n"
            "force 0.0\n"
            "force 5.0\n"
            "initial_displacement 1 1e-06\n"
            "initial_velocity 1 2e-06\n")

    def test_from_plastic_chain_transfers_only_geometry_and_elastic_moduli(self):
        first = catory.PlasticMaterial(210e9, 250e6, 2e9)
        second = catory.PlasticMaterial(70e9, 120e6, 0.0)
        chain = catory.PlasticChain([
            catory.ChainElement(0.8, 1.2e-4, first),
            catory.ChainElement(1.1, 2.5e-4, second),
        ])
        bar = catory.DynamicBar.from_plastic_chain(chain, [7800.0, 2700.0])
        self.assertEqual(len(bar.elements), 2)
        for got, want in zip(bar.node_positions_m, (0.0, 0.8, 1.9)):
            self.assertAlmostEqual(got, want, delta=1e-15)
        for element, source, density in zip(bar.elements, chain.elements,
                                           [7800.0, 2700.0]):
            self.assertEqual(element.length_m, source.length_m)
            self.assertEqual(element.area_m2, source.area_m2)
            self.assertEqual(element.young_pa, source.material.young_pa)
            self.assertEqual(element.density_kg_m3, density)
            self.assertAlmostEqual(element.volume_m3,
                                   source.length_m * source.area_m2, delta=1e-12)
            self.assertAlmostEqual(element.mass_kg, density * source.length_m
                                   * source.area_m2, delta=1e-9)
            self.assertAlmostEqual(element.axial_stiffness_n_m,
                                   source.material.young_pa * source.area_m2
                                   / source.length_m, delta=1e-6)
        direct = catory.DynamicBar([
            (0.8, 1.2e-4, 210e9, 7800.0),
            (1.1, 2.5e-4, 70e9, 2700.0),
        ])
        self.assertEqual(bar, direct)
        self.assertEqual(hash(bar), hash(direct))
        forces = [0.0, 100.0, 0.0]
        self.assertEqual(bar.to_text(forces, 1.0e-4),
                         direct.to_text(forces, 1.0e-4))
        # Yield stress and hardening are not transferred.
        other_chain = catory.PlasticChain([
            catory.ChainElement(0.8, 1.2e-4,
                                catory.PlasticMaterial(210e9, 999e6, 50e9)),
            catory.ChainElement(1.1, 2.5e-4,
                                catory.PlasticMaterial(70e9, 1e6, 0.0)),
        ])
        self.assertEqual(
            catory.DynamicBar.from_plastic_chain(other_chain, (7800.0, 2700.0)),
            bar)
        for bad_densities in ([7800.0], [7800.0, 2700.0, 1.0], [],
                              [7800.0, 0.0], [7800.0, -1.0],
                              [7800.0, math.nan], [7800.0, math.inf],
                              [7800.0, True], [7800.0, "2700"],
                              "7800", b"7800"):
            with self.subTest(densities=bad_densities):
                with self.assertRaises(catory.ModelError):
                    catory.DynamicBar.from_plastic_chain(chain, bad_densities)
        with self.assertRaises(catory.ModelError):
            catory.DynamicBar.from_plastic_chain("not a chain", [7800.0])
        with self.assertRaises(catory.ModelError):
            catory.DynamicBar.from_plastic_chain(chain, None)

    def test_history_objects_are_immutable_and_reusable(self):
        bar = catory.DynamicBar([(1.0, 1.0e-4, 210e9, 7800.0)])
        first = bar.history([0.0, 100.0], 1.0e-4)
        before_forces = first.forces
        before_steps = first.steps
        before_node = first[0].nodes[1]
        before_element = first[0].elements[0]
        second = bar.history([0.0, -100.0, 50.0], 1.0e-4)
        self.assertEqual(first.forces, before_forces)
        self.assertEqual(first.steps, before_steps)
        self.assertEqual(first[0].nodes[1], before_node)
        self.assertEqual(first[0].elements[0], before_element)
        self.assertEqual(len(first), 2)
        self.assertEqual(len(second), 3)
        self.assertEqual(list(first), list(first.steps))
        self.assertIs(first[0], first.steps[0])
        self.assertEqual(first[:1], before_steps[:1])
        self.assertEqual(hash(bar), hash(catory.DynamicBar(
            [(1.0, 1.0e-4, 210e9, 7800.0)])))
        for action in (
            lambda: setattr(bar, "elements", ()),
            lambda: setattr(bar.elements[0], "young_pa", 1.0),
            lambda: setattr(first, "steps", ()),
            lambda: setattr(first[0], "time_s", 1.0),
            lambda: setattr(first[0].nodes[1], "displacement_m", 1.0),
            lambda: setattr(first[0].elements[0], "strain", 1.0),
        ):
            with self.assertRaises(AttributeError):
                action()


class Inputs(Case):
    def test_element_and_bar_boundaries(self):
        bad_elements = [
            (0.0, 1.0, 1.0, 1.0), (-1.0, 1.0, 1.0, 1.0),
            (1.0, 0.0, 1.0, 1.0), (1.0, -1.0, 1.0, 1.0),
            (1.0, 1.0, 0.0, 1.0), (1.0, 1.0, -1.0, 1.0),
            (1.0, 1.0, 1.0, 0.0), (1.0, 1.0, 1.0, -1.0),
            (math.nan, 1.0, 1.0, 1.0), (1.0, math.inf, 1.0, 1.0),
            (1.0, 1.0, -math.inf, 1.0), (1.0, 1.0, 1.0, math.nan),
            (True, 1.0, 1.0, 1.0), ("1.0", 1.0, 1.0, 1.0),
            (1.0, True, 1.0, 1.0), (1.0, 1.0, True, 1.0),
            (1.0, 1.0, 1.0, True), (5e-324, 1.0, 1.0, 1.0),
            (1.0, 5e-324, 1.0, 1.0), (1.0, 1.0, 5e-324, 1.0),
            (1.0, 1.0, 1.0, 5e-324),
            (1e308, 10.0, 1.0, 1.0),      # volume overflow
            (1e-200, 1e-200, 1.0, 1.0),   # volume underflow to zero
        ]
        for arguments in bad_elements:
            with self.subTest(arguments=arguments):
                with self.assertRaises(catory.ModelError):
                    catory.DynamicElement(*arguments)
        bad_bars = [
            [], (), "", b"x", 1, None,
            [(1.0, 1.0, 1.0)],           # wrong arity
            [(1.0, 1.0, 1.0, 1.0, 1.0)],
            ["not an element"],
            [(1e308, 1.0, 1.0, 1.0), (1e308, 1.0, 1.0, 1.0)],  # length overflow
            [(1e16, 1.0, 1.0, 1.0), (1.0, 1.0, 1.0, 1.0)],      # no position increase
        ]
        for elements in bad_bars:
            with self.subTest(elements=elements):
                with self.assertRaises(catory.ModelError):
                    catory.DynamicBar(elements)
        bar = catory.DynamicBar((item for item in [
            catory.DynamicElement(1.0, 1.0, 2.0, 3.0)]))
        self.assertEqual(bar.node_count, 2)
        self.assertEqual(bar.node_positions_m, (0.0, 1.0))

    def test_force_step_and_initial_field_boundaries(self):
        bar = catory.DynamicBar([(1.0, 1.0, 2.0, 3.0),
                                 (1.5, 2.0, 4.0, 5.0)])
        bad_times = [0.0, -1.0, math.nan, math.inf, -math.inf, True,
                     "0.1", 5e-324]
        for dt_s in bad_times:
            with self.subTest(dt_s=dt_s):
                with self.assertRaises(catory.ModelError):
                    bar.to_text([0.0], dt_s)
        bad_forces = [[], (), "", b"0", 1, None, [math.nan], [math.inf],
                      [-math.inf], [True], ["0"], [5e-324], [0.0, math.nan],
                      (value for value in [])]
        for forces in bad_forces:
            with self.subTest(forces=forces):
                with self.assertRaises(catory.ModelError):
                    bar.to_text(forces, 1.0e-4)
        bad_displacements = [
            [], [0.0], "0 0", b"0", 0,
            {0: 1.0e-6}, {-1: 0.0}, {3: 0.0}, {True: 0.0}, {"1": 0.0},
            {1: math.nan}, {1: math.inf}, {1: True}, {1: "0"},
            {1: 5e-324}, [1.0e-6, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0],
            [True, 0.0], [0.0, 5e-324],
        ]
        for values in bad_displacements:
            with self.subTest(displacements=values):
                with self.assertRaises(catory.ModelError):
                    bar.to_text([0.0], 1.0e-4, initial_displacements=values)
                with self.assertRaises(catory.ModelError):
                    bar.history([0.0], 1.0e-4,
                                initial_displacements=values,
                                binary="/nonexistent/dynamics")
        bad_velocities = [
            [0.0], {0: 0.01}, {3: 0.0}, {2: math.nan},
            [math.inf, 0.0], "0 0", [0.0, 0.0, 0.0, 0.0],
        ]
        for values in bad_velocities:
            with self.subTest(velocities=values):
                with self.assertRaises(catory.ModelError):
                    bar.to_text([0.0], 1.0e-4, initial_velocities=values)
                with self.assertRaises(catory.ModelError):
                    bar.history([0.0], 1.0e-4,
                                initial_velocities=values,
                                binary="/nonexistent/dynamics")
        # Invalid inputs are rejected before looking for the binary.
        with self.assertRaises(catory.ModelError):
            bar.history([], 1.0e-4, binary="/nonexistent/dynamics")
        with self.assertRaises(catory.ModelError):
            bar.history([0.0], 0.0, binary="/nonexistent/dynamics")
        with self.assertRaises(catory.BinaryNotFoundError) as caught:
            bar.history([0.0], 1.0e-4, binary="/nonexistent/dynamics")
        self.assertIn("binary argument", str(caught.exception))

    def test_solver_failures_and_real_binary_failure(self):
        bar = catory.DynamicBar([(1.0, 1.0, 2.0, 3.0)])
        with tempfile.TemporaryDirectory() as folder:
            fake = self._fake(folder,
                              "import sys\n"
                              "sys.stderr.write('dynamics: line 1: bad model\\n')\n"
                              "sys.exit(2)\n")
            with self.assertRaises(catory.InputRejected) as caught:
                bar.history([0.0], 0.1, binary=fake)
            self.assertEqual(caught.exception.returncode, 2)
            self.assertEqual(caught.exception.input_line,
                             bar.to_text([0.0], 0.1).splitlines()[0])
            self.assertIn("bad model", caught.exception.stderr)

            fake = self._fake(folder,
                              "import sys\n"
                              "sys.stderr.write('dynamics: step 1: boom\\n')\n"
                              "sys.exit(1)\n")
            with self.assertRaises(catory.SolveFailed) as caught:
                bar.history([0.0], 0.1, binary=fake)
            self.assertEqual(caught.exception.returncode, 1)
            self.assertIn("boom", caught.exception.stderr)

            fake = self._fake(folder, "import time\ntime.sleep(2)\n")
            with self.assertRaises(catory.SolverError) as caught:
                bar.history([0.0], 0.1, binary=fake, timeout=0.05)
            self.assertIsNone(caught.exception.returncode)

        # Extreme but individually valid values fail inside the real binary.
        overflow = catory.DynamicBar([(1.0, 1.0, 1e308, 1.0)])
        with self.assertRaises(catory.SolveFailed) as caught:
            overflow.history([1e308], 1.0)
        self.assertEqual(caught.exception.returncode, 1)
        self.assertIn("initial acceleration", caught.exception.stderr)


class OutputChecks(Case):
    @classmethod
    def setUpClass(cls):
        cls.bar = catory.DynamicBar([
            (1.0, 1.0e-4, 210e9, 7800.0),
            (1.2, 2.0e-4, 70e9, 2700.0),
        ])
        cls.forces = [0.0, 500.0, -200.0]
        cls.dt_s = 1.0e-4
        cls.initial_displacements = {1: 1.0e-6}
        cls.initial_velocities = {2: 0.01}
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.history = cls.bar.history(
            cls.forces, cls.dt_s,
            initial_displacements=cls.initial_displacements,
            initial_velocities=cls.initial_velocities,
            workdir=cls.tmp.name)
        cls.good = (Path(cls.tmp.name) / "results.txt").read_text()
        cls.records = [
            line for line in cls.good.splitlines()
            if line and not line.startswith("#")
        ]

    def _reply(self, records):
        return "\n".join(records) + "\n"

    def _mutated(self, index, replacement):
        records = list(self.records)
        if replacement is None:
            del records[index]
        else:
            records[index] = replacement
        return self._reply(records)

    def _tokens(self, index):
        return self.records[index].split()

    def _changed_token(self, index, token_index, value):
        tokens = self._tokens(index)
        tokens[token_index] = value
        return " ".join(tokens)

    def _assert_bad(self, folder, reply, label):
        with self.subTest(case=label):
            fake = self._reply_fake(folder, reply)
            with self.assertRaises(catory.OutputError):
                self.bar.history(
                    self.forces, self.dt_s,
                    initial_displacements=self.initial_displacements,
                    initial_velocities=self.initial_velocities,
                    binary=fake)

    def test_blank_lines_and_comments_are_skipped(self):
        records = []
        for index, line in enumerate(self.records):
            if index in (2, 7):
                records.append("")
                records.append("# inserted comment")
            records.append(line)
        text = "\n".join(records) + "\n"
        with tempfile.TemporaryDirectory() as folder:
            fake = self._reply_fake(folder, text)
            history = self.bar.history(
                self.forces, self.dt_s,
                initial_displacements=self.initial_displacements,
                initial_velocities=self.initial_velocities,
                binary=fake)
        self.assertEqual(len(history), len(self.history))
        self.assertEqual(history.final_step, self.history.final_step)

    def test_malformed_replies_are_errors(self):
        step0, step1 = 0, 6
        node0, node1_line, node2_line = 1, 2, 3
        element0, element1_line = 4, 5
        cases = {
            "empty": "",
            "comments only": "# no numeric records\n",
            "truncated without newline": self.good[:-1],
            "truncated record": self.good[:-20] + "\n",
            "missing step record": self._mutated(step0, None),
            "missing node record": self._mutated(node1_line, None),
            "missing element record": self._mutated(element1_line, None),
            "extra record": self._reply(self.records + [self.records[0]]),
            "trailing garbage": self.good + "garbage\n",
            "wrong step keyword": self._changed_token(step0, 0, "Step"),
            "wrong node keyword": self._changed_token(node0, 0, "Node"),
            "wrong element keyword": self._changed_token(element0, 0, "Element"),
            "step too few tokens": " ".join(self._tokens(step0)[:-1]),
            "step too many tokens": self.records[step0] + " extra",
            "node too few tokens": " ".join(self._tokens(node0)[:-1]),
            "node too many tokens": self.records[node0] + " extra",
            "element too few tokens": " ".join(self._tokens(element0)[:-1]),
            "element too many tokens": self.records[element0] + " extra",
            "step leading zero": self._changed_token(step0, 1, "00"),
            "step out of order": self._changed_token(step1, 1, "2"),
            "node step out of order": self._changed_token(node0, 1, "1"),
            "node index out of order": self._changed_token(node0, 2, "1"),
            "node index leading zero": self._changed_token(node0, 2, "01"),
            "element step out of order": self._changed_token(element0, 1, "1"),
            "element index out of order":
                self._changed_token(element0, 2, "1"),
            "non numeric time": self._changed_token(step0, 2, "abc"),
            "nan force": self._changed_token(step0, 3, "nan"),
            "inf reaction": self._changed_token(step0, 4, "inf"),
            "non numeric node x": self._changed_token(node0, 3, "abcd"),
            "nan node u": self._changed_token(node0, 4, "nan"),
            "inf node v": self._changed_token(node0, 5, "inf"),
            "non numeric node a": self._changed_token(node0, 6, "x"),
            "nan strain": self._changed_token(element0, 3, "nan"),
            "inf stress": self._changed_token(element0, 4, "inf"),
            "negative residual": self._changed_token(step0, 5, "-1.0"),
            "negative kinetic": self._changed_token(step0, 6, "-1.0"),
            "negative elastic": self._changed_token(step0, 7, "-1.0"),
            "wrong time": self._changed_token(step0, 2, "0.001"),
            "wrong force echo": self._changed_token(step0, 3, "1.0"),
            "wrong node position": self._changed_token(node0, 3, "0.5"),
            "fixed node displacement": self._changed_token(node0, 4, "1e-6"),
            "fixed node velocity": self._changed_token(node0, 5, "1e-6"),
            "fixed node acceleration": self._changed_token(node0, 6, "1e-6"),
            "initial displacement mismatch":
                self._changed_token(node1_line, 4, "2e-6"),
            "initial velocity mismatch":
                self._changed_token(node2_line, 5, "0.02"),
            "element strain mismatch":
                self._changed_token(element0, 3, "1e-5"),
            "element stress mismatch":
                self._changed_token(element0, 4, "999.0"),
            "kinetic total mismatch": self._changed_token(step0, 6, "1.0"),
            "elastic total mismatch": self._changed_token(step0, 7, "1.0"),
            "work at step zero": self._changed_token(step0, 8, "1e-3"),
            "work recurrence mismatch": self._changed_token(step1, 8, "1e-3"),
            "left reaction mismatch": self._changed_token(step1, 4, "999.0"),
            "residual mismatch": self._changed_token(step1, 5, "0.01"),
            "trapezoidal work sign mismatch":
                self._changed_token(step1, 8, "-1e-3"),
        }
        with tempfile.TemporaryDirectory() as folder:
            for label, reply in cases.items():
                self._assert_bad(folder, reply, label)

    def test_work_energy_balance_is_checked_independently(self):
        # Change a nodal velocity and keep the reported kinetic total consistent
        # with the nodal values; work recurrence is untouched but the balance
        # W = (T + U) - (T0 + U0) no longer holds.
        step_line = 6
        last_node_line = 9
        records = list(self.records)
        node_tokens = records[last_node_line].split()
        node_tokens[5] = repr(float(node_tokens[5]) + 1.0)
        records[last_node_line] = " ".join(node_tokens)
        all_nodes = {}
        for line in records[7:10]:
            tokens = line.split()
            all_nodes[int(tokens[2])] = (float(tokens[4]), float(tokens[5]))
        masses = [element.density_kg_m3 * element.volume_m3
                  for element in self.bar.elements]
        kinetic = 0.0
        for index, mass in enumerate(masses):
            left = all_nodes[index][1]
            right = all_nodes[index + 1][1]
            kinetic += (mass / 6.0) * (left * left + left * right + right * right)
        step_tokens = records[step_line].split()
        step_tokens[6] = repr(kinetic)
        records[step_line] = " ".join(step_tokens)
        reply = self._reply(records)
        with tempfile.TemporaryDirectory() as folder:
            fake = self._reply_fake(folder, reply)
            with self.assertRaisesRegex(catory.OutputError,
                                        "work-energy balance"):
                self.bar.history(
                    self.forces, self.dt_s,
                    initial_displacements=self.initial_displacements,
                    initial_velocities=self.initial_velocities,
                    binary=fake)


class Example(Case):
    def test_example_writes_valid_vtu(self):
        script = PACKAGE / "examples" / "dynamic_bar.py"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "dynamic_bar.vtu"
            env = os.environ.copy()
            env["PYTHONPATH"] = (
                str(PACKAGE) + os.pathsep + env.get("PYTHONPATH", ""))
            done = subprocess.run(
                [sys.executable, str(script), str(path)],
                capture_output=True, text=True, timeout=120, env=env)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("final work-energy balance error", done.stdout)
            self.assertTrue(path.is_file())
            root = ET.parse(path).getroot()
            self.assertEqual(root.tag, "VTKFile")
            piece = root.find("./UnstructuredGrid/Piece")
            self.assertIsNotNone(piece)
            self.assertEqual(piece.get("NumberOfPoints"), "3")
            self.assertEqual(piece.get("NumberOfCells"), "2")
            names = {
                array.get("Name")
                for array in root.iter("DataArray")
                if array.get("Name") is not None
            }
            for name in ("displacement_m", "velocity_m_s",
                         "acceleration_m_s2", "strain", "stress_Pa",
                         "connectivity", "offsets", "types"):
                self.assertIn(name, names)
            points = root.find(".//Points/DataArray")
            self.assertEqual(len(points.text.split()), 9)
            connectivity = root.find(
                ".//Cells/DataArray[@Name='connectivity']")
            self.assertEqual(connectivity.text.split(), ["0", "1", "1", "2"])


if __name__ == "__main__":
    unittest.main()
