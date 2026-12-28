"""End-to-end tests of plane T3 nodal Coulomb friction through Python.

The independent rational oracle uses the triangle (0,0), (0,1), (1,1),
top edge clamped, E = 1000 Pa, nu = 0, thickness 1 m, bottom node (0,0)
with contact gap 0.2 m and mu = 0.25 under (200, -400) N scaled by each
fraction. The free node has diagonal stiffness (250, 500) N/m, so at each
fraction f the normal reaction is N = max(0, 400 f - 100), the tangential
effort projects 250 x_previous - 200 f onto [-mu N, mu N], and
x = (200 f + T) / 250, y = (-400 f + N) / 500. All oracle arithmetic uses
exact Fractions, independent of the Blood solver.
"""

import json
import math
import os
import stat
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
DATA = Path(__file__).resolve().parent / "data"
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory import engine as engine_module  # noqa: E402

REL = 1e-8
FRACTIONS = (0.125, 0.25, 0.5, 1.0, 0.75, 0.5, 0.375, 0.0)
GAP_M = 0.2
MU = 0.25


def oracle_cycle(fractions=FRACTIONS):
    """Exact rational contact path for the documented reference triangle."""
    last = Fraction(0)
    work = Fraction(0)
    rows = []
    for step, fraction in enumerate(fractions, 1):
        f = Fraction(str(float(fraction)))
        n = max(Fraction(0), 400 * f - 100)
        t = max(-n / 4, min(n / 4, 250 * last - 200 * f))
        if n == 0:
            t = Fraction(0)
        x = (200 * f + t) / 250
        y = (-400 * f + n) / 500
        if n == 0:
            status = "open"
            slip = Fraction(0)
            dissipation = Fraction(0)
        elif x == last:
            status = "stick"
            slip = Fraction(0)
            dissipation = Fraction(0)
        elif x > last:
            status = "slip_pos"
            slip = x - last
            dissipation = -t * slip
        else:
            status = "slip_neg"
            slip = x - last
            dissipation = -t * slip
        work += dissipation
        rows.append({
            "step": step,
            "fraction": float(f),
            "x": x,
            "y": y,
            "normal_N": n,
            "tangential_N": t,
            "clearance_M": Fraction(1, 5) + y,
            "status": status,
            "slip_M": slip,
            "dissipation_J": dissipation,
            "cumulative_dissipation_J": work,
            "active": 0 if n == 0 else 1,
            "open": 1 if n == 0 else 0,
            "stick": 1 if status == "stick" else 0,
            "slip_count": 1 if status in ("slip_pos", "slip_neg") else 0,
            "max_penetration_M": max(Fraction(0), -(Fraction(1, 5) + y)),
            "max_slip_M": abs(slip),
        })
        last = x
    return rows


def make_reference_model(fractions=FRACTIONS, frictions=None):
    mesh = catory.Mesh(
        [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0)],
        [(0, 2, 1)])
    if frictions is None:
        instance = catory.PlaneModel(
            mesh, 1000.0, 0.0, 1.0, fractions=fractions)
        instance.clamp(1)
        instance.clamp(2)
        instance.friction(0, gap_m=GAP_M, mu=MU)
        instance.force(0, fx=200.0, fy=-400.0)
    else:
        instance = catory.PlaneModel(
            mesh, 1000.0, 0.0, 1.0, fractions=fractions,
            frictions=frictions)
        instance.clamp(1)
        instance.clamp(2)
        instance.force(0, fx=200.0, fy=-400.0)
    return instance, mesh


def make_slide_model(fractions=(1.0, 2.0, 1.0)):
    mesh = catory.Mesh([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)],
                       [(0, 1, 2)])
    model = catory.PlaneModel(mesh, 1000.0, 0.3, 0.1, fractions=fractions)
    model.fix(1, ux=-0.1, uy=0.0)
    model.fix(2, ux=0.0, uy=0.0)
    model.friction(0, gap=0.0, mu=0.1)
    model.force(0, fy=-10.0)
    return model, mesh


def read_vtu(path):
    piece = ET.parse(path).getroot().find("UnstructuredGrid/Piece")
    arrays = {}
    for array in piece.iter("DataArray"):
        width = int(array.get("NumberOfComponents", 1))
        arrays[array.get("Name")] = (
            width, [float(value) for value in array.text.split()])
    return piece, arrays


class Close(unittest.TestCase):
    def close(self, got, want, scale=None, rel=REL):
        want_value = float(want)
        size = max(abs(got), abs(want_value), 1.0 if scale is None else scale)
        self.assertLessEqual(
            abs(got - want_value), rel * max(size, 1e-300),
            f"got {got!r}, want {want_value!r}, scale {size!r}")


class RationalCycleOracle(Close):
    def check_records(self, result, fractions):
        rows = oracle_cycle(fractions)
        self.assertIsInstance(result.fraction_history, tuple)
        self.assertIs(result.fractions, result.fraction_history)
        self.assertEqual(len(result.fraction_history), len(rows))
        for record, row in zip(result.fraction_history, rows):
            self.assertIsInstance(record, catory.FrictionFractionRecord)
            self.assertEqual(record.step, row["step"])
            self.close(record.fraction, row["fraction"])
            self.assertEqual(record.active, row["active"])
            self.assertEqual(record.open, row["open"])
            self.assertEqual(record.stick, row["stick"])
            self.assertEqual(record.slip, row["slip_count"])
            self.assertEqual(record.slip_count, record.slip)
            self.assertEqual(record.incremental_dissipation_J,
                             record.dissipation_J)
            self.assertGreater(record.active_set_iterations, 0)
            self.assertGreaterEqual(record.accepted_residual_norm, 0.0)
            self.assertLessEqual(record.accepted_residual_norm, 1e-8)
            self.close(record.dissipation_J, row["dissipation_J"], scale=20.0)
            self.close(record.cumulative_dissipation_J,
                       row["cumulative_dissipation_J"], scale=20.0)
            self.close(record.max_penetration_M,
                       row["max_penetration_M"], scale=1.0)
            self.close(record.max_slip_M, row["max_slip_M"], scale=1.0)
            # Only zero-valued prescribed dofs exist here: the driven
            # reaction resultants stay zero while N and T may be large.
            self.assertEqual(record.sum_rx_N, 0.0)
            self.assertEqual(record.sum_fy_N, 0.0)
            self.assertEqual(len(record.nodes), 1)
            node = record.nodes[0]
            self.assertIsInstance(node, catory.FrictionNodeRecord)
            self.assertEqual(node.node, 0)
            self.assertEqual(node.status, row["status"])
            self.close(node.normal_N, row["normal_N"], scale=300.0)
            self.close(node.tangential_N, row["tangential_N"], scale=75.0)
            self.close(node.clearance_M, row["clearance_M"], scale=1.0)
            self.close(node.slip_M, row["slip_M"], scale=1.0)
            self.close(node.dissipation_J, row["dissipation_J"], scale=20.0)
            self.assertEqual(node.is_open, row["status"] == "open")
            self.assertEqual(node.is_sticking, row["status"] == "stick")
            self.assertEqual(node.is_sliding,
                             row["status"] in ("slip_pos", "slip_neg"))
            # Clearance equals gap + uy of the solved displacement at this
            # fraction only for the final stdout state; the final fraction is
            # zero here, so the final displacement is exactly the reference.
        # The final stdout displacement is the free node position of the last
        # oracle row; the two clamped top nodes stay at zero.
        last = rows[-1]
        self.close(result.displacement[0][0], float(last["x"]), scale=1.0)
        self.close(result.displacement[0][1], float(last["y"]), scale=1.0)
        for node in (1, 2):
            self.close(result.displacement[node][0], 0.0, scale=1.0)
            self.close(result.displacement[node][1], 0.0, scale=1.0)
        if fractions and float(fractions[-1]) == 0.0:
            # The final zero fraction returns the stress-free reference state.
            for stress in result.stress:
                for value in stress:
                    self.close(value, 0.0, scale=1.0)
        return rows

    def test_cycle_reversal_matches_rational_oracle_both_solvers(self):
        for direct in (False, True):
            with self.subTest(direct=direct):
                model, mesh = make_reference_model()
                result = model.solve(direct=direct)
                self.assertEqual(result.method, "ldlt" if direct else "cg")
                rows = self.check_records(result, FRACTIONS)
                self.assertEqual(result.fraction_history[0].nodes[0].status,
                                 "open")
                self.assertEqual(result.fraction_history[2].nodes[0].status,
                                 "slip_pos")
                self.assertEqual(result.fraction_history[4].nodes[0].status,
                                 "stick")
                self.assertEqual(result.fraction_history[6].nodes[0].status,
                                 "slip_neg")
                self.assertLess(
                    result.fraction_history[6].nodes[0].slip_M, 0.0)
                self.assertEqual(rows[-1]["cumulative_dissipation_J"],
                                 Fraction(155, 8))

    def test_repeated_and_ordered_fractions_are_preserved(self):
        for fractions in ((0.5, 1.0, 0.5, 0.0), (0.5, 0.5),
                          (0.75, 0.5), (0.25, 0.75)):
            with self.subTest(fractions=fractions):
                model, _ = make_reference_model(fractions)
                result = model.solve()
                self.check_records(result, fractions)
                self.assertEqual(
                    [record.fraction for record in result.fraction_history],
                    [float(value) for value in fractions])
                self.assertEqual(
                    [record.step for record in result.fraction_history],
                    list(range(1, len(fractions) + 1)))
                # A repeated fraction remains a separate accepted step.
                if fractions == (0.5, 0.5):
                    self.assertEqual(result.fraction_history[0].fraction, 0.5)
                    self.assertEqual(result.fraction_history[1].fraction, 0.5)
                    self.assertEqual(result.fraction_history[1].step, 2)

    def test_single_step_without_fractions_and_constructor_mapping(self):
        model, _ = make_reference_model(
            fractions=None, frictions={0: (GAP_M, MU)})
        self.assertEqual(model.frictions, {0: (GAP_M, MU)})
        for direct in (False, True):
            with self.subTest(direct=direct):
                result = model.solve(direct=direct)
                rows = oracle_cycle((1.0,))
                self.assertEqual(len(result.fraction_history), 1)
                record = result.fraction_history[0]
                row = rows[0]
                self.assertEqual(record.fraction, 1.0)
                self.assertEqual(record.step, 1)
                self.assertEqual(record.nodes[0].status, row["status"])
                self.close(record.nodes[0].normal_N, row["normal_N"],
                           scale=300.0)
                self.close(record.nodes[0].tangential_N,
                           row["tangential_N"], scale=75.0)
                self.close(record.nodes[0].clearance_M,
                           row["clearance_M"], scale=1.0)
                self.close(record.dissipation_J, row["dissipation_J"],
                           scale=20.0)
                self.close(result.displacement[0][0],
                           float(row["x"]), scale=1.0)
                self.close(result.displacement[0][1],
                           float(row["y"]), scale=1.0)
                # The free contact node prints near-zero stdout reactions:
                # contact efforts are external loads, not support reactions.
                self.close(result.reaction[0][0], 0.0, scale=600.0, rel=1e-8)
                self.close(result.reaction[0][1], 0.0, scale=600.0, rel=1e-8)

    def test_support_reaction_is_not_contact_effort(self):
        # Driven x support: nonzero `sum_rx_N` while contact node is free.
        for direct in (False, True):
            with self.subTest(direct=direct):
                model, _ = make_slide_model()
                result = model.solve(direct=direct)
                self.assertEqual(len(result.fraction_history), 3)
                for record in result.fraction_history:
                    node = record.nodes[0]
                    self.assertEqual(node.node, 0)
                    self.assertGreater(node.normal_N, 0.0)
                    self.assertNotAlmostEqual(record.sum_fy_N, node.normal_N,
                                              delta=1.0)
                last = result.fraction_history[-1]
                node = last.nodes[0]
                self.assertEqual(node.status, "slip_pos")
                self.assertLess(node.tangential_N, 0.0)
                self.assertGreater(node.slip_M, 0.0)
                self.assertGreater(last.cumulative_dissipation_J, 0.0)
                # sum_rx_N is the driven support reaction and matches stdout;
                # it is not the tangential contact effort T.
                self.close(last.sum_rx_N, result.reaction[1][0], scale=5.0)
                self.assertGreater(abs(last.sum_rx_N - node.tangential_N),
                                   0.05)
                self.assertEqual(last.sum_fy_N, 0.0)
                self.assertGreater(abs(result.reaction[1][1]), 0.1)
                # The contact node itself is free: its support reaction is
                # near zero although N and T are not.
                self.close(result.reaction[0][0], 0.0, scale=20.0, rel=1e-8)
                self.close(result.reaction[0][1], 0.0, scale=20.0, rel=1e-8)


class ModelApiAndErrors(Close):
    def test_text_serialization_idempotence_and_input_errors(self):
        mesh = catory.Mesh([(0.0, 0.0), (0.0, 1.0), (1.0, 1.0)],
                           [(0, 2, 1)])
        model = catory.PlaneModel(mesh, 1000.0, 0.0, 1.0)
        model.friction(0, gap=GAP_M, mu=MU)
        lines = model.to_text().splitlines()
        self.assertIn("friction 1 0.2 0.25", lines)
        self.assertEqual(model.frictions, {0: (GAP_M, MU)})
        self.assertEqual(model.friction_nodes, (0,))
        before = model.to_text()
        # Same condition through the other keyword and alias is idempotent.
        model.friction(0, gap_m=GAP_M, mu=MU)
        model.add_friction(0, GAP_M, MU)
        self.assertEqual(model.to_text(), before)
        self.assertEqual(model.to_text().count("friction "), 1)
        # Conflicting or invalid calls leave the model unchanged.
        for call in (
                lambda: model.friction(0, gap=0.1, mu=MU),
                lambda: model.friction(0, gap=GAP_M, mu=0.5),
                lambda: model.friction(0, -0.1, 0.25),
                lambda: model.friction(0, 0.1, -0.1),
                lambda: model.friction(0, math.nan, 0.25),
                lambda: model.friction(0, 0.1, math.inf),
                lambda: model.friction(0, "0.1", 0.25),
                lambda: model.friction(0, gap=0.1),
                lambda: model.friction(0, gap=0.1, mu=0.2, gap_m=0.1),
                lambda: model.friction(0, (0.1, 0.2)),
                lambda: model.friction(99, 0.1, 0.2),
                lambda: model.friction((), 0.1, 0.2),
        ):
            with self.subTest(call=call), self.assertRaises(catory.ModelError):
                call()
            self.assertEqual(model.to_text(), before)
        self.assertEqual(model.frictions, {0: (GAP_M, MU)})

    def test_constructor_sequence_and_group_forms(self):
        mesh = catory.Mesh([(0.0, 0.0), (0.0, 1.0), (1.0, 1.0)],
                           [(0, 2, 1)])
        a = catory.PlaneModel(mesh, 1000.0, 0.0, 1.0,
                              frictions=[(0, GAP_M, MU)])
        b = catory.PlaneModel(mesh, 1000.0, 0.0, 1.0,
                              frictions=[(0, (GAP_M, MU))])
        c = catory.PlaneModel(mesh, 1000.0, 0.0, 1.0,
                              frictions={0: (GAP_M, MU)})
        for model in (a, b, c):
            self.assertIn("friction 1 0.2 0.25", model.to_text().splitlines())
        for bad in ([("node", 0.1)], [("node", 0.1, 0.2, 0.3)],
                    "0 0.1 0.2", {"0": (0.1,)},
                    {0: (-1.0, 0.2)}, {0: (0.1, -0.2)}):
            with self.subTest(bad=bad), self.assertRaises(catory.ModelError):
                catory.PlaneModel(mesh, 1000.0, 0.0, 1.0, frictions=bad)

    def test_gmsh_node_groups_and_materials_compose(self):
        mesh, groups = catory.read_gmsh(DATA / "series_2d_v41.msh")
        for use_constructor in (False, True):
            with self.subTest(use_constructor=use_constructor):
                model = catory.PlaneModel(
                    mesh, 200.0, 0.0, 1.0, fractions=(0.5,),
                    frictions={g: (0.0, 0.2) for g in ("bottom",)}
                    if use_constructor else None)
                model.assign_material(
                    groups["stiff"], catory.Material(young=200.0, poisson=0.0))
                model.assign_material(
                    groups["soft"], catory.Material(young=100.0, poisson=0.0))
                if not use_constructor:
                    model.friction("bottom", gap_m=0.0, mu=0.2)
                model.fix("top", uy=0.0)
                model.fix(5, ux=0.0)
                model.force(2, fy=-1.0)
                lines = model.to_text().splitlines()
                self.assertIn("material_element 1 200.0 0.0", lines)
                self.assertIn("material_element 8 100.0 0.0", lines)
                friction_lines = [line for line in lines
                                  if line.startswith("friction ")]
                self.assertEqual(
                    friction_lines,
                    [f"friction {node + 1} 0.0 0.2" for node in range(5)])
                result = model.solve()
                self.assertEqual(len(result.fraction_history), 1)
                record = result.fraction_history[0]
                self.assertEqual([node.node for node in record.nodes],
                                 [0, 1, 2, 3, 4])
                self.assertEqual(record.open + record.active, 5)
                for node in record.nodes:
                    self.assertIn(node.status,
                                  ("open", "stick", "slip_pos", "slip_neg"))
                    self.assertGreaterEqual(node.normal_N, 0.0)

    def test_friction_node_limit_and_atomic_rejection(self):
        mesh = catory.rectangle(1.0, 1.0, 12, 10)
        self.assertGreater(len(mesh.points), 128)
        model = catory.PlaneModel(mesh, 1000.0, 0.0, 1.0)
        model.friction(range(128), 0.0, 0.2)
        self.assertEqual(len(model.frictions), 128)
        before = model.to_text()
        with self.assertRaises(catory.ModelError) as caught:
            model.friction(128, 0.0, 0.2)
        self.assertIn("128", str(caught.exception))
        self.assertEqual(model.to_text(), before)
        with self.assertRaises(catory.ModelError) as caught:
            catory.PlaneModel(mesh, 1000.0, 0.0, 1.0,
                              frictions={node: (0.0, 0.2)
                                         for node in range(129)})
        self.assertIn("128", str(caught.exception))

    def test_incompatibilities_and_fix_conflicts_are_explicit(self):
        mesh = catory.Mesh([(0.0, 0.0), (0.0, 1.0), (1.0, 1.0)],
                           [(0, 2, 1)])
        # hyperelastic <-> friction in both directions, atomically.
        with self.assertRaises(catory.ModelError) as caught:
            catory.PlaneModel(mesh, 1000.0, 0.0, 1.0, hyperelastic=True,
                              frictions={0: (0.0, 0.2)})
        self.assertIn("friction", str(caught.exception))
        self.assertIn("hyperelastic", str(caught.exception))
        hyper = catory.PlaneModel(mesh, 1000.0, 0.0, 1.0, hyperelastic=True)
        before = hyper.to_text()
        with self.assertRaises(catory.ModelError):
            hyper.friction(0, 0.0, 0.2)
        self.assertEqual(hyper.to_text(), before)
        hyper.hyperelastic = False
        hyper.friction(0, 0.0, 0.2)
        before = hyper.to_text()
        with self.assertRaises(catory.ModelError):
            hyper.hyperelastic = True
        self.assertEqual(hyper.to_text(), before)
        self.assertFalse(hyper.hyperelastic)

        # plastic <-> friction through constructor, setter and overrides.
        with self.assertRaises(catory.ModelError) as caught:
            catory.PlaneModel(mesh, 1000.0, 0.0, 1.0, plastic=(100.0, 0.0),
                              frictions={0: (0.0, 0.2)})
        self.assertIn("friction", str(caught.exception))
        self.assertIn("plastic", str(caught.exception))
        plastic = catory.PlaneModel(mesh, 1000.0, 0.0, 1.0,
                                    plastic=(100.0, 0.0))
        before = plastic.to_text()
        with self.assertRaises(catory.ModelError):
            plastic.friction(0, 0.0, 0.2)
        self.assertEqual(plastic.to_text(), before)
        friction = catory.PlaneModel(mesh, 1000.0, 0.0, 1.0)
        friction.friction(0, 0.0, 0.2)
        before = friction.to_text()
        for call in (
                lambda: setattr(friction, "plastic", (100.0, 0.0)),
                lambda: friction.plastic_element(0, (100.0, 0.0)),
                lambda: friction.assign_plastic(
                    mesh.cell_group([0]), (100.0, 0.0))):
            with self.subTest(call=call), self.assertRaises(catory.ModelError):
                call()
            self.assertEqual(friction.to_text(), before)
        friction.plastic = None
        self.assertEqual(friction.to_text(), before)

        # thermal expansion <-> friction in both directions, atomically.
        thermal = catory.ThermalResult(
            mesh=mesh, temperature=[0.0] * len(mesh.points),
            reaction=[0.0] * len(mesh.points), flux=[],
            temperature_unit="K", iterations=0, residual=0.0,
            energy={}, method="cg", factor_bytes=0)
        before = friction.to_text()
        with self.assertRaises(catory.ModelError) as caught:
            friction.thermal_expansion(thermal, alpha=1e-5, reference=0.0)
        self.assertIn("friction", str(caught.exception))
        self.assertIn("expansion", str(caught.exception))
        self.assertEqual(friction.to_text(), before)
        expanded = catory.PlaneModel(mesh, 1000.0, 0.0, 1.0)
        expanded.thermal_expansion(thermal, alpha=1e-5, reference=0.0)
        before = expanded.to_text()
        with self.assertRaises(catory.ModelError):
            expanded.friction(0, 0.0, 0.2)
        self.assertEqual(expanded.to_text(), before)

        # A friction node cannot carry a fix on x or y, before or after.
        fixed_first = catory.PlaneModel(mesh, 1000.0, 0.0, 1.0)
        fixed_first.fix(0, ux=0.0)
        before = fixed_first.to_text()
        with self.assertRaises(catory.ModelError):
            fixed_first.friction(0, 0.0, 0.2)
        self.assertEqual(fixed_first.to_text(), before)
        contact_first = catory.PlaneModel(mesh, 1000.0, 0.0, 1.0)
        contact_first.friction(0, 0.0, 0.2)
        contact_first.fix(1, uy=0.0)
        before = contact_first.to_text()
        for call in (lambda: contact_first.fix(0, ux=0.0),
                     lambda: contact_first.fix(0, uy=0.0),
                     lambda: contact_first.clamp(0),
                     lambda: contact_first.fix([0, 1], ux=0.0)):
            with self.subTest(call=call), self.assertRaises(catory.ModelError):
                call()
            self.assertEqual(contact_first.to_text(), before)


class MalformedDiagnostics(Close):
    def setUp(self):
        self.model, self.mesh = make_reference_model(fractions=(0.5, 1.0))
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.model.solve(workdir=self.folder)
        self.reply = (self.folder / "results.txt").read_text(encoding="utf-8")
        executable = engine_module.find_binary("plane")
        done = subprocess.run(
            [str(executable), str(self.folder / "model.txt")],
            capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout, self.reply)
        self.diag = done.stderr
        (self.folder / "reply").write_text(self.reply, encoding="utf-8")
        self.fake = self.folder / "fake-plane"
        self.fake.write_text(
            '#!/bin/sh\ncat "$(dirname "$0")/reply"\n'
            'cat "$(dirname "$0")/diag" >&2\n')
        self.fake.chmod(self.fake.stat().st_mode | stat.S_IXUSR)

    def tearDown(self):
        self.tmp.cleanup()

    def solve_diag(self, text):
        (self.folder / "diag").write_text(text, encoding="utf-8")
        return self.model.solve(binary=self.fake)

    def replaced(self, old, new, count=1):
        self.assertIn(old, self.diag)
        return self.diag.replace(old, new, count)

    def line_with(self, text):
        return next(line for line in self.diag.splitlines() if text in line)

    def replace_on_line(self, line_text, old, new):
        line = self.line_with(line_text)
        self.assertIn(old, line)
        return self.diag.replace(line, line.replace(old, new, 1), 1)

    def test_valid_parse_and_timing_between_steps(self):
        result = self.solve_diag(self.diag)
        self.assertEqual([record.fraction for record in result.fraction_history],
                         [0.5, 1.0])
        self.assertEqual([record.step for record in result.fraction_history],
                         [1, 2])
        self.assertEqual(len(result.fraction_history[-1].nodes), 1)
        # Zero tokens and the smallest subnormal are valid output values.
        zero_token = self.diag.replace(
            "sum_fy_N 0.0", "sum_fy_N 0e-999", 1)
        result = self.solve_diag(zero_token)
        self.assertEqual(result.fraction_history[0].sum_fy_N, 0.0)
        lines = self.diag.splitlines()
        timing = ("timing tasks=1 parse_ns=2 assembly_ns=3 supports_ns=4 "
                  "solve_ns=5 total_ns=14")
        # Insert timing between accepted steps (outside a step block).
        split = 3
        self.assertIn("friction step 1 active", lines[split - 1])
        accepted = "\n".join(lines[:split] + [timing] + lines[split:]) + "\n"
        result = self.solve_diag(accepted)
        self.assertEqual(len(result.fraction_history), 2)

    def test_missing_extra_reordered_and_malformed_lines(self):
        node_line = self.line_with("friction step 1 node 1")
        contact_line = self.line_with("contact step 1")
        summary_line = self.line_with("friction step 1 active")
        step_two_lines = [self.line_with("friction step 2 node 1"),
                          self.line_with("contact step 2"),
                          self.line_with("friction step 2 active")]
        bad = {
            "empty": "",
            "missing last step": "\n".join(
                self.diag.splitlines()[:3]) + "\n",
            "extra step": self.diag + "\n".join(step_two_lines) + "\n",
            "blank": self.diag + "\n",
            "garbage": self.diag + "solver chatter\n",
            "missing node line": self.diag.replace(node_line + "\n", "", 1),
            "extra node line": self.diag.replace(
                node_line, node_line + "\n" + node_line, 1),
            "reordered node after contact": self.diag.replace(
                node_line + "\n" + contact_line,
                contact_line + "\n" + node_line, 1),
            "missing contact summary": self.diag.replace(
                contact_line + "\n", "", 1),
            "missing friction summary": self.diag.replace(
                summary_line + "\n", "", 1),
            "repeated contact summary": self.diag.replace(
                contact_line, contact_line + "\n" + contact_line, 1),
            "malformed node line": self.diag.replace(
                " dissipation_J ", " dissipation ", 1),
            "malformed summary": self.diag.replace(
                " cumulative_dissipation_J ", " cumulative ", 1),
            "unknown status": self.replaced("status slip_pos", "status slide"),
            "wrong node id": self.diag.replace("node 1 status", "node 2 status", 1),
            "wrong step": self.diag.replace("contact step 1", "contact step 2", 1),
            "wrong fraction": self.diag.replace(
                "fraction 0.5: friction step 1 node", "fraction 0.25: friction step 1 node", 1),
            "wrong last fraction": self.diag.replace(
                "fraction 1.0: friction step 2 node", "fraction 0.5: friction step 2 node", 1),
            "timing inside step": self.diag.replace(
                node_line, node_line + "\n"
                + "timing tasks=1 parse_ns=2 assembly_ns=3 supports_ns=4 "
                  "solve_ns=5 total_ns=14", 1),
            "missing field": self.diag.replace(" slip_M ", " ", 1),
            "nan value": self.diag.replace("normal_N 100.0", "normal_N nan", 1),
            "inf value": self.diag.replace(
                "tangential_N -25.0", "tangential_N inf", 1),
            "underflow": self.diag.replace(
                "sum_fy_N 0.0", "sum_fy_N 1e-999", 1),
            "numeric separator": self.diag.replace(
                "normal_N 100.0", "normal_N 1_00.0", 1),
        }
        for name, text in bad.items():
            with self.subTest(name=name), self.assertRaises(catory.OutputError):
                self.solve_diag(text)

    def test_inconsistent_contact_physics_counts_and_totals(self):
        summary_line = self.line_with("friction step 1 active")
        bad = {
            "closed gap": self.replace_on_line(
                "friction step 1 node 1", "clearance_M 0.0", "clearance_M 1.0"),
            "open with force": self.diag.replace(
                "status slip_pos", "status open", 1),
            "stick with slip": self.diag.replace(
                "status slip_pos", "status stick", 1),
            "sliding outside cone": self.replaced("normal_N 100.0", "normal_N 90.0"),
            "sliding inside cone": self.replaced("normal_N 100.0", "normal_N 110.0"),
            "negative normal": self.diag.replace(
                "normal_N 100.0", "normal_N -100.0", 1),
            "positive slip negative value": self.diag.replace(
                "slip_M 0.3", "slip_M -0.3", 1),
            "negative slip wrong sign": self.diag.replace(
                "status slip_pos", "status slip_neg", 1),
            "wrong dissipation": self.diag.replace(
                "dissipation_J 7.5", "dissipation_J 8.5", 1),
            "wrong cumulative": self.diag.replace(
                "cumulative_dissipation_J 22.5",
                "cumulative_dissipation_J 22.0", 1),
            "wrong max penetration": self.diag.replace(
                "max_penetration_M 0.0", "max_penetration_M 0.1", 1),
            "wrong max slip": self.diag.replace(
                "max_slip_M 0.3", "max_slip_M 0.25", 1),
            "wrong open count": self.diag.replace(
                summary_line, summary_line.replace("open 0", "open 1"), 1),
            "wrong active count": self.diag.replace(
                summary_line, summary_line.replace("active 1", "active 0"), 1),
            "wrong stick count": self.diag.replace(
                summary_line, summary_line.replace("stick 0", "stick 1"), 1),
            "wrong slip count": self.diag.replace(
                summary_line, summary_line.replace("slip 1", "slip 0"), 1),
            "final clearance mismatch": self.replace_on_line(
                "friction step 2 node 1",
                self.line_with("friction step 2 node 1").split("clearance_M ")[1].split()[0],
                "0.123456"),
            "final sum_rx mismatch": self.replace_on_line(
                "contact step 2", "sum_rx_N 0.0", "sum_rx_N 10.0"),
            "final sum_fy mismatch": self.replace_on_line(
                "contact step 2", "sum_fy_N 0.0", "sum_fy_N 10.0"),
            "zero active iterations": self.replace_on_line(
                "contact step 1", "active_set_iterations 3",
                "active_set_iterations 0"),
            "active iterations too large": self.replace_on_line(
                "contact step 1", "active_set_iterations 3",
                "active_set_iterations 999"),
            "negative residual": self.replace_on_line(
                "contact step 1", "accepted_residual_norm 0.0",
                "accepted_residual_norm -1.0"),
        }
        for name, text in bad.items():
            self.assertNotEqual(text, self.diag, name)
            with self.subTest(name=name), self.assertRaises(catory.OutputError):
                self.solve_diag(text)


class ExampleScript(Close):
    def run_example(self, folder, *arguments):
        script = PACKAGE / "examples" / "friction_cycle.py"
        env = dict(os.environ, PYTHONPATH=str(PACKAGE))
        done = subprocess.run(
            [sys.executable, str(script), *map(str, arguments)],
            cwd=folder, env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr)
        return done

    def test_json_curve_and_final_vtu_match_oracle(self):
        with tempfile.TemporaryDirectory() as folder_name:
            folder = Path(folder_name)
            json_path = folder / "curve.json"
            vtu_path = folder / "final.vtu"
            done = self.run_example(folder, json_path, vtu_path)
            history = json.loads(json_path.read_text(encoding="utf-8"))
            rows = oracle_cycle()
            self.assertEqual(len(history), len(rows))
            for record, row in zip(history, rows):
                self.assertEqual(record["fraction"], row["fraction"])
                self.assertEqual(record["step"], row["step"])
                self.assertEqual(record["active"], row["active"])
                self.assertEqual(record["open"], row["open"])
                self.assertEqual(record["stick"], row["stick"])
                self.assertEqual(record["slip_count"], row["slip_count"])
                self.assertEqual(record["sum_rx_N"], 0.0)
                self.assertEqual(record["sum_fy_N"], 0.0)
                self.close(record["dissipation_J"], row["dissipation_J"],
                           scale=20.0)
                self.close(record["cumulative_dissipation_J"],
                           row["cumulative_dissipation_J"], scale=20.0)
                self.assertEqual(len(record["nodes"]), 1)
                node = record["nodes"][0]
                self.assertEqual(node["node"], 0)
                self.assertEqual(node["status"], row["status"])
                self.close(node["normal_N"], row["normal_N"], scale=300.0)
                self.close(node["tangential_N"], row["tangential_N"],
                           scale=75.0)
                self.close(node["clearance_M"], row["clearance_M"], scale=1.0)
                self.close(node["slip_M"], row["slip_M"], scale=1.0)
                self.close(node["dissipation_J"], row["dissipation_J"],
                           scale=20.0)
                self.assertIsInstance(record["iterations"], int)
                self.assertGreater(record["iterations"], 0)
                self.assertGreaterEqual(record["residual"], 0.0)
            self.close(history[-1]["cumulative_dissipation_J"], 19.375,
                       scale=20.0)
            self.assertEqual(rows[-1]["cumulative_dissipation_J"],
                             Fraction(155, 8))
            piece, arrays = read_vtu(vtu_path)
            self.assertEqual(int(piece.get("NumberOfPoints")), 3)
            self.assertEqual(int(piece.get("NumberOfCells")), 1)
            self.assertEqual(arrays["displacement_m"][0], 3)
            self.assertEqual(arrays["stress_Pa"][0], 6)
            self.assertEqual(arrays["von_mises_Pa"][0], 1)
            self.assertIn("1.937500e+01", done.stdout)

    def test_single_vtu_and_json_arguments_follow_convention(self):
        with tempfile.TemporaryDirectory() as folder_name:
            folder = Path(folder_name)
            self.run_example(folder, "final.vtu")
            default_json = folder / "friction_cycle.json"
            self.assertTrue(default_json.exists())
            self.assertTrue((folder / "final.vtu").exists())
            self.assertEqual(
                len(json.loads(default_json.read_text(encoding="utf-8"))),
                len(FRACTIONS))
        with tempfile.TemporaryDirectory() as folder_name:
            folder = Path(folder_name)
            self.run_example(folder, "curve.json")
            self.assertTrue((folder / "curve.json").exists())
            self.assertTrue((folder / "curve.vtu").exists())
            self.assertEqual(
                len(json.loads((folder / "curve.json").read_text(
                    encoding="utf-8"))),
                len(FRACTIONS))


if __name__ == "__main__":
    unittest.main()
