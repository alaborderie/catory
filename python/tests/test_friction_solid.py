"""End-to-end tests of 3D T4 nodal Coulomb friction through Python.

The independent rational oracle uses the tetrahedron with a free apex at
(0, 0, 0) and a clamped horizontal face at z = 1, E = 3000 Pa, nu = 0 and
volume 1/6. The apex condensed stiffness is diag(250, 250, 500) N/m, so its
contact against z = -0.2 m (gap 0.2 m) with load f * (200 d_x, 200 d_y, -400)
N, where d is a unit tangent direction, has normal reaction
N = max(0, 400 f - 100), tangential trial force 250 u_previous - 200 f d
projected onto the Euclidean disk of radius N/4, and cumulative dissipation
155/8 = 19.375 J on the documented cycle. All oracle arithmetic uses exact
Fractions, independent of the Blood solver.
"""

import json
import math
import os
import re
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
YOUNG = 3000.0
POISSON = 0.0
POINTS = [(0.0, 0.0, 0.0), (0.0, 0.0, 1.0),
          (1.0, 0.0, 1.0), (0.0, 1.0, 1.0)]
CELLS = [(0, 1, 2, 3)]
DIRECTIONS = (
    (Fraction(1), Fraction(0)),
    (Fraction(0), Fraction(1)),
    (Fraction(-1), Fraction(0)),
    (Fraction(0), Fraction(-1)),
    (Fraction(3, 5), Fraction(4, 5)),
    (Fraction(-4, 5), Fraction(3, 5)),
)


def oracle_cycle(fractions=FRACTIONS, direction=(Fraction(3, 5), Fraction(4, 5))):
    """Exact rational 3D contact path for the documented horizontal-face tetra."""
    dx, dy = direction
    assert dx * dx + dy * dy == 1
    gap = Fraction(1, 5)
    mu = Fraction(1, 4)
    kt = Fraction(250)
    kn = Fraction(500)
    ref = Fraction(0)
    cumulative = Fraction(0)
    rows = []
    for step, fraction in enumerate(fractions, 1):
        f = Fraction(str(float(fraction)))
        ext = 200 * f
        normal = max(Fraction(0), 400 * f - 100)
        if normal == 0:
            status = "open"
            tangential = Fraction(0)
            s = ext / kt
            uz = -400 * f / kn
            slip_scalar = Fraction(0)
            dissipation = Fraction(0)
        else:
            uz = -gap
            limit = mu * normal
            trial = kt * ref - ext
            if abs(trial) <= limit:
                status = "stick"
                tangential = trial
                s = ref
                slip_scalar = Fraction(0)
                dissipation = Fraction(0)
            else:
                status = "slip"
                tangential = limit if trial > 0 else -limit
                s = (ext + tangential) / kt
                slip_scalar = s - ref
                dissipation = -tangential * slip_scalar
        clearance = gap + uz
        cumulative += dissipation
        slip_norm = abs(slip_scalar)
        rows.append({
            "step": step,
            "fraction": float(f),
            "ux": s * dx,
            "uy": s * dy,
            "uz": uz,
            "normal_N": normal,
            "tangential_x_N": tangential * dx,
            "tangential_y_N": tangential * dy,
            "tangential_N": abs(tangential),
            "clearance_M": clearance,
            "status": status,
            "slip_x_M": slip_scalar * dx,
            "slip_y_M": slip_scalar * dy,
            "slip_M": slip_norm,
            "dissipation_J": dissipation,
            "cumulative_dissipation_J": cumulative,
            "active": 0 if normal == 0 else 1,
            "open": 1 if status == "open" else 0,
            "stick": 1 if status == "stick" else 0,
            "slip_count": 1 if status == "slip" else 0,
            "max_penetration_M": max(Fraction(0), -clearance),
            "max_slip_M": slip_norm,
        })
        ref = s
    return rows


def make_reference_model(fractions=FRACTIONS, frictions=None,
                         direction=(Fraction(3, 5), Fraction(4, 5))):
    mesh = catory.Mesh(POINTS, CELLS)
    dx, dy = direction
    load_x = float(200 * dx)
    load_y = float(200 * dy)
    if frictions is None:
        model = catory.SolidModel(
            mesh, YOUNG, POISSON, fractions=fractions)
    else:
        model = catory.SolidModel(
            mesh, YOUNG, POISSON, fractions=fractions, frictions=frictions)
    model.clamp(1)
    model.clamp(2)
    model.clamp(3)
    if frictions is None:
        model.friction(0, gap_m=GAP_M, mu=MU)
    model.force(0, fx=load_x, fy=load_y, fz=-400.0)
    return model, mesh


def make_support_reaction_model(fractions=(0.5, 1.0)):
    mesh = catory.Mesh(POINTS, CELLS)
    model = catory.SolidModel(
        mesh, YOUNG, POISSON, fractions=fractions)
    model.fix(2, ux=0.0, uy=0.0, uz=0.0)
    model.fix(3, ux=0.0, uy=0.0, uz=0.0)
    model.fix(1, ux=0.05, uy=0.0, uz=0.0)
    model.friction(0, gap_m=GAP_M, mu=MU)
    model.force(0, fx=120.0, fy=160.0, fz=-400.0)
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
        size = max(abs(got), abs(want_value), 0.0 if scale is None else scale)
        self.assertLessEqual(
            abs(got - want_value), rel * max(size, 1e-300),
            f"got {got!r}, want {want_value!r}, scale {size!r}")


class RationalCycleOracle(Close):
    def check_records(self, result, fractions, direction):
        rows = oracle_cycle(fractions, direction)
        self.assertIsInstance(result.fraction_history, tuple)
        self.assertIs(result.fractions, result.fraction_history)
        self.assertEqual(len(result.fraction_history), len(rows))
        final = result.fraction_history[-1]
        self.assertEqual(result.iterations, final.active_set_iterations)
        self.assertEqual(result.residual, final.accepted_residual_norm)
        for record, row in zip(result.fraction_history, rows):
            self.assertIsInstance(
                record, catory.SolidFrictionFractionRecord)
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
            self.assertLessEqual(record.active_set_iterations, 70)
            self.assertGreaterEqual(record.accepted_residual_norm, 0.0)
            self.assertLessEqual(record.accepted_residual_norm, 1e-8)
            self.close(record.dissipation_J, row["dissipation_J"], scale=20.0)
            self.close(record.cumulative_dissipation_J,
                       row["cumulative_dissipation_J"], scale=20.0)
            self.close(record.max_penetration_M,
                       row["max_penetration_M"], scale=1.0)
            self.close(record.max_slip_M, row["max_slip_M"], scale=1.0)
            self.assertEqual(record.sum_rx_N, 0.0)
            self.assertEqual(record.sum_ry_N, 0.0)
            self.assertEqual(record.sum_rz_N, 0.0)
            for field in ("sum_fx_N", "sum_fy_N", "sum_fz_N",
                          "sum_mx_Nm", "sum_my_Nm", "sum_mz_Nm"):
                self.assertLessEqual(abs(getattr(record, field)), 1e-8)
            self.assertEqual(len(record.nodes), 1)
            node = record.nodes[0]
            self.assertIsInstance(node, catory.SolidFrictionNodeRecord)
            self.assertEqual(node.node, 0)
            self.assertEqual(node.status, row["status"])
            self.close(node.normal_N, row["normal_N"], scale=300.0)
            self.close(node.tangential_x_N, row["tangential_x_N"],
                       scale=75.0)
            self.close(node.tangential_y_N, row["tangential_y_N"],
                       scale=75.0)
            self.close(node.tangential_N, row["tangential_N"], scale=75.0)
            self.close(node.clearance_M, row["clearance_M"], scale=1.0)
            self.close(node.slip_x_M, row["slip_x_M"], scale=0.3)
            self.close(node.slip_y_M, row["slip_y_M"], scale=0.3)
            self.close(node.slip_M, row["slip_M"], scale=0.3)
            self.close(node.dissipation_J, row["dissipation_J"], scale=20.0)
            self.assertGreaterEqual(node.clearance_tol_M, 0.0)
            self.assertGreaterEqual(node.tangential_tol_M, 0.0)
            self.assertGreaterEqual(node.force_tol_N, 0.0)
            if row["status"] != "open":
                self.assertGreater(node.clearance_tol_M, 0.0)
                self.assertGreater(node.tangential_tol_M, 0.0)
                self.assertGreater(node.force_tol_N, 0.0)
            self.assertEqual(node.is_open, row["status"] == "open")
            self.assertEqual(node.is_sticking, row["status"] == "stick")
            self.assertEqual(node.is_sliding, row["status"] == "slip")
        last = rows[-1]
        self.close(result.displacement[0][0], float(last["ux"]), scale=1.0)
        self.close(result.displacement[0][1], float(last["uy"]), scale=1.0)
        self.close(result.displacement[0][2], float(last["uz"]), scale=1.0)
        for node in (1, 2, 3):
            for axis in range(3):
                self.close(result.displacement[node][axis], 0.0, scale=1.0)
        if fractions and float(fractions[-1]) == 0.0:
            for stress in result.stress:
                for value in stress:
                    self.close(value, 0.0, scale=1.0)
        return rows

    def test_cycle_matches_oracle_six_directions_and_both_solvers(self):
        for direction in DIRECTIONS:
            for direct in (False, True):
                with self.subTest(direction=direction, direct=direct):
                    model, _ = make_reference_model(direction=direction)
                    result = model.solve(direct=direct, timeout=5)
                    self.assertEqual(result.method,
                                     "ldlt" if direct else "cg")
                    rows = self.check_records(result, FRACTIONS, direction)
                    self.assertEqual(
                        rows[-1]["cumulative_dissipation_J"],
                        Fraction(155, 8))
                    self.close(
                        result.fraction_history[-1].cumulative_dissipation_J,
                        19.375, scale=20.0)
                    self.assertGreater(
                        abs(result.fraction_history[2].nodes[0].slip_x_M) +
                        abs(result.fraction_history[2].nodes[0].slip_y_M),
                        1e-3)

    def test_ordered_prefixes_repeated_values_and_single_step(self):
        direction = (Fraction(3, 5), Fraction(4, 5))
        prefixes = tuple(FRACTIONS[:count] for count in (1, 2, 3, 8))
        cases = prefixes + ((0.5, 0.5), (0.75, 0.5), (0.25, 0.75))
        for fractions in cases:
            with self.subTest(fractions=fractions):
                model, _ = make_reference_model(fractions)
                result = model.solve(timeout=5)
                self.check_records(result, fractions, direction)
                self.assertEqual(
                    [record.fraction for record in result.fraction_history],
                    [float(value) for value in fractions])
                self.assertEqual(
                    [record.step for record in result.fraction_history],
                    list(range(1, len(fractions) + 1)))
                if fractions == (0.5, 0.5):
                    self.assertEqual(result.fraction_history[1].step, 2)
        model, _ = make_reference_model(
            fractions=None, frictions={0: (GAP_M, MU)})
        self.assertEqual(model.frictions, {0: (GAP_M, MU)})
        for direct in (False, True):
            with self.subTest(single_direct=direct):
                result = model.solve(direct=direct, timeout=5)
                rows = self.check_records(result, (1.0,), direction)
                record = result.fraction_history[0]
                node = record.nodes[0]
                self.assertEqual(record.fraction, 1.0)
                self.assertEqual(record.step, 1)
                self.assertEqual(node.status, rows[0]["status"])
                self.assertGreater(node.normal_N, 0.0)
                self.assertGreater(abs(node.tangential_x_N), 1.0)
                self.assertGreater(abs(node.tangential_y_N), 1.0)
                self.close(result.reaction[0][0], 0.0, scale=600.0)
                self.close(result.reaction[0][1], 0.0, scale=600.0)
                self.close(result.reaction[0][2], 0.0, scale=600.0)

    def test_support_reaction_resultants_are_not_contact_efforts(self):
        for direct in (False, True):
            with self.subTest(direct=direct):
                model, _ = make_support_reaction_model()
                result = model.solve(direct=direct, timeout=5)
                self.assertEqual(len(result.fraction_history), 2)
                for record in result.fraction_history:
                    node = record.nodes[0]
                    self.assertEqual(node.node, 0)
                    self.assertGreater(node.normal_N, 0.0)
                    self.assertEqual(record.sum_ry_N, 0.0)
                    self.assertEqual(record.sum_rz_N, 0.0)
                last = result.fraction_history[-1]
                node = last.nodes[0]
                # Only node 2's x dof has a nonzero prescribed target.
                self.close(last.sum_rx_N, result.reaction[1][0], scale=500.0)
                self.assertGreater(abs(last.sum_rx_N), 1e-3)
                self.assertNotAlmostEqual(last.sum_rx_N, node.tangential_x_N,
                                          delta=1e-3)
                self.close(result.reaction[0][0], 0.0, scale=500.0)
                self.close(result.reaction[0][1], 0.0, scale=500.0)
                self.close(result.reaction[0][2], 0.0, scale=500.0)


class ModelApiAndErrors(Close):
    def test_text_serialization_idempotence_and_input_errors(self):
        mesh = catory.Mesh(POINTS, CELLS)
        model = catory.SolidModel(mesh, YOUNG, POISSON)
        model.friction(0, gap=GAP_M, mu=MU)
        lines = model.to_text().splitlines()
        self.assertIn("friction 1 0.2 0.25", lines)
        self.assertEqual(model.frictions, {0: (GAP_M, MU)})
        self.assertEqual(model.friction_nodes, (0,))
        before = model.to_text()
        model.friction(0, gap_m=GAP_M, mu=MU)
        model.add_friction(0, GAP_M, MU)
        self.assertEqual(model.to_text(), before)
        self.assertEqual(model.to_text().count("friction "), 1)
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
        mesh = catory.Mesh(POINTS, CELLS)
        a = catory.SolidModel(mesh, YOUNG, POISSON,
                              frictions=[(0, GAP_M, MU)])
        b = catory.SolidModel(mesh, YOUNG, POISSON,
                              frictions=[(0, (GAP_M, MU))])
        c = catory.SolidModel(mesh, YOUNG, POISSON,
                              frictions={0: (GAP_M, MU)})
        for model in (a, b, c):
            self.assertIn("friction 1 0.2 0.25", model.to_text().splitlines())
        for bad in ([("node", 0.1)], [("node", 0.1, 0.2, 0.3)],
                    "0 0.1 0.2", {"0": (0.1,)},
                    {0: (-1.0, 0.2)}, {0: (0.1, -0.2)},
                    {0: (math.nan, 0.2)}):
            with self.subTest(bad=bad), self.assertRaises(catory.ModelError):
                catory.SolidModel(mesh, YOUNG, POISSON, frictions=bad)

    def test_groups_compose_and_serialize(self):
        for source in ("box", "gmsh"):
            with self.subTest(source=source):
                if source == "box":
                    mesh = catory.box(1.0, 1.0, 1.0, 1, 1, 1)
                else:
                    mesh, _ = catory.read_gmsh(DATA / "tetra_v41.msh")
                for use_constructor in (False, True):
                    with self.subTest(use_constructor=use_constructor):
                        model = catory.SolidModel(
                            mesh, YOUNG, POISSON, fractions=(0.5,),
                            frictions={"zmax": (0.0, 0.2)}
                            if use_constructor else None)
                        if not use_constructor:
                            model.friction("zmax", gap_m=0.0, mu=0.2)
                        model.clamp("zmin")
                        top = sorted({n for facet in mesh.group("zmax")
                                      for n in facet})
                        self.assertEqual(model.friction_nodes, tuple(top))
                        friction_lines = [line for line in
                                          model.to_text().splitlines()
                                          if line.startswith("friction ")]
                        self.assertEqual(
                            friction_lines,
                            [f"friction {node + 1} 0.0 0.2"
                             for node in top])
                        top_node = top[0]
                        model.force(top_node, fz=-1.0)
                        result = model.solve(timeout=5)
                        self.assertEqual(len(result.fraction_history), 1)
                        record = result.fraction_history[0]
                        self.assertEqual([node.node for node in record.nodes],
                                         top)
                        self.assertEqual(record.open + record.active,
                                         len(top))
                        for node in record.nodes:
                            self.assertIn(node.status,
                                          ("open", "stick", "slip"))
                            self.assertGreaterEqual(node.normal_N, 0.0)

    def test_friction_node_limit_and_atomic_rejection(self):
        mesh = catory.box(1.0, 1.0, 1.0, 4, 4, 5)
        self.assertGreater(len(mesh.points), 128)
        model = catory.SolidModel(mesh, YOUNG, POISSON)
        model.friction(range(128), 0.0, 0.2)
        self.assertEqual(len(model.frictions), 128)
        before = model.to_text()
        with self.assertRaises(catory.ModelError) as caught:
            model.friction(128, 0.0, 0.2)
        self.assertIn("128", str(caught.exception))
        self.assertEqual(model.to_text(), before)
        with self.assertRaises(catory.ModelError) as caught:
            catory.SolidModel(mesh, YOUNG, POISSON,
                              frictions={node: (0.0, 0.2)
                                         for node in range(129)})
        self.assertIn("128", str(caught.exception))

    def test_incompatibilities_and_fix_conflicts_are_explicit(self):
        mesh = catory.Mesh(POINTS, CELLS)
        with self.assertRaises(catory.ModelError) as caught:
            catory.SolidModel(mesh, YOUNG, POISSON, hyperelastic=True,
                              frictions={0: (0.0, 0.2)})
        self.assertIn("friction", str(caught.exception))
        self.assertIn("hyperelastic", str(caught.exception))
        hyper = catory.SolidModel(mesh, YOUNG, POISSON, hyperelastic=True)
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

        for axis in (0, 1, 2):
            fixed_first = catory.SolidModel(mesh, YOUNG, POISSON)
            fixed_first.fix(0, **{"u" + "xyz"[axis]: 0.0})
            before = fixed_first.to_text()
            with self.subTest(axis=axis), \
                    self.assertRaises(catory.ModelError):
                fixed_first.friction(0, 0.0, 0.2)
            self.assertEqual(fixed_first.to_text(), before)
        contact_first = catory.SolidModel(mesh, YOUNG, POISSON)
        contact_first.friction(0, 0.0, 0.2)
        contact_first.fix(1, ux=0.0, uy=0.0, uz=0.0)
        before = contact_first.to_text()
        for call in (lambda: contact_first.fix(0, ux=0.0),
                     lambda: contact_first.fix(0, uy=0.0),
                     lambda: contact_first.fix(0, uz=0.0),
                     lambda: contact_first.clamp(0),
                     lambda: contact_first.fix([0, 1], ux=0.0)):
            with self.subTest(call=call), self.assertRaises(catory.ModelError):
                call()
            self.assertEqual(contact_first.to_text(), before)


class MalformedDiagnostics(Close):
    def setUp(self):
        self.model, self.mesh = make_reference_model(
            fractions=(0.5, 1.0))
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.model.solve(workdir=self.folder, timeout=5)
        self.reply = (self.folder / "results.txt").read_text(
            encoding="utf-8")
        executable = engine_module.find_binary("solid")
        out_path = self.folder / "capture_out.txt"
        err_path = self.folder / "capture_err.txt"
        with out_path.open("wb") as out, err_path.open("wb") as err:
            done = subprocess.run(
                [str(executable), str(self.folder / "model.txt")],
                stdout=out, stderr=err, timeout=5)
        self.assertEqual(done.returncode, 0,
                         err_path.read_text(encoding="utf-8",
                                           errors="replace"))
        self.assertEqual(out_path.read_text(encoding="utf-8"), self.reply)
        self.diag = err_path.read_text(encoding="utf-8")
        self.fake = self.folder / "fake-solid"
        self.fake.write_text(
            '#!/bin/sh\ncat "$(dirname "$0")/reply"\n'
            'cat "$(dirname "$0")/diag" >&2\n')
        self.fake.chmod(self.fake.stat().st_mode | stat.S_IXUSR)
        (self.folder / "reply").write_text(self.reply, encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def solve_diag(self, text, reply=None):
        (self.folder / "diag").write_text(text, encoding="utf-8")
        if reply is not None:
            (self.folder / "reply").write_text(reply, encoding="utf-8")
        else:
            (self.folder / "reply").write_text(self.reply, encoding="utf-8")
        return self.model.solve(binary=self.fake, timeout=5)

    def replaced(self, old, new, count=1):
        self.assertIn(old, self.diag)
        return self.diag.replace(old, new, count)

    def line_with(self, text):
        return next(line for line in self.diag.splitlines() if text in line)

    def set_on_line(self, line_text, field, value):
        line = self.line_with(line_text)
        new_line = re.sub(rf"(?<!\S){re.escape(field)} \S+",
                          f"{field} {value}", line, count=1)
        self.assertNotEqual(new_line, line,
                            f"field {field!r} not found on {line!r}")
        return self.diag.replace(line, new_line, 1)

    def replace_on_line(self, line_text, old, new):
        line = self.line_with(line_text)
        self.assertIn(old, line)
        return self.diag.replace(line, line.replace(old, new, 1), 1)

    def set_fields_on_line(self, line_text, **values):
        line = self.line_with(line_text)
        new_line = line
        for field, value in values.items():
            replaced = re.sub(rf"(?<!\S){re.escape(field)} \S+",
                              f"{field} {value}", new_line, count=1)
            self.assertNotEqual(replaced, new_line,
                                f"field {field!r} not found on {line!r}")
            new_line = replaced
        return self.diag.replace(line, new_line, 1)

    def test_valid_parse_and_timing_between_steps(self):
        result = self.solve_diag(self.diag)
        self.assertEqual([record.fraction for record in result.fraction_history],
                         [0.5, 1.0])
        self.assertEqual([record.step for record in result.fraction_history],
                         [1, 2])
        self.assertEqual(len(result.fraction_history[-1].nodes), 1)
        self.assertNotEqual(
            result.fraction_history[0].nodes[0].tangential_x_N, 0.0)
        self.assertNotEqual(
            result.fraction_history[0].nodes[0].tangential_y_N, 0.0)
        zero_token = self.set_on_line(
            "contact step 1", "sum_ry_N", "0e-999")
        self.assertEqual(self.solve_diag(zero_token)
                         .fraction_history[0].sum_ry_N, 0.0)
        subnormal = self.set_on_line(
            "contact step 1", "sum_rz_N", "5e-324")
        self.assertEqual(self.solve_diag(subnormal)
                         .fraction_history[0].sum_rz_N, 5e-324)
        timing = ("timing tasks=1 parse_ns=2 assembly_ns=3 supports_ns=4 "
                  "solve_ns=5 total_ns=14")
        lines = self.diag.splitlines()
        self.assertIn("friction step 1 active", lines[2])
        accepted = "\n".join(lines[:3] + [timing] + lines[3:]) + "\n"
        result = self.solve_diag(accepted)
        self.assertEqual(len(result.fraction_history), 2)

    def test_missing_extra_reordered_and_malformed_lines(self):
        node_line = self.line_with("friction step 1 node")
        contact_line = self.line_with("contact step 1")
        summary_line = self.line_with("friction step 1 active")
        step_two_lines = [
            self.line_with("friction step 2 node"),
            self.line_with("contact step 2"),
            self.line_with("friction step 2 active"),
        ]
        timing = ("timing tasks=1 parse_ns=2 assembly_ns=3 supports_ns=4 "
                  "solve_ns=5 total_ns=14")
        bad = {
            "empty": "",
            "missing last step": "\n".join(self.diag.splitlines()[:3]) + "\n",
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
                " tangential_N ", " tangential ", 1),
            "malformed summary": self.diag.replace(
                " cumulative_dissipation_J ", " cumulative ", 1),
            "unknown status": self.replaced("status slip", "status slide"),
            "wrong node id": self.diag.replace(
                "node 1 status", "node 2 status", 1),
            "wrong step": self.diag.replace(
                "contact step 1", "contact step 2", 1),
            "wrong fraction": self.diag.replace(
                "fraction 0.5: friction step 1 node",
                "fraction 0.25: friction step 1 node", 1),
            "wrong last fraction": self.diag.replace(
                "fraction 1.0: friction step 2 node",
                "fraction 0.5: friction step 2 node", 1),
            "timing inside step": self.diag.replace(
                node_line, node_line + "\n" + timing, 1),
            "missing field": self.diag.replace(" slip_M ", " ", 1),
            "extra summary field": self.diag.replace(
                summary_line, summary_line + " extra 1", 1),
            "nan value": re.sub(
                r"normal_N \S+", "normal_N nan", self.diag, count=1),
            "inf value": re.sub(
                r"tangential_N \S+", "tangential_N inf", self.diag, count=1),
            "underflow": self.set_on_line(
                "contact step 1", "sum_ry_N", "1e-999"),
            "numeric separator": re.sub(
                r"normal_N \S+", "normal_N 1_00.0", self.diag, count=1),
        }
        for name, text in bad.items():
            self.assertNotEqual(text, self.diag, name)
            with self.subTest(name=name), \
                    self.assertRaises(catory.OutputError):
                self.solve_diag(text)

    def test_inconsistent_contact_physics_counts_and_totals(self):
        bad = {
            "closed gap": self.set_on_line(
                "friction step 1 node", "clearance_M", "1.0"),
            "open with force": self.set_on_line(
                "friction step 1 node", "status", "open"),
            "stick with slip": self.set_on_line(
                "friction step 1 node", "status", "stick"),
            "negative normal": self.set_on_line(
                "friction step 1 node", "normal_N", "-100.0"),
            "sliding outside cone": self.set_on_line(
                "friction step 1 node", "normal_N", "90.0"),
            "sliding inside cone": self.set_on_line(
                "friction step 1 node", "normal_N", "110.0"),
            "sliding wrong x opposition": self.set_on_line(
                "friction step 1 node", "tangential_x_N", "15.0"),
            "sliding wrong y opposition": self.set_on_line(
                "friction step 1 node", "tangential_y_N", "20.0"),
            "tangential norm mismatch": self.set_on_line(
                "friction step 1 node", "tangential_N", "24.0"),
            "slip norm mismatch": self.set_on_line(
                "friction step 1 node", "slip_M", "0.29"),
            "wrong slip direction": self.set_fields_on_line(
                "friction step 1 node", slip_x_M="0.24", slip_y_M="0.18"),
            "negative normal tolerance": self.set_on_line(
                "friction step 1 node", "force_tol_N", "-1.0"),
            "negative dissipation": self.set_on_line(
                "friction step 1 node", "dissipation_J", "-7.5"),
            "wrong dissipation": self.set_on_line(
                "friction step 1 node", "dissipation_J", "8.5"),
            "wrong cumulative": self.set_on_line(
                "friction step 1 active", "cumulative_dissipation_J", "8.5"),
            "wrong max penetration": self.set_on_line(
                "friction step 1 active", "max_penetration_M", "0.1"),
            "wrong max slip": self.set_on_line(
                "friction step 1 active", "max_slip_M", "0.25"),
            "wrong open count": self.set_on_line(
                "friction step 1 active", "open", "1"),
            "wrong active count": self.set_on_line(
                "friction step 1 active", "active", "0"),
            "wrong stick count": self.set_on_line(
                "friction step 1 active", "stick", "1"),
            "wrong slip count": self.set_on_line(
                "friction step 1 active", "slip", "0"),
            "zero active iterations": self.set_on_line(
                "contact step 1", "active_set_iterations", "0"),
            "active iterations too large": self.set_on_line(
                "contact step 1", "active_set_iterations", "71"),
            "negative contact residual": self.set_on_line(
                "contact step 1", "accepted_residual_norm", "-1.0"),
            "final clearance mismatch": self.set_on_line(
                "friction step 2 node", "clearance_M", "5e-9"),
            "final sum_rx mismatch": self.set_on_line(
                "contact step 2", "sum_rx_N", "10.0"),
            "final sum_ry mismatch": self.set_on_line(
                "contact step 2", "sum_ry_N", "10.0"),
            "final sum_rz mismatch": self.set_on_line(
                "contact step 2", "sum_rz_N", "10.0"),
            "final summary force mismatch": self.set_on_line(
                "friction step 2 active", "sum_fx_N", "10.0"),
            "final summary moment mismatch": self.set_on_line(
                "friction step 2 active", "sum_mz_Nm", "1.0"),
        }
        for name, text in bad.items():
            self.assertNotEqual(text, self.diag, name)
            with self.subTest(name=name), \
                    self.assertRaises(catory.OutputError):
                self.solve_diag(text)

    def test_solver_line_equilibrium_and_intermediate_step_checks(self):
        solver = next(line for line in self.reply.splitlines()
                      if line.startswith("# solver "))
        iterations = re.search(r"iterations ([0-9]+)", solver).group(1)
        residual = re.search(r"relative_residual (\S+)", solver).group(1)
        for mutated in (
                solver.replace(f"iterations {iterations}",
                               f"iterations {int(iterations) + 1}"),
                solver.replace(f"relative_residual {residual}",
                               "relative_residual 0.125")):
            with self.subTest(solver=mutated), \
                    self.assertRaises(catory.OutputError):
                self.solve_diag(self.diag,
                                self.reply.replace(solver, mutated))
        equilibrium = next(line for line in self.reply.splitlines()
                           if line.startswith("# equilibrium "))
        for field in ("sum_fx_N", "sum_fy_N", "sum_fz_N",
                      "sum_mx_Nm", "sum_my_Nm", "sum_mz_Nm"):
            mutated = re.sub(rf"{field} \S+", f"{field} 10.0",
                             equilibrium, count=1)
            with self.subTest(equilibrium=field), \
                    self.assertRaises(catory.OutputError):
                self.solve_diag(self.diag,
                                self.reply.replace(equilibrium, mutated))
        # Step 1 is not the final step, yet its summary lines are checked
        # against its node laws and counts; mutating step 1 alone fails.
        for name, text in (
                ("step1 sliding law", self.set_on_line(
                    "friction step 1 node", "normal_N", "50.0")),
                ("step1 counts", self.set_on_line(
                    "friction step 1 active", "slip", "0")),
                ("step1 cumulative", self.set_on_line(
                    "friction step 1 active", "cumulative_dissipation_J",
                    "9.0")),
                ("step1 missing contact", self.diag.replace(
                    self.line_with("contact step 1") + "\n", "", 1))):
            with self.subTest(name=name), \
                    self.assertRaises(catory.OutputError):
                self.solve_diag(text)


class ExampleScript(Close):
    SCRIPT = PACKAGE / "examples" / "friction_solid_cycle.py"

    def run_example(self, folder, *arguments):
        env = dict(os.environ, PYTHONPATH=str(PACKAGE))
        out_path = Path(folder) / "stdout.txt"
        err_path = Path(folder) / "stderr.txt"
        with out_path.open("wb") as out, err_path.open("wb") as err:
            done = subprocess.run(
                [sys.executable, str(self.SCRIPT), *map(str, arguments)],
                cwd=folder, env=env, stdout=out, stderr=err, timeout=5)
        return (done.returncode,
                out_path.read_text(encoding="utf-8"),
                err_path.read_text(encoding="utf-8"))

    def test_json_curve_and_final_vtu_match_oracle(self):
        with tempfile.TemporaryDirectory() as folder_name:
            folder = Path(folder_name)
            json_path = folder / "curve.json"
            vtu_path = folder / "final.vtu"
            code, stdout, stderr = self.run_example(
                folder, json_path, vtu_path)
            self.assertEqual(code, 0, stderr)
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
                for field in ("sum_rx_N", "sum_ry_N", "sum_rz_N"):
                    self.assertEqual(record[field], 0.0)
                self.close(record["dissipation_J"], row["dissipation_J"],
                           scale=20.0)
                self.close(record["cumulative_dissipation_J"],
                           row["cumulative_dissipation_J"], scale=20.0)
                for field in ("sum_fx_N", "sum_fy_N", "sum_fz_N",
                              "sum_mx_Nm", "sum_my_Nm", "sum_mz_Nm"):
                    self.assertLessEqual(abs(record[field]), 1e-8)
                self.assertEqual(len(record["nodes"]), 1)
                node = record["nodes"][0]
                self.assertEqual(node["node"], 0)
                self.assertEqual(node["status"], row["status"])
                self.close(node["normal_N"], row["normal_N"], scale=300.0)
                self.close(node["tangential_x_N"], row["tangential_x_N"],
                           scale=75.0)
                self.close(node["tangential_y_N"], row["tangential_y_N"],
                           scale=75.0)
                self.close(node["tangential_N"], row["tangential_N"],
                           scale=75.0)
                self.close(node["clearance_M"], row["clearance_M"],
                           scale=1.0)
                self.close(node["slip_x_M"], row["slip_x_M"], scale=0.3)
                self.close(node["slip_y_M"], row["slip_y_M"], scale=0.3)
                self.close(node["slip_M"], row["slip_M"], scale=0.3)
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
            self.assertEqual(int(piece.get("NumberOfPoints")), 4)
            self.assertEqual(int(piece.get("NumberOfCells")), 1)
            self.assertEqual(arrays["displacement_m"][0], 3)
            self.assertEqual(arrays["stress_Pa"][0], 6)
            self.assertEqual(arrays["von_mises_Pa"][0], 1)
            self.assertNotIn("plastic_strain", arrays)
            self.assertIn("1.937500e+01", stdout)

    def test_single_vtu_and_json_arguments_follow_convention(self):
        with tempfile.TemporaryDirectory() as folder_name:
            folder = Path(folder_name)
            code, _, stderr = self.run_example(folder, "final.vtu")
            self.assertEqual(code, 0, stderr)
            default_json = folder / "friction_solid_cycle.json"
            self.assertTrue(default_json.exists())
            self.assertTrue((folder / "final.vtu").exists())
            self.assertEqual(
                len(json.loads(default_json.read_text(encoding="utf-8"))),
                len(FRACTIONS))
        with tempfile.TemporaryDirectory() as folder_name:
            folder = Path(folder_name)
            code, _, stderr = self.run_example(folder, "curve.json")
            self.assertEqual(code, 0, stderr)
            self.assertTrue((folder / "curve.json").exists())
            self.assertTrue((folder / "curve.vtu").exists())
            self.assertEqual(
                len(json.loads((folder / "curve.json").read_text(
                    encoding="utf-8"))),
                len(FRACTIONS))


if __name__ == "__main__":
    unittest.main()
