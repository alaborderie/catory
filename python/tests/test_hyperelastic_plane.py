"""End-to-end tests of the plane-stress hyperelastic T3 path through Python.

The oracles below are independent of Blood: they solve the documented
compressible neo-Hookean law with a bracketed bisection for the thickness
stretch and integrate the nominal stress over the reference triangles. The
isochoric square and the strip cycle are the references documented in
plane/README.md.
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
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory import results as result_module  # noqa: E402

REL = 1e-8


def oracle_plane_stress(young, poisson, f11, f12, f21, f22):
    """Independent plane-stress neo-Hookean response for F2 = [[f11,f12],[f21,f22]].

    Solves P_zz = 0 as mu t^2 + lambda ln(J2 t) - mu = 0 by bisection and
    returns t, J, nominal P (P11, P12, P21, P22), Cauchy (sxx, syy, sxy),
    von Mises and energy density W.
    """
    mu = young / (2.0 * (1.0 + poisson))
    lam = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    j2 = f11 * f22 - f12 * f21
    if not j2 > 0.0:
        raise ValueError("non-positive in-plane determinant")

    def residual(t):
        return mu * t * t + lam * math.log(j2 * t) - mu

    lo, hi = 1e-12, 100.0
    while residual(lo) > 0.0:
        lo *= 0.1
    while residual(hi) < 0.0:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if residual(mid) > 0.0:
            hi = mid
        else:
            lo = mid
    t = 0.5 * (lo + hi)
    det = j2 * t
    ln_det = math.log(det)
    q = lam * ln_det - mu
    inv_ft = (f22 / j2, -f21 / j2, -f12 / j2, f11 / j2)
    p = (
        mu * f11 + q * inv_ft[0],
        mu * f12 + q * inv_ft[1],
        mu * f21 + q * inv_ft[2],
        mu * f22 + q * inv_ft[3],
    )
    b11 = f11 * f11 + f12 * f12
    b12 = f11 * f21 + f12 * f22
    b22 = f21 * f21 + f22 * f22
    sxx = (mu * b11 + q) / det
    syy = (mu * b22 + q) / det
    sxy = mu * b12 / det
    energy = (0.5 * mu * (f11 * f11 + f12 * f12 + f21 * f21 + f22 * f22
                          + t * t - 3.0)
              - mu * ln_det + 0.5 * lam * ln_det * ln_det)
    von_mises = math.sqrt(sxx * sxx - sxx * syy + syy * syy + 3.0 * sxy * sxy)
    return {
        "thickness": t,
        "J": det,
        "P": p,
        "sigma": (sxx, syy, sxy),
        "von_mises": von_mises,
        "W": energy,
    }


def oracle_uniaxial(young, poisson, stretch):
    """Homogeneous uniaxial plane-stress strip at axial stretch `stretch`.

    Symmetry gives lambda_y = lambda_z = t. The free lateral condition
    P_yy = 0 is mu t^2 + lambda ln(stretch t^2) - mu = 0, solved by bisection.
    """
    mu = young / (2.0 * (1.0 + poisson))
    lam = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))

    def residual(t):
        return mu * t * t + lam * math.log(stretch * t * t) - mu

    lo, hi = 1e-12, 100.0
    while residual(lo) > 0.0:
        lo *= 0.1
    while residual(hi) < 0.0:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if residual(mid) > 0.0:
            hi = mid
        else:
            lo = mid
    t = 0.5 * (lo + hi)
    det = stretch * t * t
    ln_det = math.log(det)
    q = lam * ln_det - mu
    pxx = mu * stretch + q / stretch
    sxx = (mu * stretch * stretch + q) / det
    energy = (0.5 * mu * (stretch * stretch + 2.0 * t * t - 3.0)
              - mu * ln_det + 0.5 * lam * ln_det * ln_det)
    return {
        "thickness": t,
        "J": det,
        "P": (pxx, 0.0, 0.0, 0.0),
        "sigma": (sxx, 0.0, 0.0),
        "von_mises": abs(sxx),
        "W": energy,
    }


def oracle_reactions(mesh, p, thickness):
    """Nodal internal forces of constant nominal stress P on a T3 mesh."""
    forces = [[0.0, 0.0] for _ in mesh.points]
    for a, b, c in mesh.cells:
        xa, ya = mesh.points[a]
        xb, yb = mesh.points[b]
        xc, yc = mesh.points[c]
        det2 = (xb - xa) * (yc - ya) - (xc - xa) * (yb - ya)
        area = abs(det2) / 2.0
        grads = (
            ((yb - yc) / det2, (xc - xb) / det2),
            ((yc - ya) / det2, (xa - xc) / det2),
            ((ya - yb) / det2, (xb - xa) / det2),
        )
        for (gx, gy), node in zip(grads, (a, b, c)):
            forces[node][0] += thickness * area * (p[0] * gx + p[1] * gy)
            forces[node][1] += thickness * area * (p[2] * gx + p[3] * gy)
    return forces


def read_vtu(path):
    piece = ET.parse(path).getroot().find("UnstructuredGrid/Piece")
    arrays = {}
    for array in piece.iter("DataArray"):
        name = array.get("Name")
        width = int(array.get("NumberOfComponents", 1))
        values = [float(v) for v in array.text.split()]
        components = [array.get(f"ComponentName{i}")
                      for i in range(width)] if width > 1 else []
        arrays[name] = (width, values, components)
    return piece, arrays


class Close:
    def close(self, got, want, scale, rel=REL):
        self.assertLessEqual(
            abs(got - want), rel * max(abs(scale), abs(want), 1e-300),
            f"got {got!r}, want {want!r}, scale {scale!r}")


def isochoric_square():
    points = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.5, 0.5)]
    cells = [(i, (i + 1) % 4, 4) for i in range(4)]
    return catory.Mesh(points, cells)


def isochoric_model(angle, fractions=(0.2, 0.4, 0.6, 0.8, 1.0),
                    hyperelastic=True):
    mesh = isochoric_square()
    model = catory.PlaneModel(
        mesh, 100e6, 0.25, 1.0, fractions=fractions,
        hyperelastic=hyperelastic)
    c, s = math.cos(angle), math.sin(angle)
    for i, (x, y) in enumerate(mesh.points[:4]):
        model.fix(i, ux=1.25 * c * x - 0.8 * s * y - x,
                  uy=1.25 * s * x + 0.8 * c * y - y)
    return model, mesh


class IsochoricSquareOracle(Close, unittest.TestCase):
    def test_isochoric_square_stresses_energy_reactions_and_diagnostics(self):
        e, nu = 100e6, 0.25
        mu = e / (2.0 * (1.0 + nu))
        fractions = (0.2, 0.4, 0.6, 0.8, 1.0)
        for angle in (0.0, 0.3, 1.1):
            c, s = math.cos(angle), math.sin(angle)
            for direct in (False, True):
                with self.subTest(angle=angle, direct=direct):
                    model, mesh = isochoric_model(
                        angle, fractions=fractions)
                    result = model.solve(direct=direct)
                    self.assertEqual(len(result.fraction_history), len(fractions))
                    for v, record in zip(fractions, result.fraction_history):
                        self.assertEqual(record.fraction, v)
                        self.assertGreaterEqual(record.newton_iterations, 0)
                        self.assertGreaterEqual(record.accepted_residual_norm, 0.0)
                        # Prescribed displacements scale by v, so the
                        # deformation gradient is I + v (F - I).
                        f11 = 1.0 + v * (1.25 * c - 1.0)
                        f12 = v * (-0.8 * s)
                        f21 = v * (1.25 * s)
                        f22 = 1.0 + v * (0.8 * c - 1.0)
                        state = oracle_plane_stress(
                            e, nu, f11, f12, f21, f22)
                        self.close(record.energy_J, state["W"], state["W"])
                        for key in ("min_J", "max_J"):
                            self.close(record.__getattribute__(key),
                                       state["J"], state["J"])
                        for key in ("min_thickness", "max_thickness"):
                            self.close(record.__getattribute__(key),
                                       state["thickness"], state["thickness"])
                    # Exact final state for F = R diag(5/4, 4/5, 1).
                    expected_sigma = (
                        22.5e6 * c * c - 14.4e6 * s * s,
                        22.5e6 * s * s - 14.4e6 * c * c,
                        36.9e6 * s * c)
                    expected_vm = math.sqrt(
                        22.5e6 ** 2 - 22.5e6 * -14.4e6 + 14.4e6 ** 2)
                    state = oracle_plane_stress(
                        e, nu, 1.25 * c, -0.8 * s, 1.25 * s, 0.8 * c)
                    self.close(state["W"], 4.05e6, 4.05e6, 1e-12)
                    self.close(result.fraction_history[-1].energy_J,
                               4.05e6, 4.05e6)
                    for stress, vm in zip(result.stress, result.von_mises):
                        for got, want in zip(stress, expected_sigma):
                            self.close(got, want, 22.5e6, 1e-7)
                        self.close(vm, expected_vm, expected_vm, 1e-7)
                    self.close(mu, 40e6, 40e6, 1e-12)
                    expected_reactions = oracle_reactions(
                        mesh, state["P"], 1.0)
                    for got, want in zip(result.reaction, expected_reactions):
                        for x, y in zip(got, want):
                            self.close(x, y, 18e6, 1e-7)
                    right = sum(c * result.reaction[i][0]
                                + s * result.reaction[i][1] for i in (1, 2))
                    top = sum(-s * result.reaction[i][0]
                              + c * result.reaction[i][1] for i in (2, 3))
                    self.close(right, 18e6, 18e6, 1e-7)
                    self.close(top, -18e6, 18e6, 1e-7)
                    # Affine placement of the corners and the free center.
                    for (x, y), (ux, uy) in zip(mesh.points,
                                                result.displacement):
                        self.close(x + ux, c * 1.25 * x - s * 0.8 * y,
                                   1.0, 1e-8)
                        self.close(y + uy, s * 1.25 * x + c * 0.8 * y,
                                   1.0, 1e-8)
                    self.assertEqual(result.plastic_strain, [])
                    self.assertEqual(result.equivalent_plastic_strain, [])

    def test_isochoric_square_vtu_exports_cauchy_stress_and_displacement(self):
        model, mesh = isochoric_model(0.3, fractions=(1.0,))
        result = model.solve()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "square.vtu"
            result.write_vtu(path)
            piece, arrays = read_vtu(path)
        self.assertEqual(int(piece.get("NumberOfPoints")), len(mesh.points))
        self.assertEqual(int(piece.get("NumberOfCells")), len(mesh.cells))
        width, displacement, components = arrays["displacement_m"]
        self.assertEqual((width, components), (3, ["X", "Y", "Z"]))
        self.assertEqual(len(displacement), 3 * len(mesh.points))
        for index, (ux, uy) in enumerate(result.displacement):
            self.close(displacement[3 * index], ux, 1.0, 1e-12)
            self.close(displacement[3 * index + 1], uy, 1.0, 1e-12)
            self.assertEqual(displacement[3 * index + 2], 0.0)
        width, stress, components = arrays["stress_Pa"]
        self.assertEqual((width, components),
                         (6, ["XX", "YY", "ZZ", "XY", "YZ", "XZ"]))
        expected = []
        for sxx, syy, sxy in result.stress:
            expected += [sxx, syy, 0.0, sxy, 0.0, 0.0]
        self.assertEqual(stress, expected)
        self.assertEqual(arrays["von_mises_Pa"][1], result.von_mises)
        self.assertEqual(arrays["reaction_N"][0], 3)
        self.assertNotIn("plastic_strain", arrays)
        self.assertNotIn("equivalent_plastic_strain", arrays)


class StripCycleOracle(Close, unittest.TestCase):
    E, NU, T = 1000.0, 0.3, 0.1
    WIDTH, HEIGHT, PEAK = 1.0, 0.5, 0.3

    def make_strip(self, fractions, hyperelastic=True):
        mesh = catory.rectangle(self.WIDTH, self.HEIGHT, 2, 2)
        model = catory.PlaneModel(
            mesh, self.E, self.NU, self.T, fractions=fractions,
            hyperelastic=hyperelastic)
        model.fix("xmin", ux=0.0)
        bottom_left = min(mesh.nodes("xmin"),
                          key=lambda n: mesh.points[n][1])
        model.fix(bottom_left, uy=0.0)
        model.fix("xmax", ux=self.PEAK)
        return model, mesh

    def check_diagnostics(self, records, fractions):
        area_ref = self.T * self.HEIGHT
        volume_ref = self.T * self.WIDTH * self.HEIGHT
        self.assertEqual(len(records), len(fractions))
        for v, record in zip(fractions, records):
            self.assertEqual(record.fraction, v)
            state = oracle_uniaxial(self.E, self.NU, 1.0 + self.PEAK * v)
            self.close(record.sum_rx_N, state["P"][0] * area_ref,
                       abs(state["P"][0] * area_ref), 1e-7)
            self.close(record.sum_fy_N, 0.0, 1.0, 1e-8)
            self.close(record.energy_J, state["W"] * volume_ref,
                       abs(state["W"] * volume_ref), 1e-7)
            for key in ("min_J", "max_J"):
                self.close(record.__getattribute__(key), state["J"],
                           state["J"], 1e-7)
            for key in ("min_thickness", "max_thickness"):
                self.close(record.__getattribute__(key), state["thickness"],
                           state["thickness"], 1e-7)
            self.assertGreaterEqual(record.newton_iterations, 0)
            self.assertGreaterEqual(record.accepted_residual_norm, 0.0)

    def test_strip_cycle_returns_to_reference_and_matches_oracle(self):
        fractions = (0.5, 1.0, 0.5, 0.0)
        model, mesh = self.make_strip(fractions)
        result = model.solve()
        self.check_diagnostics(result.fraction_history, fractions)
        for (ux, uy) in result.displacement:
            self.assertEqual(ux, 0.0)
            self.assertEqual(uy, 0.0)
        for row in result.stress + result.reaction:
            for value in row:
                self.assertAlmostEqual(value, 0.0, delta=1e-12)
        final = result.fraction_history[-1]
        self.assertEqual(final.newton_iterations, 0)
        self.assertEqual(final.accepted_residual_norm, 0.0)
        self.assertEqual(final.energy_J, 0.0)
        self.assertEqual((final.min_J, final.max_J), (1.0, 1.0))
        self.assertEqual((final.min_thickness, final.max_thickness),
                         (1.0, 1.0))
        # The example's peak energy and J match the recorded reference.
        self.close(result.fraction_history[1].energy_J,
                   1.9736821493299797, 1.9736821493299797, 1e-8)
        self.close(result.fraction_history[1].min_J,
                   1.1051090916445774, 1.1051090916445774, 1e-8)
        # At v = 0.5 the lateral and axial displacements are affine.
        state = oracle_uniaxial(self.E, self.NU, 1.15)
        half_model, mesh = self.make_strip((0.5,))
        half = half_model.solve()
        for (x, y), (ux, uy) in zip(mesh.points, half.displacement):
            self.close(x + ux, 1.15 * x, 1.0, 1e-8)
            self.close(y + uy, state["thickness"] * y, 0.5, 1e-8)

    def test_unload_matches_direct_solve_and_direct_solver_agrees(self):
        fractions = (0.5, 1.0, 0.5, 0.0)
        model, mesh = self.make_strip(fractions)
        cyclic = model.solve()
        direct = model.solve(direct=True)
        direct_prefix_model, _ = self.make_strip((0.5,))
        prefix = direct_prefix_model.solve()
        mid_model, _ = self.make_strip((0.5, 1.0, 0.5))
        mid = mid_model.solve()
        for a, b in zip(cyclic.fraction_history, direct.fraction_history):
            self.assertEqual(a.fraction, b.fraction)
            for field in ("sum_rx_N", "energy_J", "min_J", "max_J",
                          "min_thickness", "max_thickness"):
                x, y = getattr(a, field), getattr(b, field)
                self.close(x, y, max(abs(x), abs(y), 1.0), 1e-6)
            self.close(a.accepted_residual_norm,
                       b.accepted_residual_norm, 1e-12, 1e-2)
        for rows_a, rows_b in ((cyclic.displacement, direct.displacement),
                               (cyclic.stress, direct.stress),
                               (cyclic.reaction, direct.reaction)):
            for row_a, row_b in zip(rows_a, rows_b):
                for x, y in zip(row_a, row_b):
                    self.close(x, y, max(abs(x), abs(y), 1.0), 1e-7)
        # Unloading from 1.0 to 0.5 reproduces a direct 0.5 solve.
        unloading = cyclic.fraction_history[2]
        direct_record = prefix.fraction_history[0]
        for field in ("sum_rx_N", "energy_J", "min_J", "max_J",
                      "min_thickness", "max_thickness"):
            x, y = getattr(unloading, field), getattr(direct_record, field)
            self.close(x, y, max(abs(x), abs(y), 1.0), 1e-7)
        for rows_a, rows_b in ((prefix.displacement, mid.displacement),
                               (prefix.stress, mid.stress),
                               (prefix.reaction, mid.reaction)):
            for row_a, row_b in zip(rows_a, rows_b):
                for u, v in zip(row_a, row_b):
                    self.close(u, v, max(abs(u), abs(v), 1.0), 1e-7)

    def test_repeated_fractions_keep_separate_records_and_zero_traces(self):
        for fractions in ((0.5, 1.0, 0.5, 0.0), (0.0, 0.0)):
            with self.subTest(fractions=fractions):
                model, _ = self.make_strip(fractions)
                result = model.solve()
                self.check_diagnostics(result.fraction_history, fractions)
                self.assertEqual([r.fraction for r in result.fraction_history],
                                 list(fractions))
        # Consecutive repeated zero target: both fractions need no correction
        # and must still carry the iteration-0 trace and state line.
        model, _ = self.make_strip((0.0, 0.0))
        result = model.solve()
        for record in result.fraction_history:
            self.assertEqual(record.newton_iterations, 0)
            self.assertEqual(record.accepted_residual_norm, 0.0)
        # A repeated fraction is preserved even when the solver iterates on
        # the already-reached state; both records remain available in order.
        model, _ = self.make_strip((0.5, 0.5))
        result = model.solve()
        self.assertEqual(len(result.fraction_history), 2)
        self.assertEqual([r.fraction for r in result.fraction_history],
                         [0.5, 0.5])
        area_ref = self.T * self.HEIGHT
        volume_ref = self.T * self.WIDTH * self.HEIGHT
        state = oracle_uniaxial(self.E, self.NU, 1.15)
        for record in result.fraction_history:
            self.close(record.sum_rx_N, state["P"][0] * area_ref,
                       abs(state["P"][0] * area_ref), 1e-7)
            self.close(record.energy_J, state["W"] * volume_ref,
                       abs(state["W"] * volume_ref), 1e-7)


class ExampleScript(Close, unittest.TestCase):
    FRACTIONS = (0.5, 1.0, 0.5, 0.0, 1.0)
    E, NU, T = 1000.0, 0.3, 0.1
    WIDTH, HEIGHT, PEAK = 1.0, 0.5, 0.3

    def test_one_run_curve_and_final_vtu(self):
        script = PACKAGE / "examples" / "hyperelastic_strip.py"
        with tempfile.TemporaryDirectory() as folder:
            json_path = Path(folder) / "curve.json"
            vtu_path = Path(folder) / "final.vtu"
            env = dict(os.environ, PYTHONPATH=str(PACKAGE))
            done = subprocess.run(
                [sys.executable, str(script), str(json_path), str(vtu_path)],
                cwd=folder, env=env, capture_output=True, text=True,
                timeout=120)
            self.assertEqual(done.returncode, 0, done.stderr)
            history = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(len(history), len(self.FRACTIONS))
            area_ref = self.T * self.HEIGHT
            volume_ref = self.T * self.WIDTH * self.HEIGHT
            for fraction, row in zip(self.FRACTIONS, history):
                self.assertEqual(row["fraction"], fraction)
                self.assertAlmostEqual(row["prescribed_ux_m"],
                                       self.PEAK * fraction, delta=1e-15)
                state = oracle_uniaxial(
                    self.E, self.NU, 1.0 + self.PEAK * fraction)
                self.close(row["sum_reactions_N"],
                           state["P"][0] * area_ref,
                           abs(state["P"][0] * area_ref), 1e-7)
                self.close(row["sum_fy_N"], 0.0, 1.0, 1e-8)
                self.close(row["energy_J"], state["W"] * volume_ref,
                           abs(state["W"] * volume_ref), 1e-7)
                for key in ("min_J", "max_J"):
                    self.close(row[key], state["J"], state["J"], 1e-7)
                for key in ("min_thickness", "max_thickness"):
                    self.close(row[key], state["thickness"],
                               state["thickness"], 1e-7)
                self.assertIsInstance(row["iterations"], int)
                self.assertGreaterEqual(row["iterations"], 0)
                self.assertGreaterEqual(row["residual"], 0.0)
            self.assertEqual(history[3]["energy_J"], 0.0)
            self.assertEqual(history[3]["min_J"], 1.0)
            # Reloading from zero and loading from half stretch give
            # different Newton paths to the same equilibrium.
            for left, right in ((0, 2), (1, 4)):
                for key in ("energy_J", "sum_reactions_N"):
                    peak = history[left][key]
                    self.assertAlmostEqual(history[right][key], peak,
                                           delta=1e-12 * abs(peak))
            piece, arrays = read_vtu(vtu_path)
            self.assertEqual(int(piece.get("NumberOfPoints")), 9)
            self.assertEqual(int(piece.get("NumberOfCells")), 8)
            self.assertEqual(arrays["displacement_m"][0], 3)
            width, stress, components = arrays["stress_Pa"]
            self.assertEqual((width, components),
                             (6, ["XX", "YY", "ZZ", "XY", "YZ", "XZ"]))
            final = oracle_uniaxial(self.E, self.NU, 1.3)
            for cell in range(8):
                row = stress[6 * cell:6 * cell + 6]
                self.close(row[0], final["sigma"][0], abs(final["sigma"][0]),
                           1e-7)
                self.close(row[1], 0.0, abs(final["sigma"][0]), 1e-7)
                self.assertEqual(row[2], 0.0)
                self.close(row[3], 0.0, abs(final["sigma"][0]), 1e-7)
                self.assertEqual(row[4], 0.0)
                self.assertEqual(row[5], 0.0)
            self.assertNotIn("plastic_strain", arrays)
            self.assertIn(f"{final['sigma'][0]:.6e}", done.stdout)
            self.assertIn(f"{final['P'][0] * area_ref:.6e}", done.stdout)


class ModelApi(Close, unittest.TestCase):
    E, NU, SY, H = 1000.0, 0.3, 100.0, 2000.0

    def setUp(self):
        self.mesh = catory.rectangle(1.0, 0.5, 2, 2)

    def test_signed_energy_for_auxetic_materials(self):
        # The stable thickness branch of this law can have W < 0.
        # The rectangle has reference volume 0.5, like the unit T3.
        for override in (False, True):
            model = catory.PlaneModel(self.mesh, self.E, 0.3 if override else -0.9,
                                      1, hyperelastic=True)
            if override:
                group = self.mesh.cell_group(range(len(self.mesh.cells)))
                model.assign_material(group, catory.Material(young=self.E, poisson=-0.9))
            for i, (x, y) in enumerate(self.mesh.points):
                model.fix(i, ux=-0.08*x, uy=-0.08*y)
            for direct in (False, True):
                with self.subTest(override=override, direct=direct):
                    record = model.solve(direct=direct).fraction_history[0]
                    self.assertAlmostEqual(record.energy_J, -0.9816602482755465, delta=1e-11)

    def test_explicit_option_text_and_defaults(self):
        linear = catory.PlaneModel(self.mesh, self.E, self.NU, 0.1)
        self.assertFalse(linear.hyperelastic)
        self.assertNotIn("hyperelastic", linear.to_text())
        model = catory.PlaneModel(
            self.mesh, self.E, self.NU, 0.1,
            fractions=(0.5, 0.5), hyperelastic=True)
        self.assertTrue(model.hyperelastic)
        self.assertEqual(model.fractions, (0.5, 0.5))
        lines = model.to_text().splitlines()
        self.assertIn("hyperelastic", lines)
        self.assertIn("fractions 0.5 0.5", lines)
        self.assertNotIn("plastic", model.to_text())
        model.hyperelastic = False
        self.assertNotIn("hyperelastic", model.to_text())
        self.assertTrue(model.hyperelastic is False)
        model.hyperelastic = True
        self.assertIn("hyperelastic", model.to_text().splitlines())
        for bad in (1, 0, None, "yes", [], {}):
            with self.subTest(bad=bad), self.assertRaises(catory.ModelError):
                catory.PlaneModel(self.mesh, self.E, self.NU, 0.1,
                                  hyperelastic=bad)
            with self.subTest(bad=bad), self.assertRaises(catory.ModelError):
                model.hyperelastic = bad
        self.assertTrue(model.hyperelastic)

    def test_incompatibilities_and_atomic_updates(self):
        with self.assertRaises(catory.ModelError) as caught:
            catory.PlaneModel(self.mesh, self.E, self.NU, 0.1,
                              plastic=(self.SY, self.H), hyperelastic=True)
        self.assertIn("hyperelastic", str(caught.exception))
        self.assertIn("plastic", str(caught.exception))
        with self.assertRaises(catory.ModelError):
            catory.PlaneModel(self.mesh, self.E, self.NU, 0.1,
                              plastic_elements={0: (self.SY, self.H)},
                              hyperelastic=True)
        plastic = catory.PlaneModel(
            self.mesh, self.E, self.NU, 0.1, plastic=(self.SY, self.H),
            plastic_elements={0: (self.SY * 2.0, self.H)},
            fractions=(0.5,))
        before = plastic.to_text()
        with self.assertRaises(catory.ModelError):
            plastic.hyperelastic = True
        self.assertEqual(plastic.to_text(), before)
        self.assertFalse(plastic.hyperelastic)
        plasticElement = catory.PlaneModel(
            self.mesh, self.E, self.NU, 0.1, plastic=(self.SY, self.H))
        before = plasticElement.to_text()
        with self.assertRaises(catory.ModelError):
            plasticElement.hyperelastic = True
        self.assertEqual(plasticElement.to_text(), before)

        hyper = catory.PlaneModel(
            self.mesh, self.E, self.NU, 0.1, hyperelastic=True,
            fractions=(0.5, 1.0, 0.5))
        before = hyper.to_text()
        for call in (
                lambda: setattr(hyper, "plastic", (self.SY, self.H)),
                lambda: hyper.plastic_element(0, (self.SY, self.H)),
                lambda: hyper.assign_plastic(
                    self.mesh.cell_group([0]), (self.SY, self.H))):
            with self.subTest(call=call), self.assertRaises(catory.ModelError):
                call()
            self.assertEqual(hyper.to_text(), before)
        # Removing an absent plastic law is a no-op and stays compatible.
        hyper.plastic = None
        self.assertEqual(hyper.to_text(), before)

        thermal_result = result_module.ThermalResult(
            mesh=self.mesh, temperature=[0.0] * len(self.mesh.points),
            reaction=[0.0] * len(self.mesh.points), flux=[],
            temperature_unit="K", iterations=0, residual=0.0,
            energy={}, method="cg", factor_bytes=0)
        with self.assertRaises(catory.ModelError) as caught:
            hyper.thermal_expansion(thermal_result, alpha=1e-5,
                                    reference=0.0)
        self.assertIn("hyperelastic", str(caught.exception))
        self.assertIn("expansion", str(caught.exception))
        self.assertEqual(hyper.to_text(), before)

        expanded = catory.PlaneModel(self.mesh, self.E, self.NU, 0.1)
        expanded.fix("xmin", ux=0.0)
        expanded.fix(0, uy=0.0)
        expanded.thermal_expansion(thermal_result, alpha=1e-5,
                                   reference=0.0)
        expanded_before = expanded.to_text()
        with self.assertRaises(catory.ModelError):
            expanded.hyperelastic = True
        self.assertEqual(expanded.to_text(), expanded_before)
        self.assertFalse(expanded.hyperelastic)

        # Once the plastic law is removed, switching to hyperelastic is valid.
        plastic_only = catory.PlaneModel(
            self.mesh, self.E, self.NU, 0.1, plastic=(self.SY, self.H))
        plastic_only.plastic = None
        plastic_only.hyperelastic = True
        self.assertIn("hyperelastic", plastic_only.to_text().splitlines())
        with self.assertRaises(catory.ModelError):
            plastic_only.plastic = (self.SY, self.H)

    def test_groups_and_materials_are_composed_with_hyperelasticity(self):
        mesh = isochoric_square()
        model = catory.PlaneModel(
            mesh, 80e6, 0.25, 1.0, fractions=(0.5, 1.0),
            hyperelastic=True)
        first = mesh.cell_group([0, 1])
        second = mesh.cell_group([2, 3])
        stiff = catory.Material(young=100e6, poisson=0.25)
        soft = catory.Material(young=60e6, poisson=0.25)
        model.assign_material(first, stiff)
        model.assign_material(second, soft)
        model.assign_material(first, stiff)  # idempotent repeat
        lines = model.to_text().splitlines()
        self.assertIn("hyperelastic", lines)
        self.assertIn("material_element 1 100000000.0 0.25", lines)
        self.assertIn("material_element 3 60000000.0 0.25", lines)
        before = model.to_text()
        with self.assertRaises(catory.ModelError):
            model.assign_material(first, soft)
        self.assertEqual(model.to_text(), before)
        with self.assertRaises(catory.ModelError):
            model.assign_material(catory.rectangle(1.0, 1.0, 1, 1)
                                  .cell_group([0]), stiff)
        # Fix every node to the rotated affine isochoric deformation.
        angle = 0.3
        c, s = math.cos(angle), math.sin(angle)
        f = (1.25 * c, -0.8 * s, 1.25 * s, 0.8 * c)
        for i, (x, y) in enumerate(mesh.points):
            model.fix(i, ux=f[0] * x + f[1] * y - x,
                      uy=f[2] * x + f[3] * y - y)
        result = model.solve()
        for v, record in zip((0.5, 1.0), result.fraction_history):
            materials = (stiff, stiff, soft, soft)
            f11 = 1.0 + v * (f[0] - 1.0)
            f12 = v * f[1]
            f21 = v * f[2]
            f22 = 1.0 + v * (f[3] - 1.0)
            states = [
                oracle_plane_stress(material.young, material.poisson,
                                    f11, f12, f21, f22)
                for material in materials]
            area = 0.25
            energy = sum(area * state["W"] for state in states)
            self.close(record.energy_J, energy, abs(energy), 1e-7)
            self.close(record.min_J, min(st["J"] for st in states),
                       min(st["J"] for st in states), 1e-7)
            self.close(record.max_J, max(st["J"] for st in states),
                       max(st["J"] for st in states), 1e-7)
            self.close(record.min_thickness,
                       min(st["thickness"] for st in states),
                       min(st["thickness"] for st in states), 1e-7)
            self.close(record.max_thickness,
                       max(st["thickness"] for st in states),
                       max(st["thickness"] for st in states), 1e-7)
        final_states = [
            oracle_plane_stress(material.young, material.poisson,
                                f[0], f[1], f[2], f[3])
            for material in (stiff, stiff, soft, soft)]
        for cell, ((sxx, syy, sxy), state) in enumerate(
                zip(result.stress, final_states)):
            expected = state["sigma"]
            for got, want in zip((sxx, syy, sxy), expected):
                self.close(got, want, abs(want), 1e-7)
        for (x, y), (ux, uy) in zip(mesh.points, result.displacement):
            self.close(x + ux, f[0] * x + f[1] * y, 1.0, 1e-9)
            self.close(y + uy, f[2] * x + f[3] * y, 1.0, 1e-9)

    def test_linear_and_plastic_paths_keep_their_records_and_text(self):
        linear = catory.PlaneModel(
            self.mesh, self.E, self.NU, 0.1, fractions=(0.5, 1.0))
        linear.fix("xmin", ux=0.0)
        linear.fix(0, uy=0.0)
        linear.fix("xmax", ux=0.001)
        self.assertNotIn("hyperelastic", linear.to_text())
        linear_result = linear.solve()
        self.assertEqual([r.fraction for r in linear_result.fraction_history],
                         [0.5, 1.0])
        for record in linear_result.fraction_history:
            self.assertIsInstance(record, catory.FractionRecord)
            fraction, iterations, residual, rx, fy = record
            self.assertEqual((fraction, iterations, residual, rx, fy),
                             (record.fraction, record.newton_iterations,
                              record.accepted_residual_norm, record.sum_rx_N, record.sum_fy_N))

        plastic = catory.PlaneModel(
            self.mesh, self.E, self.NU, 0.1,
            plastic=(self.SY, self.H), fractions=(0.5,))
        plastic.fix("xmin", ux=0.0)
        plastic.fix(0, uy=0.0)
        plastic.fix("xmax", ux=0.002)
        self.assertNotIn("hyperelastic", plastic.to_text())
        plastic_result = plastic.solve()
        self.assertEqual(len(plastic_result.fraction_history), 1)
        record = plastic_result.fraction_history[0]
        self.assertEqual(record.fraction, 0.5)
        self.assertIsInstance(record, catory.FractionRecord)
        fraction, iterations, residual, rx, fy = record
        self.assertEqual((fraction, iterations, residual, rx, fy),
                         (record.fraction, record.newton_iterations,
                          record.accepted_residual_norm, record.sum_rx_N, record.sum_fy_N))
        self.assertEqual(len(plastic_result.plastic_strain),
                         len(self.mesh.cells))


class DiagnosticsValidation(unittest.TestCase):
    def setUp(self):
        self.mesh = catory.rectangle(1.0, 0.5, 1, 1)
        self.model = catory.PlaneModel(
            self.mesh, 1000.0, 0.3, 0.1, fractions=(0.5, 1.0),
            hyperelastic=True)
        self.model.fix("xmin", ux=0.0)
        self.model.fix(0, uy=0.0)
        self.model.fix("xmax", ux=0.1)
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.model.solve(workdir=self.folder)
        self.reply = (self.folder / "results.txt").read_text(encoding="utf-8")
        (self.folder / "reply").write_text(self.reply, encoding="utf-8")
        self.fake = self.folder / "fake-plane"
        self.fake.write_text(
            '#!/bin/sh\ncat "$(dirname "$0")/reply"\n'
            'cat "$(dirname "$0")/diag" >&2\n')
        self.fake.chmod(self.fake.stat().st_mode | stat.S_IXUSR)
        self.diag = self.folder / "diag"
        self.trace = ("# fraction 0.5: iteration 0 residual_norm 0.0\n")
        self.summary = (
            "# fraction 0.5: newton iterations 0 accepted_residual_norm 0.0 "
            "sum_rx_N 10.0 sum_fy_N 0.0\n")
        self.state = (
            "# fraction 0.5: hyperelastic energy_J 1.0 min_J 1.0 max_J 1.0 "
            "min_thickness 1.0 max_thickness 1.0\n")

    def tearDown(self):
        self.tmp.cleanup()

    def solve_diag(self, text):
        self.diag.write_text(text, encoding="utf-8")
        return self.model.solve(binary=self.fake)

    def test_valid_zero_trace_and_repeated_fractions(self):
        self.model.fractions = (0.5,)
        result = self.solve_diag(self.trace + self.summary + self.state)
        record = result.fraction_history[0]
        self.assertEqual(record.fraction, 0.5)
        self.assertIsInstance(record, catory.HyperelasticFractionRecord)
        self.assertEqual(record.newton_iterations, 0)
        self.assertEqual(record.accepted_residual_norm, 0.0)
        self.assertEqual(record.sum_rx_N, 10.0)
        self.assertEqual(record.sum_fy_N, 0.0)
        self.assertEqual(record.energy_J, 1.0)
        self.assertEqual((record.min_J, record.max_J), (1.0, 1.0))
        self.assertEqual((record.min_thickness, record.max_thickness),
                         (1.0, 1.0))

        self.model.fractions = (0.5, 0.5)
        second_state = self.state.replace("energy_J 1.0", "energy_J 2.5")
        result = self.solve_diag(
            self.trace + self.summary + self.state
            + self.trace + self.summary + second_state)
        self.assertEqual([r.fraction for r in result.fraction_history],
                         [0.5, 0.5])
        self.assertEqual([r.energy_J for r in result.fraction_history],
                         [1.0, 2.5])
        # 0e-999 and the smallest subnormal are valid output tokens.
        self.model.fractions = (0.5,)
        subnormal_state = (
            "# fraction 0.5: hyperelastic energy_J 0e-999 min_J 5e-324 "
            "max_J 5e-324 min_thickness 5e-324 max_thickness 5e-324\n")
        record = self.solve_diag(
            self.trace + self.summary + subnormal_state).fraction_history[0]
        self.assertEqual(record.energy_J, 0.0)
        self.assertEqual(record.min_J, 5e-324)
        self.assertEqual(record.min_thickness, 5e-324)

    def test_missing_extra_reordered_and_inconsistent_diagnostics(self):
        self.model.fractions = (0.5,)
        good = self.trace + self.summary + self.state
        bad = {
            "missing trace": self.summary + self.state,
            "missing hyper state": self.trace + self.summary,
            "interrupted summary": (
                self.trace + self.summary
                + "timing tasks=1 parse_ns=2 assembly_ns=3 supports_ns=4 "
                "solve_ns=5 total_ns=14\n" + self.state),
            "missing hyper state before next trace": (
                self.trace + self.summary + self.trace),
            "extra hyper state": good + self.state,
            "hyper state before summary": self.state + self.trace + self.summary,
            "wrong state fraction": good.replace(
                "fraction 0.5: hyperelastic", "fraction 1.0: hyperelastic"),
            "huge state fraction": good.replace(
                "fraction 0.5: hyperelastic", "fraction inf: hyperelastic"),
            "swapped state fractions": (
                self.trace + self.summary + self.state.replace("0.5", "1.0")),
            "inconsistent residual": (
                self.trace.replace("norm 0.0", "norm 0.5")
                + self.summary + self.state),
            "skipped trace": (
                self.trace.replace("iteration 0", "iteration 1")
                + self.summary.replace("iterations 0", "iterations 1")
                + self.state),
            "count too large": (
                self.trace + self.summary.replace("iterations 0", "iterations 1")
                + self.state),
            "wrong summary fraction": good.replace(
                "fraction 0.5: newton", "fraction 0.25: newton"),
            "negative residual": good.replace(
                "accepted_residual_norm 0.0", "accepted_residual_norm -1.0"),
            "blank": good + "\n",
            "garbage": good + "solver chatter\n",
            "malformed state": good.replace(" max_thickness", ""),
            "renamed state field": good.replace("energy_J", "energy"),
        }
        for name, text in bad.items():
            with self.subTest(name=name), self.assertRaises(catory.OutputError):
                self.solve_diag(text)
        # A hyperelastic summary line for a linear model is refused.
        linear = catory.PlaneModel(
            self.mesh, 1000.0, 0.3, 0.1, fractions=(0.5,))
        linear.fix("xmin", ux=0.0)
        linear.fix(0, uy=0.0)
        linear.fix("xmax", ux=0.1)
        self.model = linear
        self.diag.write_text(self.summary + self.state, encoding="utf-8")
        with self.assertRaises(catory.OutputError):
            linear.solve(binary=self.fake)

    def test_unused_auxetic_default_does_not_allow_negative_energy(self):
        self.model.fractions = (0.5,)
        self.model.poisson = -0.9
        group = self.mesh.cell_group(range(len(self.mesh.cells)))
        self.model.assign_material(group, catory.Material(young=1000, poisson=0.3))
        negative = self.state.replace("energy_J 1.0", "energy_J -1.0")
        with self.assertRaises(catory.OutputError):
            self.solve_diag(self.trace + self.summary + negative)

    def test_non_finite_underflow_and_invalid_state_values(self):
        self.model.fractions = (0.5,)
        good = self.trace + self.summary + self.state
        replacements = (
            "energy_J nan", "energy_J inf", "energy_J -1.0",
            "energy_J 1e-999", "energy_J 1_2",
            "min_J 0.0", "min_J -1.0", "min_J nan",
            "max_J 0.0", "max_J 1e-999",
            "min_thickness 0.0", "max_thickness -2.0",
            "min_thickness 1e-999",
        )
        for replacement in replacements:
            old = {
                "energy_J": "energy_J 1.0",
                "min_J": "min_J 1.0",
                "max_J": "max_J 1.0",
                "min_thickness": "min_thickness 1.0",
                "max_thickness": "max_thickness 1.0",
            }[replacement.split()[0]]
            text = good.replace(old, replacement, 1)
            with self.subTest(replacement=replacement), \
                    self.assertRaises(catory.OutputError):
                self.solve_diag(text)
        # min/max ordering is validated.
        for bad in (
                self.state.replace("min_J 1.0 max_J 1.0",
                                   "min_J 2.0 max_J 1.0"),
                self.state.replace("min_thickness 1.0 max_thickness 1.0",
                                   "min_thickness 2.0 max_thickness 1.0")):
            with self.subTest(bad=bad), self.assertRaises(catory.OutputError):
                self.solve_diag(self.trace + self.summary + bad)
        # A hyperelastic state line is not accepted for a plastic model.
        plastic = catory.PlaneModel(
            self.mesh, 1000.0, 0.3, 0.1, plastic=(100.0, 1000.0),
            fractions=(0.5,))
        plastic.fix("xmin", ux=0.0)
        plastic.fix(0, uy=0.0)
        plastic.fix("xmax", ux=0.1)
        self.model = plastic
        with self.assertRaises(catory.OutputError):
            self.solve_diag(self.trace + self.summary + self.state)


if __name__ == "__main__":
    unittest.main()
