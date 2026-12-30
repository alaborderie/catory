"""End-to-end tests of the 3D finite-strain hyperelastic T4 path in Python.

The oracles below are independent of Blood: they evaluate the documented
compressible neo-Hookean law from the deformation gradient or solve the
uniaxial lateral-contraction equation by bisection.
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
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory import engine  # noqa: E402

REL = 1e-7


def oracle_general(young, poisson, F):
    """Nominal P, Cauchy sigma (3x3), energy density W and determinant J."""
    mu = young / (2.0 * (1.0 + poisson))
    lam = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    a, b, c = F
    cof = [
        [b[1] * c[2] - b[2] * c[1], b[2] * c[0] - b[0] * c[2],
         b[0] * c[1] - b[1] * c[0]],
        [c[1] * a[2] - c[2] * a[1], c[2] * a[0] - c[0] * a[2],
         c[0] * a[1] - c[1] * a[0]],
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
         a[0] * b[1] - a[1] * b[0]],
    ]
    J = sum(F[0][j] * cof[0][j] for j in range(3))
    ln_j = math.log(J)
    q = lam * ln_j - mu
    P = [[mu * F[i][j] + q * cof[i][j] / J for j in range(3)]
         for i in range(3)]
    sigma = [[sum(P[i][k] * F[j][k] for k in range(3)) / J
              for j in range(3)] for i in range(3)]
    square = sum(F[i][j] ** 2 for i in range(3) for j in range(3))
    W = 0.5 * mu * (square - 3.0) - mu * ln_j + 0.5 * lam * ln_j * ln_j
    voigt = [sigma[0][0], sigma[1][1], sigma[2][2],
             sigma[0][1], sigma[1][2], sigma[2][0]]
    vm = math.sqrt(0.5 * ((voigt[0] - voigt[1]) ** 2
                          + (voigt[1] - voigt[2]) ** 2
                          + (voigt[2] - voigt[0]) ** 2)
                   + 3.0 * (voigt[3] ** 2 + voigt[4] ** 2 + voigt[5] ** 2))
    return {"P": P, "sigma": voigt, "W": W, "J": J, "von_mises": vm}


def oracle_uniaxial(young, poisson, stretch):
    """Homogeneous uniaxial stretch with free lateral contraction."""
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
    F = [[stretch, 0.0, 0.0], [0.0, t, 0.0], [0.0, 0.0, t]]
    state = oracle_general(young, poisson, F)
    state["lateral"] = t
    state["P_xx"] = state["P"][0][0]
    state["sigma_xx"] = state["sigma"][0]
    return state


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


class UniaxialCycle(Close, unittest.TestCase):
    E, NU = 1000.0, 0.3
    PEAK = 0.2
    FRACTIONS = (0.5, 1.0, 0.5, 0.0, 0.5, 1.0)

    def make_model(self, fractions):
        mesh = catory.box(1.0, 1.0, 1.0, 1, 1, 1)
        model = catory.SolidModel(
            mesh, self.E, self.NU, fractions=fractions, hyperelastic=True)
        model.fix("xmin", ux=0.0)
        model.fix("xmax", ux=self.PEAK)
        model.fix("ymin", uy=0.0)
        model.fix("zmin", uz=0.0)
        return model, mesh

    def check_state(self, result, mesh, records, fractions):
        self.assertIsInstance(records, tuple)
        self.assertIs(result.fractions, records)
        self.assertEqual(len(records), len(fractions))
        for value, record in zip(fractions, records):
            self.assertIsInstance(
                record, catory.SolidHyperelasticFractionRecord)
            self.assertEqual(record.fraction, value)
            self.assertGreaterEqual(record.newton_iterations, 0)
            self.assertLessEqual(record.newton_iterations, 50)
            self.assertGreaterEqual(record.accepted_residual_norm, 0.0)
            self.assertLessEqual(record.accepted_residual_norm, 1e-8)
            state = oracle_uniaxial(self.E, self.NU, 1.0 + self.PEAK * value)
            area = 1.0
            self.close(record.sum_rx_N, state["P_xx"] * area,
                       abs(state["P_xx"] * area) + 1.0)
            self.close(record.sum_ry_N, 0.0, 1.0)
            self.close(record.sum_rz_N, 0.0, 1.0)
            self.close(record.energy_J, state["W"], abs(state["W"]) + 1.0,
                       1e-7)
            self.close(record.min_J, state["J"], state["J"], 1e-7)
            self.close(record.max_J, state["J"], state["J"], 1e-7)
            if value == 0.0:
                self.assertEqual(record.newton_iterations, 0)
                self.assertEqual(record.accepted_residual_norm, 0.0)
                self.assertEqual(record.energy_J, 0.0)
                self.assertEqual((record.min_J, record.max_J), (1.0, 1.0))
        state = oracle_uniaxial(self.E, self.NU, 1.0 + self.PEAK * fractions[-1])
        for (x, y, z), displacement in zip(mesh.points, result.displacement):
            stretch = 1.0 + self.PEAK * fractions[-1]
            want = (stretch * x - x,
                    state["lateral"] * y - y,
                    state["lateral"] * z - z)
            for got, target in zip(displacement, want):
                self.close(got, target, max(abs(v) for v in want) + 1e-30,
                           1e-8)
        for stress, vm in zip(result.stress, result.von_mises):
            want = (state["sigma_xx"], 0.0, 0.0, 0.0, 0.0, 0.0)
            for got, target in zip(stress, want):
                self.close(got, target, abs(state["sigma_xx"]) + 1.0)
            self.close(vm, abs(state["sigma_xx"]),
                       abs(state["sigma_xx"]) + 1.0)

    def test_loading_unloading_zero_cycle_and_direct_agreement(self):
        for direct in (False, True):
            with self.subTest(direct=direct):
                model, mesh = self.make_model(self.FRACTIONS)
                result = model.solve(direct=direct)
                self.assertEqual(result.method, "ldlt" if direct else "cg")
                self.check_state(result, mesh, result.fraction_history,
                                 self.FRACTIONS)
                history = result.fraction_history
                # Unloading reproduces the earlier 0.5 state; reloading
                # reproduces the peak; the zero fraction is exact rest.
                for first, second in ((0, 2), (1, 5)):
                    for field in ("sum_rx_N", "sum_ry_N", "sum_rz_N",
                                  "energy_J", "min_J", "max_J"):
                        left = getattr(history[first], field)
                        right = getattr(history[second], field)
                        self.close(right, left, max(abs(left), abs(right), 1.0),
                                   1e-7)
                self.assertEqual(history[3].newton_iterations, 0)
                self.assertEqual(history[3].accepted_residual_norm, 0.0)
                self.assertEqual(history[3].energy_J, 0.0)
                self.assertEqual((history[3].min_J, history[3].max_J),
                                 (1.0, 1.0))
                with self.assertRaises(AttributeError):
                    history[1].energy_J = 0.0

    def test_final_zero_state_is_exact_and_previous_history_is_unchanged(self):
        fractions = (0.5, 1.0, 0.5, 0.0)
        model, mesh = self.make_model(fractions)
        peak = model.solve()
        saved = peak.fraction_history
        for row in peak.displacement + peak.stress + peak.reaction:
            for value in row:
                self.assertEqual(value, 0.0)
        for record in saved:
            self.assertEqual(record.fraction in fractions, True)
        # A new solve on the same model returns an independent immutable
        # history and does not alter the previous result.
        again = model.solve(direct=True)
        self.assertEqual([r.fraction for r in again.fraction_history],
                         list(fractions))
        for old, new in zip(saved, again.fraction_history):
            self.assertEqual(old.fraction, new.fraction)
            self.close(old.energy_J, new.energy_J, max(old.energy_J, 1.0),
                       1e-10)
            self.close(old.sum_rx_N, new.sum_rx_N,
                       abs(old.sum_rx_N) + 1.0, 1e-10)

    def test_mesh_scale_invariance_and_newton_convergence(self):
        # Same homogeneous cube with a refined conforming mesh.
        for nx in (1, 2):
            with self.subTest(nx=nx):
                mesh = catory.box(1.0, 1.0, 1.0, nx, nx, nx)
                model = catory.SolidModel(
                    mesh, self.E, self.NU, fractions=(1.0,), hyperelastic=True)
                model.fix("xmin", ux=0.0)
                model.fix("xmax", ux=self.PEAK)
                model.fix("ymin", uy=0.0)
                model.fix("zmin", uz=0.0)
                result = model.solve()
                record = result.fraction_history[0]
                state = oracle_uniaxial(self.E, self.NU, 1.0 + self.PEAK)
                self.close(record.energy_J, state["W"],
                           max(abs(state["W"]), 1.0), 1e-7)
                self.close(record.sum_rx_N, state["P_xx"],
                           abs(state["P_xx"]), 1e-7)
                self.assertGreaterEqual(record.newton_iterations, 2)


class AuxeticCompression(Close, unittest.TestCase):
    def test_signed_energy_of_compressed_auxetic_cube(self):
        model = catory.SolidModel(catory.box(1, 1, 1, 1, 1, 1), 1200, -0.5,
                                  hyperelastic=True, fractions=(1, 0, 1))
        for axis in "xyz":
            model.fix(axis + "min", **{"u" + axis: 0.0})
            model.fix(axis + "max", **{"u" + axis: -0.75})
        # Homogeneous F = I/4, unit volume, mu = 1200 and lambda = -600.
        j = 0.25**3
        log_j = math.log(j)
        energy = 600 * (3 * 0.25**2 - 3) - 1200 * log_j - 300 * log_j**2
        self.assertLess(energy, 0)
        for direct in (False, True):
            with self.subTest(direct=direct):
                first, unloaded, last = model.solve(direct=direct).fraction_history
                for state in (first, last):
                    self.close(state.energy_J, energy, abs(energy), 1e-12)
                    self.close(state.min_J, j, j, 1e-12)
                    self.close(state.max_J, j, j, 1e-12)
                self.assertEqual(unloaded.energy_J, 0.0)


class RotatedIsochoric(Close, unittest.TestCase):
    E, NU = 100e6, 0.25
    C, S = 0.6, 0.8
    STRETCH = (1.25, 0.8, 1.0)

    def deformation(self):
        rotation = [[self.C, -self.S, 0.0], [self.S, self.C, 0.0],
                    [0.0, 0.0, 1.0]]
        diag = self.STRETCH
        return [[sum(rotation[i][k] * (diag[k] if k == j else 0.0)
                     for k in range(3)) for j in range(3)]
                for i in range(3)]

    def scaled(self, fraction):
        base = self.deformation()
        return [[(1.0 if i == j else 0.0)
                 + fraction * (base[i][j] - (1.0 if i == j else 0.0))
                 for j in range(3)] for i in range(3)]

    def test_isochoric_rotation_cycle_stresses_energy_and_vtu(self):
        fractions = (0.5, 1.0, 0.5, 0.0, 1.0)
        mesh = catory.box(1.0, 1.0, 1.0, 1, 1, 1)
        model = catory.SolidModel(
            mesh, self.E, self.NU, fractions=fractions, hyperelastic=True)
        base = self.deformation()
        for node, point in enumerate(mesh.points):
            model.fix(node, ux=sum(base[0][j] * point[j] for j in range(3)) - point[0],
                      uy=sum(base[1][j] * point[j] for j in range(3)) - point[1],
                      uz=sum(base[2][j] * point[j] for j in range(3)) - point[2])
        result = model.solve()
        self.assertEqual(len(result.fraction_history), len(fractions))
        for fraction, record in zip(fractions, result.fraction_history):
            F = self.scaled(fraction)
            state = oracle_general(self.E, self.NU, F)
            self.assertEqual(record.fraction, fraction)
            self.close(record.energy_J, state["W"] * 1.0,
                       max(abs(state["W"]), 1.0), 1e-7)
            self.close(record.min_J, state["J"], state["J"], 1e-7)
            self.close(record.max_J, state["J"], state["J"], 1e-7)
        final = oracle_general(self.E, self.NU, base)
        self.close(final["W"], 4.05e6, 4.05e6, 1e-12)
        self.close(final["sigma"][0], 22.5e6 * self.C * self.C
                   - 14.4e6 * self.S * self.S, 22.5e6, 1e-6)
        for stress, vm in zip(result.stress, result.von_mises):
            for got, want in zip(stress, final["sigma"]):
                self.close(got, want, 22.5e6, 1e-6)
            self.close(vm, final["von_mises"], 22.5e6, 1e-6)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rotated.vtu"
            result.write_vtu(path)
            piece, arrays = read_vtu(path)
        self.assertEqual(int(piece.get("NumberOfPoints")), len(mesh.points))
        self.assertEqual(int(piece.get("NumberOfCells")), len(mesh.cells))
        self.assertEqual(arrays["stress_Pa"][0], 6)
        self.assertEqual(arrays["stress_Pa"][2],
                         ["XX", "YY", "ZZ", "XY", "YZ", "XZ"])
        self.assertEqual(arrays["displacement_m"][0], 3)
        self.assertEqual(arrays["reaction_N"][0], 3)
        self.assertNotIn("plastic_strain", arrays)

        zero_model = catory.SolidModel(
            mesh, self.E, self.NU, fractions=(1.0, 0.0), hyperelastic=True)
        for node, point in enumerate(mesh.points):
            zero_model.fix(
                node,
                ux=sum(base[0][j] * point[j] for j in range(3)) - point[0],
                uy=sum(base[1][j] * point[j] for j in range(3)) - point[1],
                uz=sum(base[2][j] * point[j] for j in range(3)) - point[2])
        zero = zero_model.solve()
        self.assertEqual(zero.fraction_history[-1].energy_J, 0.0)
        for row in zero.displacement + zero.stress:
            for value in row:
                self.assertEqual(value, 0.0)


class ModelApiAndGroups(Close, unittest.TestCase):
    E, NU = 1000.0, 0.3

    def setUp(self):
        self.mesh = catory.box(1.0, 1.0, 1.0, 1, 1, 1)

    def test_explicit_options_text_and_atomic_updates(self):
        linear = catory.SolidModel(self.mesh, self.E, self.NU)
        self.assertFalse(linear.hyperelastic)
        self.assertIsNone(linear.fractions)
        self.assertNotIn("hyperelastic", linear.to_text())
        self.assertNotIn("fractions", linear.to_text())
        expected_prefix = f"material {self.E!r} {self.NU!r}\nnode 1 "
        self.assertTrue(linear.to_text().startswith(expected_prefix))
        model = catory.SolidModel(
            self.mesh, self.E, self.NU,
            fractions=(0.5, 0.5), hyperelastic=True)
        self.assertTrue(model.hyperelastic)
        self.assertEqual(model.fractions, (0.5, 0.5))
        lines = model.to_text().splitlines()
        self.assertEqual(lines[:3],
                         [f"material {self.E!r} {self.NU!r}",
                          "hyperelastic", "fractions 0.5 0.5"])
        before = model.to_text()
        for bad in (1, 0, None, "yes", [], {}):
            with self.subTest(bad=bad), self.assertRaises(catory.ModelError):
                catory.SolidModel(self.mesh, self.E, self.NU,
                                  hyperelastic=bad)
            with self.subTest(bad=bad), self.assertRaises(catory.ModelError):
                model.hyperelastic = bad
            self.assertEqual(model.to_text(), before)
        for bad in ((), [], (0.5, -0.1), (math.nan,), (math.inf,),
                    "0.5", b"0.5", {0.5}, (True,)):
            with self.subTest(bad=bad), self.assertRaises(catory.ModelError):
                catory.SolidModel(self.mesh, self.E, self.NU, fractions=bad)
            with self.subTest(bad=bad), self.assertRaises(catory.ModelError):
                model.fractions = bad
            self.assertEqual(model.to_text(), before)
        model.hyperelastic = False
        self.assertFalse(model.hyperelastic)
        self.assertNotIn("hyperelastic", model.to_text().splitlines())
        model.fractions = None
        self.assertIsNone(model.fractions)
        self.assertEqual(model.to_text(), linear.to_text())

    def test_groups_reuse_and_linear_api_is_preserved(self):
        model = catory.SolidModel(
            self.mesh, self.E, self.NU,
            fractions=(0.5, 1.0, 0.5, 0.0), hyperelastic=True)
        model.fix("xmin", ux=0.0)
        model.fix("xmax", ux=0.1)
        model.fix("ymin", uy=0.0)
        model.fix("zmin", uz=0.0)
        # Repeating identical prescriptions, including through overlapping
        # groups, is allowed; changing one raises atomically.
        model.fix("xmin", ux=0.0)
        model.fix("zmin", uz=0.0)
        before = model.to_text()
        with self.assertRaises(catory.ModelError):
            model.fix("xmax", ux=0.2)
        with self.assertRaises(catory.ModelError):
            model.fix("xmin", ux=0.1)
        self.assertEqual(model.to_text(), before)
        result = model.solve()
        self.assertEqual([r.fraction for r in result.fraction_history],
                         [0.5, 1.0, 0.5, 0.0])
        for row in result.displacement + result.stress + result.reaction:
            for value in row:
                self.assertEqual(value, 0.0)

        # A linear model on the same mesh keeps its previous API and text.
        linear = catory.SolidModel(self.mesh, self.E, self.NU)
        self.assertNotIn("hyperelastic", linear.to_text())
        linear.fix("xmin", ux=0.0)
        linear.fix("xmax", ux=0.1)
        linear.fix("ymin", uy=0.0)
        linear.fix("zmin", uz=0.0)
        direct = linear.solve()
        self.assertEqual(direct.fraction_history, ())
        self.assertIsInstance(direct.fractions, tuple)

        fractioned = catory.SolidModel(
            self.mesh, self.E, 0.0, fractions=(0.5, 1.0, 0.5, 0.0))
        fractioned.fix("xmin", ux=0.0)
        fractioned.fix("xmax", ux=0.1)
        fractioned.fix("ymin", uy=0.0)
        fractioned.fix("zmin", uz=0.0)
        history = fractioned.solve().fraction_history
        self.assertEqual(len(history), 4)
        for record in history:
            self.assertIsInstance(record, catory.SolidFractionRecord)
            self.assertEqual(record.newton_iterations, 0)
            self.assertGreaterEqual(record.accepted_residual_norm, 0.0)
        self.assertEqual([r.fraction for r in history],
                         [0.5, 1.0, 0.5, 0.0])

    def test_gmsh_groups_compose_with_hyperelasticity(self):
        mesh, groups = catory.read_gmsh(
            Path(__file__).resolve().parent / "data" / "tetra_v41.msh")
        self.assertEqual(set(groups), {"body"})
        model = catory.SolidModel(
            mesh, self.E, self.NU, fractions=(0.5, 1.0), hyperelastic=True)
        model.fix("xmin", ux=0.0)
        model.fix("xmax", ux=0.1)
        model.fix("ymin", uy=0.0)
        model.fix("zmin", uz=0.0)
        result = model.solve()
        state = oracle_uniaxial(self.E, self.NU, 1.1)
        record = result.fraction_history[-1]
        self.close(record.energy_J, state["W"] * 1.0, state["W"], 1e-7)
        self.close(record.sum_rx_N, state["P_xx"], abs(state["P_xx"]), 1e-7)


class Rejections(Close, unittest.TestCase):
    def mesh(self):
        return catory.box(1.0, 1.0, 1.0, 1, 1, 1)

    def test_invalid_material_and_inversion_are_reported(self):
        model = catory.SolidModel(
            self.mesh(), 1000.0, 0.5, fractions=(1.0,), hyperelastic=True)
        model.fix("xmin", ux=0.0)
        model.fix("xmax", ux=0.1)
        model.fix("ymin", uy=0.0)
        model.fix("zmin", uz=0.0)
        with self.assertRaises(catory.InputRejected) as caught:
            model.solve()
        self.assertEqual(caught.exception.returncode, 2)
        self.assertIn("nu must satisfy", str(caught.exception))

        inverted = catory.SolidModel(
            self.mesh(), 1000.0, 0.3, fractions=(1.0,), hyperelastic=True)
        inverted.fix("xmin", ux=0.0)
        inverted.fix("xmax", ux=-1.0)
        inverted.fix("ymin", uy=0.0)
        inverted.fix("zmin", uz=0.0)
        with self.assertRaises(catory.SolveFailed) as caught:
            inverted.solve()
        self.assertEqual(caught.exception.returncode, 1)
        self.assertIn("non-positive determinant", str(caught.exception))


class DiagnosticsValidation(unittest.TestCase):
    def setUp(self):
        self.mesh = catory.box(1.0, 1.0, 1.0, 1, 1, 1)
        self.model = catory.SolidModel(
            self.mesh, 1000.0, 0.3, fractions=(0.5,), hyperelastic=True)
        self.model.fix("xmin", ux=0.0)
        self.model.fix("xmax", ux=0.1)
        self.model.fix("ymin", uy=0.0)
        self.model.fix("zmin", uz=0.0)
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.fake = self.folder / "fake-solid"
        self.fake.write_text(
            '#!/bin/sh\ncat "$(dirname "$0")/reply"\n'
            'cat "$(dirname "$0")/diag" >&2\n')
        self.fake.chmod(self.fake.stat().st_mode | stat.S_IXUSR)
        self.diag_path = self.folder / "diag"

    def tearDown(self):
        self.tmp.cleanup()

    def capture(self, model):
        executable = engine.find_binary("solid")
        model_path = self.folder / "capture_model.txt"
        out_path = self.folder / "capture_out.txt"
        err_path = self.folder / "capture_err.txt"
        model_path.write_text(model.to_text(), encoding="utf-8")
        with out_path.open("wb") as out, err_path.open("wb") as err:
            done = subprocess.run(
                [str(executable), str(model_path)], stdout=out, stderr=err,
                timeout=30, check=False)
        if done.returncode != 0:
            raise AssertionError(
                f"solver failed with status {done.returncode}: "
                f"{err_path.read_text(encoding='utf-8', errors='replace')}")
        return (out_path.read_text(encoding="utf-8"),
                err_path.read_text(encoding="utf-8"))

    def solve_with(self, model, diag, reply):
        self.model = model
        self.diag_path.write_text(diag, encoding="utf-8")
        (self.folder / "reply").write_text(reply, encoding="utf-8")
        return model.solve(binary=self.fake)

    def test_valid_history_tokens_and_zero_fraction(self):
        reply, diag = self.capture(self.model)
        result = self.solve_with(self.model, diag, reply)
        self.assertIsInstance(result.fraction_history, tuple)
        record = result.fraction_history[0]
        self.assertIsInstance(record, catory.SolidHyperelasticFractionRecord)
        self.assertEqual(record.fraction, 0.5)
        with self.assertRaises(AttributeError):
            record.energy_J = 0.0

        state = next(line for line in diag.splitlines()
                     if ": hyperelastic energy_J " in line)
        match = re.search(r"energy_J (\S+) min_J (\S+) max_J (\S+)", state)
        self.assertIsNotNone(match)
        replaced = (state.replace(f"energy_J {match.group(1)}", "energy_J 0e-999")
                    .replace(f"min_J {match.group(2)}", "min_J 5e-324")
                    .replace(f"max_J {match.group(3)}", "max_J 5e-324"))
        record = self.solve_with(
            self.model, diag.replace(state, replaced), reply).fraction_history[0]
        self.assertEqual(record.energy_J, 0.0)
        self.assertEqual((record.min_J, record.max_J), (5e-324, 5e-324))

        zero = catory.SolidModel(
            self.mesh, 1000.0, 0.3, fractions=(0.0,), hyperelastic=True)
        zero.fix("xmin", ux=0.0)
        zero.fix("xmax", ux=0.1)
        zero.fix("ymin", uy=0.0)
        zero.fix("zmin", uz=0.0)
        zero_reply, zero_diag = self.capture(zero)
        record = self.solve_with(zero, zero_diag, zero_reply).fraction_history[0]
        self.assertEqual(record.fraction, 0.0)
        self.assertEqual(record.newton_iterations, 0)
        self.assertEqual(record.accepted_residual_norm, 0.0)
        self.assertEqual((record.sum_rx_N, record.sum_ry_N, record.sum_rz_N),
                         (0.0, 0.0, 0.0))
        self.assertEqual((record.energy_J, record.min_J, record.max_J),
                         (0.0, 1.0, 1.0))
        zero_state = next(line for line in zero_diag.splitlines()
                          if ": hyperelastic energy_J " in line)
        for replacement in (
                zero_state.replace("energy_J 0.0", "energy_J 1.0"),
                zero_state.replace("min_J 1.0", "min_J 1.1"),
                zero_state.replace("max_J 1.0", "max_J 0.9"),
                zero_state.replace("min_J 1.0", "min_J 0.9")):
            with self.subTest(zero_mutation=replacement), \
                    self.assertRaises(catory.OutputError):
                self.solve_with(
                    zero, zero_diag.replace(zero_state, replacement), zero_reply)
        zero_summary = next(line for line in zero_diag.splitlines()
                            if "newton iterations" in line)
        for field in ("sum_rx_N", "sum_ry_N", "sum_rz_N"):
            mutated = re.sub(rf"{field} \S+", f"{field} 1.0", zero_summary)
            with self.subTest(zero_balance=field), \
                    self.assertRaises(catory.OutputError):
                self.solve_with(
                    zero, zero_diag.replace(zero_summary, mutated), zero_reply)

    def test_missing_extra_reordered_and_inconsistent_diagnostics(self):
        reply, diag = self.capture(self.model)
        result = self.solve_with(self.model, diag, reply)
        self.assertEqual(result.fraction_history[0].fraction, 0.5)
        lines = diag.splitlines(keepends=True)
        trace = [line for line in lines if ": iteration " in line]
        summary = next(line for line in lines if "newton iterations" in line)
        state = next(line for line in lines if ": hyperelastic energy_J " in line)
        good = "".join(trace) + summary + state
        last_residual = re.search(r"residual_norm (\S+)", trace[-1]).group(1)
        accepted = re.search(r"accepted_residual_norm (\S+)", summary).group(1)
        bad = {
            "missing trace": "".join(trace[1:]) + summary + state,
            "missing state": "".join(trace) + summary,
            "extra state": good + state,
            "state before summary": state + "".join(trace) + summary,
            "timing inside trace": (
                trace[0] + "timing tasks=1 parse_ns=2 assembly_ns=3 "
                "supports_ns=4 solve_ns=5 total_ns=14\n"
                + "".join(trace[1:]) + summary + state),
            "timing inside state": (
                "".join(trace) + summary
                + "timing tasks=1 parse_ns=2 assembly_ns=3 supports_ns=4 "
                  "solve_ns=5 total_ns=14\n" + state),
            "missing state before next trace": "".join(trace) + summary + trace[0],
            "wrong state fraction": good.replace(
                "fraction 0.5: hyperelastic", "fraction 1.0: hyperelastic"),
            "inconsistent residual": (
                "".join(trace[:-1])
                + trace[-1].replace(f"residual_norm {last_residual}",
                                    "residual_norm 0.5")
                + summary + state),
            "skipped trace": ("".join(trace).replace("iteration 0", "iteration 1")
                              + summary + state),
            "count too large": good.replace(
                f"iterations {len(trace) - 1}",
                f"iterations {len(trace)}", 1),
            "wrong summary fraction": good.replace(
                "fraction 0.5: newton", "fraction 0.25: newton"),
            "negative residual": good.replace(
                f"accepted_residual_norm {accepted}",
                "accepted_residual_norm -1.0", 1),
            "summary missing ry": summary.replace("sum_ry_N", "sum_ry"),
            "summary missing rz": summary.replace(" sum_rz_N 0.0", ""),
            "summary extra field": summary.replace("\n", " extra 1\n"),
            "malformed state": state.replace(" max_J", ""),
            "renamed state field": state.replace("energy_J", "energy"),
            "state extra field": state.replace("\n", " extra 1\n"),
            "blank line": good + "\n",
            "garbage": good + "solver chatter\n",
        }
        for name, text in bad.items():
            with self.subTest(name=name), \
                    self.assertRaises(catory.OutputError):
                self.solve_with(self.model, text, reply)
        old_values = {
            "energy_J": re.search(r"energy_J (\S+)", state).group(1),
            "min_J": re.search(r"min_J (\S+)", state).group(1),
            "max_J": re.search(r"max_J (\S+)", state).group(1),
        }
        replacement_cases = (
            ("energy_J", "energy_J -1.0"),
            ("energy_J", "energy_J nan"),
            ("energy_J", "energy_J inf"),
            ("energy_J", "energy_J 1e-999"),
            ("energy_J", "energy_J 1_2"),
            ("min_J", "min_J 0.0"),
            ("min_J", "min_J -1.0"),
            ("min_J", "min_J nan"),
            ("min_J", "min_J 1e-999"),
            ("max_J", "max_J 0.0"),
            ("max_J", "max_J -2.0"),
            ("max_J", "max_J 1e-999"),
        )
        for field, replacement in replacement_cases:
            mutated = state.replace(
                f"{field} {old_values[field]}", replacement, 1)
            with self.subTest(replacement=replacement), \
                    self.assertRaises(catory.OutputError):
                self.solve_with(self.model, "".join(trace) + summary + mutated,
                                reply)
        for mutated in (
                state.replace(f"min_J {old_values['min_J']}", "min_J 2.0"),
                state.replace(f"max_J {old_values['max_J']}", "max_J 0.5")):
            with self.subTest(order=mutated), \
                    self.assertRaises(catory.OutputError):
                self.solve_with(self.model, "".join(trace) + summary + mutated,
                                reply)

    def test_balances_solver_line_and_equilibrium_are_checked(self):
        hyper_model = self.model
        reply, diag = self.capture(hyper_model)
        result = self.solve_with(hyper_model, diag, reply)
        self.assertGreater(abs(result.fraction_history[0].sum_rx_N), 1.0)
        summary = next(line for line in diag.splitlines()
                       if "newton iterations" in line)
        for field in ("sum_rx_N", "sum_ry_N", "sum_rz_N"):
            mutated = re.sub(rf"{field} \S+", f"{field} 123.0", summary)
            with self.subTest(balance=field), \
                    self.assertRaises(catory.OutputError):
                self.solve_with(hyper_model, diag.replace(summary, mutated), reply)
        solver = next(line for line in reply.splitlines()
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
                self.solve_with(hyper_model, diag, reply.replace(solver, mutated))
        equilibrium = next(line for line in reply.splitlines()
                           if line.startswith("# equilibrium "))
        for field in ("sum_fx_N", "sum_fy_N", "sum_fz_N",
                      "sum_mx_Nm", "sum_my_Nm", "sum_mz_Nm"):
            mutated = re.sub(rf"{field} \S+", f"{field} 123.0", equilibrium)
            with self.subTest(equilibrium=field), \
                    self.assertRaises(catory.OutputError):
                self.solve_with(hyper_model, diag, reply.replace(equilibrium, mutated))

        linear = catory.SolidModel(
            self.mesh, 1000.0, 0.3, fractions=(0.5,), hyperelastic=False)
        linear.fix("xmin", ux=0.0)
        linear.fix("xmax", ux=0.1)
        linear.fix("ymin", uy=0.0)
        linear.fix("zmin", uz=0.0)
        linear_reply, linear_real_diag = self.capture(linear)
        record = self.solve_with(
            linear, linear_real_diag, linear_reply).fraction_history[0]
        self.assertIsInstance(record, catory.SolidFractionRecord)
        linear_diag = (
            "# fraction 0.5: newton iterations 0 accepted_residual_norm 0.0\n")
        for bad in (
                "# fraction 0.5: iteration 0 residual_norm 0.0\n" + linear_diag,
                "# fraction 0.5: newton iterations 1 accepted_residual_norm 0.0\n",
                "# fraction 0.5: newton iterations 0 accepted_residual_norm -1.0\n",
                linear_diag.replace("0.5", "0.25"),
                linear_diag + "\n", linear_diag + "chatter\n",
                linear_diag.replace("newton", "newton iterations 0 sum_rx_N 0.0")):
            with self.subTest(linear=bad), \
                    self.assertRaises(catory.OutputError):
                self.solve_with(linear, bad, linear_reply)
        hyper_diag = (
            "# fraction 0.5: iteration 0 residual_norm 0.0\n"
            "# fraction 0.5: newton iterations 0 accepted_residual_norm 0.0 "
            "sum_rx_N 0.0 sum_ry_N 0.0 sum_rz_N 0.0\n"
            "# fraction 0.5: hyperelastic energy_J 0.0 min_J 1.0 max_J 1.0\n")
        with self.assertRaises(catory.OutputError):
            self.solve_with(linear, hyper_diag, linear_reply)
        with self.assertRaises(catory.OutputError):
            self.solve_with(hyper_model, linear_diag, linear_reply)
        with self.assertRaises(catory.OutputError):
            self.solve_with(hyper_model, hyper_diag, linear_reply)
        timing = ("timing tasks=1 parse_ns=2 assembly_ns=3 supports_ns=4 "
                  "solve_ns=5 total_ns=14\n")
        self.assertEqual(len(self.solve_with(
            linear, linear_real_diag + timing, linear_reply).fraction_history), 1)

        plain = catory.SolidModel(self.mesh, 1000.0, 0.3)
        plain.fix("xmin", ux=0.0)
        plain.fix("xmax", ux=0.1)
        plain.fix("ymin", uy=0.0)
        plain.fix("zmin", uz=0.0)
        plain_reply, plain_diag = self.capture(plain)
        self.assertEqual(self.solve_with(
            plain, plain_diag, plain_reply).fraction_history, ())
        with self.assertRaises(catory.OutputError):
            self.solve_with(plain, linear_diag, plain_reply)


class ExampleScript(Close, unittest.TestCase):
    SCRIPT = PACKAGE / "examples" / "hyperelastic_block.py"
    E, NU = 1000.0, 0.3
    PEAK = 0.2
    FRACTIONS = (0.5, 1.0, 0.5, 0.0, 1.0)

    def run_script(self, folder, arguments):
        env = dict(os.environ, PYTHONPATH=str(PACKAGE))
        out_file = Path(folder) / "stdout.txt"
        err_file = Path(folder) / "stderr.txt"
        with out_file.open("wb") as out, err_file.open("wb") as err:
            done = subprocess.run(
                [sys.executable, str(self.SCRIPT), *map(str, arguments)],
                cwd=folder, env=env, stdout=out, stderr=err, timeout=120)
        return (done.returncode, out_file.read_text(encoding="utf-8"),
                err_file.read_text(encoding="utf-8"))

    def test_curve_json_final_vtu_and_single_vtu_argument(self):
        with tempfile.TemporaryDirectory() as folder:
            json_path = Path(folder) / "curve.json"
            vtu_path = Path(folder) / "final.vtu"
            code, stdout, stderr = self.run_script(
                folder, [json_path, vtu_path])
            self.assertEqual(code, 0, stderr)
            self.assertEqual(stderr, "")
            history = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(len(history), len(self.FRACTIONS))
            for fraction, row in zip(self.FRACTIONS, history):
                self.assertEqual(row["fraction"], fraction)
                self.assertAlmostEqual(row["prescribed_ux_m"],
                                       self.PEAK * fraction, delta=1e-15)
                state = oracle_uniaxial(self.E, self.NU,
                                        1.0 + self.PEAK * fraction)
                area = 0.5 * 0.5
                volume = 1.0 * 0.5 * 0.5
                self.close(row["sum_rx_N"], state["P_xx"] * area,
                           abs(state["P_xx"] * area) + 1.0)
                self.close(row["sum_ry_N"], 0.0, 1.0)
                self.close(row["sum_rz_N"], 0.0, 1.0)
                self.close(row["energy_J"], state["W"] * volume,
                           abs(state["W"] * volume) + 1.0)
                self.close(row["min_J"], state["J"], state["J"], 1e-7)
                self.close(row["max_J"], state["J"], state["J"], 1e-7)
                self.assertIsInstance(row["iterations"], int)
                self.assertGreaterEqual(row["iterations"], 0)
                self.assertGreaterEqual(row["residual"], 0.0)
            self.assertEqual(history[3]["energy_J"], 0.0)
            self.assertEqual(history[3]["min_J"], 1.0)
            for left, right in ((0, 2), (1, 4)):
                for key in ("energy_J", "sum_rx_N"):
                    self.assertAlmostEqual(
                        history[left][key], history[right][key],
                        delta=1e-10 * abs(history[left][key]))
            piece, arrays = read_vtu(vtu_path)
            self.assertEqual(int(piece.get("NumberOfPoints")), 27)
            self.assertEqual(int(piece.get("NumberOfCells")), 48)
            width, stress, components = arrays["stress_Pa"]
            self.assertEqual((width, components),
                             (6, ["XX", "YY", "ZZ", "XY", "YZ", "XZ"]))
            final = oracle_uniaxial(self.E, self.NU, 1.0 + self.PEAK)
            self.close(stress[0], final["sigma_xx"], abs(final["sigma_xx"]))
            self.close(stress[1], 0.0, abs(final["sigma_xx"]))
            self.assertNotIn("plastic_strain", arrays)
            self.assertIn(f"final sxx_Pa {final['sigma_xx']:.6e}", stdout)

        # Single .vtu argument writes the default JSON beside it in cwd, the
        # convention used by tools/check_installed.py.
        with tempfile.TemporaryDirectory() as folder:
            vtu_path = Path(folder) / "block.vtu"
            code, _, stderr = self.run_script(folder, [vtu_path])
            self.assertEqual(code, 0, stderr)
            self.assertTrue(vtu_path.is_file())
            json_path = Path(folder) / "hyperelastic_block.json"
            self.assertTrue(json_path.is_file())
            history = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual([row["fraction"] for row in history],
                             list(self.FRACTIONS))
            piece, arrays = read_vtu(vtu_path)
            self.assertEqual(int(piece.get("NumberOfCells")), 48)


if __name__ == "__main__":
    unittest.main()
