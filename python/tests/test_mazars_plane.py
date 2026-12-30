"""End-to-end tests of the local plane-stress Mazars damage path in Python.

The oracles below are independent of Blood. They use the plane-stress
uniaxial and shear closed forms documented in plane/README.md: the three
principal strains include ezz = -nu/(1-nu) (exx + eyy), the irreversible
history is kappa = max(previous kappa, eps_eq), the branch damages follow
D(k) = 1 - (1 - A) K0/k - A exp(-B (k - K0)) clamped to [0, 1], and with
beta = 1 the stress is (1 - alpha_t d_t - alpha_c d_c) D_e eps.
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
from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest import mock

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory import engine as engine_module  # noqa: E402
from catory import results as result_module  # noqa: E402

REL = 1e-7

E = 1000.0
NU = 0.3
THICKNESS = 0.1
PARAMS = (1e-4, 0.5, 2000.0, 1.34, 2537.0)


def branch(kappa, k0, a, b):
    if kappa <= k0:
        return 0.0
    raw = 1.0 - (1.0 - a) * k0 / kappa - a * math.exp(-b * (kappa - k0))
    return min(1.0, max(0.0, raw))


def uniaxial_oracle(young, poisson, strain, kappa, params):
    """Plane-stress uniaxial state for a prescribed axial strain."""
    k0, at, bt, ac, bc = params
    if strain >= 0.0:
        eps_eq = strain
        alpha_t = 1.0 if eps_eq > 0.0 else 0.0
        alpha_c = 0.0
    else:
        axial = -strain
        eps_eq = math.sqrt(2.0) * poisson * axial
        alpha_t = 0.0
        alpha_c = 1.0 if eps_eq > 0.0 else 0.0
    new_kappa = max(kappa, eps_eq)
    dt = branch(new_kappa, k0, at, bt)
    dc = branch(new_kappa, k0, ac, bc)
    damage = min(1.0, max(0.0, alpha_t * dt + alpha_c * dc))
    stress = (1.0 - damage) * young * strain
    return {
        "kappa": new_kappa,
        "eps_eq": eps_eq,
        "alpha_t": alpha_t,
        "alpha_c": alpha_c,
        "d_t": dt,
        "d_c": dc,
        "damage": damage,
        "stress": stress,
    }


def make_strip(fractions, params=PARAMS, young=E, poisson=NU, peak=3e-4,
               height=0.2):
    mesh = catory.rectangle(1.0, height, 2, 2)
    model = catory.PlaneModel(
        mesh, young, poisson, THICKNESS, mazars=params, fractions=fractions)
    model.fix("xmin", ux=0.0)
    model.fix(0, uy=0.0)
    model.fix("xmax", ux=peak)
    return model, mesh


def make_compression_strip(axial, fractions, params=PARAMS):
    mesh = catory.rectangle(1.0, 0.2, 2, 2)
    model = catory.PlaneModel(
        mesh, E, NU, THICKNESS, mazars=params, fractions=fractions)
    model.fix("xmin", ux=0.0)
    model.fix(0, uy=0.0)
    model.fix("xmax", ux=-axial)
    return model, mesh


def make_shear(gamma, fractions, params=(1e-4, 0.8, 800.0, 1.34, 2537.0)):
    mesh = catory.rectangle(1.0, 0.4, 2, 2)
    model = catory.PlaneModel(
        mesh, E, NU, THICKNESS, mazars=params, fractions=fractions)
    center = min(range(len(mesh.points)),
                 key=lambda i: abs(mesh.points[i][0] - 0.5)
                 + abs(mesh.points[i][1] - 0.2))
    for index, (_, y) in enumerate(mesh.points):
        if index == center:
            continue
        model.fix(index, ux=gamma * y, uy=0.0)
    return model, mesh, center


def read_vtu(path):
    piece = ET.parse(path).getroot().find("UnstructuredGrid/Piece")
    arrays = {}
    for array in piece.iter("DataArray"):
        width = int(array.get("NumberOfComponents", 1))
        arrays[array.get("Name")] = (
            width, [float(value) for value in array.text.split()])
    return piece, arrays


class Close(unittest.TestCase):
    def close(self, got, want, scale, rel=REL):
        self.assertLessEqual(
            abs(got - want), rel * max(abs(scale), abs(want), 1e-300),
            f"got {got!r}, want {want!r}, scale {scale!r}")

    def check_element(self, element_record, oracle, element_index):
        self.assertEqual(element_record.element, element_index)
        for key in ("kappa", "damage", "eps_eq", "alpha_t", "alpha_c",
                    "d_t", "d_c"):
            value = getattr(element_record, key)
            expected = oracle[key]
            scale = 1.0 if key in ("alpha_t", "alpha_c") else max(abs(expected), 1e-12)
            self.close(value, expected, scale, 1e-7)


class TensionCycleOracle(Close):
    FRACTIONS = (0.5, 1.0, 0.35, 0.0, 0.8)
    PEAK = 3e-4
    HEIGHT = 0.2

    def check_cycle(self, result, mesh, fractions=None):
        if fractions is None:
            fractions = self.FRACTIONS
        self.assertIsInstance(result.fraction_history, tuple)
        self.assertIs(result.fractions, result.fraction_history)
        self.assertEqual(len(result.fraction_history), len(fractions))
        kappa = 0.0
        area = THICKNESS * self.HEIGHT
        for index, (fraction, record) in enumerate(
                zip(fractions, result.fraction_history), 1):
            self.assertIsInstance(record, catory.MazarsFractionRecord)
            self.assertEqual(record.fraction, fraction)
            self.assertEqual(record.step, index)
            self.assertGreaterEqual(record.iterations, 0)
            self.assertLessEqual(record.iterations, 100)
            self.assertGreaterEqual(record.accepted_residual_norm, 0.0)
            self.assertIsInstance(record.elements, tuple)
            self.assertEqual(len(record.elements), len(mesh.cells))
            oracle = uniaxial_oracle(E, NU, self.PEAK * fraction, kappa,
                                     PARAMS)
            kappa = oracle["kappa"]
            self.close(record.sum_rx_N, oracle["stress"] * area,
                       abs(oracle["stress"] * area) + 1e-12, 1e-6)
            self.close(record.sum_fy_N, 0.0, 1.0, 1e-9)
            for cell, element in enumerate(record.elements):
                self.assertIsInstance(element, catory.MazarsElementRecord)
                self.check_element(element, oracle, cell)
                self.assertLessEqual(element.damage, 1.0)
                self.assertGreaterEqual(element.damage, 0.0)
            if fraction == 0.0:
                self.assertEqual(record.iterations, 0)
                self.assertEqual(record.accepted_residual_norm, 0.0)
                self.assertEqual(record.sum_rx_N, 0.0)
                self.assertEqual(record.sum_fy_N, 0.0)
                for element in record.elements:
                    self.assertEqual(element.eps_eq, 0.0)
                    self.assertEqual(element.alpha_t, 0.0)
                    self.assertEqual(element.alpha_c, 0.0)
                    self.assertEqual(element.damage, 0.0)
                    self.assertGreater(element.kappa, PARAMS[0])
                    self.assertGreater(element.d_t, 0.0)
            else:
                self.assertGreater(record.sum_rx_N, 0.0)
        # Irreversible history never decreases and the final reload below the
        # peak uses the retained kappa while its strain is smaller.
        for cell in range(len(mesh.cells)):
            kappas = [record.elements[cell].kappa
                      for record in result.fraction_history]
            self.assertEqual(kappas, sorted(kappas))
            self.assertEqual(kappas[-1], kappas[1])
            self.assertGreater(kappas[2], 0.0)
            final = result.fraction_history[-1].elements[cell]
            self.assertLess(final.eps_eq, final.kappa)
            self.assertGreater(final.damage, 0.0)
            self.close(result.kappa[cell], final.kappa, final.kappa, 1e-12)
            self.close(result.damage[cell], final.damage, final.damage, 1e-12)

    def test_tension_cycle_pcg_and_direct_match_oracle(self):
        for direct in (False, True):
            with self.subTest(direct=direct):
                model, mesh = make_strip(self.FRACTIONS)
                result = model.solve(direct=direct)
                self.assertEqual(result.method, "ldlt" if direct else "cg")
                self.assertEqual(result.factor_bytes > 0, direct)
                self.check_cycle(result, mesh)
                # Final stress is the damaged uniaxial stress.
                oracle = uniaxial_oracle(E, NU, self.PEAK * 0.8, 0.0, PARAMS)
                final_peak = uniaxial_oracle(
                    E, NU, self.PEAK, 0.0, PARAMS)["kappa"]
                final = uniaxial_oracle(E, NU, self.PEAK * 0.8,
                                        final_peak, PARAMS)
                for sxx, syy, sxy in result.stress:
                    self.close(sxx, final["stress"], abs(final["stress"]), 1e-6)
                    self.close(syy, 0.0, abs(final["stress"]), 1e-6)
                    self.close(sxy, 0.0, abs(final["stress"]), 1e-6)
                self.assertNotEqual(oracle["damage"], 0.0)

    def test_history_records_are_immutable(self):
        model, mesh = make_strip(self.FRACTIONS)
        result = model.solve()
        record = result.fraction_history[0]
        element = record.elements[0]
        self.assertIsInstance(result.fraction_history, tuple)
        self.assertIsInstance(record.elements, tuple)
        with self.assertRaises(FrozenInstanceError):
            record.fraction = 0.1
        with self.assertRaises(FrozenInstanceError):
            element.kappa = 0.1
        with self.assertRaises(FrozenInstanceError):
            element.damage = 0.1
        with self.assertRaises(AttributeError):
            record.elements = ()
        with self.assertRaises(AttributeError):
            element.element = 1
        self.assertEqual(element.index, element.element)
        self.assertEqual(element.equivalent_strain, element.eps_eq)
        self.assertEqual(element.damage_t, element.d_t)
        self.assertEqual(element.damage_c, element.d_c)
        self.assertEqual(record.newton_iterations, record.iterations)
        self.assertEqual(record.secant_iterations, record.iterations)

    def test_compression_uses_out_of_plane_ezz_and_clamped_ac(self):
        axial = 7e-4
        fractions = (0.5, 1.0)
        for direct in (False, True):
            with self.subTest(direct=direct):
                model, mesh = make_compression_strip(axial, fractions)
                result = model.solve(direct=direct)
                eps_eq = math.sqrt(2.0) * NU * axial
                damage_c = branch(eps_eq, PARAMS[0], PARAMS[3], PARAMS[4])
                damage_t = branch(eps_eq, PARAMS[0], PARAMS[1], PARAMS[2])
                stress = -(1.0 - damage_c) * E * axial
                area = THICKNESS * 0.2
                record = result.fraction_history[-1]
                self.assertGreater(damage_c, 0.0)
                self.assertLess(damage_c, 1.0)
                self.close(record.sum_rx_N, stress * area, abs(stress * area), 1e-6)
                for cell, element in enumerate(record.elements):
                    self.close(element.kappa, eps_eq, eps_eq, 1e-7)
                    self.close(element.eps_eq, eps_eq, eps_eq, 1e-7)
                    self.assertGreater(element.eps_eq, 1.2 * NU * axial)
                    self.assertLessEqual(element.alpha_t, 1e-9)
                    self.close(element.alpha_c, 1.0, 1.0, 1e-9)
                    self.close(element.d_c, damage_c, max(damage_c, 1e-12), 1e-7)
                    self.close(element.d_t, damage_t, max(damage_t, 1e-12), 1e-7)
                    self.close(element.damage, damage_c, max(damage_c, 1e-12), 1e-7)
                for sxx, syy, sxy in result.stress:
                    self.close(sxx, stress, abs(stress), 1e-6)
                    self.close(syy, 0.0, abs(stress), 1e-6)
                    self.close(sxy, 0.0, abs(stress), 1e-6)

    def test_shear_weights_direction_and_both_solvers(self):
        gamma = 4e-4
        params = (1e-4, 0.8, 800.0, 1.34, 2537.0)
        fractions = (0.5, 1.0)
        runs = {}
        for direct in (False, True):
            with self.subTest(direct=direct):
                model, mesh, _ = make_shear(gamma, fractions, params)
                result = model.solve(direct=direct)
                eps_eq = gamma / 2.0
                dt = branch(eps_eq, params[0], params[1], params[2])
                dc = branch(eps_eq, params[0], params[3], params[4])
                alpha_t = 1.0 / (1.0 + NU)
                alpha_c = NU / (1.0 + NU)
                damage = alpha_t * dt + alpha_c * dc
                shear = E / (2.0 * (1.0 + NU))
                stress_xy = (1.0 - damage) * shear * gamma
                record = result.fraction_history[-1]
                for element in record.elements:
                    self.close(element.kappa, eps_eq, eps_eq, 1e-7)
                    self.close(element.eps_eq, eps_eq, eps_eq, 1e-7)
                    self.close(element.alpha_t, alpha_t, 1.0, 1e-7)
                    self.close(element.alpha_c, alpha_c, 1.0, 1e-7)
                    self.close(element.d_t, dt, max(dt, 1e-12), 1e-7)
                    self.close(element.d_c, dc, max(dc, 1e-12), 1e-7)
                    self.close(element.damage, damage, max(damage, 1e-12), 1e-7)
                for (sxx, syy, sxy), vm in zip(result.stress, result.von_mises):
                    self.close(sxx, 0.0, abs(stress_xy), 1e-6)
                    self.close(syy, 0.0, abs(stress_xy), 1e-6)
                    self.close(sxy, stress_xy, abs(stress_xy), 1e-6)
                    self.close(vm, math.sqrt(3.0) * abs(stress_xy),
                               abs(stress_xy), 1e-6)
                runs[direct] = result
        # The same equivalent strain in tension gives alpha_c ~ 0, so damage
        # direction follows the principal effective stresses.
        tension_model, _ = make_strip((1.0,), params=params, peak=gamma / 2.0)
        tension = tension_model.solve()
        tension_eps = tension.fraction_history[0].elements[0].eps_eq
        self.close(tension_eps, eps_eq, eps_eq, 1e-7)
        tension_damage = tension.fraction_history[0].elements[0].damage
        shear_damage = runs[False].fraction_history[-1].elements[0].damage
        self.assertNotAlmostEqual(tension_damage, shear_damage, delta=1e-4)
        for a, b in zip(runs[False].fraction_history,
                        runs[True].fraction_history):
            for ea, eb in zip(a.elements, b.elements):
                for key in ("kappa", "damage", "eps_eq", "alpha_t",
                            "alpha_c", "d_t", "d_c"):
                    self.close(getattr(ea, key), getattr(eb, key),
                               max(abs(getattr(ea, key)), 1e-12), 1e-7)
        for ra, rb in zip(runs[False].fraction_history,
                          runs[True].fraction_history):
            self.close(ra.sum_rx_N, rb.sum_rx_N, abs(ra.sum_rx_N) + 1.0, 1e-6)

    def test_nonconvergence_fails_cleanly(self):
        mesh = catory.rectangle(1.0, 0.2, 2, 2)
        model = catory.PlaneModel(
            mesh, E, NU, THICKNESS, mazars=PARAMS, fractions=(1.0,))
        model.fix("xmin", ux=0.0)
        model.fix(0, uy=0.0)
        for j, factor in enumerate((0.5, 1.0, 0.5)):
            model.force(j * 3 + 2, fx=factor)
        before = model.to_text()
        with self.assertRaises(catory.SolveFailed) as caught:
            model.solve()
        self.assertEqual(caught.exception.returncode, 1)
        self.assertIn("fraction 1.0", caught.exception.stderr)
        self.assertIn("iteration", caught.exception.stderr)
        self.assertEqual(model.to_text(), before)
        # A rejected Mazars parameter tuple fails at the model boundary.
        with self.assertRaises(catory.ModelError):
            catory.PlaneModel(mesh, E, NU, THICKNESS, mazars=(0.0, 0.5, 1.0, 1.0, 1.0))

    def test_vtu_exports_damage_and_kappa_and_linear_omits_them(self):
        model, mesh = make_strip(self.FRACTIONS)
        result = model.solve()
        final = result.fraction_history[-1]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "strip.vtu"
            result.write_vtu(path)
            piece, arrays = read_vtu(path)
        self.assertEqual(int(piece.get("NumberOfPoints")), len(mesh.points))
        self.assertEqual(int(piece.get("NumberOfCells")), len(mesh.cells))
        self.assertEqual(arrays["damage"][0], 1)
        self.assertEqual(arrays["kappa"][0], 1)
        self.assertEqual(arrays["damage"][1],
                         [element.damage for element in final.elements])
        self.assertEqual(arrays["kappa"][1],
                         [element.kappa for element in final.elements])
        self.assertEqual(arrays["damage"][1], result.damage)
        self.assertEqual(arrays["kappa"][1], result.kappa)
        # Linear models keep empty damage/kappa and omit both VTU arrays.
        linear = catory.PlaneModel(mesh, E, NU, THICKNESS)
        linear.fix("xmin", ux=0.0)
        linear.fix(0, uy=0.0)
        linear.fix("xmax", ux=3e-4)
        linear_result = linear.solve()
        self.assertEqual(linear_result.damage, [])
        self.assertEqual(linear_result.kappa, [])
        self.assertEqual(linear_result.mazars_elements, ())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "linear.vtu"
            linear_result.write_vtu(path)
            _, linear_arrays = read_vtu(path)
        self.assertNotIn("damage", linear_arrays)
        self.assertNotIn("kappa", linear_arrays)


class MaterialsAndComposition(Close):
    def test_groups_material_overrides_and_mazars_text(self):
        mesh = catory.rectangle(1.0, 0.2, 1, 2)
        model = catory.PlaneModel(
            mesh, E, NU, THICKNESS,
            mazars=PARAMS, fractions=(1.0,))
        model.assign_material(mesh.cell_group([1, 2, 3]),
                              catory.Material(young=2000.0, poisson=0.45))
        self.assertEqual(model.mazars, PARAMS)
        lines = model.to_text().splitlines()
        self.assertIn("mazars 0.0001 0.5 2000.0 1.34 2537.0", lines)
        self.assertIn("material_element 2 2000.0 0.45", lines)
        self.assertIn("material_element 4 2000.0 0.45", lines)
        self.assertEqual(sum(line.startswith("mazars ") for line in lines), 1)
        # Prescribe a homogeneous axial compression with zero lateral strain
        # on every node. Each material then has its own ezz, eps_eq, damage
        # and stress; all degrees of freedom are fixed.
        axial = 5e-4
        for index, (x, _) in enumerate(mesh.points):
            model.fix(index, ux=-axial * x, uy=0.0)
        result = model.solve()
        record = result.fraction_history[0]
        for cell, element in enumerate(record.elements):
            young, poisson = ((E, NU) if cell == 0 else (2000.0, 0.45))
            ezz = poisson / (1.0 - poisson) * axial
            dt = branch(ezz, PARAMS[0], PARAMS[1], PARAMS[2])
            dc = branch(ezz, PARAMS[0], PARAMS[3], PARAMS[4])
            self.close(element.kappa, ezz, ezz, 1e-7)
            self.close(element.eps_eq, ezz, ezz, 1e-7)
            self.assertLessEqual(element.alpha_t, 1e-9)
            self.close(element.alpha_c, 1.0, 1.0, 1e-8)
            self.close(element.d_t, dt, max(dt, 1e-12), 1e-7)
            self.close(element.d_c, dc, max(dc, 1e-12), 1e-7)
            self.close(element.damage, dc, max(dc, 1e-12), 1e-7)
            factor = 1.0 / (1.0 - poisson * poisson)
            expected_sxx = -(1.0 - dc) * young * factor * axial
            expected_syy = -(1.0 - dc) * young * factor * poisson * axial
            sxx, syy, sxy = result.stress[cell]
            self.close(sxx, expected_sxx, abs(expected_sxx), 1e-6)
            self.close(syy, expected_syy, abs(expected_syy), 1e-6)
            self.close(sxy, 0.0, abs(expected_sxx), 1e-6)
        self.assertNotAlmostEqual(record.elements[0].kappa,
                                  record.elements[1].kappa, places=8)
        # Conflicting material assignment stays atomic and leaves Mazars.
        before = model.to_text()
        with self.assertRaises(catory.ModelError):
            model.assign_material(mesh.cell_group([1]),
                                  catory.Material(young=3000.0, poisson=0.2))
        self.assertEqual(model.to_text(), before)

    def test_single_fraction_without_fractions_and_aliases(self):
        mesh = catory.rectangle(1.0, 0.2, 1, 1)
        model = catory.PlaneModel(mesh, E, NU, THICKNESS, mazars=PARAMS)
        self.assertEqual(model.mazars, PARAMS)
        self.assertNotIn("fractions ", model.to_text())
        model.fix("xmin", ux=0.0)
        model.fix(0, uy=0.0)
        model.fix("xmax", ux=3e-4)
        result = model.solve()
        self.assertEqual(len(result.fraction_history), 1)
        record = result.fraction_history[0]
        self.assertEqual((record.fraction, record.step), (1.0, 1))
        self.assertEqual(len(record.elements), 2)
        element = record.elements[0]
        self.assertEqual(result.mazars_damage, result.damage)
        self.assertEqual(result.mazars_kappa, result.kappa)
        self.assertIs(result.mazars_elements, record.elements)
        self.assertEqual(element.kappa, result.kappa[0])
        self.assertEqual(element.damage, result.damage[0])
        # A model without mazars keeps an empty history without fractions.
        linear = catory.PlaneModel(mesh, E, NU, THICKNESS)
        linear.fix("xmin", ux=0.0)
        linear.fix(0, uy=0.0)
        linear.fix("xmax", ux=3e-4)
        self.assertEqual(linear.solve().fraction_history, ())

    def test_model_api_validation_conflicts_and_atomic_setters(self):
        mesh = catory.rectangle(1.0, 1.0, 1, 1)
        model = catory.PlaneModel(mesh, E, NU, THICKNESS)
        model.mazars = PARAMS
        self.assertEqual(model.mazars, PARAMS)
        self.assertIn("mazars 0.0001 0.5 2000.0 1.34 2537.0",
                      model.to_text().splitlines())
        for bad in (
                None, (), (1e-4, 0.5, 2000, 1.34), (1e-4, 0.5, 2000, 1.34, 2537, 1),
                "mazars", {1, 2, 3, 4, 5},
                (0.0, 0.5, 2000, 1.34, 2537), (-1e-4, 0.5, 2000, 1.34, 2537),
                (math.nan, 0.5, 2000, 1.34, 2537),
                (math.inf, 0.5, 2000, 1.34, 2537),
                (1e-4, -0.1, 2000, 1.34, 2537),
                (1e-4, 0.5, -1, 1.34, 2537),
                (1e-4, 0.5, 2000, -1, 2537),
                (1e-4, 0.5, 2000, 1.34, -1),
                (1e-4, math.nan, 2000, 1.34, 2537),
                (1e-4, math.inf, 2000, 1.34, 2537),
                (True, 0.5, 2000, 1.34, 2537)):
            if bad is None:
                model.mazars = None
                self.assertIsNone(model.mazars)
                model.mazars = PARAMS
                continue
            with self.subTest(bad=bad), self.assertRaises(catory.ModelError):
                catory.PlaneModel(mesh, E, NU, THICKNESS, mazars=bad)
            before = model.to_text()
            with self.subTest(setter_bad=bad), self.assertRaises(catory.ModelError):
                model.mazars = bad
            self.assertEqual(model.to_text(), before)
            self.assertEqual(model.mazars, PARAMS)

        conflicts = (
            dict(plastic=(100.0, 1000.0)),
            dict(plastic=(100.0, 1000.0), plastic_elements={0: (50.0, 0.0)}),
            dict(hyperelastic=True),
            dict(frictions={0: (0.0, 0.1)}),
        )
        for options in conflicts:
            with self.subTest(options=options), self.assertRaises(catory.ModelError) as caught:
                catory.PlaneModel(mesh, E, NU, THICKNESS,
                                  mazars=PARAMS, **options)
            self.assertIn("mazars", str(caught.exception))
        # Empty friction mapping adds no statement and composes with Mazars.
        empty = catory.PlaneModel(mesh, E, NU, THICKNESS,
                                  mazars=PARAMS, frictions={})
        self.assertEqual(empty.frictions, {})
        self.assertIn("mazars ", empty.to_text())

        # Every conflicting setter or method leaves the model unchanged.
        test_cases = []
        hyper = catory.PlaneModel(mesh, E, NU, THICKNESS, hyperelastic=True)
        test_cases += [
            (lambda: setattr(hyper, "mazars", PARAMS), hyper),
            (lambda: setattr(model, "hyperelastic", True), model),
        ]
        plastic = catory.PlaneModel(mesh, E, NU, THICKNESS,
                                    plastic=(100.0, 1000.0))
        test_cases += [
            (lambda: setattr(plastic, "mazars", PARAMS), plastic),
            (lambda: setattr(model, "plastic", (100.0, 1000.0)), model),
            (lambda: model.plastic_element(0, (100.0, 1000.0)), model),
            (lambda: model.assign_plastic(mesh.cell_group([0]), (100.0, 1000.0)), model),
        ]
        friction = catory.PlaneModel(mesh, E, NU, THICKNESS)
        friction.fix("xmin", ux=0.0)
        friction.fix(0, uy=0.0)
        friction.friction(3, gap_m=0.0, mu=0.1)
        test_cases += [
            (lambda: setattr(friction, "mazars", PARAMS), friction),
            (lambda: model.friction(3, gap_m=0.0, mu=0.1), model),
        ]
        thermal_result = result_module.ThermalResult(
            mesh=mesh, temperature=[0.0] * len(mesh.points),
            reaction=[0.0] * len(mesh.points), flux=[],
            temperature_unit="K", iterations=0, residual=0.0,
            energy={}, method="cg", factor_bytes=0)
        test_cases += [
            (lambda: model.thermal_expansion(thermal_result, alpha=1e-5,
                                             reference=0.0), model),
        ]
        expanded = catory.PlaneModel(mesh, E, NU, THICKNESS)
        expanded.thermal_expansion(thermal_result, alpha=1e-5, reference=0.0)
        test_cases += [(lambda: setattr(expanded, "mazars", PARAMS), expanded)]
        for call, target in test_cases:
            before = target.to_text()
            with self.subTest(call=call), self.assertRaises(catory.ModelError):
                call()
            self.assertEqual(target.to_text(), before)
        for target in (hyper, plastic, friction, expanded):
            text = target.to_text()
            self.assertNotIn("mazars ", text)
            self.assertEqual(target.mazars, None)
        # Removing Mazars makes plastic and hyperelastic selection available.
        model.mazars = None
        model.plastic = (100.0, 1000.0)
        self.assertIn("plastic 100.0 1000.0", model.to_text().splitlines())


class ExampleScript(Close):
    def run_example(self, folder, *arguments):
        script = PACKAGE / "examples" / "mazars_strip.py"
        env = dict(os.environ, PYTHONPATH=str(PACKAGE))
        done = subprocess.run(
            [sys.executable, str(script), *map(str, arguments)],
            cwd=folder, env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr)
        return done

    def test_json_history_and_vtu_damage_kappa(self):
        with tempfile.TemporaryDirectory() as folder_name:
            folder = Path(folder_name)
            json_path = folder / "curve.json"
            vtu_path = folder / "final.vtu"
            done = self.run_example(folder, json_path, vtu_path)
            history = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(len(history), 5)
            self.assertEqual([row["fraction"] for row in history],
                             [0.5, 1.0, 0.35, 0.0, 0.8])
            self.assertEqual([row["step"] for row in history],
                             [1, 2, 3, 4, 5])
            kappa = 0.0
            final_ref = None
            for row in history:
                oracle = uniaxial_oracle(
                    E, NU, 3e-4 * row["fraction"], kappa, PARAMS)
                kappa = oracle["kappa"]
                final_ref = oracle
                self.assertEqual(len(row["elements"]), 8)
                self.assertIsInstance(row["iterations"], int)
                self.assertGreaterEqual(row["iterations"], 0)
                self.assertGreaterEqual(row["residual"], 0.0)
                for element in row["elements"]:
                    for key in ("kappa", "damage", "eps_eq", "alpha_t",
                                "alpha_c", "d_t", "d_c"):
                        scale = (1.0 if key in ("alpha_t", "alpha_c")
                                 else max(abs(oracle[key]), 1e-12))
                        self.close(element[key], oracle[key], scale, 1e-7)
            zero = history[3]
            self.assertEqual(zero["iterations"], 0)
            self.assertEqual(zero["residual"], 0.0)
            self.assertEqual(zero["sum_rx_N"], 0.0)
            self.assertEqual(zero["sum_fy_N"], 0.0)
            for element in zero["elements"]:
                self.assertEqual(element["damage"], 0.0)
                self.assertEqual(element["eps_eq"], 0.0)
                self.assertEqual(element["alpha_t"], 0.0)
                self.assertEqual(element["alpha_c"], 0.0)
                self.assertGreater(element["kappa"], PARAMS[0])
            peak_kappa = history[1]["elements"][0]["kappa"]
            self.close(history[-1]["elements"][0]["kappa"],
                       peak_kappa, peak_kappa, 1e-7)
            area = THICKNESS * 0.2
            self.close(history[-1]["sum_rx_N"],
                       final_ref["stress"] * area,
                       abs(final_ref["stress"] * area), 1e-6)
            piece, arrays = read_vtu(vtu_path)
            self.assertEqual(int(piece.get("NumberOfPoints")), 9)
            self.assertEqual(int(piece.get("NumberOfCells")), 8)
            self.assertEqual(arrays["damage"][0], 1)
            self.assertEqual(arrays["kappa"][0], 1)
            self.assertEqual(arrays["damage"][1],
                             [row["damage"] for row in history[-1]["elements"]])
            self.assertEqual(arrays["kappa"][1],
                             [row["kappa"] for row in history[-1]["elements"]])
            self.assertIn(f"{final_ref['stress']:.6e}", done.stdout)

    def test_single_vtu_and_json_arguments_follow_convention(self):
        with tempfile.TemporaryDirectory() as folder_name:
            folder = Path(folder_name)
            self.run_example(folder, "final.vtu")
            default_json = folder / "mazars_strip.json"
            self.assertTrue(default_json.exists())
            self.assertTrue((folder / "final.vtu").exists())
            self.assertEqual(
                len(json.loads(default_json.read_text(encoding="utf-8"))), 5)
        with tempfile.TemporaryDirectory() as folder_name:
            folder = Path(folder_name)
            self.run_example(folder, "curve.json")
            self.assertTrue((folder / "curve.json").exists())
            self.assertTrue((folder / "curve.vtu").exists())
            self.assertEqual(
                len(json.loads((folder / "curve.json").read_text(
                    encoding="utf-8"))), 5)


class DiagnosticsValidation(Close):
    def test_unresolved_branch_cancellation(self):
        threshold = 1 / 1024
        with self.assertRaisesRegex(catory.OutputError, "cancellation"):
            result_module._mazars_branch(math.nextafter(threshold, 1.0),
                                         threshold, 1e18, 1024., "element 1")

    FRACTIONS = (0.5, 0.75, 1.0, 0.0, 0.8)

    def setUp(self):
        self.mesh = catory.rectangle(1.0, 0.2, 1, 2)
        self.model = catory.PlaneModel(
            self.mesh, E, NU, THICKNESS, mazars=PARAMS,
            fractions=self.FRACTIONS)
        self.model.fix("xmin", ux=0.0)
        self.model.fix(0, uy=0.0)
        self.model.fix("xmax", ux=3e-4)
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
        # Capture the real diagnostics with a regular file, not a pipe.
        executable = str(catory.engine.find_binary("plane"))
        with (self.folder / "real.out").open("wb") as out, \
                (self.folder / "real.err").open("wb") as err:
            done = subprocess.run(
                [executable, str(self.folder / "model.txt")],
                stdout=out, stderr=err, timeout=120)
        self.assertEqual(done.returncode, 0)
        self.diag = (self.folder / "real.err").read_text(encoding="utf-8")
        self.assertEqual((self.folder / "real.out").read_text(encoding="utf-8"),
                         self.reply)

    def tearDown(self):
        self.tmp.cleanup()

    def solve_diag(self, text, reply=None):
        (self.folder / "diag").write_text(text, encoding="utf-8")
        (self.folder / "reply").write_text(
            self.reply if reply is None else reply, encoding="utf-8")
        return self.model.solve(binary=self.fake)

    def line_with(self, text):
        return next(line for line in self.diag.splitlines() if text in line)

    def test_valid_parse_timing_and_zero_tokens(self):
        result = self.solve_diag(self.diag)
        self.assertEqual([record.fraction for record in result.fraction_history],
                         list(self.FRACTIONS))
        self.assertEqual([record.step for record in result.fraction_history],
                         [1, 2, 3, 4, 5])
        for record in result.fraction_history:
            self.assertEqual(len(record.elements), 4)
            self.assertIsInstance(record, catory.MazarsFractionRecord)
        zero = result.fraction_history[3]
        self.assertEqual(zero.iterations, 0)
        self.assertEqual(zero.accepted_residual_norm, 0.0)
        # Zero tokens and the smallest subnormal are valid output values.
        token = self.diag.replace("sum_fy_N 0.0", "sum_fy_N 0e-999", 1)
        self.assertNotEqual(token, self.diag)
        result = self.solve_diag(token)
        self.assertEqual(result.fraction_history[0].sum_fy_N, 0.0)
        # Timing lines are accepted between accepted steps and at the end.
        lines = self.diag.splitlines()
        timing = ("timing tasks=1 parse_ns=2 assembly_ns=3 supports_ns=4 "
                  "solve_ns=5 total_ns=14")
        split = next(i for i, line in enumerate(lines) if "step 2 iteration 0" in line)
        accepted = "\n".join(lines[:split] + [timing] + lines[split:] + [timing]) + "\n"
        result = self.solve_diag(accepted)
        self.assertEqual(len(result.fraction_history), len(self.FRACTIONS))

    def test_missing_extra_reordered_and_malformed_lines(self):
        trace = self.line_with("mazars step 1 iteration 0")
        element = self.line_with("mazars step 1 element 1")
        summary = self.line_with("mazars step 1 iterations")
        step_two = [line for line in self.diag.splitlines()
                    if "mazars step 2" in line]
        bad = {
            "empty": "",
            "missing last step": "\n".join(self.diag.splitlines()[:-4]) + "\n",
            "extra step": self.diag + "\n".join(
                line.replace("step 5", "step 6").replace("fraction 0.8", "fraction 0.7")
                for line in self.diag.splitlines() if "step 5" in line) + "\n",
            "blank": self.diag + "\n",
            "garbage": self.diag + "solver chatter\n",
            "missing trace": self.diag.replace(trace + "\n", "", 1),
            "extra trace": self.diag.replace(
                trace, trace + "\n" + trace, 1),
            "missing element line": self.diag.replace(element + "\n", "", 1),
            "extra element line": self.diag.replace(
                element, element + "\n" + element, 1),
            "reordered element lines": self.diag.replace(
                self.line_with("mazars step 1 element 1") + "\n"
                + self.line_with("mazars step 1 element 2"),
                self.line_with("mazars step 1 element 2") + "\n"
                + self.line_with("mazars step 1 element 1"), 1),
            "element before trace": self.diag.replace(
                trace, self.line_with("mazars step 1 element 1") + "\n" + trace, 1),
            "trace after element": self.diag.replace(
                self.line_with("mazars step 1 element 2") + "\n",
                self.line_with("mazars step 1 element 2") + "\n" + trace + "\n", 1),
            "missing summary": self.diag.replace(summary + "\n", "", 1),
            "duplicate summary": self.diag.replace(
                summary, summary + "\n" + summary, 1),
            "malformed trace": self.diag.replace(
                "iteration 0 residual_norm", "iteration 0 residual", 1),
            "malformed element": self.diag.replace(
                " eps_eq ", " eq ", 1),
            "malformed summary": self.diag.replace(
                " accepted_residual_norm ", " accepted ", 1),
            "wrong trace fraction": self.diag.replace(
                "fraction 0.5: mazars step 1 iteration", "fraction 0.25: mazars step 1 iteration", 1),
            "wrong step": self.diag.replace("mazars step 1 iteration", "mazars step 2 iteration", 1),
            "leading zero step": self.diag.replace("mazars step 1 iteration", "mazars step 01 iteration", 1),
            "leading zero element": self.diag.replace("element 1 kappa", "element 01 kappa", 1),
            "wrong element id": self.diag.replace("step 1 element 1 kappa", "step 1 element 3 kappa", 1),
            "skipped iteration": self.diag.replace(
                "mazars step 1 iteration 1 residual_norm",
                "mazars step 1 iteration 2 residual_norm", 1),
            "missing iteration zero": self.diag.replace(trace + "\n", "", 1),
            "negative residual": self.diag.replace(
                "residual_norm 0.0", "residual_norm -1.0", 1),
            "nan value": self.diag.replace("kappa 0.0001", "kappa nan", 1),
            "inf value": self.diag.replace("damage 0.2", "damage inf", 1),
            "underflow": self.diag.replace("sum_fy_N 0.0", "sum_fy_N 1e-999", 1),
            "numeric separator": self.diag.replace("kappa 0.0001", "kappa 1_0.0", 1),
            "timing inside step": self.diag.replace(
                trace, trace + "\n"
                + "timing tasks=1 parse_ns=2 assembly_ns=3 supports_ns=4 "
                  "solve_ns=5 total_ns=14", 1),
        }
        # Ensure at least one replacement actually matches a real numeric token.
        for line in self.diag.splitlines():
            if "mazars step 1 element 1 kappa" in line:
                kappa_token = line.split("kappa ")[1].split()[0]
                bad["nan value"] = self.diag.replace(
                    f"kappa {kappa_token}", "kappa nan", 1)
                bad["numeric separator"] = self.diag.replace(
                    f"kappa {kappa_token}", f"kappa 1_{kappa_token}", 1)
                bad["negative kappa"] = self.diag.replace(
                    f"kappa {kappa_token}", "kappa -1.0", 1)
                break
        for line in self.diag.splitlines():
            if "mazars step 1 element 1 damage" in line:
                damage_token = line.split("damage ")[1].split()[0]
                bad["inf value"] = self.diag.replace(
                    f"damage {damage_token}", "damage inf", 1)
                break
        for line in self.diag.splitlines():
            if "fraction 0.5: mazars step 1 iterations" in line:
                bad["wrong summary iterations"] = self.diag.replace(
                    line, line.replace("iterations ", "iterations 99 ", 1), 1)
                bad["accepted residual mismatch"] = self.diag.replace(
                    line, line.replace("accepted_residual_norm ",
                                       "accepted_residual_norm 0.5", 1), 1)
                bad["negative sum_rx"] = self.diag.replace(
                    line, line.replace("sum_rx_N ", "sum_rx_N -1.0 0.0 ", 1), 1)
                break
        for name, text in bad.items():
            self.assertNotEqual(text, self.diag, name)
            with self.subTest(name=name), self.assertRaises(catory.OutputError):
                self.solve_diag(text)

    def test_inconsistent_history_branch_weights_and_reactions(self):
        def replace_on_line(line_text, old, new):
            line = self.line_with(line_text)
            self.assertIn(old, line)
            return self.diag.replace(line, line.replace(old, new, 1), 1)

        def replace_token(line_text, field, value):
            line = self.line_with(line_text)
            token = line.split(f"{field} ")[1].split()[0]
            return self.diag.replace(line, line.replace(
                f"{field} {token}", f"{field} {value}", 1), 1)

        bad = {
            "branch d_t mismatch": replace_token("step 1 element 1 kappa", "d_t", "0.9"),
            "branch d_c mismatch": replace_token("step 1 element 1 kappa", "d_c", "0.9"),
            "combined damage mismatch": replace_token("step 1 element 1 kappa", "damage", "0.9"),
            "alpha_t out of bounds": replace_token("step 1 element 1 kappa", "alpha_t", "1.2"),
            "alpha_c negative": replace_token("step 1 element 1 kappa", "alpha_c", "-0.1"),
            "weights do not sum to one": replace_token(
                "step 1 element 1 kappa", "alpha_t", "0.5"),
            "eps_eq above kappa": replace_token(
                "step 1 element 1 kappa", "eps_eq", "0.001"),
            "decreasing kappa": replace_token(
                "mazars step 2 element 1 kappa", "kappa", "0.00011"),
            "zero fraction damage": replace_token(
                "mazars step 4 element 1 kappa", "damage", "0.1"),
            "zero fraction alpha": replace_token(
                "mazars step 4 element 1 kappa", "alpha_t", "1.0"),
            "zero fraction eps_eq": replace_token(
                "mazars step 4 element 1 kappa", "eps_eq", "0.0001"),
            "zero fraction kappa changed": replace_token(
                "mazars step 4 element 1 kappa", "kappa", "0.0002"),
            "zero fraction iterations": replace_on_line(
                "fraction 0.0: mazars step 4 iterations", "iterations 0",
                "iterations 1"),
            "zero fraction residual": replace_on_line(
                "fraction 0.0: mazars step 4 iterations",
                "accepted_residual_norm 0.0", "accepted_residual_norm 0.1"),
            "zero fraction reaction": replace_on_line(
                "fraction 0.0: mazars step 4 iterations",
                "sum_rx_N 0.0", "sum_rx_N 0.1"),
            "zero fraction fy": replace_on_line(
                "fraction 0.0: mazars step 4 iterations",
                "sum_fy_N 0.0", "sum_fy_N 0.1"),
            "final reaction mismatch": replace_token(
                "fraction 0.8: mazars step 5 iterations", "sum_rx_N", "1.0"),
        }
        for name, text in bad.items():
            self.assertNotEqual(text, self.diag, name)
            with self.subTest(name=name), self.assertRaises(catory.OutputError):
                self.solve_diag(text)

        # Final summary must match the stdout solver line and support
        # reactions, and the equilibrium resultants must match loads/reactions.
        solver_bad = self.reply.replace(
            "# solver cg jacobi iterations ",
            "# solver cg jacobi iterations 999 ", 1)
        self.assertNotEqual(solver_bad, self.reply)
        with self.assertRaises(catory.OutputError):
            self.solve_diag(self.diag, reply=solver_bad)
        equilibrium_bad = self.reply.replace(
            "# equilibrium sum_fx_N 0.0", "# equilibrium sum_fx_N 1.0", 1)
        self.assertNotEqual(equilibrium_bad, self.reply)
        with self.assertRaises(catory.OutputError):
            self.solve_diag(self.diag, reply=equilibrium_bad)
        # Mutate the first final-node reaction in stdout: the summary and
        # equilibrium checks must refuse the inconsistent result.
        lines = self.reply.splitlines()
        for index, line in enumerate(lines):
            if line.startswith("node ") and len(line.split()) == 8:
                fields = line.split()
                if fields[6] != "0.0":
                    fields[6] = "0.5"
                    lines[index] = " ".join(fields)
                    break
        reaction_bad = "\n".join(lines) + "\n"
        self.assertNotEqual(reaction_bad, self.reply)
        with self.assertRaises(catory.OutputError):
            self.solve_diag(self.diag, reply=reaction_bad)


class BinaryResolution(unittest.TestCase):
    """Pure-Python checks for plane binary lookup (CATORY_HOME / CATORY_PLANE)."""

    def _make_executable(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return path

    def test_catory_home_alone(self):
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            binary = self._make_executable(home / "plane" / "build" / "plane")
            with mock.patch.dict(os.environ, {"CATORY_HOME": str(home)}, clear=True):
                self.assertEqual(engine_module.find_binary("plane"), binary.absolute())

    def test_catory_plane_priority_over_catory_home(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            home = root / "home"
            self._make_executable(home / "plane" / "build" / "plane")
            override = self._make_executable(root / "override" / "plane")
            env = {"CATORY_HOME": str(home), "CATORY_PLANE": str(override)}
            with mock.patch.dict(os.environ, env, clear=True):
                self.assertEqual(engine_module.find_binary("plane"), override.absolute())

    def test_invalid_override_rejected_without_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            home = root / "home"
            self._make_executable(home / "plane" / "build" / "plane")
            non_exec = root / "non_exec_plane"
            non_exec.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            for env in (
                {"CATORY_HOME": str(home), "CATORY_PLANE": str(root / "missing")},
                {"CATORY_HOME": str(home), "CATORY_PLANE": str(non_exec)},
                {"CATORY_HOME": str(root / "missing_home")},
            ):
                with self.subTest(env=env), mock.patch.dict(os.environ, env, clear=True):
                    with self.assertRaises(catory.BinaryNotFoundError):
                        engine_module.find_binary("plane")


if __name__ == "__main__":
    unittest.main()
