"""Tests of 3D T4 linear thermoelasticity in SolidModel (Python API + real binaries).

Standard library only. Covers:
- Real ThermalModel -> SolidModel.thermal_expansion coupling on the same 3D T4
  mesh using the real `thermal` and `solid` binaries (no skipping):
  * Independent rational T4 bipyramid reference (O, X, Y, A, B in metres,
    OXYA + OYXB, k=15, base at 28 degC, compensated entering fluxes on oblique
    faces XYA/XYB, E=200 GPa, nu=0.3, T_ref=20 degC, global alpha=12e-6/K,
    element 2 override 6e-6/K): verifies both signs, all 6 stress components,
    von Mises, displacements and reactions in both CG and LDLt, in degC, K,
    and cross-unit (K <-> degC).
  * Full clamping: E=200 GPa, nu=0.3, alpha=12e-6/K, dT=50 K -> -300 MPa,
    zero von Mises.
  * Free uniform expansion and non-uniform linear conduction gradient
    T(x) = T0 + g x with mesh refinement (n = 2, 4).
  * Reference shifts and cancellations (300.001 K vs 300 K).
- Atomic refusals in SolidModel (model state and to_text() unchanged on error):
  * Symmetric mutual exclusion with hyperelastic, plastic (law/element/group)
    and friction.
  * Invalid ThermalResult, unit, mesh mismatch, temperature count, non-finite
    values, missing element_alpha when alpha=None, duplicates and
    conflicts in element_alpha / expansion_element / assign_expansion.
"""

import math
import os
import subprocess
import sys
import unittest
from fractions import Fraction as Q
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
ROOT = PACKAGE.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory import results as result_module  # noqa: E402

SOLID_BINARY = Path(os.environ.get("SOLID_BINARY", ROOT / "solid" / "build" / "solid"))
THERMAL_BINARY = Path(os.environ.get("THERMAL_BINARY", ROOT / "thermal" / "build" / "thermal"))
REL = 1e-7


def bipyramid_mesh():
    """Two-T4 bipyramid from t4_bipyramid.py converted from mm to metres."""
    points = [
        (0.0, 0.0, 0.0),    # 0: O
        (0.06, 0.0, 0.0),   # 1: X
        (0.0, 0.06, 0.0),   # 2: Y
        (0.0, 0.0, 0.12),   # 3: A
        (0.0, 0.0, -0.06),  # 4: B
    ]
    cells = [
        (0, 1, 2, 3),  # 0: OXYA
        (0, 2, 1, 4),  # 1: OYXB
    ]
    groups = {
        "base": [(0, 1, 2)],
        "face_xya": [(1, 2, 3)],
        "face_xyb": [(1, 2, 4)],
    }
    return catory.Mesh(points, cells, groups)


def bipyramid_reference():
    """Exact rational reference values in SI units (m, Pa, N, degC)."""
    E = Q(200_000_000_000)
    nu = Q(3, 10)
    k = Q(15)
    L = Q(60, 1000)  # 0.06 m
    base = Q(28)
    ref = Q(20)
    grad = Q(800)  # K/m
    area = L * L / 2

    specs = []
    reaction = Q(0)
    for z_m, alpha_ppm in ((Q(120, 1000), 12), (Q(-60, 1000), 6)):
        nz_sign = 1 if z_m > 0 else -1
        watts = k * grad * nz_sign * area
        ratio = z_m / L
        qin = float(watts / area) / math.sqrt(float(1 + 2 * ratio * ratio))
        T = base + grad * z_m
        dT_mean = (3 * base + T) / 4 - ref
        theta = Q(alpha_ppm, 10**6) * dT_mean
        stress = -E * theta / (1 - nu)
        ez = theta - 2 * nu * stress / E
        uz = z_m * ez
        vol = area * abs(z_m) / 3
        reaction += stress * vol / L
        specs.append({
            "z": float(z_m),
            "qin": qin,
            "T": float(T),
            "dT_mean": float(dT_mean),
            "stress": float(stress),
            "uz": float(uz),
        })
    return specs, float(reaction)


class TestSolidModelThermoelasticAPI(unittest.TestCase):
    """Pure Python API contract and atomic refusals (no binary execution)."""

    def setUp(self):
        self.mesh = bipyramid_mesh()
        self.thermal_k = result_module.ThermalResult(
            mesh=self.mesh,
            temperature=[301.15, 301.15, 301.15, 397.15, 253.15],
            reaction=[0.0] * 5,
            flux=[],
            temperature_unit="K",
            iterations=0,
            residual=0.0,
            energy={},
            method="cg",
            factor_bytes=0,
        )
        self.thermal_c = result_module.ThermalResult(
            mesh=self.mesh,
            temperature=[28.0, 28.0, 28.0, 124.0, -20.0],
            reaction=[0.0] * 5,
            flux=[],
            temperature_unit="degC",
            iterations=0,
            residual=0.0,
            energy={},
            method="cg",
            factor_bytes=0,
        )

    def test_text_emission_and_element_overrides(self):
        model = catory.SolidModel(self.mesh, 200e9, 0.3)
        model.fix("base", 0.0, 0.0, 0.0)
        model.thermal_expansion(
            self.thermal_c, alpha=12e-6, reference=20.0, unit="degC",
            element_alpha={1: 6e-6},
        )
        self.assertEqual(model.expansion_elements, {1: 6e-6})
        text = model.to_text()
        self.assertIn("expansion 1.2e-05 20.0\n", text)
        self.assertIn("expansion_element 2 6e-06\n", text)
        self.assertIn("temperature 4 124.0\n", text)
        self.assertIn("temperature 5 -20.0\n", text)

        # Idempotent expansion_element and CellGroup assign_expansion
        model.expansion_element(1, 6e-6)
        top_group = catory.CellGroup(self.mesh, [0])
        model.assign_expansion(top_group, 10e-6)
        self.assertEqual(model.expansion_elements, {0: 1e-5, 1: 6e-6})

        # alpha=None allowed when element_alpha covers every cell
        model2 = catory.SolidModel(self.mesh, 200e9, 0.3)
        model2.thermal_expansion(
            self.thermal_c, alpha=None, reference=20.0, unit="degC",
            element_alpha={0: 12e-6, 1: 6e-6},
        )
        self.assertEqual(model2.expansion_elements, {0: 1.2e-5, 1: 6e-6})

    def test_unit_conversion_k_and_degc_in_to_text(self):
        m_c = catory.SolidModel(self.mesh, 200e9, 0.3)
        m_c.thermal_expansion(self.thermal_k, alpha=12e-6, reference=20.0, unit="degC")
        lines_c = [l for l in m_c.to_text().splitlines() if l.startswith("temperature ")]
        temps_c = [float(l.split()[2]) for l in lines_c]
        for got, exp in zip(temps_c, (28.0, 28.0, 28.0, 124.0, -20.0)):
            self.assertAlmostEqual(got, exp, places=11)

        m_k = catory.SolidModel(self.mesh, 200e9, 0.3)
        m_k.thermal_expansion(self.thermal_c, alpha=12e-6, reference=293.15, unit="K")
        lines_k = [l for l in m_k.to_text().splitlines() if l.startswith("temperature ")]
        temps_k = [float(l.split()[2]) for l in lines_k]
        for got, exp in zip(temps_k, (301.15, 301.15, 301.15, 397.15, 253.15)):
            self.assertAlmostEqual(got, exp, places=11)

    def test_mutual_exclusion_atomic_both_directions(self):
        # 1. Existing thermal -> refuse hyperelastic, plastic, plastic_element, assign_plastic, friction
        model = catory.SolidModel(self.mesh, 200e9, 0.3)
        model.thermal_expansion(self.thermal_c, alpha=12e-6, reference=20.0, unit="degC")
        before = model.to_text()
        top_group = catory.CellGroup(self.mesh, [0])

        for action, word in (
            (lambda: setattr(model, "hyperelastic", True), "hyperelastic"),
            (lambda: setattr(model, "plastic", (250e6, 1e9)), "plastic"),
            (lambda: model.plastic_element(0, (250e6, 1e9)), "plastic"),
            (lambda: model.assign_plastic(top_group, (250e6, 1e9)), "plastic"),
            (lambda: model.friction(3, 0.0, 0.2), "friction"),
        ):
            with self.assertRaises(catory.ModelError) as caught:
                action()
            self.assertIn(word, str(caught.exception))
            self.assertIn("expansion", str(caught.exception))
            self.assertEqual(model.to_text(), before)

        # 2. Existing hyperelastic / plastic / friction -> refuse thermal_expansion
        m_hyp = catory.SolidModel(self.mesh, 200e9, 0.3, hyperelastic=True)
        m_pla = catory.SolidModel(self.mesh, 200e9, 0.3, plastic=(250e6, 1e9))
        m_fri = catory.SolidModel(self.mesh, 200e9, 0.3, frictions={3: (0.0, 0.2)})
        for target, word in ((m_hyp, "hyperelastic"), (m_pla, "plastic"), (m_fri, "friction")):
            before = target.to_text()
            with self.assertRaises(catory.ModelError) as caught:
                target.thermal_expansion(self.thermal_c, alpha=12e-6, reference=20.0, unit="degC")
            self.assertIn(word, str(caught.exception))
            self.assertIn("expansion", str(caught.exception))
            self.assertEqual(target.to_text(), before)

    def test_invalid_inputs_atomic_refusals(self):
        model = catory.SolidModel(self.mesh, 200e9, 0.3)
        model.thermal_expansion(self.thermal_c, alpha=12e-6, reference=20.0, unit="degC")
        before = model.to_text()

        other_mesh = catory.box(0.1, 0.1, 0.1, 1, 1, 1)
        bad_mesh_res = result_module.ThermalResult(
            mesh=other_mesh, temperature=[20.0] * len(other_mesh.points),
            reaction=[0.0] * len(other_mesh.points), flux=[],
            temperature_unit="degC", iterations=0, residual=0.0,
            energy={}, method="cg", factor_bytes=0,
        )
        bad_len_res = result_module.ThermalResult(
            mesh=self.mesh, temperature=[20.0] * 3,
            reaction=[0.0] * 3, flux=[],
            temperature_unit="degC", iterations=0, residual=0.0,
            energy={}, method="cg", factor_bytes=0,
        )
        bad_unit_res = result_module.ThermalResult(
            mesh=self.mesh, temperature=[20.0] * 5,
            reaction=[0.0] * 5, flux=[],
            temperature_unit="F", iterations=0, residual=0.0,
            energy={}, method="cg", factor_bytes=0,
        )
        bad_nan_res = result_module.ThermalResult(
            mesh=self.mesh, temperature=[20.0, float("nan"), 20.0, 20.0, 20.0],
            reaction=[0.0] * 5, flux=[],
            temperature_unit="degC", iterations=0, residual=0.0,
            energy={}, method="cg", factor_bytes=0,
        )
        other_group = catory.CellGroup(other_mesh, [0])

        bad_calls = [
            lambda: model.thermal_expansion("not a result", alpha=1e-5, reference=20.0),
            lambda: model.thermal_expansion(self.thermal_c, alpha=1e-5, reference=20.0, unit="F"),
            lambda: model.thermal_expansion(bad_unit_res, alpha=1e-5, reference=20.0),
            lambda: model.thermal_expansion(bad_mesh_res, alpha=1e-5, reference=20.0),
            lambda: model.thermal_expansion(bad_len_res, alpha=1e-5, reference=20.0),
            lambda: model.thermal_expansion(bad_nan_res, alpha=1e-5, reference=20.0),
            lambda: model.thermal_expansion(self.thermal_c, alpha=float("nan"), reference=20.0),
            lambda: model.thermal_expansion(self.thermal_c, alpha=1e-5, reference=float("inf")),
            lambda: model.thermal_expansion(self.thermal_c, alpha=None, reference=20.0,
                                            element_alpha={0: 1e-5}),
            lambda: model.thermal_expansion(self.thermal_c, alpha=1e-5, reference=20.0,
                                            element_alpha={99: 1e-5}),
            lambda: model.thermal_expansion(self.thermal_c, alpha=1e-5, reference=20.0,
                                            element_alpha=[(0, 1e-5), (0, 2e-5)]),
            lambda: model.thermal_expansion(self.thermal_c, alpha=1e-5, reference=20.0,
                                            element_alpha={other_group: 1e-5}),
            lambda: model.expansion_element(99, 1e-5),
            lambda: model.assign_expansion(other_group, 1e-5),
        ]
        for call in bad_calls:
            with self.assertRaises(catory.ModelError):
                call()
            self.assertEqual(model.to_text(), before)

        # Conflict on existing expansion_element leaves model unchanged
        model.expansion_element(1, 6e-6)
        before2 = model.to_text()
        with self.assertRaises(catory.ModelError):
            model.expansion_element(1, 7e-6)
        self.assertEqual(model.to_text(), before2)

        # expansion_element before thermal_expansion refused
        fresh = catory.SolidModel(self.mesh, 200e9, 0.3)
        with self.assertRaises(catory.ModelError):
            fresh.expansion_element(0, 1e-5)


class TestSolidModelThermoelasticCoupledRealBinaries(unittest.TestCase):
    """End-to-end ThermalModel -> SolidModel.thermal_expansion on real binaries."""

    def setUp(self):
        self.assertTrue(SOLID_BINARY.is_file(), f"missing solid binary: {SOLID_BINARY}")
        self.assertTrue(THERMAL_BINARY.is_file(), f"missing thermal binary: {THERMAL_BINARY}")

    def test_t4_bipyramid_coupled_cg_direct_and_units(self):
        """Real ThermalModel -> SolidModel on t4_bipyramid in CG/direct and degC/K."""
        mesh = bipyramid_mesh()
        specs, expected_r = bipyramid_reference()
        s_top, s_bot = specs[0]["stress"], specs[1]["stress"]
        uz_a, uz_b = specs[0]["uz"], specs[1]["uz"]

        # Test all four unit combinations (thermal_unit, solid_unit) and both solvers
        unit_pairs = (
            ("degC", "degC", 28.0, 20.0),
            ("K", "K", 301.15, 293.15),
            ("K", "degC", 301.15, 20.0),
            ("degC", "K", 28.0, 293.15),
        )
        for t_unit, s_unit, base_t, ref_t in unit_pairs:
            tmodel = catory.ThermalModel(mesh, conductivity=15.0, temperature_unit=t_unit)
            tmodel.temperature("base", base_t)
            tmodel.flux("face_xya", specs[0]["qin"])
            tmodel.flux("face_xyb", specs[1]["qin"])
            t_res = tmodel.solve(binary=THERMAL_BINARY, direct=True)

            # Verify exact affine conduction temperatures
            offset = 273.15 if t_unit == "K" else 0.0
            for idx, exp_c in ((0, 28.0), (1, 28.0), (2, 28.0), (3, 124.0), (4, -20.0)):
                self.assertAlmostEqual(t_res.temperature[idx], exp_c + offset, delta=1e-9)

            for direct in (False, True):
                smodel = catory.SolidModel(mesh, 200e9, 0.3)
                smodel.fix("base", 0.0, 0.0, 0.0)
                smodel.thermal_expansion(
                    t_res, alpha=12e-6, reference=ref_t, unit=s_unit,
                    element_alpha={1: 6e-6},
                )
                s_res = smodel.solve(binary=SOLID_BINARY, direct=direct)

                # Both signs and all 6 stress components + von Mises
                st0 = s_res.stress[0]
                self.assertLess(st0[0], 0.0)
                self.assertAlmostEqual(st0[0], s_top, delta=abs(s_top) * REL)
                self.assertAlmostEqual(st0[1], s_top, delta=abs(s_top) * REL)
                for k in range(2, 6):
                    self.assertAlmostEqual(st0[k], 0.0, delta=abs(s_top) * REL)
                self.assertAlmostEqual(s_res.von_mises[0], abs(s_top), delta=abs(s_top) * REL)

                st1 = s_res.stress[1]
                self.assertGreater(st1[0], 0.0)
                self.assertAlmostEqual(st1[0], s_bot, delta=abs(s_top) * REL)
                self.assertAlmostEqual(st1[1], s_bot, delta=abs(s_top) * REL)
                for k in range(2, 6):
                    self.assertAlmostEqual(st1[k], 0.0, delta=abs(s_top) * REL)
                self.assertAlmostEqual(s_res.von_mises[1], abs(s_bot), delta=abs(s_top) * REL)

                # Apex displacements
                self.assertAlmostEqual(s_res.displacement[3][2], uz_a, delta=abs(uz_a) * REL)
                self.assertAlmostEqual(s_res.displacement[4][2], uz_b, delta=abs(uz_a) * REL)
                for axis in (0, 1):
                    self.assertAlmostEqual(s_res.displacement[3][axis], 0.0, delta=abs(uz_a) * REL)
                    self.assertAlmostEqual(s_res.displacement[4][axis], 0.0, delta=abs(uz_a) * REL)

                # Reactions: Rx(X) = Ry(Y) = -127542.857 N, Rx(O) = Ry(O) = +127542.857 N
                self.assertAlmostEqual(s_res.reaction[1][0], expected_r, delta=abs(expected_r) * REL)
                self.assertAlmostEqual(s_res.reaction[2][1], expected_r, delta=abs(expected_r) * REL)
                self.assertAlmostEqual(s_res.reaction[0][0], -expected_r, delta=abs(expected_r) * REL)
                self.assertAlmostEqual(s_res.reaction[0][1], -expected_r, delta=abs(expected_r) * REL)
                for n in range(5):
                    self.assertAlmostEqual(s_res.reaction[n][2], 0.0, delta=abs(expected_r) * REL)

    def test_clamped_cube_300mpa_coupled_and_reference_cancellation(self):
        """ThermalModel -> SolidModel clamped cube (-300 MPa, VM=0) + 300.001 K cancellation."""
        mesh = catory.box(0.2, 0.2, 0.2, 2, 2, 2)
        tmodel = catory.ThermalModel(mesh, conductivity=50.0, temperature_unit="K")
        tmodel.temperature("xmin", 343.15)
        tmodel.temperature("xmax", 343.15)
        t_res = tmodel.solve(binary=THERMAL_BINARY, direct=True)

        smodel = catory.SolidModel(mesh, 200e9, 0.3)
        for i in range(len(mesh.points)):
            smodel.fix(i, 0.0, 0.0, 0.0)
        smodel.thermal_expansion(t_res, alpha=12e-6, reference=20.0, unit="degC")
        s_res = smodel.solve(binary=SOLID_BINARY, direct=True)
        for stress, vm in zip(s_res.stress, s_res.von_mises):
            for a in range(3):
                self.assertAlmostEqual(stress[a], -300e6, delta=300e6 * 1e-9)
            for a in range(3, 6):
                self.assertAlmostEqual(stress[a], 0.0, delta=300e6 * 1e-10)
            self.assertAlmostEqual(vm, 0.0, delta=300e6 * 1e-10)

        # Reference offset cancellation: 300.001 K vs 300.0 K
        tmodel2 = catory.ThermalModel(mesh, conductivity=50.0, temperature_unit="K")
        tmodel2.temperature("xmin", 300.001)
        tmodel2.temperature("xmax", 300.001)
        t_res2 = tmodel2.solve(binary=THERMAL_BINARY, direct=True)
        smodel2 = catory.SolidModel(mesh, 200e9, 0.3)
        for i in range(len(mesh.points)):
            smodel2.fix(i, 0.0, 0.0, 0.0)
        smodel2.thermal_expansion(t_res2, alpha=12e-6, reference=300.0, unit="K")
        s_res2 = smodel2.solve(binary=SOLID_BINARY, direct=True)
        expected = -200e9 * 12e-6 * 0.001 / 0.4
        for stress in s_res2.stress:
            for a in range(3):
                self.assertAlmostEqual(stress[a], expected, delta=abs(expected) * 1e-8)

    def test_coupled_linear_gradient_refinement(self):
        """Conduction T(x) = 20 + 100 x -> SolidModel free cube converges with refinement."""
        alpha, grad = 12e-6, 100.0
        errors = []
        for n in (2, 4):
            mesh = catory.box(1.0, 1.0, 1.0, n, n, n)
            tmodel = catory.ThermalModel(mesh, conductivity=40.0, temperature_unit="degC")
            tmodel.temperature("xmin", 20.0)
            tmodel.temperature("xmax", 120.0)
            t_res = tmodel.solve(binary=THERMAL_BINARY)

            origin = next(i for i, p in enumerate(mesh.points) if p == (0.0, 0.0, 0.0))
            on_x = next(i for i, p in enumerate(mesh.points) if p == (1.0, 0.0, 0.0))
            on_y = next(i for i, p in enumerate(mesh.points) if p == (0.0, 1.0, 0.0))
            smodel = catory.SolidModel(mesh, 200e9, 0.3)
            smodel.fix(origin, ux=0.0, uy=0.0, uz=0.0)
            smodel.fix(on_x, uy=0.0, uz=0.0)
            smodel.fix(on_y, uz=0.0)
            smodel.thermal_expansion(t_res, alpha=alpha, reference=20.0, unit="degC")
            s_res = smodel.solve(binary=SOLID_BINARY)

            max_err = 0.0
            for (x, y, z), (ux, uy, uz) in zip(mesh.points, s_res.displacement):
                ux_ex = 0.5 * alpha * grad * (x * x - y * y - z * z)
                uy_ex = alpha * grad * x * y
                uz_ex = alpha * grad * x * z
                max_err = max(max_err, math.sqrt((ux - ux_ex)**2 + (uy - uy_ex)**2 + (uz - uz_ex)**2))
            errors.append(max_err)
        # Pre-asymptotic T4 shear locking on coarse n=2 -> n=4 gives ratio ~0.46
        self.assertLess(errors[1], errors[0] * 0.55)

    def test_example_script_runs(self):
        script = PACKAGE / "examples" / "thermoelastic_solid.py"
        self.assertTrue(script.is_file(), f"missing example script: {script}")
        env = dict(os.environ)
        env["PYTHONPATH"] = str(PACKAGE)
        env["SOLID_BINARY"] = str(SOLID_BINARY)
        env["THERMAL_BINARY"] = str(THERMAL_BINARY)
        proc = subprocess.run(
            [sys.executable, "-B", str(script)],
            capture_output=True, text=True, env=env, timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("bipyramid", proc.stdout.lower())


if __name__ == "__main__":
    unittest.main()
