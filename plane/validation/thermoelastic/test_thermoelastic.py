"""Thermoelastic plane-stress T3 validation, standard library only.

Run from the repository root after building ``plane`` and ``thermal``:

    python3 -m unittest discover -s plane/validation/thermoelastic -v
"""

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[2]
sys.path.insert(0, str(REPOSITORY / "python"))
sys.path.insert(0, str(HERE))

import catory  # noqa: E402
import measure  # noqa: E402
import oracles  # noqa: E402

# One set of SI material and geometry parameters.
LENGTH = 0.4
HEIGHT = 0.2
THICKNESS = 0.01
YOUNG = 210e9
POISSON = 0.3
ALPHA = 12e-6
CONDUCTIVITY = 50.0
REFERENCE_K = 300.0
HOT_K = 350.0
REFERENCE_C = 26.85
HOT_C = 76.85
DELTA = 50.0

# Linear steady thermal field, in K: DeltaT = GX*x + GY*y from the reference.
GX = 20.0
GY = 30.0

REL = 1e-7
BALANCE = 1e-8
GRADIENT_LADDER = (4, 8, 16, 32)  # ny; nx = 2 ny, square triangles


def make_mesh(ny=4, nx=None):
    nx = 2 * ny if nx is None else nx
    return catory.rectangle(LENGTH, HEIGHT, nx, ny)


def node_at(mesh, x, y, tol=1e-12):
    matches = [n for n, (px, py) in enumerate(mesh.points)
               if abs(px - x) <= tol and abs(py - y) <= tol]
    if len(matches) != 1:
        raise AssertionError(f"expected one node at {(x, y)}, found {matches}")
    return matches[0]


def fix_all(model, fixed):
    for (node, axis), value in fixed.items():
        model.fix(node, **{"ux" if axis == 0 else "uy": value})


def supports_uniform(mesh, kind):
    """Explicit supports and their exact prescribed values (all zero)."""
    n0 = node_at(mesh, 0.0, 0.0)
    n_l = node_at(mesh, LENGTH, 0.0)
    if kind == "free":
        # Remove three rigid motions without restraining expansion.
        return {(n0, 0): 0.0, (n0, 1): 0.0, (n_l, 1): 0.0}
    if kind == "uniaxial":
        fixed = {}
        for node in mesh.nodes("xmin") + mesh.nodes("xmax"):
            fixed[node, 0] = 0.0
        fixed[n0, 1] = 0.0
        return fixed
    if kind == "biaxial":
        fixed = {}
        for side in ("xmin", "xmax", "ymin", "ymax"):
            for node in mesh.nodes(side):
                fixed[node, 0] = 0.0
                fixed[node, 1] = 0.0
        return fixed
    raise ValueError(kind)


def supports_gradient(mesh):
    n0 = node_at(mesh, 0.0, 0.0)
    n_l = node_at(mesh, LENGTH, 0.0)
    _, uy_l = oracles.linear_gradient_displacement(LENGTH, 0.0, ALPHA, GX, GY)
    return {(n0, 0): 0.0, (n0, 1): 0.0, (n_l, 1): uy_l}


def uniform_thermal(mesh, temperature, unit="K", direct=False):
    model = catory.ThermalModel(mesh, CONDUCTIVITY, thickness=THICKNESS,
                                temperature_unit=unit)
    model.temperature("xmin", temperature)
    return model.solve(direct=direct)


def gradient_thermal(mesh, unit="K", direct=False):
    base = REFERENCE_K if unit == "K" else REFERENCE_K - oracles.KELVIN_OFFSET
    model = catory.ThermalModel(mesh, CONDUCTIVITY, thickness=THICKNESS,
                                temperature_unit=unit)
    boundary = set()
    for side in ("xmin", "xmax", "ymin", "ymax"):
        boundary.update(mesh.nodes(side))
    for node in sorted(boundary):
        x, y = mesh.points[node]
        model.temperature(node, oracles.linear_temperature(x, y, base, GX, GY))
    return model.solve(direct=direct)


def substitution_model(mesh, kind, delta):
    """Equivalent mechanical model for uniform DeltaT, no thermal API used.

    The exact free expansion u_th = alpha DeltaT (x, y) is subtracted from the
    prescribed values.  The plane solver then returns u_mech = u - u_th,
    its stress is already D(eps - eps_th), and its reaction is the thermal one.
    """
    fixed = supports_uniform(mesh, kind)
    shifted = {}
    for (node, axis), value in fixed.items():
        x, y = mesh.points[node]
        u_th = ALPHA * delta * (x if axis == 0 else y)
        shifted[node, axis] = value - u_th
    model = catory.PlaneModel(mesh, YOUNG, POISSON, THICKNESS)
    fix_all(model, shifted)
    return model, fixed


def recover_uniform(mesh, displacement, delta):
    return [
        (ux + ALPHA * delta * x, uy + ALPHA * delta * y)
        for (x, y), (ux, uy) in zip(mesh.points, displacement)
    ]


def gradient_force_model(mesh, delta):
    """Plane model with explicit consistent nodal loads of thermal strain."""
    model = catory.PlaneModel(mesh, YOUNG, POISSON, THICKNESS)
    fix_all(model, supports_gradient(mesh))
    for node, (fx, fy) in enumerate(oracles.thermal_nodal_forces(
            mesh, delta, THICKNESS, YOUNG, POISSON, ALPHA)):
        if fx != 0.0 or fy != 0.0:
            model.force(node, fx=fx, fy=fy)
    return model


def max_diff(actual, expected):
    if len(actual) != len(expected) or not actual:
        raise ValueError("incompatible field sizes")
    return max(abs(a - b) for a, b in zip(actual, expected))


def max_stress_diff(actual, expected):
    if len(actual) != len(expected) or not actual:
        raise ValueError("incompatible cell counts")
    if any(len(row) != 3 for field in (actual, expected) for row in field):
        raise ValueError("plane stress needs three components")
    return max(abs(a - b) for row_a, row_b in zip(actual, expected)
               for a, b in zip(row_a, row_b))


def finite(values):
    return all(math.isfinite(v) for v in values)


def assert_uniform_solution(case, mesh, result, kind, delta, *,
                            actual_displacement=None, method=None):
    """Compare a uniform-DeltaT plane solution with the closed forms."""
    if method is not None:
        case.assertEqual(result.method, method)
        if method == "cg":
            case.assertEqual(result.factor_bytes, 0)
        else:
            case.assertGreater(result.factor_bytes, 0)
    case.assertLessEqual(result.residual, 1e-8)
    displacement = (result.displacement if actual_displacement is None
                    else actual_displacement)
    abs_delta = abs(delta)
    u_scale = max(ALPHA * abs_delta * max(LENGTH, HEIGHT), 1e-300)
    sigma_scale = max(YOUNG * ALPHA * abs_delta / (1.0 - POISSON), 1e-300)
    force_scale = max(sigma_scale * THICKNESS * max(LENGTH, HEIGHT), 1e-300)
    moment_scale = force_scale * max(LENGTH, HEIGHT)

    if kind == "free":
        exact_u = [oracles.uniform_free_displacement(x, y, ALPHA, delta)
                   for x, y in mesh.points]
        exact_stress = (0.0, 0.0, 0.0)
        exact_vm = 0.0
    elif kind == "uniaxial":
        exact_u = [oracles.uniaxial_prevented_displacement(
            x, y, POISSON, ALPHA, delta) for x, y in mesh.points]
        exact_stress = oracles.uniaxial_prevented_stress(YOUNG, ALPHA, delta)
        exact_vm = abs(exact_stress[0])
    elif kind == "biaxial":
        exact_u = [(0.0, 0.0)] * len(mesh.points)
        exact_stress = oracles.biaxial_prevented_stress(
            YOUNG, POISSON, ALPHA, delta)
        exact_vm = abs(exact_stress[0])
    else:
        raise ValueError(kind)

    flat_u = [(u[0], u[1]) for u in displacement]
    flat_exact_u = [(u[0], u[1]) for u in exact_u]
    case.assertLessEqual(max_diff(
        [v for u in flat_u for v in u],
        [v for u in flat_exact_u for v in u]), REL * u_scale)

    fixed = supports_uniform(mesh, kind)
    for (node, axis), value in fixed.items():
        case.assertLessEqual(abs(displacement[node][axis] - value),
                             1e-12 * u_scale,
                             f"prescribed dof {(node, axis)} changed")

    stress_values = [v for s in result.stress for v in s]
    case.assertTrue(finite(stress_values))
    case.assertTrue(finite([v for s in result.von_mises for v in (s,)]))
    case.assertLessEqual(max_stress_diff(result.stress,
                                         [exact_stress] * len(mesh.cells)),
                         REL * sigma_scale)
    for value in result.von_mises:
        case.assertLessEqual(abs(value - exact_vm), REL * sigma_scale)

    uniform_delta = [delta] * len(mesh.points)
    recomputed = oracles.postprocess_thermal_stress(
        mesh, displacement, uniform_delta, YOUNG, POISSON, ALPHA)
    case.assertLessEqual(max_stress_diff(result.stress, recomputed),
                         1e-8 * sigma_scale)

    expected_reaction = oracles.expected_boundary_nodal_reactions(
        mesh, exact_stress, THICKNESS)
    for (rx, ry), (ex, ey) in zip(result.reaction, expected_reaction):
        case.assertLessEqual(abs(rx - ex), REL * force_scale)
        case.assertLessEqual(abs(ry - ey), REL * force_scale)

    for side in ("xmin", "xmax", "ymin", "ymax"):
        nx, ny = oracles.side_normal(side)
        sxx, syy, sxy = exact_stress
        normal_stress = sxx * nx * nx + syy * ny * ny + 2.0 * sxy * nx * ny
        length = math.fsum(mesh.measure(facet) for facet in mesh.group(side))
        expected_face = normal_stress * THICKNESS * length
        got_face = oracles.face_normal_resultant(mesh, result.reaction, side)
        case.assertLessEqual(abs(got_face - expected_face), REL * force_scale,
                             f"integrated reaction on {side}")

    totals = oracles.force_moment_totals(mesh, result.reaction)
    equilibrium = result.equilibrium
    case.assertLessEqual(abs(totals["sum_fx_N"]), BALANCE * force_scale)
    case.assertLessEqual(abs(totals["sum_fy_N"]), BALANCE * force_scale)
    case.assertLessEqual(abs(totals["sum_mz_Nm"]), BALANCE * moment_scale)
    case.assertLessEqual(abs(equilibrium["sum_fx_N"]), BALANCE * force_scale)
    case.assertLessEqual(abs(equilibrium["sum_fy_N"]), BALANCE * force_scale)
    case.assertLessEqual(abs(equilibrium["sum_mz_Nm"]), BALANCE * moment_scale)


def assert_finite_result(case, result):
    for field in (result.displacement, result.reaction):
        case.assertEqual(len(field), len(result.mesh.points))
        case.assertTrue(all(len(row) == 2 for row in field))
    case.assertEqual(len(result.stress), len(result.mesh.cells))
    case.assertEqual(len(result.von_mises), len(result.mesh.cells))
    values = [v for row in result.displacement for v in row]
    values += [v for row in result.reaction for v in row]
    values += [v for row in result.stress for v in row]
    values += result.von_mises
    case.assertTrue(finite(values), "non-finite value in mechanical result")


class OracleMath(unittest.TestCase):
    def test_incomplete_fields_are_rejected(self):
        with self.assertRaises(ValueError):
            max_diff([1], [1, 2])
        for rows in ([(1,)], [(1, 2, 3)] * 2):
            with self.assertRaises(ValueError):
                max_stress_diff(rows, [(1, 2, 3)])

    def test_bilayer_displacement_from_section_equilibrium(self):
        layers = [(0.1, 10, 210e9, 0.30, 12e-6), (0.1, 30, 70e9, 0.33, 24e-6)]
        ref = oracles.multilayer_plane_stress_reference(layers, 0.4, 100, 20, 20)
        u = lambda x, y: oracles.multilayer_displacement(ref, x, y)
        a, b = 11040e-6 / 13, -5880e-5 / 13
        h, x = 1e-5, 0.2
        for y, nu, thermal in [(0.05, 0.30, 12e-6 * 50), (0.15, 0.33, 24e-6 * 10)]:
            dx = [(p - m) / (2*h) for p, m in zip(u(x+h, y), u(x-h, y))]
            dy = [(p - m) / (2*h) for p, m in zip(u(x, y+h), u(x, y-h))]
            self.assertAlmostEqual(dx[0], a + b*y, delta=1e-12)
            self.assertAlmostEqual(dy[1], thermal - nu*(a+b*y-thermal), delta=1e-12)
            self.assertAlmostEqual(dx[1]+dy[0], 0, delta=1e-12)
            self.assertAlmostEqual(u(x,y)[1]-u(0,y)[1], -b*x*x/2, delta=1e-14)
        for side in (-1, 1):
            ux, uy = u(x, 0.1 + side*1e-10)
            self.assertAlmostEqual(ux, (a+b*0.1)*x, delta=1e-12)
            self.assertAlmostEqual(uy, 0.1*(1.3*12e-6*50-0.3*(a+b*0.05))-b*x*x/2,
                                   delta=1e-12)

    def test_temperature_unit_conversion_and_reference_units(self):
        self.assertAlmostEqual(oracles.to_kelvin(26.85, "degC"), 300.0, places=12)
        self.assertEqual(oracles.temperature_deltas([350.0], "K", 300.0, "K"),
                         [50.0])
        self.assertAlmostEqual(oracles.temperature_deltas(
            [HOT_C], "degC", REFERENCE_C, "degC")[0], 50.0, places=11)
        self.assertAlmostEqual(oracles.temperature_deltas(
            [HOT_C], "degC", REFERENCE_K, "K")[0], 50.0, places=11)
        self.assertAlmostEqual(oracles.temperature_deltas(
            [HOT_K], "K", REFERENCE_C, "degC")[0], 50.0, places=11)
        for args in (([300.0], "F", 300.0, "K"),
                     ([300.0], "K", 300.0, "F")):
            with self.subTest(args=args), self.assertRaises(ValueError):
                oracles.temperature_deltas(*args)

    def test_thermal_nodal_load_matches_boundary_pressure(self):
        mesh = make_mesh(4)
        delta = [DELTA] * len(mesh.points)
        forces = oracles.thermal_nodal_forces(
            mesh, delta, THICKNESS, YOUNG, POISSON, ALPHA)
        pressure = YOUNG * ALPHA * DELTA / (1.0 - POISSON)
        expected = oracles.expected_boundary_nodal_reactions(
            mesh, (pressure, pressure, 0.0), THICKNESS)
        scale = pressure * THICKNESS * max(LENGTH, HEIGHT)
        self.assertLessEqual(
            max_diff([v for f in forces for v in f],
                     [v for f in expected for v in f]), 1e-10 * scale)
        totals = oracles.force_moment_totals(mesh, forces)
        self.assertLessEqual(abs(totals["sum_fx_N"]), 1e-10 * scale)
        self.assertLessEqual(abs(totals["sum_fy_N"]), 1e-10 * scale)

    def test_constrained_postprocessing_is_biaxial_compression(self):
        mesh = make_mesh(2)
        zero_u = [(0.0, 0.0)] * len(mesh.points)
        delta = [DELTA] * len(mesh.points)
        stresses = oracles.postprocess_thermal_stress(
            mesh, zero_u, delta, YOUNG, POISSON, ALPHA)
        p = YOUNG * ALPHA * DELTA / (1.0 - POISSON)
        for stress in stresses:
            self.assertLessEqual(max(abs(stress[0] + p),
                                     abs(stress[1] + p),
                                     abs(stress[2])), 1e-9 * p)

    def test_linear_gradient_is_stress_free_and_harmonic(self):
        mesh = make_mesh(4)
        delta = [GX * x + GY * y for x, y in mesh.points]
        forces = oracles.thermal_nodal_forces(
            mesh, delta, THICKNESS, YOUNG, POISSON, ALPHA)
        totals = oracles.force_moment_totals(mesh, forces)
        scale = YOUNG * ALPHA * math.hypot(GX, GY) * THICKNESS * max(LENGTH, HEIGHT) ** 2
        self.assertLessEqual(abs(totals["sum_fx_N"]), 1e-10 * scale)
        self.assertLessEqual(abs(totals["sum_fy_N"]), 1e-10 * scale)
        self.assertLessEqual(abs(totals["sum_mz_Nm"]), 1e-10 * scale * LENGTH)
        for x, y in ((0.1, 0.05), (0.3, 0.15)):
            ux, uy = oracles.linear_gradient_displacement(x, y, ALPHA, GX, GY)
            h = 1e-5

            def u_at(dx, dy):
                return oracles.linear_gradient_displacement(
                    x + dx, y + dy, ALPHA, GX, GY)

            ux_xp, uy_xp = u_at(h, 0.0)
            ux_xm, uy_xm = u_at(-h, 0.0)
            ux_yp, uy_yp = u_at(0.0, h)
            ux_ym, uy_ym = u_at(0.0, -h)
            exx = (ux_xp - ux_xm) / (2.0 * h)
            eyy = (uy_yp - uy_ym) / (2.0 * h)
            gxy = (ux_yp - ux_ym) / (2.0 * h) + (uy_xp - uy_xm) / (2.0 * h)
            exact = ALPHA * (GX * x + GY * y)
            self.assertAlmostEqual(exx / exact, 1.0, places=8)
            self.assertAlmostEqual(eyy / exact, 1.0, places=8)
            self.assertLessEqual(abs(gxy), 1e-8 * abs(exact))

    def test_multilayer_reference_identities_prepared_for_later(self):
        # Steel-like and copper-like layers, only a pure mathematical oracle.
        layers = (
            (0.05, 40.0, 210e9, 0.30, 12e-6),
            (0.03, 120.0, 100e9, 0.25, 17e-6),
        )
        ref = oracles.multilayer_plane_stress_reference(
            layers, LENGTH, 350.0, 300.0, REFERENCE_K)
        self.assertEqual(len(ref["layers"]), 2)
        self.assertAlmostEqual(ref["T_interfaces"][0], 350.0, places=12)
        self.assertAlmostEqual(ref["T_interfaces"][-1], 300.0, places=12)
        for layer in ref["layers"]:
            self.assertAlmostEqual(
                oracles.multilayer_temperature(ref, layer["y0_m"]),
                layer["T0"], places=12)
            self.assertAlmostEqual(
                oracles.multilayer_temperature(ref, layer["y1_m"]),
                layer["T1"], places=12)
            flux = -layer["conductivity_W_mK"] * layer["temperature_slope_per_m"]
            self.assertAlmostEqual(flux, ref["heat_flux_W_m2"][1], places=9)
            self.assertLessEqual(
                abs(oracles.multilayer_temperature(
                    ref, (layer["y0_m"] + layer["y1_m"]) / 2.0)
                    - (layer["T0"] + layer["T1"]) / 2.0), 1e-12)
        # Free-end force and moment resulting from sigma_xx(y) vanish.
        force = moment = 0.0
        for layer in ref["layers"]:
            y0, y1 = layer["y0_m"], layer["y1_m"]
            sig0 = layer["sigma_xx_const_Pa"]
            slope = layer["sigma_xx_slope_Pa_per_m"]
            force += sig0 * (y1 - y0) + slope * (y1 * y1 - y0 * y0) / 2.0
            moment += sig0 * (y1 * y1 - y0 * y0) / 2.0 \
                + slope * (y1 ** 3 - y0 ** 3) / 3.0
        scale = 1e9
        self.assertLessEqual(abs(force), 1e-8 * scale * ref["height_m"])
        self.assertLessEqual(abs(moment), 1e-8 * scale * ref["height_m"] ** 2)
        # Displacement is continuous and has the imposed curvature -B*x^2/2.
        y_interface = ref["layers"][0]["y1_m"]
        x = 0.2
        _, uy = oracles.multilayer_displacement(ref, x, y_interface)
        self.assertTrue(math.isfinite(uy))
        sxx, syy, sxy = oracles.multilayer_stress(ref, 0.01)
        self.assertNotEqual(sxx, 0.0)
        self.assertEqual((syy, sxy), (0.0, 0.0))
        self.assertTrue(math.isfinite(oracles.multilayer_displacement(ref, x, 0.01)[0]))


class RecordedResults(unittest.TestCase):
    def test_recorded_results_match_sources_and_pass(self):
        report = json.loads((HERE / "results.json").read_text())
        self.assertTrue(report["passed"])
        self.assertEqual(report["failures"], [])
        self.assertEqual(report["environment"]["solver_sources_sha256"],
                         measure.sources_sha256(measure.ALL_SOURCE_PATTERNS))


class MeasureVerdict(unittest.TestCase):
    """The measure verdict checks the absolute thermal energy imbalance."""

    def uniform_report(self, imbalance):
        limits = measure.thresholds()["uniform"]
        metrics = {
            key: 0.0 for key in limits
            if key not in ("solver_residual", "thermal_temperature_error_K",
                           "thermal_energy_imbalance_W")
            and not key.startswith("cg_ldlt_")
        }
        metrics["residual"] = 0.0
        level = {
            "ny": 4,
            "cg": dict(metrics),
            "ldlt": dict(metrics),
            "thermal": {"temperature_error_K": 0.0,
                        "energy_imbalance_W": imbalance},
            "cg_ldlt": {"displacement_gap_scaled": 0.0,
                        "stress_gap_scaled": 0.0,
                        "reaction_gap_scaled": 0.0},
        }
        return {"free": {"levels": [level]}}, limits

    def gradient_report(self, imbalance):
        limits = measure.thresholds()["gradient"]
        metrics = {
            "residual": 0.0,
            "prescribed_error_scaled": 0.0,
            "stress_postprocess_gap_scaled": 0.0,
            "reaction_force_balance_scaled": 0.0,
            "reaction_moment_balance_scaled": 0.0,
            "reported_equilibrium_force_scaled": 0.0,
            "reported_equilibrium_moment_scaled": 0.0,
            "displacement_l2_relative": 1.0,
            "stress_l2_norm_Pa_m": 1.0,
        }
        level = {
            "ny": 4,
            "cg": dict(metrics),
            "ldlt": dict(metrics),
            "thermal": {"max_temperature_error_K": 0.0,
                        "flux_error_scaled": 0.0,
                        "energy_imbalance_W": imbalance},
            "cg_ldlt": {"displacement_gap_scaled": 0.0,
                        "stress_gap_scaled": 0.0,
                        "reaction_gap_scaled": 0.0},
            "order_u": 1.9,
            "order_s": 1.0,
        }
        return [level], limits

    def test_uniform_and_gradient_imbalance_verdict_checks_absolute_value(self):
        cases = (
            ("uniform", self.uniform_report, measure.check_uniform),
            ("gradient", self.gradient_report, measure.check_gradient),
        )
        for label, make_report, check in cases:
            with self.subTest(label=label, imbalance=0.0):
                report, limits = make_report(0.0)
                failures = []
                check(report, limits, failures)
                self.assertEqual(failures, [])
            for imbalance in (-1.0, 1.0):
                with self.subTest(label=label, imbalance=imbalance):
                    report, limits = make_report(imbalance)
                    failures = []
                    check(report, limits, failures)
                    self.assertTrue(failures)
                    self.assertTrue(all("energy_imbalance_W" in failure
                                        for failure in failures), failures)
            with self.subTest(label=label, imbalance=-5e-10):
                report, limits = make_report(-5e-10)
                failures = []
                check(report, limits, failures)
                self.assertEqual(failures, [])

    def test_verdict_thresholds_include_gradient_thermal_balance(self):
        limits = measure.thresholds()
        for group in ("uniform", "gradient"):
            self.assertEqual(limits[group]["thermal_energy_imbalance_W"], 1e-9)


class ThermalStationary(unittest.TestCase):
    def test_thermal_solver_linear_field_in_kelvin_and_degc(self):
        mesh = make_mesh(4)
        k_result = gradient_thermal(mesh, "K")
        c_result = gradient_thermal(mesh, "degC")
        self.assertIs(k_result.mesh, mesh)
        self.assertEqual((k_result.temperature_unit, c_result.temperature_unit),
                         ("K", "degC"))
        for (x, y), tk, tc in zip(mesh.points, k_result.temperature,
                                  c_result.temperature):
            exact_k = oracles.linear_temperature(x, y, REFERENCE_K, GX, GY)
            self.assertLessEqual(abs(tk - exact_k), 1e-7)
            self.assertLessEqual(abs((tc + oracles.KELVIN_OFFSET) - tk), 2e-7)
        expected_flux = (-CONDUCTIVITY * GX, -CONDUCTIVITY * GY)
        for q in k_result.flux:
            for got, want in zip(q, expected_flux):
                self.assertLessEqual(abs(got - want),
                                     1e-6 * CONDUCTIVITY * math.hypot(GX, GY))

    def test_uniform_thermal_field_and_balance(self):
        mesh = make_mesh(4)
        for unit, temperature in (("K", HOT_K), ("degC", HOT_C)):
            with self.subTest(unit=unit):
                result = uniform_thermal(mesh, temperature, unit)
                self.assertTrue(all(t == temperature for t in result.temperature))
                self.assertEqual(result.iterations, 0)
                for key in ("source_W", "boundary_flux_W", "reaction_W", "imbalance_W"):
                    self.assertEqual(result.energy[key], 0.0)


class ModelSubstitution(unittest.TestCase):
    """Current-engine proof of the oracles and analytic references."""

    def test_uniform_cases_by_mechanical_substitution_pcg_and_direct(self):
        mesh = make_mesh(4)
        for kind in ("free", "uniaxial", "biaxial"):
            for direct in (False, True):
                with self.subTest(kind=kind, direct=direct):
                    model, fixed = substitution_model(mesh, kind, DELTA)
                    result = model.solve(direct=direct)
                    assert_finite_result(self, result)
                    actual = recover_uniform(mesh, result.displacement, DELTA)
                    assert_uniform_solution(
                        self, mesh, result, kind, DELTA,
                        actual_displacement=actual,
                        method="ldlt" if direct else "cg")
                    for (node, axis), value in fixed.items():
                        self.assertLessEqual(abs(actual[node][axis] - value),
                                             1e-11 * ALPHA * DELTA * LENGTH)

    def test_linear_gradient_thermal_load_converges(self):
        levels = []
        for ny in GRADIENT_LADDER:
            mesh = make_mesh(ny)
            thermal = gradient_thermal(mesh, "K")
            self.assertLessEqual(
                max(abs(t - oracles.linear_temperature(x, y, REFERENCE_K, GX, GY))
                    for (x, y), t in zip(mesh.points, thermal.temperature)), 1e-7)
            delta = oracles.temperature_deltas(
                thermal.temperature, thermal.temperature_unit, REFERENCE_K, "K")
            model = gradient_force_model(mesh, delta)
            result = model.solve()
            assert_finite_result(self, result)
            self.assertLessEqual(result.residual, 1e-8)
            fixed = supports_gradient(mesh)
            for (node, axis), value in fixed.items():
                self.assertLessEqual(
                    abs(result.displacement[node][axis] - value),
                    1e-11 * ALPHA * math.hypot(GX, GY) * LENGTH ** 2)
            exact = lambda x, y: oracles.linear_gradient_displacement(
                x, y, ALPHA, GX, GY)
            _, norm, relative = oracles.displacement_l2_error(
                mesh, result.displacement, exact)
            self.assertGreater(norm, 0.0)
            stress = oracles.postprocess_thermal_stress(
                mesh, result.displacement, delta, YOUNG, POISSON, ALPHA)
            stress_norm = oracles.stress_l2_norm(mesh, stress)
            levels.append({"ny": ny, "u": relative, "s": stress_norm})
            totals = oracles.force_moment_totals(mesh, result.reaction)
            force_scale = YOUNG * ALPHA * math.hypot(GX, GY) * THICKNESS * LENGTH * HEIGHT
            self.assertLessEqual(abs(totals["sum_fx_N"]), BALANCE * force_scale)
            self.assertLessEqual(abs(totals["sum_fy_N"]), BALANCE * force_scale)
            self.assertLessEqual(abs(totals["sum_mz_Nm"]),
                                 BALANCE * force_scale * LENGTH)
        for coarse, fine in zip(levels, levels[1:]):
            self.assertLess(fine["u"], coarse["u"])
            self.assertLess(fine["s"], coarse["s"])
            fine["order_u"] = math.log2(coarse["u"] / fine["u"])
            fine["order_s"] = math.log2(coarse["s"] / fine["s"])
        self.assertGreaterEqual(levels[-1]["order_u"], 1.65)
        self.assertLessEqual(levels[-1]["order_u"], 2.15)
        self.assertGreaterEqual(levels[-1]["order_s"], 0.80)
        self.assertLessEqual(levels[-1]["order_s"], 1.20)


def apply_thermal(model, thermal_result, reference, unit="K"):
    if unit is None:  # exercise the default unit='K'
        model.thermal_expansion(thermal_result, alpha=ALPHA, reference=reference)
    else:
        model.thermal_expansion(thermal_result, alpha=ALPHA,
                                reference=reference, unit=unit)


class ThermalExpansionAPI(unittest.TestCase):
    """Transfer the solved nodal field directly into the mechanical model."""

    def test_free_expansion_and_explicit_supports(self):
        mesh = make_mesh(4)
        thermal = uniform_thermal(mesh, HOT_K, "K")
        model = catory.PlaneModel(mesh, YOUNG, POISSON, THICKNESS)
        fixed = supports_uniform(mesh, "free")
        fix_all(model, fixed)
        apply_thermal(model, thermal, REFERENCE_K, "K")
        result = model.solve()
        assert_finite_result(self, result)
        assert_uniform_solution(self, mesh, result, "free", DELTA, method="cg")

        # No hidden support: the same mutated model without fixes is a mechanism.
        unsupported = catory.PlaneModel(mesh, YOUNG, POISSON, THICKNESS)
        apply_thermal(unsupported, thermal, REFERENCE_K, "K")
        with self.assertRaises(catory.InputRejected) as caught:
            unsupported.solve()
        self.assertEqual(caught.exception.returncode, 2)
        self.assertIn("mechanism", str(caught.exception))

    def test_uniaxial_prevented_with_free_interior_dofs(self):
        mesh = make_mesh(4)
        thermal = uniform_thermal(mesh, HOT_K, "K")
        model = catory.PlaneModel(mesh, YOUNG, POISSON, THICKNESS)
        fixed = supports_uniform(mesh, "uniaxial")
        fix_all(model, fixed)
        apply_thermal(model, thermal, REFERENCE_K, "K")
        result = model.solve()
        assert_finite_result(self, result)
        assert_uniform_solution(self, mesh, result, "uniaxial", DELTA, method="cg")
        # Interior nodes are free and expand laterally as (1+nu) alpha DeltaT y.
        interior = [n for n, (x, y) in enumerate(mesh.points)
                    if 0 < x < LENGTH and 0 < y < HEIGHT]
        self.assertTrue(interior)
        force_scale = YOUNG * ALPHA * DELTA * THICKNESS * HEIGHT
        for node in interior:
            self.assertNotIn((node, 0), fixed)
            self.assertNotIn((node, 1), fixed)
            x, y = mesh.points[node]
            self.assertGreater(result.displacement[node][1], 0.0)
            self.assertLessEqual(
                abs(result.displacement[node][1]
                    - (1.0 + POISSON) * ALPHA * DELTA * y),
                REL * ALPHA * DELTA * HEIGHT)
            self.assertLessEqual(abs(result.reaction[node][0]), 1e-7 * force_scale)
            self.assertLessEqual(abs(result.reaction[node][1]), 1e-7 * force_scale)

    def test_biaxial_prevented_with_free_interior_dofs(self):
        mesh = make_mesh(4)
        thermal = uniform_thermal(mesh, HOT_K, "K")
        model = catory.PlaneModel(mesh, YOUNG, POISSON, THICKNESS)
        fixed = supports_uniform(mesh, "biaxial")
        fix_all(model, fixed)
        apply_thermal(model, thermal, REFERENCE_K, "K")
        result = model.solve()
        assert_finite_result(self, result)
        assert_uniform_solution(self, mesh, result, "biaxial", DELTA, method="cg")
        interior = [n for n, (x, y) in enumerate(mesh.points)
                    if 0 < x < LENGTH and 0 < y < HEIGHT]
        self.assertTrue(interior)
        force_scale = YOUNG * ALPHA * DELTA * THICKNESS * HEIGHT / (1.0 - POISSON)
        for node in interior:
            self.assertLessEqual(abs(result.displacement[node][0]),
                                 1e-12 * ALPHA * DELTA * LENGTH)
            self.assertLessEqual(abs(result.displacement[node][1]),
                                 1e-12 * ALPHA * DELTA * HEIGHT)
            self.assertLessEqual(abs(result.reaction[node][0]), 1e-7 * force_scale)
            self.assertLessEqual(abs(result.reaction[node][1]), 1e-7 * force_scale)

    def test_cooling_and_interior_heat_source(self):
        mesh = make_mesh(4)
        heat = catory.ThermalModel(mesh, CONDUCTIVITY, THICKNESS)
        heat.temperature("xmin", REFERENCE_K - 30)
        heat.temperature("xmax", REFERENCE_K - 30)
        heat.source(500 * CONDUCTIVITY)
        field = heat.solve()
        delta = [t - REFERENCE_K for t in field.temperature]
        self.assertLess(max(delta), -15)
        self.assertGreater(max(delta) - min(delta), 5)
        expected = gradient_force_model(mesh, delta).solve(direct=True)
        model = catory.PlaneModel(mesh, YOUNG, POISSON, THICKNESS)
        fix_all(model, supports_gradient(mesh))
        apply_thermal(model, field, REFERENCE_K, "K")
        actual = model.solve(direct=True)
        assert_finite_result(self, actual)
        for name, tol in (("displacement", 1e-11), ("reaction", 1e-3)):
            flatten = lambda r: [v for row in getattr(r, name) for v in row]
            self.assertLess(max_diff(flatten(actual), flatten(expected)), tol)
        stress = oracles.postprocess_thermal_stress(
            mesh, expected.displacement, delta, YOUNG, POISSON, ALPHA)
        self.assertLess(max_stress_diff(actual.stress, stress), 1.0)

    def test_direct_and_pcg_agree(self):
        mesh = make_mesh(4)
        thermal = uniform_thermal(mesh, HOT_K, "K")
        fixed = supports_uniform(mesh, "uniaxial")
        cg_model = catory.PlaneModel(mesh, YOUNG, POISSON, THICKNESS)
        ldlt_model = catory.PlaneModel(mesh, YOUNG, POISSON, THICKNESS)
        fix_all(cg_model, fixed)
        fix_all(ldlt_model, fixed)
        apply_thermal(cg_model, thermal, REFERENCE_K, "K")
        apply_thermal(ldlt_model, thermal, REFERENCE_K, "K")
        cg = cg_model.solve()
        ldlt = ldlt_model.solve(direct=True)
        assert_uniform_solution(self, mesh, cg, "uniaxial", DELTA, method="cg")
        assert_uniform_solution(self, mesh, ldlt, "uniaxial", DELTA, method="ldlt")
        self.assertLessEqual(max_diff(
            [v for row in cg.displacement for v in row],
            [v for row in ldlt.displacement for v in row]), REL * ALPHA * DELTA * HEIGHT)
        self.assertLessEqual(max_stress_diff(cg.stress, ldlt.stress),
                             REL * YOUNG * ALPHA * DELTA)
        self.assertLessEqual(max_diff(
            [v for row in cg.reaction for v in row],
            [v for row in ldlt.reaction for v in row]),
            REL * YOUNG * ALPHA * DELTA * THICKNESS * HEIGHT)

    def test_kelvin_and_degc_reference_conversion(self):
        mesh = make_mesh(4)
        fixed = supports_uniform(mesh, "uniaxial")
        cases = (
            ("K", HOT_K, REFERENCE_K, "K", False),
            ("degC", HOT_C, REFERENCE_C, "degC", False),
            ("degC", HOT_C, REFERENCE_K, "K", False),
            ("K", HOT_K, REFERENCE_C, "degC", False),
            ("K", HOT_K, REFERENCE_K, None, True),  # default unit='K'
        )
        reference_result = None
        for field_unit, temperature, reference, unit, use_default in cases:
            label = (field_unit, temperature, reference, unit, use_default)
            with self.subTest(case=label):
                thermal = uniform_thermal(mesh, temperature, field_unit)
                model = catory.PlaneModel(mesh, YOUNG, POISSON, THICKNESS)
                fix_all(model, fixed)
                apply_thermal(model, thermal, reference,
                              None if use_default else unit)
                result = model.solve()
                assert_uniform_solution(self, mesh, result, "uniaxial", DELTA)
                if reference_result is None:
                    reference_result = result
                else:
                    self.assertLessEqual(max_diff(
                        [v for row in result.displacement for v in row],
                        [v for row in reference_result.displacement for v in row]),
                        REL * ALPHA * DELTA * HEIGHT)
                    self.assertLessEqual(max_stress_diff(result.stress,
                                                         reference_result.stress),
                                         REL * YOUNG * ALPHA * DELTA)

    def test_invalid_arguments_leave_model_unchanged(self):
        mesh = make_mesh(4)
        thermal = uniform_thermal(mesh, HOT_K, "K")
        model = catory.PlaneModel(mesh, YOUNG, POISSON, THICKNESS)
        fix_all(model, supports_uniform(mesh, "uniaxial"))
        before = model.to_text()
        for kwargs in (
            {"alpha": ALPHA, "reference": REFERENCE_K, "unit": "F"},
            {"alpha": math.nan, "reference": REFERENCE_K, "unit": "K"},
            {"alpha": math.inf, "reference": REFERENCE_K, "unit": "K"},
            {"alpha": ALPHA, "reference": math.nan, "unit": "K"},
            {"alpha": ALPHA, "reference": math.inf, "unit": "K"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(catory.ModelError):
                model.thermal_expansion(thermal, **kwargs)
            self.assertEqual(model.to_text(), before)

    def test_linear_gradient_convergence_with_mutator(self):
        levels = []
        for ny in GRADIENT_LADDER:
            mesh = make_mesh(ny)
            thermal = gradient_thermal(mesh, "K")
            delta = oracles.temperature_deltas(
                thermal.temperature, thermal.temperature_unit, REFERENCE_K, "K")
            model = catory.PlaneModel(mesh, YOUNG, POISSON, THICKNESS)
            fixed = supports_gradient(mesh)
            fix_all(model, fixed)
            apply_thermal(model, thermal, REFERENCE_K, "K")
            result = model.solve()
            assert_finite_result(self, result)
            self.assertLessEqual(result.residual, 1e-8)
            self.assertIs(result.mesh, mesh)
            for (node, axis), value in fixed.items():
                self.assertLessEqual(
                    abs(result.displacement[node][axis] - value),
                    1e-11 * ALPHA * math.hypot(GX, GY) * LENGTH ** 2)
            exact = lambda x, y: oracles.linear_gradient_displacement(
                x, y, ALPHA, GX, GY)
            _, norm, relative = oracles.displacement_l2_error(
                mesh, result.displacement, exact)
            self.assertGreater(norm, 0.0)
            expected_stress = oracles.postprocess_thermal_stress(
                mesh, result.displacement, delta, YOUNG, POISSON, ALPHA)
            stress_scale = YOUNG * ALPHA * math.hypot(GX, GY) * HEIGHT
            self.assertLessEqual(max_stress_diff(result.stress, expected_stress),
                                 1e-7 * stress_scale)
            stress_norm = oracles.stress_l2_norm(mesh, result.stress)
            levels.append({"ny": ny, "u": relative, "s": stress_norm})
            totals = oracles.force_moment_totals(mesh, result.reaction)
            force_scale = YOUNG * ALPHA * math.hypot(GX, GY) * THICKNESS * LENGTH * HEIGHT
            self.assertLessEqual(abs(totals["sum_fx_N"]), BALANCE * force_scale)
            self.assertLessEqual(abs(totals["sum_fy_N"]), BALANCE * force_scale)
            self.assertLessEqual(abs(totals["sum_mz_Nm"]),
                                 BALANCE * force_scale * LENGTH)
            self.assertLessEqual(abs(result.equilibrium["sum_fx_N"]),
                                 BALANCE * force_scale)
            self.assertLessEqual(abs(result.equilibrium["sum_fy_N"]),
                                 BALANCE * force_scale)
            self.assertLessEqual(abs(result.equilibrium["sum_mz_Nm"]),
                                 BALANCE * force_scale * LENGTH)
        for coarse, fine in zip(levels, levels[1:]):
            self.assertLess(fine["u"], coarse["u"])
            self.assertLess(fine["s"], coarse["s"])
            fine["order_u"] = math.log2(coarse["u"] / fine["u"])
            fine["order_s"] = math.log2(coarse["s"] / fine["s"])
        self.assertGreaterEqual(levels[-1]["order_u"], 1.65)
        self.assertLessEqual(levels[-1]["order_u"], 2.15)
        self.assertGreaterEqual(levels[-1]["order_s"], 0.80)
        self.assertLessEqual(levels[-1]["order_s"], 1.20)

    def test_matches_independent_model_substitution(self):
        mesh = make_mesh(4)
        thermal = uniform_thermal(mesh, HOT_K, "K")
        for kind in ("uniaxial", "biaxial"):
            with self.subTest(kind=kind):
                substitute, _ = substitution_model(mesh, kind, DELTA)
                sub_result = substitute.solve()
                actual_sub = recover_uniform(mesh, sub_result.displacement, DELTA)
                model = catory.PlaneModel(mesh, YOUNG, POISSON, THICKNESS)
                fix_all(model, supports_uniform(mesh, kind))
                apply_thermal(model, thermal, REFERENCE_K, "K")
                result = model.solve()
                self.assertLessEqual(max_diff(
                    [v for row in result.displacement for v in row],
                    [v for row in actual_sub for v in row]),
                    REL * ALPHA * DELTA * HEIGHT)
                self.assertLessEqual(max_stress_diff(result.stress, sub_result.stress),
                                     REL * YOUNG * ALPHA * DELTA)
                self.assertLessEqual(max_diff(
                    [v for row in result.reaction for v in row],
                    [v for row in sub_result.reaction for v in row]),
                    REL * YOUNG * ALPHA * DELTA * THICKNESS * HEIGHT)

        # Gradient on one mesh: oracle forces are the substitute thermal load.
        ny = 4
        mesh = make_mesh(ny)
        thermal = gradient_thermal(mesh, "K")
        delta = oracles.temperature_deltas(
            thermal.temperature, thermal.temperature_unit, REFERENCE_K, "K")
        force_model = gradient_force_model(mesh, delta)
        force_result = force_model.solve()
        model = catory.PlaneModel(mesh, YOUNG, POISSON, THICKNESS)
        fix_all(model, supports_gradient(mesh))
        apply_thermal(model, thermal, REFERENCE_K, "K")
        result = model.solve()
        self.assertLessEqual(max_diff(
            [v for row in result.displacement for v in row],
            [v for row in force_result.displacement for v in row]),
            REL * ALPHA * math.hypot(GX, GY) * LENGTH ** 2)
        self.assertLessEqual(max_diff(
            [v for row in result.reaction for v in row],
            [v for row in force_result.reaction for v in row]),
            REL * YOUNG * ALPHA * math.hypot(GX, GY) * THICKNESS * LENGTH * HEIGHT)
        expected_stress = oracles.postprocess_thermal_stress(
            mesh, force_result.displacement, delta, YOUNG, POISSON, ALPHA)
        self.assertLessEqual(max_stress_diff(result.stress, expected_stress),
                             1e-7 * YOUNG * ALPHA * math.hypot(GX, GY) * HEIGHT)

    def test_example_script_runs_end_to_end(self):
        script = REPOSITORY / "python" / "examples" / "thermoelastic.py"
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "out.vtu"
            env = dict(os.environ, PYTHONPATH=str(REPOSITORY / "python"))
            done = subprocess.run(
                [sys.executable, str(script), str(output)],
                cwd=folder, env=env, capture_output=True, text=True,
                timeout=300)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertTrue(output.is_file())
            ET.parse(output)
            self.assertIn("exact", done.stdout)


if __name__ == "__main__":
    unittest.main()
