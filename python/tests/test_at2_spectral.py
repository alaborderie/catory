"""Tests of the plane-stress spectral AT2 option in the Python API.

The unit tests validate the model keyword, the independent 2D plane-stress
spectral split used by the parser and synthetic spectral diagnostics without
running the Blood solver. The end-to-end tests at the bottom are ready for the
global Blood spectral kernel: they require a plane binary accepting
`at2_spectral` and are intentionally not run against the older isotropic
solver.

For a homogeneous state the spectral degradation is
`g = eta + (1 - eta) (1 - d)^2`, driven by the positive undegraded density
`psi_plus`:
`d = max(d_old, 2(1-eta) psi_plus / (2(1-eta) psi_plus + Gc/length))`.
The elastic energy density is `g psi_plus + psi_minus` and the stress is
`g sigma_plus + sigma_minus`; the negative part is never degraded.
"""

import math
import stat
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory import results as result_module  # noqa: E402

E = 1000.0
NU = 0.3
THICKNESS = 0.1
PEAK = 3e-4
AT2 = (1e-5, 0.1, 1e-4)
FRACTIONS = (0.5, 1.0, 0.35, 0.0, 0.8)
REL = 1e-7


def spectral_split(young, poisson, exx, eyy, gamma):
    """Independent closed-form 2D plane-stress spectral split (moderate data)."""
    lam = young * poisson / (1.0 - poisson * poisson)
    mu = young / (2.0 * (1.0 + poisson))
    trace = exx + eyy
    half_trace = 0.5 * trace
    deviator = 0.5 * (exx - eyy)
    shear = 0.5 * gamma
    radius = math.hypot(deviator, shear)
    first = half_trace + radius
    second = half_trace - radius
    if radius > 0.0:
        product = exx * eyy - 0.25 * gamma * gamma
        if half_trace >= 0.0:
            second = product / first
        else:
            first = product / second
    positive_trace = max(trace, 0.0)
    negative_trace = min(trace, 0.0)
    p1, p2 = max(first, 0.0), max(second, 0.0)
    n1, n2 = min(first, 0.0), min(second, 0.0)
    positive = 0.5 * lam * positive_trace**2 + mu * (p1 * p1 + p2 * p2)
    negative = 0.5 * lam * negative_trace**2 + mu * (n1 * n1 + n2 * n2)
    if second >= 0.0:
        plus = (exx, eyy, gamma)
        minus = (0.0, 0.0, 0.0)
    elif first <= 0.0:
        plus = (0.0, 0.0, 0.0)
        minus = (exx, eyy, gamma)
    else:
        large = 0.5 * (1.0 + abs(deviator) / radius)
        off = 0.5 * (shear / radius)
        small = off * off / large
        if deviator >= 0.0:
            px, py = large, small
        else:
            px, py = small, large
        d_positive = 0.5 * first / radius
        d_negative = -0.5 * second / radius
        plus = (first * px, first * py, d_positive * gamma)
        minus = (second * py, second * px, d_negative * gamma)
    stress_plus = (
        lam * positive_trace + 2.0 * mu * plus[0],
        lam * positive_trace + 2.0 * mu * plus[1],
        mu * plus[2],
    )
    stress_minus = (
        lam * negative_trace + 2.0 * mu * minus[0],
        lam * negative_trace + 2.0 * mu * minus[1],
        mu * minus[2],
    )
    return {
        "positive": positive,
        "negative": negative,
        "stress_plus": stress_plus,
        "stress_minus": stress_minus,
    }


def homogeneous_spectral_oracle(fractions, exx, eyy, gamma, area, *,
                               young=E, poisson=NU, thickness=THICKNESS,
                               at2=AT2):
    """Homogeneous damage and energy oracle for the spectral AT2 path."""
    gc, length, eta = at2
    volume = area * thickness
    damage = 0.0
    rows = []
    for fraction in fractions:
        terms = spectral_split(
            young, poisson, exx * fraction, eyy * fraction, gamma * fraction)
        drive = 2.0 * (1.0 - eta) * terms["positive"]
        if drive > 0.0:
            damage = max(damage, drive / (drive + gc / length))
        degradation = eta + (1.0 - eta) * (1.0 - damage) ** 2
        elastic = volume * (
            degradation * terms["positive"] + terms["negative"])
        fracture = volume * 0.5 * gc * damage * damage / length
        stress = tuple(
            degradation * terms["stress_plus"][index]
            + terms["stress_minus"][index]
            for index in range(3))
        rows.append({
            "fraction": fraction,
            "damage": damage,
            "mean_g": degradation,
            "stress": stress,
            "elastic_J": elastic,
            "fracture_J": fracture,
            "total_J": elastic + fracture,
            "positive": terms["positive"],
            "negative": terms["negative"],
        })
    return rows


def free_strip_oracle(peak=PEAK / 2):
    """Solve zero transverse stress and the scalar damage equation together."""
    gc, length, eta = AT2
    lam = E * NU / (1 - NU**2)
    mu = E / (2 * (1 + NU))
    damage = 0.
    rows = []
    for fraction in FRACTIONS:
        ex = fraction * peak

        def state(d):
            g = eta + (1 - eta) * (1 - d)**2
            # Mixed principal signs with positive trace: sigma_yy =
            # g lambda (ex + ey) + 2 mu ey = 0 on both free edges.
            ey = -g * lam * ex / (2 * mu + g * lam)
            active = 0.5 * lam * (ex + ey)**2 + mu * ex**2
            residual = gc / length * d - 2 * (1 - eta) * (1 - d) * active
            return residual, ey, g, active

        if state(damage)[0] < 0:
            lo, hi = damage, 1.
            for _ in range(60):
                mid = (lo + hi) / 2
                if state(mid)[0] < 0:
                    lo = mid
                else:
                    hi = mid
            damage = hi
        _, ey, g, active = state(damage)
        volume = 0.2 * THICKNESS
        elastic = volume * (g * active + mu * ey**2)
        fracture = volume * 0.5 * gc / length * damage**2
        sx = g * (lam * (ex + ey) + 2 * mu * ex)
        rows.append(dict(fraction=fraction, damage=damage, mean_g=g, ey=ey,
                         stress=(sx, 0., 0.), elastic_J=elastic,
                         fracture_J=fracture, total_J=elastic + fracture))
    return rows


class Close(unittest.TestCase):
    def close(self, got, want, scale, rel=1e-6):
        self.assertLessEqual(
            abs(got - want),
            rel * max(abs(scale), abs(want), 1e-300) + 1e-12,
            f"got {got!r}, want {want!r}, scale {scale!r}")


def affine_displacements(points, exx, eyy, gamma):
    half = 0.5 * gamma
    return [(exx * x + half * y, eyy * y + half * x) for x, y in points]


def fix_affine(model, mesh, exx, eyy, gamma, boundary_only=False):
    points = mesh.points
    if boundary_only:
        boundary = set()
        for group in ("xmin", "xmax", "ymin", "ymax"):
            boundary.update(mesh.nodes(group))
        chosen = sorted(boundary)
    else:
        chosen = range(len(points))
    displacements = affine_displacements(points, exx, eyy, gamma)
    for node in chosen:
        ux, uy = displacements[node]
        model.fix(node, ux=ux, uy=uy)


class ModelValidation(Close):
    def setUp(self):
        self.mesh = catory.rectangle(1.0, 0.2, 1, 2)
        self.other = catory.rectangle(1.0, 1.0, 1, 1)

    def test_at2_spectral_default_false_and_strict_boolean(self):
        model = catory.PlaneModel(
            self.mesh, E, NU, THICKNESS, at2=AT2, fractions=(0.5, 1.0))
        self.assertIs(model.at2_spectral, False)
        lines = model.to_text().splitlines()
        self.assertIn("at2 1e-05 0.1 0.0001", lines)
        self.assertFalse(any(
            line.startswith("at2_spectral ") for line in lines))
        for bad in (1, 0, None, "True", [], {}):
            with self.subTest(bad=bad), self.assertRaises(catory.ModelError):
                catory.PlaneModel(
                    self.mesh, E, NU, THICKNESS, at2=AT2,
                    at2_spectral=bad)
            before = model.to_text()
            with self.subTest(setter_bad=bad), self.assertRaises(
                    catory.ModelError):
                model.at2_spectral = bad
            self.assertEqual(model.to_text(), before)
            self.assertIs(model.at2_spectral, False)

    def test_at2_spectral_requires_at2_and_emits_spectral_law(self):
        with self.assertRaisesRegex(catory.ModelError, "at2_spectral"):
            catory.PlaneModel(
                self.mesh, E, NU, THICKNESS, at2_spectral=True)
        empty = catory.PlaneModel(self.mesh, E, NU, THICKNESS)
        before = empty.to_text()
        with self.assertRaisesRegex(catory.ModelError, "at2_spectral"):
            empty.at2_spectral = True
        self.assertEqual(empty.to_text(), before)
        self.assertIs(empty.at2_spectral, False)

        model = catory.PlaneModel(
            self.mesh, E, NU, THICKNESS, at2=AT2,
            fractions=(0.5, 1.0), at2_cracks="ymin")
        model.assign_material(
            self.mesh.cell_group([0]),
            catory.Material(young=2000.0, poisson=0.45))
        model.fix("xmin", ux=0.0)
        model.fix(0, uy=0.0)
        model.fix("xmax", ux=PEAK)
        model.force(1, fy=0.25)
        linear_text = model.to_text()
        model.at2_spectral = True
        self.assertIs(model.at2_spectral, True)
        lines = model.to_text().splitlines()
        self.assertIn("at2_spectral 1e-05 0.1 0.0001", lines)
        self.assertNotIn("at2 1e-05 0.1 0.0001", lines)
        self.assertEqual(
            sum(line.startswith("at2_spectral ") for line in lines), 1)
        self.assertEqual(
            [line for line in lines if line.startswith("at2_crack ")],
            ["at2_crack 1", "at2_crack 2"])
        self.assertIn("material_element 1 2000.0 0.45", lines)
        self.assertIn("fractions 0.5 1.0", lines)
        self.assertIn("force 2 y 0.25", lines)
        # Toggling only changes the law keyword; composition is preserved.
        model.at2_spectral = False
        self.assertEqual(model.to_text(), linear_text)
        model.at2_spectral = True
        self.assertIn(
            "at2_spectral 1e-05 0.1 0.0001", model.to_text().splitlines())

        # The active law cannot be removed while the spectral option is on.
        before = model.to_text()
        with self.assertRaises(catory.ModelError):
            model.at2 = None
        self.assertEqual(model.to_text(), before)
        self.assertEqual(model.at2, AT2)
        model.at2 = (2e-5, 0.2, 2e-4)
        self.assertIn(
            "at2_spectral 2e-05 0.2 0.0002", model.to_text().splitlines())
        model.at2_spectral = False
        model.at2_cracks = None
        model.at2 = None
        self.assertIsNone(model.at2)

    def test_at2_spectral_requires_non_negative_poisson_below_half(self):
        for bad_nu in (-1e-12, -0.2, 0.5, 0.6):
            with self.subTest(bad_nu=bad_nu), self.assertRaisesRegex(
                    catory.ModelError, "poisson"):
                catory.PlaneModel(
                    self.other, E, bad_nu, THICKNESS,
                    at2=AT2, at2_spectral=True)
        for good_nu in (0.0, math.nextafter(0.5, 0.0)):
            with self.subTest(good_nu=good_nu):
                model = catory.PlaneModel(
                    self.other, E, good_nu, THICKNESS,
                    at2=AT2, at2_spectral=True)
                self.assertIs(model.at2_spectral, True)

        model = catory.PlaneModel(
            self.other, E, 0.25, THICKNESS, at2=AT2, at2_spectral=True)
        before = model.to_text()
        for bad_nu in (-1e-12, -0.1):
            material = catory.Material(young=2000.0, poisson=bad_nu)
            with self.subTest(assign_bad=bad_nu), self.assertRaisesRegex(
                    catory.ModelError, "poisson"):
                model.assign_material(self.other.cell_group([0]), material)
            self.assertEqual(model.to_text(), before)
        model.assign_material(
            self.other.cell_group([0]),
            catory.Material(young=2000.0, poisson=0.0))
        self.assertIn(
            "material_element 1 2000.0 0.0", model.to_text().splitlines())

        auxetic = catory.PlaneModel(
            self.other, E, -0.2, THICKNESS, at2=AT2)
        auxetic.assign_material(
            self.other.cell_group([0]),
            catory.Material(young=2000.0, poisson=0.3))
        before = auxetic.to_text()
        with self.assertRaisesRegex(catory.ModelError, "poisson"):
            auxetic.at2_spectral = True
        self.assertEqual(auxetic.to_text(), before)
        self.assertIs(auxetic.at2_spectral, False)

        valid = catory.PlaneModel(
            self.other, E, 0.2, THICKNESS, at2=AT2)
        valid.assign_material(
            self.other.cell_group([1]),
            catory.Material(young=2000.0, poisson=-0.1))
        before = valid.to_text()
        with self.assertRaisesRegex(catory.ModelError, "poisson"):
            valid.at2_spectral = True
        self.assertEqual(valid.to_text(), before)
        self.assertIs(valid.at2_spectral, False)

        mutated = catory.PlaneModel(
            self.other, E, 0.2, THICKNESS, at2=AT2, at2_spectral=True)
        mutated.poisson = -0.05
        with self.assertRaisesRegex(catory.ModelError, "poisson"):
            mutated.to_text()


class OracleUnitTests(Close):
    def response(self, strain, *, young=E, poisson=NU):
        mesh = catory.Mesh(
            [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)], [(0, 1, 2)])
        exx, eyy, gamma = strain
        u = affine_displacements(mesh.points, exx, eyy, gamma)
        return result_module._at2_triangle_response(
            mesh, (0, 1, 2), u, young, poisson, spectral=True)

    def test_homogeneous_states_match_closed_form_spectral_split(self):
        states = (
            ("tension", (2e-4, -NU * 2e-4, 0.0)),
            ("hydrostatic compression", (-1e-4, -1e-4, 0.0)),
            ("uniaxial stress compression", (-2e-4, NU * 2e-4, 0.0)),
            ("pure shear", (0.0, 0.0, 3e-4)),
            ("mixed shear extension", (1e-4, -4e-5, 2e-4)),
        )
        for name, strain in states:
            with self.subTest(name=name):
                got = self.response(strain)
                want = spectral_split(E, NU, *strain)
                for key in ("positive", "negative"):
                    self.close(got[key], want[key], want[key], 1e-12)
                for key in ("stress_plus", "stress_minus"):
                    for g_value, w_value in zip(got[key], want[key]):
                        self.close(g_value, w_value, abs(w_value) + 1e-12,
                                   1e-12)
                exx, eyy, gamma = strain
                full = (
                    E / (1.0 - NU * NU) * (exx + NU * eyy),
                    E / (1.0 - NU * NU) * (NU * exx + eyy),
                    E / (2.0 * (1.0 + NU)) * gamma,
                )
                for index in range(3):
                    total = (got["stress_plus"][index]
                             + got["stress_minus"][index])
                    self.close(total, full[index], abs(full[index]) + 1e-12,
                               1e-12)

    def test_isotropic_default_response_is_unchanged(self):
        mesh = catory.Mesh(
            [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)], [(0, 1, 2)])
        for strain in (
                (2e-4, -NU * 2e-4, 0.0),
                (-2e-4, NU * 2e-4, 0.0),
                (0.0, 0.0, 3e-4)):
            with self.subTest(strain=strain):
                exx, eyy, gamma = strain
                u = affine_displacements(mesh.points, exx, eyy, gamma)
                response = result_module._at2_triangle_response(
                    mesh, (0, 1, 2), u, E, NU)
                self.assertNotIn("stress_plus", response)
                sxx = E / (1.0 - NU * NU) * (exx + NU * eyy)
                syy = E / (1.0 - NU * NU) * (NU * exx + eyy)
                sxy = E / (2.0 * (1.0 + NU)) * gamma
                h = 0.5 * (sxx * exx + syy * eyy + sxy * gamma)
                for got, want in ((response["sxx"], sxx),
                                  (response["syy"], syy),
                                  (response["sxy"], sxy),
                                  (response["H"], h)):
                    self.close(got, want, abs(want) + 1e-12, 1e-12)

    def test_spectral_split_rotates_with_the_base(self):
        theta = 0.37
        c, s = math.cos(theta), math.sin(theta)
        strain = (1.7e-4, -5.2e-5, 2.3e-4)
        base_mesh = catory.Mesh(
            [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)], [(0, 1, 2)])
        base_u = affine_displacements(base_mesh.points, *strain)
        base = result_module._at2_triangle_response(
            base_mesh, (0, 1, 2), base_u, E, NU, spectral=True)
        rotated_points = [(c * x - s * y, s * x + c * y)
                          for x, y in base_mesh.points]
        rotated_u = [(c * ux - s * uy, s * ux + c * uy)
                     for ux, uy in base_u]
        rotated_mesh = catory.Mesh(rotated_points, [(0, 1, 2)])
        rotated = result_module._at2_triangle_response(
            rotated_mesh, (0, 1, 2), rotated_u, E, NU, spectral=True)
        for key in ("positive", "negative"):
            self.close(rotated[key], base[key], base[key], 1e-12)
        for key in ("stress_plus", "stress_minus"):
            sxx, syy, sxy = base[key]
            want = (
                c * c * sxx - 2.0 * c * s * sxy + s * s * syy,
                s * s * sxx + 2.0 * c * s * sxy + c * c * syy,
                (c * c - s * s) * sxy + c * s * (sxx - syy),
            )
            for got_value, want_value in zip(rotated[key], want):
                self.close(got_value, want_value,
                           abs(want_value) + 1e-12, 1e-12)

    def test_free_strip_oracle_equilibrium_and_work(self):
        for row in free_strip_oracle():
            ex = row["fraction"] * PEAK / 2
            split = spectral_split(E, NU, ex, row["ey"], 0.)
            sy = row["mean_g"] * split["stress_plus"][1] + split["stress_minus"][1]
            self.assertAlmostEqual(sy, 0., delta=1e-15)
            self.assertAlmostEqual(2 * row["elastic_J"], 0.2 * THICKNESS * ex * row["stress"][0],
                                   delta=1e-19)

    def test_large_contrast_keeps_minor_density(self):
        response = self.response((1., -1e-200, 0.), young=2e200, poisson=0.)
        self.assertAlmostEqual(response["negative"] / 1e-200, 1., delta=1e-12)

    def test_weak_compression_and_tiny_strain_energy(self):
        weak = self.response((1.0, -1e-20, 0.0), young=1.0, poisson=0.3)
        mu = 1.0 / (2.0 * (1.0 + 0.3))
        self.assertGreater(weak["negative"], 0.0)
        self.assertAlmostEqual(weak["negative"] / (mu * 1e-40), 1., delta=1e-9)
        tiny = self.response(
            (1e-200, 0.0, 0.0), young=2e200, poisson=0.0)
        self.assertAlmostEqual(tiny["positive"] / 1e-200, 1., delta=1e-12)
        self.assertEqual(tiny["negative"], 0.0)
        self.close(tiny["stress_plus"][0], 2.0, 2.0, 1e-12)
        self.close(tiny["stress_minus"][0], 0.0, 1.0, 1e-12)


def synthetic_spectral_reply(mesh, model, strain):
    """Build a complete one-step stdout reply for a fully fixed T3 mesh."""
    exx, eyy, gamma = strain
    gc, length, eta = AT2
    area = abs(
        (mesh.points[1][0] - mesh.points[0][0])
        * (mesh.points[2][1] - mesh.points[0][1])
        - (mesh.points[1][1] - mesh.points[0][1])
        * (mesh.points[2][0] - mesh.points[0][0])) / 2.0
    volume = THICKNESS * area
    terms = spectral_split(E, NU, exx, eyy, gamma)
    drive = 2.0 * (1.0 - eta) * terms["positive"]
    damage = drive / (drive + gc / length) if drive > 0.0 else 0.0
    degradation = eta + (1.0 - eta) * (1.0 - damage) ** 2
    stress = tuple(
        degradation * terms["stress_plus"][index]
        + terms["stress_minus"][index]
        for index in range(3))
    sxx, syy, sxy = stress
    elastic = volume * (
        degradation * terms["positive"] + terms["negative"])
    fracture = volume * 0.5 * gc * damage * damage / length
    total = elastic + fracture
    vm = math.sqrt(sxx * sxx - sxx * syy + syy * syy + 3.0 * sxy * sxy)
    displacements = affine_displacements(mesh.points, exx, eyy, gamma)
    # Right triangle with nodes (0,0), (1,0), (0,1).
    reactions = (
        (-volume * (sxx + sxy), -volume * (sxy + syy)),
        (volume * sxx, volume * sxy),
        (volume * sxy, volume * syy),
    )
    lines = [
        result_module._AT2_STEP_HEADER,
        result_module._AT2_NODE_HEADER,
        result_module._AT2_ELEMENT_HEADER,
        f"at2_step 1 1.0 1 1 1 0.0 0.0 "
        f"{elastic!r} {fracture!r} {total!r}",
    ]
    for index, ((x, y), (ux, uy), (rx, ry)) in enumerate(
            zip(mesh.points, displacements, reactions), 1):
        lines.append(
            f"at2_node 1 {index} {damage!r} {ux!r} {uy!r} "
            f"{rx!r} {ry!r}")
    lines.append(f"at2_element 1 1 {degradation!r}")
    lines.append("# catory plane: nodes 3 elements 1 dofs 6")
    lines.append("# solver cg jacobi iterations 1 relative_residual 0.0")
    lines.append("# equilibrium sum_fx_N 0.0 sum_fy_N 0.0 sum_mz_Nm 0.0")
    for index, ((x, y), (ux, uy), (rx, ry)) in enumerate(
            zip(mesh.points, displacements, reactions), 1):
        lines.append(
            f"node {index} {x!r} {y!r} {ux!r} {uy!r} {rx!r} {ry!r}")
    lines.append(f"element 1 {sxx!r} {syy!r} {sxy!r} {vm!r}")
    return "\n".join(lines) + "\n"


class SyntheticSpectralDiagnostics(Close):
    def setUp(self):
        self.mesh = catory.Mesh(
            [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)], [(0, 1, 2)])
        self.strain = (0.0, 0.0, 6e-4)

    def build_model_and_reply(self, strain=None):
        exx, eyy, gamma = self.strain if strain is None else strain
        model = catory.PlaneModel(
            self.mesh, E, NU, THICKNESS, at2=AT2,
            fractions=(1.0,), at2_spectral=True)
        fix_affine(model, self.mesh, exx, eyy, gamma)
        reply = synthetic_spectral_reply(self.mesh, model, (exx, eyy, gamma))
        return model, reply

    def solve_fake(self, model, reply, folder):
        fake = folder / "fake-plane"
        fake.write_text(
            '#!/bin/sh\ncat "$(dirname "$0")/reply"\n'
            'cat "$(dirname "$0")/diag" >&2\n')
        fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
        (folder / "reply").write_text(reply, encoding="utf-8")
        (folder / "diag").write_text("", encoding="utf-8")
        return model.solve(binary=fake)

    def extreme_reply(self, strain, stress, elastic):
        model = catory.PlaneModel(self.mesh, 2e200, 0., 1., at2=(1., 1., 0.25),
                                  at2_cracks=(0, 1, 2), at2_spectral=True)
        fix_affine(model, self.mesh, *strain)
        sx, sy, tau = stress
        vm = math.hypot(sx - sy/2, math.sqrt(0.75)*sy, math.sqrt(3)*tau)
        forces = [(-(sx + tau)/2, -(sy + tau)/2), (sx/2, tau/2), (tau/2, sy/2)]
        lines = [result_module._AT2_STEP_HEADER, result_module._AT2_NODE_HEADER,
                 result_module._AT2_ELEMENT_HEADER,
                 f"at2_step 1 1 1 1 1 0 0 {elastic} 0.25 {elastic + 0.25}"]
        final = ["# catory plane: nodes 3 elements 1 dofs 6",
                 "# solver cg jacobi iterations 1 relative_residual 0.0",
                 "# equilibrium sum_fx_N 0.0 sum_fy_N 0.0 sum_mz_Nm 0.0"]
        disp = affine_displacements(self.mesh.points, *strain)
        for i, ((x, y), (u, v), (fx, fy)) in enumerate(zip(self.mesh.points, disp, forces), 1):
            lines.append(f"at2_node 1 {i} 1 {u} {v} {fx} {fy}")
            final.append(f"node {i} {x} {y} {u} {v} {fx} {fy}")
        lines.append("at2_element 1 1 0.25")
        final.append(f"element 1 {sx} {sy} {tau} {vm}")
        return model, "\n".join(lines + final) + "\n"

    def test_weak_transverse_force_and_stress_checked_independently(self):
        strain = (1., -1e-200, 0.)
        model, valid = self.extreme_reply(strain, (5e199, -2., 0.), 1.25e199)
        _, altered = self.extreme_reply(strain, (5e199, 0., 0.), 1.25e199)
        with tempfile.TemporaryDirectory() as folder:
            self.solve_fake(model, valid, Path(folder))
            for bad, label in ((altered, "reaction y"),
                               (valid.replace("element 1 5e+199 -2.0", "element 1 5e+199 0.0"), "syy_Pa")):
                with self.subTest(label=label), self.assertRaisesRegex(catory.OutputError, label):
                    self.solve_fake(model, bad, Path(folder))

    def test_tiny_shear_retained_beside_large_normal_strain(self):
        model, valid = self.extreme_reply((1e30, 1e30, 1e-300),
                                          (5e229, 5e229, 2.5e-101), 2.5e259)
        with tempfile.TemporaryDirectory() as folder:
            result = self.solve_fake(model, valid, Path(folder))
            self.assertEqual(result.reaction[1][1], 1.25e-101)

    def test_valid_synthetic_tension_and_shear_replies(self):
        for strain in ((PEAK, -NU * PEAK, 0.0), self.strain):
            with self.subTest(strain=strain):
                model, reply = self.build_model_and_reply(strain)
                self.assertIn(
                    "at2_spectral 1e-05 0.1 0.0001",
                    model.to_text().splitlines())
                with tempfile.TemporaryDirectory() as folder_name:
                    result = self.solve_fake(
                        model, reply, Path(folder_name))
                record = result.fraction_history[-1]
                terms = spectral_split(E, NU, *strain)
                drive = 2.0 * (1.0 - AT2[2]) * terms["positive"]
                damage = (drive / (drive + AT2[0] / AT2[1])
                          if drive > 0.0 else 0.0)
                degradation = (AT2[2] + (1.0 - AT2[2])
                               * (1.0 - damage) ** 2)
                for node in record.nodes:
                    self.close(node.damage, damage, 1.0, 1e-12)
                self.close(record.elements[0].mean_g, degradation, 1.0, 1e-12)
                volume = THICKNESS * 0.5
                self.close(
                    record.elastic_energy_J,
                    volume * (degradation * terms["positive"]
                              + terms["negative"]),
                    volume * (terms["positive"] + terms["negative"]),
                    1e-12)
                expected = tuple(
                    degradation * terms["stress_plus"][index]
                    + terms["stress_minus"][index]
                    for index in range(3))
                for got, want in zip(result.stress[0], expected):
                    self.close(got, want, abs(want) + 1e-12, 1e-12)
                self.assertEqual(result.at2_nodes, record.nodes)
                self.assertIs(result.at2_damage, result.damage)
                self.assertEqual(result.damage, [damage] * 3)
                self.assertEqual(result.mean_g, [degradation])

    def test_altered_spectral_histories_and_final_state_are_rejected(self):
        model, reply = self.build_model_and_reply()
        exx, eyy, gamma = self.strain
        terms = spectral_split(E, NU, exx, eyy, gamma)
        gc, length, eta = AT2
        drive = 2.0 * (1.0 - eta) * terms["positive"]
        damage = drive / (drive + gc / length)
        degradation = eta + (1.0 - eta) * (1.0 - damage) ** 2
        volume = THICKNESS * 0.5
        isotropic_elastic = volume * degradation * (
            terms["positive"] + terms["negative"])
        stress = tuple(
            degradation * terms["stress_plus"][index]
            + terms["stress_minus"][index]
            for index in range(3))
        sxx, syy, sxy = stress
        lines = reply.splitlines()

        def replace_line(prefix, change):
            changed = list(lines)
            index = next(i for i, line in enumerate(changed)
                         if line.startswith(prefix))
            fields = changed[index].split()
            change(fields)
            changed[index] = " ".join(fields)
            return "\n".join(changed) + "\n"

        fracture = float(next(
            line for line in lines if line.startswith("at2_step ")).split()[9])
        isotropic_total = isotropic_elastic + fracture

        def isotropic_energy(fields):
            fields[8] = repr(isotropic_elastic)
            fields[10] = repr(isotropic_total)

        def old_isotropic_stress(fields):
            s_iso = (
                degradation * E / (1.0 - NU * NU)
                * (exx + NU * eyy),
                degradation * E / (1.0 - NU * NU)
                * (NU * exx + eyy),
                degradation * E / (2.0 * (1.0 + NU)) * gamma,
            )
            vm = math.sqrt(
                s_iso[0] * s_iso[0] - s_iso[0] * s_iso[1]
                + s_iso[1] * s_iso[1] + 3.0 * s_iso[2] * s_iso[2])
            fields[2:6] = [repr(s_iso[0]), repr(s_iso[1]),
                           repr(s_iso[2]), repr(vm)]

        bad = {
            "isotropic elastic energy": replace_line(
                "at2_step 1 ", isotropic_energy),
            "node reaction mismatch": replace_line(
                "at2_node 1 1 ",
                lambda fields: fields.__setitem__(6, repr(float(fields[6]) + 1e-3))),
            "mean_g mismatch": replace_line(
                "at2_element 1 1 ",
                lambda fields: fields.__setitem__(
                    3, repr(float(fields[3]) * 0.9))),
            "isotropic final stress": replace_line(
                "element 1 ", old_isotropic_stress),
            "final von Mises mismatch": replace_line(
                "element 1 ",
                lambda fields: fields.__setitem__(5, repr(float(fields[5]) + 0.1))),
            "final displacement mismatch": replace_line(
                "node 2 ",
                lambda fields: fields.__setitem__(4, repr(float(fields[4]) + 1e-5))),
            "truncated reply": reply[:-3],
        }
        for name, text in bad.items():
            with self.subTest(name=name):
                self.assertNotEqual(text, reply)
                with tempfile.TemporaryDirectory() as folder_name:
                    with self.assertRaises(catory.OutputError):
                        self.solve_fake(model, text, Path(folder_name))

    def test_spectral_parser_rejects_out_of_range_poisson(self):
        model, reply = self.build_model_and_reply()
        for poisson in (-0.1, 0.5, 0.6):
            with self.subTest(poisson=poisson), self.assertRaisesRegex(
                    catory.OutputError, "spectral"):
                result_module.parse_at2_output(
                    reply, (1.0,), mesh=self.mesh,
                    gc=AT2[0], length=AT2[1], eta=AT2[2],
                    thickness=THICKNESS, materials=((E, poisson),),
                    fixed=model._fixed, spectral=True)


class SpectralEndToEnd(Close):
    """Prepared end-to-end tests for a plane binary with `at2_spectral`.

    These require the global Blood spectral kernel and must not be run against
    the older isotropic solver, which rejects the `at2_spectral` keyword.
    """

    def test_platen_release_and_recontact_in_one_history(self):
        mesh = catory.Mesh([(0., 0.), (1., 0.), (0., 1.)], [(0, 1, 2)])
        model = catory.PlaneModel(mesh, 120., .25, 1., at2=(.1, 1., .01),
                                  at2_spectral=True, fractions=(.1, 1., 0., .5))
        model.fix(0, ux=0., uy=0.)
        model.fix(1, ux=.05, uy=0.)
        model.fix(2, ux=0.)
        model.at2_platen(2, uy=-.0075)
        for direct in (False, True):
            with self.subTest(direct=direct):
                result = model.solve(direct=direct)
                first, peak, unloaded, last = (step.nodes[2] for step in result.fraction_history)
                self.assertLess(first.uy_m, -.00075)
                self.assertEqual(first.ry_N, 0.)
                self.assertEqual(peak.uy_m, -.0075)
                self.assertLess(peak.ry_N, 0.)
                self.assertEqual(unloaded.ry_N, 0.)
                self.assertEqual(last.damage, peak.damage)
                self.assertEqual(last.uy_m, -.00375)
                self.assertAlmostEqual(last.ry_N, .5 * peak.ry_N, delta=1e-10)
                self.assertEqual(result.reaction[2][1], last.ry_N)

    def test_tensile_increment_survives_rigid_translation(self):
        mesh = catory.Mesh([(0., 0.), (1., 0.), (0., 1.)], [(0, 1, 2)])
        cases = [(offset, 2.**-40) for offset in (0., 2.**-7, -2.**-7)]
        for offset in (2.**-7, -2.**-7, 0.01, -0.01):
            cases.append((offset, math.nextafter(offset, math.inf) - offset))
        for offset, extension in cases:
            load = 1e4 * extension
            model = catory.PlaneModel(mesh, 2e12, 0., 1., at2=(1., 1., 1e-8),
                                      at2_cracks=(0, 1, 2), at2_spectral=True)
            model.fix(0, ux=0., uy=offset)
            model.fix(1, ux=-0.001, uy=offset)
            model.fix(2, ux=0.)
            model.force(2, fy=load)
            for direct in (False, True):
                with self.subTest(offset=offset, extension=extension, direct=direct):
                    result = model.solve(direct=direct)
                    self.assertEqual(result.displacement[2][1] - offset, extension)
                    self.assertEqual(result.reaction[2][1], 0.)
                    self.assertEqual(result.reaction[0][1], -load)

    def test_coupled_translation_preserves_shear_free_extension(self):
        mesh = catory.Mesh([(0., 0.), (1., 0.), (0., 1.)], [(0, 1, 2)])
        for offset in (2.**-7, -2.**-7, 0.01, -0.01):
            spacing = offset - math.nextafter(offset, -math.inf)
            for count in (1, 2, 8, 524288):
                extension = count * spacing
                load = 1e4 * extension
                model = catory.PlaneModel(mesh, 2e12, 0., 1., at2=(1., 1., 1e-8),
                                          at2_cracks=(0, 1, 2), at2_spectral=True)
                model.fix(0, ux=0.)
                model.fix(1, ux=-0.001)
                model.fix(2, ux=0., uy=offset)
                model.force(0, fy=-load)
                for direct in (False, True):
                    with self.subTest(offset=offset, count=count, direct=direct):
                        result = model.solve(direct=direct)
                        for j in (0, 1):
                            self.assertEqual(offset - result.displacement[j][1], extension)
                            self.assertEqual(result.reaction[j][1], 0.)
                        self.assertEqual(result.reaction[2][1], load)

    def test_rigid_spin_with_zero_initial_free_displacement(self):
        mesh = catory.Mesh([(0., 0.), (1., 0.), (0., 1.)], [(0, 1, 2)])
        for offset in (0., 2.**-7, -2.**-7, 2.**-8, -2.**-8):
            for spin in (-2.**-8, 2.**-8, 2.**-6, -2.**-6):
                spacing = max(math.ulp(offset), math.ulp(offset + spin))
                extensions = [spacing, 2.**-40]
                if offset == 0.:
                    # Odd multiples exercise the finer grid just below
                    # the power-of-two rotation (including 8388607 * 2^-61).
                    gap = spin - math.nextafter(spin, -math.inf)
                    extensions.extend(gap * n for n in (2**23 - 1, 2**23 + 1))
                for extension in extensions:
                    load = 1e4 * extension
                    model = catory.PlaneModel(mesh, 2e12, 0., 1., at2=(1., 1., 1e-8),
                                              at2_cracks=(0, 1, 2), at2_spectral=True)
                    model.fix(0, ux=0.)
                    model.fix(1, ux=-0.001)
                    model.fix(2, ux=-spin, uy=offset)
                    model.force(0, fy=-load)
                    for direct in (False, True):
                        with self.subTest(offset=offset, spin=spin, extension=extension,
                                          direct=direct):
                            result = model.solve(direct=direct)
                            self.assertEqual(result.displacement[0][1], offset - extension)
                            self.assertEqual(result.displacement[1][1], offset + spin - extension)
                            self.assertEqual(result.reaction[2][1], load)
                            self.assertEqual(result.reaction[0][1], 0.)
                            self.assertEqual(result.reaction[1][1], 0.)

    def test_spin_with_vanishing_displacement_and_aspect_ratio(self):
        for height, spin, extension in ((1., 0.005, (2**24 - 1) * 2.**-60),
                                        (4., 0.001, 127 * 2.**-62)):
            mesh = catory.Mesh([(0., 0.), (1., 0.), (0., height)], [(0, 1, 2)])
            load = 1e4 * extension / height
            model = catory.PlaneModel(mesh, 2e12, 0., 1., at2=(1., 1., 1e-8),
                                      at2_cracks=(0, 1, 2), at2_spectral=True)
            model.fix(0, ux=0.)
            model.fix(1, ux=-0.001)
            model.fix(2, ux=-height * spin, uy=-spin)
            model.force(0, fy=-load)
            for direct in (False, True):
                with self.subTest(height=height, direct=direct):
                    result = model.solve(direct=direct)
                    self.assertEqual(result.displacement[0][1], -spin - extension)
                    self.assertEqual(result.displacement[1][1], -extension)
                    self.assertAlmostEqual(result.reaction[2][1], load, delta=math.ulp(load))
                    for j in (0, 1):
                        self.assertLessEqual(abs(result.reaction[j][1]), math.ulp(load))

    def test_free_resultant_check_preserves_total_energy(self):
        mesh = catory.Mesh([(0., 0.), (1., 0.), (0., 1.)], [(0, 1, 2)])
        model = catory.PlaneModel(mesh, 2e12, 0., 1., at2=(1., 1., 1e-8),
                                  at2_cracks=(0, 1, 2), at2_spectral=True)
        model.fix(0, ux=0.)
        model.fix(1, ux=-0.001)
        model.fix(2, ux=0., uy=2.**-7)
        model.force(0, fy=-1e-8)
        for direct in (False, True):
            with self.subTest(direct=direct):
                result = model.solve(direct=direct)
                step = result.fraction_history[-1]
                self.assertNotEqual(step.nodes[0].ry_N, 0.)
                self.assertEqual(step.total_energy_J, 500000.25)
                self.assertEqual(step.total_energy_J,
                                 step.elastic_energy_J + step.fracture_energy_J)
                self.assertEqual(result.total_energy_J, step.total_energy_J)

    def test_tied_shear_defects_at_shared_support(self):
        # Each pair has identical residual maxima on opposite sides
        # of its support. 32 pairs exceed the 50-correction budget if
        # Newton repairs only a single coordinate per iteration.
        spin = 2.**-8
        extension = (2**23 - 1) * 2.**-61
        load = 1e4 * extension
        for pairs in (1, 32):
            points, cells = [], []
            for j in range(pairs):
                x = 4 * j
                a = len(points)
                points.extend(((x, 0), (x + 1, 0), (x, 1), (x, 2), (x - 1, 2)))
                cells.extend(((a, a + 1, a + 2), (a + 3, a + 4, a + 2)))
            mesh = catory.Mesh(points, cells)
            model = catory.PlaneModel(mesh, 2e12, 0., 1., at2=(1., 1., 1e-8),
                                      at2_cracks=tuple(range(len(points))), at2_spectral=True)
            for a in range(0, len(points), 5):
                model.fix(a, ux=0.)
                model.fix(a + 1, ux=-0.001)
                model.fix(a + 2, ux=-spin, uy=0.)
                model.fix(a + 3, ux=-2 * spin)
                model.fix(a + 4, ux=-2 * spin + 0.001)
                model.force(a, fy=-load)
                model.force(a + 3, fy=load)
            for direct in (False, True):
                with self.subTest(pairs=pairs, direct=direct):
                    result = model.solve(direct=direct)
                    expected = (-extension, spin - extension, 0., extension, extension - spin)
                    for i, (_, uy) in enumerate(result.displacement):
                        self.assertEqual(uy, expected[i % 5])
                        self.assertEqual(result.reaction[i][1], 0.)
                    self.assertEqual(result.elastic_energy_J, pairs * 1e6)

    def test_unrepresentable_shear_does_not_hide_a_nodal_load(self):
        mesh = catory.Mesh([(0., 0.), (1., 0.), (0., 1.)], [(0, 1, 2)])
        load = 1e4 * 2.**-40
        model = catory.PlaneModel(mesh, 2e12, 0., 1., at2=(1., 1., 1e-8),
                                  at2_cracks=(0, 1, 2), at2_spectral=True)
        model.fix(0, ux=0.)
        model.fix(1, ux=-0.001)
        model.fix(2, ux=-2.**-8, uy=2.**-7)
        model.force(1, fy=-load)
        for direct in (False, True):
            with self.subTest(direct=direct), self.assertRaisesRegex(
                    catory.SolveFailed, "cannot resolve the applied nodal load"):
                model.solve(direct=direct)
        # Correct support force, but opposite errors on both free nodes.
        y = 2.**-7 - 2.**-40
        reply = "\n".join((
            result_module._AT2_STEP_HEADER, result_module._AT2_NODE_HEADER,
            result_module._AT2_ELEMENT_HEADER,
            "at2_step 1 1 1 1 1 0 0 500000 0.25 500000.25",
            f"at2_node 1 1 1 0 {y} 1e9 {-load}",
            f"at2_node 1 2 1 -0.001 {y + 2.**-8} -1e9 {load}",
            f"at2_node 1 3 1 -0.00390625 0.0078125 0 {load}",
            "at2_element 1 1 1e-8", "# catory plane: nodes 3 elements 1 dofs 6", ""))
        with self.assertRaisesRegex(catory.OutputError, "does not resolve"):
            result_module.parse_at2_output(
                reply, (1.,), mesh=mesh, gc=1., length=1., eta=1e-8,
                thickness=1., materials=((2e12, 0.),), cracks=(0, 1, 2),
                fixed={(0, 0): 0., (1, 0): -0.001, (2, 0): -2.**-8, (2, 1): 2.**-7},
                forces={(1, 1): -load}, spectral=True)

    def test_reject_unbalanced_free_pair(self):
        mesh = catory.Mesh([(0., 0.), (1., 0.), (0., 1.)], [(0, 1, 2)])
        load = 1e4 * 2.**-40
        for displacement in (0.007812499994282649, 0.007812499997765633):
            support = 1e4 * (2.**-7 - displacement)
            reply = "\n".join((
                result_module._AT2_STEP_HEADER, result_module._AT2_NODE_HEADER,
                result_module._AT2_ELEMENT_HEADER,
                "at2_step 1 1 1 1 1 0 0 500000 0.25 500000.25",
                f"at2_node 1 1 1 0 {displacement} 1e9 {load - support}",
                f"at2_node 1 2 1 -0.001 {displacement} -1e9 0",
                f"at2_node 1 3 1 0 0.0078125 0 {support}",
                "at2_element 1 1 1e-8", "# catory plane: nodes 3 elements 1 dofs 6", ""))
            with self.assertRaisesRegex(catory.OutputError, "free resultant y"):
                result_module.parse_at2_output(
                    reply, (1.,), mesh=mesh, gc=1., length=1., eta=1e-8,
                    thickness=1., materials=((2e12, 0.),), cracks=(0, 1, 2),
                    fixed={(0, 0): 0., (1, 0): -0.001, (2, 0): 0., (2, 1): 2.**-7},
                    forces={(0, 1): -load}, spectral=True)

    def test_reject_lost_tensile_increment(self):
        mesh = catory.Mesh([(0., 0.), (1., 0.), (0., 1.)], [(0, 1, 2)])
        load = 1e4 * 2.**-40
        reply = "\n".join((
            result_module._AT2_STEP_HEADER, result_module._AT2_NODE_HEADER,
            result_module._AT2_ELEMENT_HEADER,
            "at2_step 1 1 1 1 1 0 0 500000 0.25 500000.25",
            "at2_node 1 1 1 0 0.0078125 1e9 0",
            "at2_node 1 2 1 -0.001 0.0078125 -1e9 0",
            f"at2_node 1 3 1 0 0.0078125 0 {-load}",
            "at2_element 1 1 1e-8", "# catory plane: nodes 3 elements 1 dofs 6", ""))
        with self.assertRaisesRegex(catory.OutputError, "free force at node 3"):
            result_module.parse_at2_output(
                reply, (1.,), mesh=mesh, gc=1., length=1., eta=1e-8,
                thickness=1., materials=((2e12, 0.),), cracks=(0, 1, 2),
                fixed={(0, 0): 0., (0, 1): 2.**-7, (1, 0): -0.001,
                       (1, 1): 2.**-7, (2, 0): 0.},
                forces={(2, 1): load}, spectral=True)

    def test_free_shear_roundoff_under_rigid_spin(self):
        for swap in (False, True):
            points = [(0., 0.), (1., 0.), (0., 3.)]
            if swap:
                points = [(y, x) for x, y in points]
            mesh = catory.Mesh(points, [(0, 1, 2)])
            for direct in (False, True):
                for spin in (0.001, 0.003):
                    with self.subTest(swap=swap, direct=direct, spin=spin):
                        model = catory.PlaneModel(mesh, 2e11, 0.25, 1.,
                                                  at2=(100., 0.01, 1e-5), at2_spectral=True)
                        model.fix(0, ux=0., uy=0.)
                        if swap:
                            model.fix(1, uy=-0.001)
                            model.fix(2, ux=-0.003, uy=spin)
                        else:
                            model.fix(1, ux=-0.001)
                            model.fix(2, ux=spin, uy=-0.003)
                        result = model.solve(direct=direct)
                        axis = 0 if swap else 1
                        self.assertAlmostEqual(result.displacement[1][axis], -spin/3, delta=1e-18)
                        self.assertLess(abs(result.reaction[1][axis]), 1e-7)
                        self.assertEqual(max(result.damage), 0.)
                        self.assertAlmostEqual(result.elastic_energy_J, 400000., delta=1e-8)

    def make_strip(self, fractions=FRACTIONS, at2=AT2, peak=PEAK / 2):
        mesh = catory.rectangle(1.0, 0.2, 2, 2)
        model = catory.PlaneModel(
            mesh, E, NU, THICKNESS, at2=at2, fractions=fractions,
            at2_spectral=True)
        model.fix("xmin", ux=0.0)
        model.fix(0, uy=0.0)
        model.fix("xmax", ux=peak)
        return model, mesh

    def check_traction(self, result, mesh):
        oracle = free_strip_oracle()
        self.assertEqual(len(result.fraction_history), len(FRACTIONS))
        for step, (record, ref) in enumerate(
                zip(result.fraction_history, oracle), 1):
            self.assertEqual(record.fraction, ref["fraction"])
            self.assertEqual(record.step, step)
            self.close(record.elastic_energy_J, ref["elastic_J"],
                       ref["total_J"], 1e-6)
            self.close(record.fracture_energy_J, ref["fracture_J"],
                       ref["total_J"], 1e-6)
            self.close(record.total_energy_J, ref["total_J"],
                       ref["total_J"], 1e-6)
            for node, (_, y) in zip(record.nodes, mesh.points, strict=True):
                self.assertAlmostEqual(node.uy_m, ref["ey"] * y, delta=1e-10)
                self.close(node.damage, ref["damage"], 1.0, 1e-6)
            for element in record.elements:
                self.close(element.mean_g, ref["mean_g"], 1.0, 1e-6)
            reaction = sum(record.nodes[index].rx_N for index in (2, 5, 8))
            expected_reaction = ref["stress"][0] * THICKNESS * 0.2
            self.close(reaction, expected_reaction,
                       abs(expected_reaction) + 1e-12,
                       1e-6 if ref["fraction"] != 0.0 else 1e-9)
            if ref["fraction"] == 0.0:
                self.assertLessEqual(record.elastic_energy_J, 1e-15)
        final = result.fraction_history[-1]
        final_ref = oracle[-1]
        final_vm = math.sqrt(
            final_ref["stress"][0] ** 2
            - final_ref["stress"][0] * final_ref["stress"][1]
            + final_ref["stress"][1] ** 2
            + 3.0 * final_ref["stress"][2] ** 2)
        for (sxx, syy, sxy), vm in zip(result.stress, result.von_mises):
            for got, want in zip((sxx, syy, sxy), final_ref["stress"]):
                self.close(got, want, abs(want) + 1e-12, 1e-6)
            self.close(vm, final_vm, final_vm + 1e-12, 1e-6)
        self.assertEqual(result.damage,
                         [node.damage for node in final.nodes])
        self.assertEqual(result.mean_g,
                         [element.mean_g for element in final.elements])

    def test_high_load_strip_energy_and_irreversibility(self):
        # At twice the low-load travel the strip can localize. Do not
        # prescribe the side on which this symmetric specimen softens.
        for direct in (False, True):
            with self.subTest(direct=direct):
                model, mesh = self.make_strip(peak=PEAK)
                result = model.solve(direct=direct)
                old = [0.] * len(mesh.points)
                for step in result.fraction_history:
                    work = math.fsum(n.rx_N*n.ux_m + n.ry_N*n.uy_m for n in step.nodes)
                    self.assertAlmostEqual(work, 2 * step.elastic_energy_J, delta=1e-14)
                    for n in step.nodes:
                        self.assertGreaterEqual(n.damage, old[n.node] - 1e-12)
                        old[n.node] = n.damage
                peak = result.fraction_history[1]
                homogeneous = free_strip_oracle(PEAK)[1]
                self.assertLessEqual(peak.total_energy_J, homogeneous["total_J"] + 1e-14)

    def test_traction_cycle_pcg_and_direct_match_spectral_oracle(self):
        runs = {}
        for direct in (False, True):
            with self.subTest(direct=direct):
                model, mesh = self.make_strip()
                result = model.solve(direct=direct)
                self.assertEqual(
                    result.method, "ldlt" if direct else "cg")
                self.check_traction(result, mesh)
                runs[direct] = result
        for a, b in zip(runs[False].fraction_history,
                        runs[True].fraction_history):
            for na, nb in zip(a.nodes, b.nodes):
                self.close(na.damage, nb.damage, 1.0, 1e-5)
                self.close(na.rx_N, nb.rx_N, abs(na.rx_N) + 1e-12, 1e-5)
            for ea, eb in zip(a.elements, b.elements):
                self.close(ea.mean_g, eb.mean_g, 1.0, 1e-5)
            self.close(a.total_energy_J, b.total_energy_J,
                       abs(a.total_energy_J) + 1e-30, 1e-5)

    def make_homogeneous(self, exx, eyy, gamma, fractions=(0.5, 1.0),
                         boundary_only=True):
        mesh = catory.rectangle(1.0, 0.2, 2, 2)
        model = catory.PlaneModel(
            mesh, E, NU, THICKNESS, at2=AT2, fractions=fractions,
            at2_spectral=True)
        fix_affine(model, mesh, exx, eyy, gamma,
                   boundary_only=boundary_only)
        return model, mesh

    def check_homogeneous(self, result, mesh, exx, eyy, gamma, fractions):
        oracle = homogeneous_spectral_oracle(
            fractions, exx, eyy, gamma, area=0.2)
        self.assertEqual(len(result.fraction_history), len(fractions))
        displacements = affine_displacements(mesh.points, exx, eyy, gamma)
        boundary = set()
        for group in ("xmin", "xmax", "ymin", "ymax"):
            boundary.update(mesh.nodes(group))
        interior = [node for node in range(len(mesh.points))
                    if node not in boundary]
        for step, (record, ref) in enumerate(
                zip(result.fraction_history, oracle), 1):
            self.assertEqual(record.fraction, ref["fraction"])
            self.assertEqual(record.step, step)
            self.close(record.elastic_energy_J, ref["elastic_J"],
                       ref["total_J"] + 1e-30, 1e-6)
            self.close(record.fracture_energy_J, ref["fracture_J"],
                       ref["total_J"] + 1e-30, 1e-6)
            for node in record.nodes:
                self.close(node.damage, ref["damage"], 1.0, 1e-6)
            for element in record.elements:
                self.close(element.mean_g, ref["mean_g"], 1.0, 1e-6)
            for node in interior:
                want_ux = displacements[node][0] * ref["fraction"]
                want_uy = displacements[node][1] * ref["fraction"]
                self.close(record.nodes[node].ux_m, want_ux,
                           abs(want_ux) + 1e-12, 1e-6)
                self.close(record.nodes[node].uy_m, want_uy,
                           abs(want_uy) + 1e-12, 1e-6)
        final_ref = oracle[-1]
        for (sxx, syy, sxy), vm in zip(result.stress, result.von_mises):
            for got, want in zip((sxx, syy, sxy), final_ref["stress"]):
                self.close(got, want, abs(want) + 1e-12, 1e-6)
            want_vm = math.sqrt(
                final_ref["stress"][0] ** 2
                - final_ref["stress"][0] * final_ref["stress"][1]
                + final_ref["stress"][1] ** 2
                + 3.0 * final_ref["stress"][2] ** 2)
            self.close(vm, want_vm, want_vm + 1e-12, 1e-6)

    def test_pure_compression_keeps_negative_part_undegraded(self):
        exx = eyy = -PEAK
        for direct in (False, True):
            with self.subTest(direct=direct):
                model, mesh = self.make_homogeneous(
                    exx, eyy, 0.0, fractions=(0.5, 1.0))
                result = model.solve(direct=direct)
                self.assertEqual(
                    result.method, "ldlt" if direct else "cg")
                self.check_homogeneous(
                    result, mesh, exx, eyy, 0.0, (0.5, 1.0))
                for record in result.fraction_history:
                    self.assertLessEqual(record.fracture_energy_J, 1e-18)
                    for node in record.nodes:
                        self.assertLessEqual(node.damage, 1e-12)
                    for element in record.elements:
                        self.close(element.mean_g, 1.0, 1.0, 1e-12)
                for value in result.stress:
                    self.assertLess(value[0], 0.0)
                    self.assertLess(value[1], 0.0)

    def test_shear_pcg_direct_match_spectral_oracle(self):
        gamma = 6e-4
        runs = {}
        for direct in (False, True):
            with self.subTest(direct=direct):
                model, mesh = self.make_homogeneous(
                    0.0, 0.0, gamma, fractions=(0.5, 1.0))
                result = model.solve(direct=direct)
                self.assertEqual(
                    result.method, "ldlt" if direct else "cg")
                self.check_homogeneous(
                    result, mesh, 0.0, 0.0, gamma, (0.5, 1.0))
                final = result.fraction_history[-1]
                oracle = homogeneous_spectral_oracle(
                    (0.5, 1.0), 0.0, 0.0, gamma, area=0.2)[-1]
                self.assertGreater(oracle["damage"], 0.0)
                self.assertLess(oracle["mean_g"], 1.0)
                # Positive and negative shear parts are both present; only
                # the positive part is degraded, leaving residual normal
                # stress and a partially degraded shear stress.
                self.assertNotEqual(oracle["stress"][0], 0.0)
                boundary = set()
                for group in ("xmin", "xmax", "ymin", "ymax"):
                    boundary.update(mesh.nodes(group))
                center = next(node for node in range(len(mesh.points))
                              if node not in boundary)
                self.close(final.nodes[center].damage,
                           oracle["damage"], 1.0, 1e-6)
                runs[direct] = result
        for a, b in zip(runs[False].fraction_history,
                        runs[True].fraction_history):
            for na, nb in zip(a.nodes, b.nodes):
                self.close(na.damage, nb.damage, 1.0, 1e-5)
                self.close(na.rx_N, nb.rx_N, abs(na.rx_N) + 1e-12, 1e-5)
            self.close(a.total_energy_J, b.total_energy_J,
                       abs(a.total_energy_J) + 1e-30, 1e-5)

    def test_history_records_are_immutable_and_vtu_exports_spectral_fields(self):
        from dataclasses import FrozenInstanceError
        model, _mesh = self.make_homogeneous(
            0.0, 0.0, 6e-4, fractions=(0.5, 1.0))
        result = model.solve()
        record = result.fraction_history[0]
        self.assertIsInstance(result.fraction_history, tuple)
        with self.assertRaises(FrozenInstanceError):
            record.fraction = 0.1
        with self.assertRaises(FrozenInstanceError):
            record.nodes[0].damage = 0.5
        with self.assertRaises(FrozenInstanceError):
            record.elements[0].mean_g = 0.5
        with tempfile.TemporaryDirectory() as folder_name:
            path = Path(folder_name) / "spectral.vtu"
            result.write_vtu(path)
            piece = ET.parse(path).getroot().find("UnstructuredGrid/Piece")
            arrays = {}
            for kind in ("PointData", "CellData"):
                parent = piece.find(kind)
                if parent is None:
                    continue
                for array in parent.findall("DataArray"):
                    arrays[array.get("Name")] = (
                        kind, int(array.get("NumberOfComponents", 1)),
                        [float(value) for value in array.text.split()])
        self.assertEqual(arrays["damage"][0], "PointData")
        self.assertEqual(arrays["damage"][2], result.damage)
        self.assertEqual(arrays["mean_g"][0], "CellData")
        self.assertEqual(arrays["mean_g"][2], result.mean_g)
        self.assertEqual(arrays["stress_Pa"][0], "CellData")
        self.assertEqual(arrays["stress_Pa"][1], 6)


if __name__ == "__main__":
    unittest.main()
