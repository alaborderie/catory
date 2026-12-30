"""Analytical simplex fixtures. No executable or solver output files required."""

import math
import sys
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import catory
from catory import _linear_balance as balance, results

if __package__:
    from .test_plane_strain import bilayer, bilayer_reference
else:
    from test_plane_strain import bilayer, bilayer_reference


def simplex(d, size=1, young=12000, nu=0, thickness=1, inverted=False, **options):
    points = [(0,) * d] + [tuple(size if i == j else 0 for j in range(d)) for i in range(d)]
    cell = list(range(d+1))
    if inverted:
        cell[1], cell[2] = cell[2], cell[1]
    mesh = catory.Mesh(points, [cell], {"side": [tuple(range(d))]})
    if d == 2:
        return catory.PlaneModel(mesh, young, nu, thickness, **options)
    return catory.SolidModel(mesh, young, nu, **options)


def fields(model):
    mesh = model.mesh
    d = mesh.dim
    names = ["sum_f" + a + "_N" for a in "xyz"[:d]]
    names += ["sum_m" + a + "_Nm" for a in ("z" if d == 2 else "xyz")]
    return results.MechanicalResult(
        mesh, [[0.] * d for _ in mesh.points], [[0.] * d for _ in mesh.points],
        [[0.] * (3 if d == 2 else 6) for _ in mesh.cells], [0.] * len(mesh.cells),
        1, 0., dict.fromkeys(names, 0.), "cg", 0)


def output(model, r):
    mesh = model.mesh
    count = len(mesh.points) * mesh.dim
    lines = [f"# catory {model._solver}: nodes {len(mesh.points)} elements {len(mesh.cells)} dofs {count}",
             f"# dofs total {count} free {count-len(model._fixed)}",
             f"# solver cg jacobi iterations 1 relative_residual {r.residual}",
             "# equilibrium " + " ".join(f"{k} {v}" for k, v in r.equilibrium.items())]
    strain = getattr(model, "plane_strain", False)
    if strain:
        lines.extend(("# hypothesis plane_strain", f"# energy elastic_J {r.elastic_energy}",
                      "# node id x_m y_m ux_m uy_m rx_N ry_N"))
    for i, p in enumerate(mesh.points):
        lines.append(" ".join(map(str, ("node", i+1, *p, *r.displacement[i], *r.reaction[i]))))
    if strain:
        lines.append("# element id sxx_Pa syy_Pa szz_Pa sxy_Pa von_mises_Pa")
    for i, s in enumerate(r.stress):
        if strain:
            s = (*s[:2], r.stress_zz[i], s[2])
        lines.append(" ".join(map(str, ("element", i+1, *s, r.von_mises[i]))))
    return "\n".join(lines) + "\n"


def prescribe(model, r, fraction=1, free=()):
    for i, row in enumerate(r.displacement):
        values = {key: v / fraction for j, (key, v) in enumerate(zip(("ux", "uy", "uz"), row))
                  if (i, j) not in free}
        if values:
            model.fix(i, **values)


def axial(d, fraction=1, **options):
    model = simplex(d, **options)
    r = fields(model)
    r.displacement[1][0] = .001
    r.stress[0][0] = r.von_mises[0] = 12
    force = 6 if d == 2 else 2
    r.reaction[0][0] = -force
    prescribe(model, r, free={(1, 0)})
    model.force(1, fx=force / fraction)
    return model, r


def history(d, residual=0, x=0, y=0):
    line = f"# fraction 0.5: newton iterations 0 accepted_residual_norm {residual}"
    return line + (f" sum_rx_N {x} sum_fy_N {y}" if d == 2 else "") + "\n"


def heat(model, unit="K", alpha=1e-4):
    temperatures = [303.15 if unit == "K" else 30.] * len(model.mesh.points)
    field = results.ThermalResult(model.mesh, temperatures, [], [], unit, 0, 0., {}, "cg", 0)
    model.thermal_expansion(field, alpha=alpha, reference=20, unit="degC")


def isotropic(r, stress):
    d = r.mesh.dim
    for j in range(d):
        r.stress[0][j] = stress
        r.reaction[j+1][j] = stress / math.factorial(d)
        r.reaction[0][j] = -r.reaction[j+1][j]
    r.von_mises[0] = abs(stress) if d == 2 else 0.


class LinearBalance(unittest.TestCase):
    def test_witness_and_model_free_parser(self):
        for d in (2, 3):
            for case in ("control", "fixed", "free", "pair", "reaction", "sign", "vm", "balance"):
                with self.subTest(d=d, case=case):
                    model, r = axial(d)
                    if case == "fixed":
                        r.displacement[0][0] = .003
                        for row in r.displacement[2:]:
                            row[0] = .003
                    elif case == "free":
                        r.displacement[1][0] = .1
                    elif case == "pair":
                        r.reaction[0][1], r.reaction[2][1] = 100, -100
                    elif case == "reaction":
                        r.reaction[0][0] -= 10
                        r.reaction[1][0] = 10
                    elif case == "sign":
                        r.stress[0][0] = -12
                    elif case == "vm":
                        r.von_mises[0] = 24
                    elif case == "balance":
                        r.equilibrium["sum_fx_N"] = 10
                    text = output(model, r)
                    results.read_mechanical(model._solver, model.mesh, text, "cg")
                    if case == "control":
                        model._read(text, "cg")
                    else:
                        with self.assertRaises(catory.OutputError):
                            model._read(text, "cg")

    def test_free_residual(self):
        for d in (2, 3):
            for error in (1e-10, 1e-9, 1e-5):
                model, r = axial(d)
                factor = 1 + error
                r.displacement[1][0] *= factor
                r.stress[0][0] *= factor
                r.von_mises[0] *= factor
                r.reaction[1][0] = -r.reaction[0][0] * error
                r.reaction[0][0] *= factor
                r.residual = min(error, 1e-9)
                if error < 1e-8:
                    model._read(output(model, r), "cg")
                else:
                    with self.assertRaisesRegex(catory.OutputError, "free DOFs"):
                        model._read(output(model, r), "cg")

    def test_moved_support_residual(self):
        # Mirrored triangles keep the support reactions in balance.
        mesh = catory.Mesh([(0, 0), (0, 1), (1, 0), (-1, 0)], [[0, 2, 1], [0, 1, 3]], {})
        model = catory.PlaneModel(mesh, 12000, 0, 1)
        r = fields(model)
        r.displacement[0][0] = r.displacement[1][0] = 1
        prescribe(model, r, free={(2, 0), (3, 0)})
        r.residual = 5.8e-11
        for error in (r.residual, 1e-7):
            for k, sign in enumerate((1, -1)):
                r.displacement[k+2][0] = 1 + sign * error
                r.stress[k][0] = r.von_mises[k] = 12000 * error
                r.reaction[k+2][0] = sign * 6000 * error
            if error == r.residual:
                model._read(output(model, r), "cg")
            else:
                with self.assertRaisesRegex(catory.OutputError, "free DOFs"):
                    model._read(output(model, r), "cg")

    def test_stress_free_translation_residual(self):
        model = simplex(2)
        r = fields(model)
        for row in r.displacement:
            row[0] = .1
        prescribe(model, r, free={(1, 1), (2, 1)})
        r.residual = 1.
        model._read(output(model, r), "cg")

        model, r = axial(2)
        r.residual = 1.
        with self.assertRaisesRegex(catory.OutputError, "rounding floor"):
            model._read(output(model, r), "cg")

    def test_decoupled_large_residual(self):
        points = [(0, 0), (.3, 0), (0, .7), (.3, .7)]
        mesh = catory.Mesh(points, [(0, 1, 2), (1, 3, 2)])
        model = catory.PlaneModel(mesh, 2.1e11, 0, 1)
        r = fields(model)
        # Rigid rotation plus translation gives uy = .01 * x.
        r.displacement = [[.1, 0], [.1, .003], [.093, 0], [.093, .003]]
        prescribe(model, r, free={(2, 0), (2, 1)})
        self.assertEqual(list(balance._coupled_components(model)), [[4], [5]])
        r.residual = 1.
        model._read(output(model, r), "cg")
        r.displacement[2][1] = .003
        with self.assertRaisesRegex(catory.OutputError, "stress mismatch"):
            model._read(output(model, r), "cg")

        # Flip the diagonal so both gradient components at node 2 are nonzero.
        mesh = catory.Mesh(points, [(0, 1, 3), (0, 3, 2)])
        model = catory.PlaneModel(mesh, 2.1e11, .3, 1)
        r.mesh = mesh
        r.displacement[2][1] = 0
        prescribe(model, r, free={(2, 0), (2, 1)})
        self.assertEqual(list(balance._coupled_components(model)), [[4, 5]])
        with self.assertRaisesRegex(catory.OutputError, "rounding floor"):
            model._read(output(model, r), "cg")

        w, h = 1.7, .13
        mesh = catory.Mesh([(0, 0), (w, 0), (2*w, 0), (0, h), (w, h), (2*w, h)],
                           [(0, 1, 3), (1, 4, 3), (1, 2, 4), (2, 5, 4)])
        model = catory.PlaneModel(mesh, 12000, .25, 1)
        r = fields(model)
        for row in r.displacement:
            row[0] = .001
        # Only node 3 moves vertically. Its diagonal neighbor 1 is uncoupled.
        v = 1e-8
        r.displacement[3][1] = v
        prescribe(model, r, free={(1, 1), (2, 1), (3, 1)})
        sx, sy, shear = 3200*v/h, 12800*v/h, -4800*v/w
        r.stress[:2] = [[sx, sy, 0], [0, 0, shear]]
        r.von_mises[:2] = [math.sqrt(sx*sx + sy*sy - sx*sy), -math.sqrt(3)*shear]
        model.force(3, fy=(w*sy - h*shear)/2)
        r.reaction[0] = [-h*sx/2, -w*sy/2]
        r.reaction[1][0] = (h*sx - w*shear)/2
        r.reaction[4] = [w*shear/2, h*shear/2]
        self.assertEqual(list(balance._coupled_components(model)), [[3, 5], [7]])
        r.residual = 2.
        model._read(output(model, r), "cg")

    def test_large_residual_requires_roundoff(self):
        for d in (2, 3):
            model, r = axial(d)
            r.residual = 2e-8
            with self.assertRaisesRegex(catory.OutputError, "residual"):
                model._read(output(model, r), "cg")

            # Within the ordinary relative allowance, but above roundoff.
            extra = -r.reaction[0][0] * 5e-9
            model.force(1, fx=extra)
            r.reaction[1][0] = -extra
            with self.assertRaisesRegex(catory.OutputError, "rounding floor"):
                model._read(output(model, r), "cg")

            model = simplex(d)
            r = fields(model)
            prescribe(model, r)
            r.residual = 2e-8
            with self.assertRaisesRegex(catory.OutputError, "residual"):
                model._read(output(model, r), "cg")

            # Translation gives the same large |K||u| / ||f|| as slender bending.
            # The imbalance is 1.8e-7 of the load but only 9e-15 of |K||u|.
            model = simplex(d)
            r = fields(model)
            for row in r.displacement:
                row[0] = 1e4
            r.residual = 1.8e-7
            r.displacement[1][0] += .001 * (1 + r.residual)
            r.stress[0][0] = r.von_mises[0] = 12 * (1 + r.residual)
            force = 12 / math.factorial(d)
            model.force(1, fx=force)
            model.force(0, fx=-force)
            r.reaction[0][0] = -force * r.residual
            r.reaction[1][0] = force * r.residual
            prescribe(model, r, free={(i, 0) for i in range(d+1)})
            model._read(output(model, r), "cg")

    def test_fraction_history_and_forces(self):
        for d in (2, 3):
            model, r = axial(d, .5, fractions=[.5])
            text = output(model, r)
            model._read(text, "cg", history(d))
            with self.assertRaisesRegex(catory.OutputError, "residual"):
                model._read(text, "cg", history(d, 1e-10))
            model.force(1, fx=1)
            with self.assertRaisesRegex(catory.OutputError, "reaction"):
                model._read(text, "cg", history(d))

    def test_prescribed_fraction_and_driven_sums(self):
        model = simplex(2, fractions=[.5])
        r = fields(model)
        r.displacement[1][0] = r.displacement[2][1] = .001
        isotropic(r, 12)
        prescribe(model, r, .5)
        text = output(model, r)
        model._read(text, "cg", history(2, x=6, y=6))
        for x, y in ((0, 6), (6, 0)):
            with self.assertRaisesRegex(catory.OutputError, "sum_"):
                model._read(text, "cg", history(2, x=x, y=y))
        r.displacement[1][0] *= 2
        with self.assertRaisesRegex(catory.OutputError, "prescribed"):
            model._read(output(model, r), "cg", history(2, x=6, y=6))

    def test_prescribed_fraction_underflow(self):
        for d in (2, 3):
            model = simplex(d, fractions=[.5])
            model.fix(0, ux=math.ulp(0.0))
            model._read(output(model, fields(model)), "cg", history(d))

            model = simplex(d, fractions=[.5])
            r = fields(model)
            for i, row in enumerate(r.displacement):
                model.fix(i, ux=3 * math.ulp(0.0))
                row[0] = 2 * math.ulp(0.0)
            model._read(output(model, r), "cg", history(d))

    def test_zero_fraction(self):
        for d in (2, 3):
            model = simplex(d, fractions=[0])
            model.fix(0, ux=.001)
            model.force(1, fx=6)
            r = fields(model)
            summary = history(d).replace("fraction 0.5", "fraction 0")
            model._read(output(model, r), "cg", summary)
            r.displacement[0][0] = 1e-300
            with self.assertRaisesRegex(catory.OutputError, "prescribed"):
                model._read(output(model, r), "cg", summary)

    def test_load_cancellation(self):
        model = simplex(2)
        r = fields(model)
        prescribe(model, r)
        for value in (1e300, 1e-200, -1e300):
            model.force(0, fx=value)
        r.reaction[0][0] = -1e-200
        model._read(output(model, r), "cg")
        r.reaction[0][0] = 0
        with self.assertRaisesRegex(catory.OutputError, "reaction"):
            model._read(output(model, r), "cg")

    def test_mixed_material_square(self):
        mesh = catory.Mesh([(0, 0), (1, 0), (0, 1), (1, 1)], [(0, 1, 2), (3, 1, 2)])
        model = catory.PlaneModel(mesh, 12000, 0, 1)
        model.assign_material(mesh.cell_group([1]), catory.Material(young=24000, poisson=0))
        r = fields(model)
        r.displacement[1][0] = r.displacement[3][0] = .001
        prescribe(model, r)
        r.stress = [(12, 0, 0), (24, 0, 0)]
        r.von_mises = [12, 24]
        r.reaction = [(-6, 0), (6, 0), (-12, 0), (12, 0)]
        model._read(output(model, r), "cg")
        r.stress.reverse()
        r.von_mises.reverse()
        with self.assertRaisesRegex(catory.OutputError, "stress"):
            model._read(output(model, r), "cg")

    def test_material(self):
        model = simplex(2)
        model.assign_material(model.mesh.cell_group([0]), catory.Material(young=24000, poisson=.25))
        r = fields(model)
        r.displacement[1][0] = r.displacement[2][1] = .001
        prescribe(model, r)
        isotropic(r, 32)
        model._read(output(model, r), "cg")
        for wrong in (12, 24, 32.00032):
            isotropic(r, wrong)
            with self.assertRaisesRegex(catory.OutputError, "stress"):
                model._read(output(model, r), "cg")

    def test_thermal_cancellation(self):
        model = simplex(2)
        field = results.ThermalResult(model.mesh, [0.1, 39.9, 20], [], [], "degC",
                                      0, 0., {}, "cg", 0)
        model.thermal_expansion(field, alpha=1e-4, reference=20, unit="degC")
        r = fields(model)
        prescribe(model, r)
        model._read(output(model, r), "cg")

    def test_thermal(self):
        for d in (2, 3):
            for unit in ("degC", "K"):
                model = simplex(d, nu=.25, fractions=[.5])
                if d == 2:
                    model.assign_material(model.mesh.cell_group([0]),
                                          catory.Material(young=12000, poisson=.25, alpha=2e-4))
                heat(model, unit)
                if d == 3:
                    model.expansion_element(0, 2e-4)
                r = fields(model)
                prescribe(model, r)
                expected = -32 if d == 2 else -48
                isotropic(r, expected)
                model._read(output(model, r), "cg", history(d))
                for wrong in (0, expected / 2, -expected):
                    isotropic(r, wrong)
                    with self.assertRaisesRegex(catory.OutputError, "stress"):
                        model._read(output(model, r), "cg", history(d))
                model = simplex(d, nu=.25)
                heat(model, unit)
                r = fields(model)
                for i in range(d):
                    r.displacement[i+1][i] = .001
                prescribe(model, r, free={(i+1, i) for i in range(d)})
                model._read(output(model, r), "cg")

    def test_traction(self):
        for d in (2, 3):
            model = simplex(d, thickness=2)
            r = fields(model)
            prescribe(model, r)
            model.traction("side", tx=12)
            for i in range(d):
                r.reaction[i][0] = -12 if d == 2 else -2
            model._read(output(model, r), "cg")
            r.reaction[0][0] /= 2
            with self.assertRaisesRegex(catory.OutputError, "reaction"):
                model._read(output(model, r), "cg")

    def test_shear_and_moment(self):
        for d in (2, 3):
            model = simplex(d)
            r = fields(model)
            r.displacement[2][0] = .002
            r.stress[0][d] = 12
            r.von_mises[0] = math.sqrt(3) * 12
            force = 12 / math.factorial(d)
            r.reaction[1][1] = r.reaction[2][0] = force
            r.reaction[0][0] = r.reaction[0][1] = -force
            prescribe(model, r)
            model._read(output(model, r), "cg")
            r.equilibrium["sum_mz_Nm"] = 1
            with self.assertRaisesRegex(catory.OutputError, "sum_mz"):
                model._read(output(model, r), "cg")
            r.stress[0][d], r.stress[0][-2] = 0, 12
            with self.assertRaisesRegex(catory.OutputError, "stress"):
                model._read(output(model, r), "cg")

    def test_scale_and_orientation(self):
        for d in (2, 3):
            # size, E, thickness, displacement, stress, nodal force before 1/d!
            cases = [(1e200, 1e200, 1, 1e-200, 1e-200, 1 if d == 2 else 1e200),
                     (1e-100, 1, 1, 1e-100, 1, 1e-100 if d == 2 else 1e-200),
                     (1, 1e-200, 1, 1, 1e-200, 1e-200)]
            if d == 2:
                cases.append((1, 1e300, 1e-300, 1, 1e300, 1))
            for a, young, thickness, u, stress, force in cases:
                with self.subTest(d=d, a=a, young=young):
                    model = simplex(d, a, young, thickness=thickness, inverted=True)
                    r = fields(model)
                    r.displacement[1][0] = u
                    prescribe(model, r)
                    r.stress[0][0] = r.von_mises[0] = stress
                    r.reaction[1][0] = force / math.factorial(d)
                    r.reaction[0][0] = -r.reaction[1][0]
                    model._read(output(model, r), "cg")
                    r.reaction[1][0] *= 1.00001
                    with self.assertRaisesRegex(catory.OutputError, "reaction"):
                        model._read(output(model, r), "cg")

    def test_wide_moment_and_temperature(self):
        model = simplex(3, size=1e200, young=1e200)
        r = fields(model)
        r.displacement[2][0] = 2e-200
        r.stress[0][3] = 1e-200
        r.von_mises[0] = math.sqrt(3) * 1e-200
        r.reaction[1][1] = r.reaction[2][0] = 1e200 / 6
        r.reaction[0][0] = r.reaction[0][1] = -1e200 / 6
        prescribe(model, r)
        model._read(output(model, r), "cg")
        model = simplex(2, young=1)
        field = results.ThermalResult(model.mesh, [1e308]*3, [], [], "K", 0, 0., {}, "cg", 0)
        model.thermal_expansion(field, alpha=1e-308, reference=-1e308)
        r = fields(model)
        prescribe(model, r)
        isotropic(r, -2)
        model._read(output(model, r), "cg")

    def test_poisson_and_translation(self):
        for d in (2, 3):
            for nu in (.4999, -.5):
                model = simplex(d, nu=nu)
                r = fields(model)
                for i in range(d):
                    r.displacement[i+1][i] = .001
                prescribe(model, r)
                isotropic(r, 12 / (1 - (d-1)*nu))
                model._read(output(model, r), "cg")
            model = simplex(d)
            r = fields(model)
            for row in r.displacement:
                row[0] = 1e8
            r.displacement[1][0] += .001
            r.stress[0][0] = r.von_mises[0] = 12
            r.reaction[1][0] = 12 / math.factorial(d)
            r.reaction[0][0] = -r.reaction[1][0]
            prescribe(model, r)
            model._read(output(model, r), "cg")

    def test_component_norms(self):
        for shared in ("free", "fixed", "none"):
            points = [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1)]
            if shared == "none":
                points.append((0, 0))
            mesh = catory.Mesh(points, [(0, 1, 2), (5 if shared == "none" else 0, 3, 4)])
            model = catory.PlaneModel(mesh, 12000, 0, 1)
            r = fields(model)
            r.displacement[1][0] = .001
            r.stress[0][0] = r.von_mises[0] = 12
            r.reaction[0][0] = -6
            r.residual = 1e-9
            model.force(1, fx=6)
            model.force(3, fx=6e-9)
            r.reaction[3][0] = -6e-9
            free = {(1, 0), (3, 0)}
            if shared == "free":
                free.add((0, 1))
            prescribe(model, r, free=free)
            if shared == "free":
                model._read(output(model, r), "cg")
            else:
                with self.assertRaisesRegex(catory.OutputError, "free DOFs"):
                    model._read(output(model, r), "cg")

    def test_open_resultant_with_truthful_header(self):
        for d in (2, 3):
            model, r = axial(d)
            del model._fixed[0, 1]
            model.force(0, fy=1e-9)
            r.reaction[0][1] = -1e-9
            r.equilibrium["sum_fy_N"] = 1e-9
            with self.assertRaisesRegex(catory.OutputError, "does not close"):
                model._read(output(model, r), "cg")

    def test_degenerate(self):
        for d in (2, 3):
            model = simplex(d)
            r = fields(model)
            model.mesh.points[1] = model.mesh.points[0]
            with self.assertRaisesRegex(catory.OutputError, "degenerate"):
                model._read(output(model, r), "cg")

    def test_invalid_material_and_thickness(self):
        for d, kwargs in ((2, dict(young=0)), (2, dict(nu=1)), (2, dict(nu=-1)),
                          (2, dict(nu=0.5)), (2, dict(thickness=0)), (3, dict(young=-1)),
                          (3, dict(nu=0.5)), (3, dict(nu=-1))):
            model = simplex(d, **kwargs)
            r = fields(model)
            with self.assertRaisesRegex(catory.OutputError, "invalid"):
                model._read(output(model, r), "cg")

    def test_plane_strain_and_nonlinear_dispatch(self):
        model, r = axial(2)
        model.plane_strain = True
        for zz, energy in (([], .003), ([0, 0], .003), ([0], None)):
            r.stress_zz, r.elastic_energy = zz, energy
            with self.assertRaises(catory.OutputError):
                balance.verify_plane_linear(model, r)
        for d in (2, 3):
            model = simplex(d, hyperelastic=True)
            parser = "parse_fraction_history" if d == 2 else "parse_solid_fraction_history"
            verify = "verify_plane_linear" if d == 2 else "verify_solid_linear"
            with patch.object(balance, verify) as check, patch.object(results, parser, return_value=(None,)), \
                    patch.object(results, "read_mechanical", return_value=r):
                if d == 3:
                    with patch.object(model, "_check_hyperelastic_balance"):
                        model._read("", "cg")
                else:
                    model._read("", "cg")
                check.assert_not_called()


class PlaneStrainBalance(unittest.TestCase):
    def test_wrong_zz_with_matching_vm_and_energy(self):
        model = simplex(2, young=10000, nu=.25, plane_strain=True)
        r = fields(model)
        r.displacement[1][0] = .001
        prescribe(model, r)
        r.reaction = [[-6, -2], [6, 0], [0, 2]]
        r.stress[0] = [12, 4, 0]
        r.stress_zz, r.von_mises = [12], [8]
        x, y, z = 12, 4, 12
        r.elastic_energy = .5 * (x*x + y*y + z*z - 2*model.poisson*(x*y + y*z + z*x)) / (2*model.young)
        with self.assertRaisesRegex(catory.OutputError, "linear stress mismatch"):
            model._read(output(model, r), "cg")

    def test_cold_and_clamped_hot(self):
        for hot in (False, True):
            model = simplex(2, young=10000, nu=.25, plane_strain=True)
            if hot:
                heat(model)
            u = 0 if hot else .001
            sx, sy, sz, vm, energy = (-20, -20, -20, 0, .015) if hot else (12, 4, 4, 8, .003)
            model.clamp([0, 2])
            model.fix(1, ux=u, uy=0)

            def report(x=sx, y=sy, z=sz, equivalent=vm, work=energy, shift=0, motion=u):
                r = fields(model)
                r.displacement[1][0] = motion
                r.stress[0] = [x, y, 0]
                r.stress_zz, r.von_mises, r.elastic_energy = [z], [equivalent], work
                r.reaction = [[-x/2-shift, -y/2], [x/2+shift, 0], [0, y/2]]
                return output(model, r)

            model._read(report(), "cg")
            cases = dict(zz=report(z=sz+1), von_mises=report(equivalent=vm+1),
                         elastic_energy=report(work=2*energy), balanced_reactions=report(shift=1),
                         fixed_displacement=report(motion=u+.001),
                         hydrostatic_shift=report(x=sx+2, y=sy+2, z=sz+2))
            if not hot:
                cases["same_vm_wrong_zz"] = report(z=12)
            for name, text in cases.items():
                with self.subTest(hot=hot, name=name):
                    results.read_mechanical("plane", model.mesh, text, "cg", plane_strain=True)
                    with self.assertRaises(catory.OutputError):
                        model._read(text, "cg")

    def test_bilayer(self):
        for reverse in (False, True):
            for heated in (False, True):
                with self.subTest(reverse=reverse, heated=heated):
                    mesh = bilayer(reverse)
                    model = catory.PlaneModel(mesh, 200e9, .25, .1, plane_strain=True)
                    model.assign_material(mesh.cell_group([2, 3]),
                                          catory.Material(young=90e9, poisson=-.2, alpha=7e-6))
                    if heated:
                        field = results.ThermalResult(mesh, [330.] * 6, [], [], "K", 0, 0., {}, "cg", 0)
                        model.thermal_expansion(field, alpha=12e-6, reference=300)
                    u, reaction, stresses, energy = bilayer_reference(heated)
                    for node, (ux, _) in enumerate(u):
                        model.fix(node, ux=float(ux))
                    model.fix("base", uy=0)
                    model.traction("left", ty=-3e6)
                    model.traction("right", ty=3e6)
                    model.traction("top", tx=3e6, ty=12e6)
                    r = fields(model)
                    r.displacement = [tuple(map(float, row)) for row in u]
                    r.reaction = [tuple(map(float, row)) for row in reaction]
                    r.stress = [tuple(map(float, row[:3])) for row in stresses]
                    r.stress_zz = [float(row[3]) for row in stresses]
                    r.von_mises = [row[4] for row in stresses]
                    r.elastic_energy = float(energy)
                    model._read(output(model, r), "cg")

    def test_nearly_compensated_expansion(self):
        model = simplex(2, young=10000, nu=.25, plane_strain=True)
        heat(model)
        r = fields(model)
        # In-plane expansion cancels thermal pressure to printing precision.
        r.displacement[1][0] = r.displacement[2][1] = .00125 + 1e-14
        prescribe(model, r)
        r.stress_zz, r.von_mises, r.elastic_energy = [-10], [10], .0025
        model._read(output(model, r), "cg")

    def test_thermal_rounding_energy(self):
        model = simplex(2, young=10000, nu=.25, plane_strain=True)
        field = results.ThermalResult(model.mesh, [300. + 1e-13]*3, [], [], "K", 0, 0., {}, "cg", 0)
        model.thermal_expansion(field, alpha=1e-4, reference=300)
        r = fields(model)
        prescribe(model, r)
        # A rounded temperature difference can erase the entire stress.
        r.stress_zz = [0.]
        r.elastic_energy = 1.5e-30
        model._read(output(model, r), "cg")
        r.elastic_energy = 1e-15
        with self.assertRaisesRegex(catory.OutputError, "energy"):
            model._read(output(model, r), "cg")

    def test_coupled_components(self):
        # grad N1=(1,1)/2, grad N2=(-1,1)/2. K_1x,2y vanishes iff lambda=mu.
        mesh = catory.Mesh([(0, 0), (1, 1), (-1, 1)], [(0, 1, 2)])
        model = catory.PlaneModel(mesh, 10000, .25, 1, plane_strain=True)
        model.clamp(0)
        model.fix(1, uy=0)
        model.fix(2, ux=0)
        self.assertEqual(list(balance._coupled_components(model)), [[2], [5]])
        # Only the independent y equation has a zero RHS, so the large
        # residual requires the second pass through the stiffness entries.
        model.force(1, fx=4)
        r = fields(model)
        r.residual = .1
        r.displacement[1][0] = .001
        r.reaction = [[-2, -2], [0, 2], [-2, 0]]
        r.stress = [[6, 2, 2]]
        r.stress_zz, r.von_mises, r.elastic_energy = [2], [math.sqrt(28)], .002
        model._read(output(model, r), "cg")
        model.plane_strain = False
        self.assertEqual(list(balance._coupled_components(model)), [[2, 5]])


class LinearFractionBalance(unittest.TestCase):
    def test_all_steps_and_axes(self):
        fractions = (.25, .5, 1.)
        for driven in (False, True):
            if driven:
                model = simplex(2, fractions=fractions)
                r = fields(model)
                r.displacement[1][0] = .001
                r.stress[0][0] = r.von_mises[0] = 12
                r.reaction[0][0], r.reaction[1][0] = -6, 6
                prescribe(model, r, free={(2, 1)})
            else:
                model, r = axial(2, fractions=fractions)
            text = output(model, r)

            def records(bad=None):
                rows = []
                for i, f in enumerate(fractions):
                    x = 6*f if driven else 0
                    y = 0
                    if bad == (i, 0):
                        x += 1234 if driven else 1e-320
                    if bad == (i, 1):
                        y = -1234
                    rows.append(f"# fraction {f}: newton iterations 0 accepted_residual_norm 0 "
                                f"sum_rx_N {x} sum_fy_N {y}\n")
                return "".join(rows)

            self.assertEqual(len(model._read(text, "cg", records()).fraction_history), 3)
            for step in range(3):
                for axis in range(2):
                    with self.subTest(driven=driven, step=step, axis=axis), self.assertRaises(catory.OutputError):
                        model._read(text, "cg", records((step, axis)))

    def check_drive(self, model, reaction, axis=0, fraction=.5):
        record = SimpleNamespace(fraction=fraction, accepted_residual_norm=.1,
                                 sum_rx_N=reaction if axis == 0 else 0,
                                 sum_fy_N=reaction if axis == 1 else 0)
        balance._check_drive_envelope(model, fields(model), [record, None], [], [], 0.)

    def test_drive_lever_amplification(self):
        # Rigid rotation about vertex 0. The horizontal drive at vertex 1
        # is only 1/4096 of its vertical displacement.
        h = 1 / 4096
        mesh = catory.Mesh([(0, 0), (1, h), (1, 1)], [(0, 1, 2)])
        model = catory.PlaneModel(mesh, 12000, 0, 1, fractions=[.5, 1.])
        model.clamp(0)
        model.fix(1, ux=h)
        r = fields(model)
        r.displacement = [[0, 0], [h, -1], [1, -1]]
        text = output(model, r)
        final = history(2).replace("fraction 0.5", "fraction 1.0")
        # grad N1 = (1, -1)/(1-h), area = (1-h)/2.
        bound = 9000 / (1-h) * h * .5
        model._read(text, "cg", history(2, x=-5e-6*bound) + final)
        model._read(text, "cg", history(2, 1e-8, x=-8e-5*bound) + final)
        with self.assertRaisesRegex(catory.OutputError, "energy envelope"):
            model._read(text, "cg", history(2, 0., x=-8e-5*bound) + final)
        for residual in (0., 1e-8, 1.):
            for factor in (10, -.1):
                with self.subTest(residual=residual, factor=factor), self.assertRaisesRegex(
                        catory.OutputError, "energy envelope"):
                    model._read(text, "cg", history(2, residual, x=factor*bound) + final)

    def test_single_moving_vertex_one(self):
        mesh = catory.Mesh([(0, 0), (2, 0), (0, 1)], [(0, 1, 2)])
        model = catory.PlaneModel(mesh, 12000, 0, 1)
        model.fix(1, ux=.002)
        # Unit area, grad N1 = (.5, 0), whereas grad N0 = (-.5, -1).
        bound = 12000 * .5**2 * .002 * .5
        self.check_drive(model, .99999 * bound)
        with self.assertRaisesRegex(catory.OutputError, "energy envelope"):
            self.check_drive(model, 1.00001 * bound)

    def test_drive_limits(self):
        for strain in (False, True):
            for nu in (-.9, -.3, 0, .25, .49):
                for axis, value in ((0, .002), (1, -.002)):
                    with self.subTest(strain=strain, nu=nu, axis=axis):
                        model = simplex(2, thickness=2, plane_strain=strain)
                        model.assign_material(model.mesh.cell_group([0]),
                                              catory.Material(young=10000, poisson=nu))
                        # Both legs move, so the trial gradient is (1,1).
                        model.fix([1, 2], **{("ux", "uy")[axis]: value})
                        mu = 5000 / (1 + nu)
                        lam = 2*mu*nu / (1 - (2 if strain else 1)*nu)
                        limit = (lam + 3*mu)*value*.5
                        self.check_drive(model, limit, axis)
                        self.check_drive(model, -limit*1e-7, axis)
                        for bad in (limit*1.001, -limit*1e-4):
                            with self.assertRaisesRegex(catory.OutputError, "energy envelope"):
                                self.check_drive(model, bad, axis)

    def test_zero_and_exclusions(self):
        model = simplex(2)
        model.fix(1, ux=.001)
        self.check_drive(model, 0, fraction=0)
        with self.assertRaises(catory.OutputError):
            self.check_drive(model, 1e-320, fraction=0)
        for case in ("thermal", "force", "variable", "mixed", "rigid"):
            with self.subTest(case=case):
                model = simplex(2)
                model.fix(1, ux=.001)
                if case == "thermal":
                    heat(model)
                elif case == "force":
                    model.force(2, fy=1)
                elif case == "variable":
                    model.fix(2, ux=.002)
                elif case == "mixed":
                    model.fix(2, uy=.001)
                else:
                    model.fix([0, 2], ux=.001)
                self.check_drive(model, -1000)


def measure_ten_thousand():
    for d in (2, 3):
        template, data = axial(d)
        points, cells = [], []
        for i in range(10000):
            start = len(points)
            cells.append(tuple(range(start, start+d+1)))
            points.extend((x+2*i, *rest) for x, *rest in template.mesh.points)
        mesh = catory.Mesh(points, cells)
        if d == 2:
            model = catory.PlaneModel(mesh, 12000, 0, 1)
            verify = balance.verify_plane_linear
        else:
            model = catory.SolidModel(mesh, 12000, 0)
            verify = balance.verify_solid_linear
        r = fields(model)
        r.displacement = data.displacement * 10000
        r.reaction = data.reaction * 10000
        r.stress = data.stress * 10000
        r.von_mises = data.von_mises * 10000
        for cell in cells:
            model.force(cell[1], fx=-data.reaction[0][0])
            for (n, axis), value in template._fixed.items():
                model._fixed[cell[n], axis] = value
        start = time.perf_counter()
        verify(model, r)
        print(f"T{d+1} verification, 10000 elements: {time.perf_counter()-start:.3f} s")


if __name__ == "__main__":
    if "--time" in sys.argv:
        measure_ten_thousand()
    else:
        unittest.main()
