"""Tests of 3D T4 linear thermoelasticity on the real `solid` binary.

Standard library only. Covers:
- Independent closed-form references:
  * Free uniform expansion (zero stress, zero reaction, exact linear u).
  * Full clamping: E=200 GPa, nu=0.3, alpha=12e-6/K, dT=50 K -> -300 MPa,
    zero shear, zero von Mises, exact reactions and balance.
  * Partial supports: uniaxial clamping (-E alpha dT) and biaxial clamping
    (-E alpha dT / (1 - nu)).
  * Non-uniform linear temperature gradient T(x) = T0 + g x on a cube with
    exact stress-free quadratic continuum solution and mesh refinement
    (n = 2, 4, 8).
  * Discrete T4 bipyramid with per-element expansion_element override and
    exact rational stresses, displacements and reactions.
- Linear superposition with mechanical loads and `fractions`.
- PCG vs LDLt (`--direct`) agreement.
- Signs, all 24 T4 node permutations with cancelling nodal temperatures,
  element ordering permutations with cancelling nodal forces, extreme scales,
  and compatibility without `expansion` (bit-for-bit regression on non-expanded
  models is verified by `ByteIdentity` in `test_solid.py`).
- Explicit refusals (exit code 2, empty stdout, diagnostic on stderr):
  unsupported combinations (friction, hyperelastic, plastic, plastic_element),
  incomplete inputs, duplicates, out-of-range ids, non-finite/subnormal values,
  and overflow (exit code 1).
"""

import itertools
import math
import os
import subprocess
import tempfile
import unittest
from fractions import Fraction as Q
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINARY = Path(os.environ.get("SOLID_BINARY", ROOT / "build" / "solid"))
REL = 1e-7


def run_solid(text, options=()):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.txt"
        path.write_text(text)
        return subprocess.run(
            [str(BINARY), *options, str(path)],
            capture_output=True, text=True, timeout=120,
        )


def parse_output(text):
    nodes = {}
    elements = {}
    equilibrium = None
    solver = None
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "#":
            if len(parts) >= 2 and parts[1] == "equilibrium":
                equilibrium = {
                    parts[i]: float(parts[i + 1])
                    for i in range(2, len(parts) - 1, 2)
                }
            elif len(parts) >= 2 and parts[1] == "solver":
                solver = line
            continue
        if parts[0] == "node":
            idx = int(parts[1]) - 1
            coords = tuple(float(v) for v in parts[2:5])
            disp = tuple(float(v) for v in parts[5:8])
            reac = tuple(float(v) for v in parts[8:11])
            nodes[idx] = (coords, disp, reac)
        elif parts[0] == "element":
            idx = int(parts[1]) - 1
            stress = tuple(float(v) for v in parts[2:8])
            vm = float(parts[8])
            elements[idx] = (stress, vm)
    return nodes, elements, equilibrium, solver


def cube_mesh(nx, ny, nz, lx=1.0, ly=1.0, lz=1.0):
    """Structured cube divided into 6 * nx * ny * nz conforming T4 elements."""
    points = []
    for k in range(nz + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                points.append((lx * i / nx, ly * j / ny, lz * k / nz))

    def nid(i, j, k):
        return (k * (ny + 1) + j) * (nx + 1) + i

    cells = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                n000 = nid(i, j, k)
                n100 = nid(i + 1, j, k)
                n010 = nid(i, j + 1, k)
                n110 = nid(i + 1, j + 1, k)
                n001 = nid(i, j, k + 1)
                n101 = nid(i + 1, j, k + 1)
                n011 = nid(i, j + 1, k + 1)
                n111 = nid(i + 1, j + 1, k + 1)
                # Kuhn triangulation along diagonal n000 -> n111
                cells.extend([
                    (n000, n100, n110, n111),
                    (n000, n110, n010, n111),
                    (n000, n010, n011, n111),
                    (n000, n011, n001, n111),
                    (n000, n001, n101, n111),
                    (n000, n101, n100, n111),
                ])
    return points, cells


def model_text(nodes, elements, fixes, forces, e=200e9, nu=0.3,
               expansion=None, expansion_elements=None, temperatures=None,
               fractions=None, extra_lines=()):
    lines = [f"material {e!r} {nu!r}"]
    if expansion is not None:
        lines.append(f"expansion {expansion[0]!r} {expansion[1]!r}")
    if expansion_elements is not None:
        for elem, alpha in expansion_elements.items():
            lines.append(f"expansion_element {elem + 1} {alpha!r}")
    if fractions is not None:
        lines.append("fractions " + " ".join(repr(v) for v in fractions))
    lines.extend(extra_lines)
    for i, (x, y, z) in enumerate(nodes, 1):
        lines.append(f"node {i} {x!r} {y!r} {z!r}")
    for i, (a, b, c, d) in enumerate(elements, 1):
        lines.append(f"element {i} {a + 1} {b + 1} {c + 1} {d + 1}")
    axes = ("x", "y", "z")
    for (node, axis), value in fixes.items():
        lines.append(f"fix {node + 1} {axes[axis]} {value!r}")
    for (node, axis), value in forces.items():
        lines.append(f"force {node + 1} {axes[axis]} {value!r}")
    if temperatures is not None:
        for i, temp in enumerate(temperatures, 1):
            lines.append(f"temperature {i} {temp!r}")
    return "\n".join(lines) + "\n"


def minimal_cube_supports(points):
    """Isostatic 6-dof supports at the far corners (0,0,0), (lx,0,0), (0,ly,0)."""
    lx = max(p[0] for p in points)
    ly = max(p[1] for p in points)
    origin = next(i for i, p in enumerate(points) if p == (0.0, 0.0, 0.0))
    on_x = next(i for i, p in enumerate(points) if p == (lx, 0.0, 0.0))
    on_y = next(i for i, p in enumerate(points) if p == (0.0, ly, 0.0))
    return {
        (origin, 0): 0.0, (origin, 1): 0.0, (origin, 2): 0.0,
        (on_x, 1): 0.0, (on_x, 2): 0.0,
        (on_y, 2): 0.0,
    }


def check_balance_zero(test_case, eq, force_scale, moment_scale, tol=1e-9):
    for key in ("sum_fx_N", "sum_fy_N", "sum_fz_N"):
        test_case.assertLessEqual(abs(eq[key]), tol * force_scale)
    for key in ("sum_mx_Nm", "sum_my_Nm", "sum_mz_Nm"):
        test_case.assertLessEqual(abs(eq[key]), tol * moment_scale)


class TestSolidThermoelasticReferences(unittest.TestCase):

    def setUp(self):
        self.assertTrue(BINARY.is_file(), f"missing built binary: {BINARY}")

    def test_full_clamping_300mpa_zero_von_mises(self):
        """E=200 GPa, nu=0.3, alpha=12e-6/K, dT=50 K -> -300 MPa, VM=0."""
        points, cells = cube_mesh(2, 2, 2, 0.5, 0.5, 0.5)
        fixes = {(i, a): 0.0 for i in range(len(points)) for a in range(3)}
        temps = [343.15] * len(points)
        text = model_text(
            points, cells, fixes, {}, e=200e9, nu=0.3,
            expansion=(12e-6, 293.15), temperatures=temps,
        )
        expected_s = -200e9 * 12e-6 * 50.0 / (1.0 - 2.0 * 0.3)
        self.assertAlmostEqual(expected_s, -300e6, places=6)

        for options in ((), ("--direct",)):
            proc = run_solid(text, options)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            nodes, elems, eq, _ = parse_output(proc.stdout)
            for idx, (_, disp, reac) in nodes.items():
                for a in range(3):
                    self.assertEqual(disp[a], 0.0)
                    self.assertTrue(math.isfinite(reac[a]))
            for stress, vm in elems.values():
                for a in range(3):
                    self.assertAlmostEqual(stress[a], expected_s, delta=abs(expected_s) * 1e-11)
                for a in range(3, 6):
                    self.assertAlmostEqual(stress[a], 0.0, delta=abs(expected_s) * 1e-12)
                self.assertAlmostEqual(vm, 0.0, delta=abs(expected_s) * 1e-12)
            # Net reaction on each face x=0.5 must equal sigma_xx * area = -300e6 * 0.25 = -75 MN
            rx_pos = sum(nodes[i][2][0] for i, p in enumerate(points) if p[0] == 0.5)
            rx_neg = sum(nodes[i][2][0] for i, p in enumerate(points) if p[0] == 0.0)
            self.assertAlmostEqual(rx_pos, expected_s * 0.25, delta=abs(expected_s * 0.25) * 1e-11)
            self.assertAlmostEqual(rx_neg, -expected_s * 0.25, delta=abs(expected_s * 0.25) * 1e-11)
            check_balance_zero(self, eq, abs(expected_s) * 0.25, abs(expected_s) * 0.125)

    def test_free_expansion_positive_negative_and_zero(self):
        """Free uniform expansion gives exact u = alpha dT x and zero stress/reaction."""
        points, cells = cube_mesh(2, 2, 2, 1.0, 0.8, 0.6)
        fixes = minimal_cube_supports(points)
        cases = [
            (12e-6, 20.0, 70.0),    # heating, positive alpha
            (12e-6, 20.0, -30.0),   # cooling, positive alpha
            (-5e-6, 300.0, 340.0),  # negative alpha
            (0.0, 20.0, 120.0),     # zero alpha
            (12e-6, 293.15, 293.15),  # zero dT
        ]
        for alpha, tref, temp in cases:
            eps = alpha * (temp - tref)
            text = model_text(
                points, cells, fixes, {}, e=200e9, nu=0.3,
                expansion=(alpha, tref), temperatures=[temp] * len(points),
            )
            u_scale = max(abs(eps), 1e-12)
            s_scale = max(200e9 * abs(eps), 1.0)
            for options in ((), ("--direct",)):
                proc = run_solid(text, options)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                nodes, elems, eq, _ = parse_output(proc.stdout)
                for i, (x, y, z) in enumerate(points):
                    _, disp, reac = nodes[i]
                    for val, ref in zip(disp, (eps * x, eps * y, eps * z)):
                        self.assertAlmostEqual(val, ref, delta=REL * u_scale)
                    for r in reac:
                        self.assertAlmostEqual(r, 0.0, delta=REL * s_scale)
                for stress, vm in elems.values():
                    for s in stress:
                        self.assertAlmostEqual(s, 0.0, delta=REL * s_scale)
                    self.assertAlmostEqual(vm, 0.0, delta=REL * s_scale)
                check_balance_zero(self, eq, s_scale, s_scale)

    def test_partial_supports_uniaxial_and_biaxial(self):
        """Uniaxial clamping (-E alpha dT) and biaxial clamping (-E alpha dT / (1 - nu))."""
        points, cells = cube_mesh(2, 2, 2, 1.0, 1.0, 1.0)
        e, nu, alpha, dt = 200e9, 0.3, 12e-6, 50.0
        eps_th = alpha * dt
        temps = [20.0 + dt] * len(points)

        # Uniaxial: x=0 and x=1 fixed in x; y=0 fixed in y; z=0 fixed in z.
        fixes_uni = {}
        for i, (x, y, z) in enumerate(points):
            if x in (0.0, 1.0):
                fixes_uni[(i, 0)] = 0.0
            if y == 0.0:
                fixes_uni[(i, 1)] = 0.0
            if z == 0.0:
                fixes_uni[(i, 2)] = 0.0
        sxx_uni = -e * eps_th
        ey_uni = (1.0 + nu) * eps_th
        text_uni = model_text(
            points, cells, fixes_uni, {}, e=e, nu=nu,
            expansion=(alpha, 20.0), temperatures=temps,
        )
        for options in ((), ("--direct",)):
            proc = run_solid(text_uni, options)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            nodes, elems, eq, _ = parse_output(proc.stdout)
            for i, (x, y, z) in enumerate(points):
                _, disp, _ = nodes[i]
                self.assertAlmostEqual(disp[0], 0.0, delta=REL * eps_th)
                self.assertAlmostEqual(disp[1], ey_uni * y, delta=REL * ey_uni)
                self.assertAlmostEqual(disp[2], ey_uni * z, delta=REL * ey_uni)
            for stress, vm in elems.values():
                self.assertAlmostEqual(stress[0], sxx_uni, delta=REL * abs(sxx_uni))
                for k in range(1, 6):
                    self.assertAlmostEqual(stress[k], 0.0, delta=REL * abs(sxx_uni))
                self.assertAlmostEqual(vm, abs(sxx_uni), delta=REL * abs(sxx_uni))
            rx_face = sum(nodes[i][2][0] for i, p in enumerate(points) if p[0] == 1.0)
            self.assertAlmostEqual(rx_face, sxx_uni, delta=REL * abs(sxx_uni))
            check_balance_zero(self, eq, abs(sxx_uni), abs(sxx_uni))

        # Biaxial: x in {0,1} fixed in x, y in {0,1} fixed in y, z=0 fixed in z.
        fixes_bi = {}
        for i, (x, y, z) in enumerate(points):
            if x in (0.0, 1.0):
                fixes_bi[(i, 0)] = 0.0
            if y in (0.0, 1.0):
                fixes_bi[(i, 1)] = 0.0
            if z == 0.0:
                fixes_bi[(i, 2)] = 0.0
        s_bi = -e * eps_th / (1.0 - nu)
        ez_bi = (1.0 + nu) / (1.0 - nu) * eps_th
        text_bi = model_text(
            points, cells, fixes_bi, {}, e=e, nu=nu,
            expansion=(alpha, 20.0), temperatures=temps,
        )
        for options in ((), ("--direct",)):
            proc = run_solid(text_bi, options)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            nodes, elems, eq, _ = parse_output(proc.stdout)
            for i, (x, y, z) in enumerate(points):
                _, disp, _ = nodes[i]
                self.assertAlmostEqual(disp[0], 0.0, delta=REL * eps_th)
                self.assertAlmostEqual(disp[1], 0.0, delta=REL * eps_th)
                self.assertAlmostEqual(disp[2], ez_bi * z, delta=REL * ez_bi)
            for stress, vm in elems.values():
                self.assertAlmostEqual(stress[0], s_bi, delta=REL * abs(s_bi))
                self.assertAlmostEqual(stress[1], s_bi, delta=REL * abs(s_bi))
                for k in range(2, 6):
                    self.assertAlmostEqual(stress[k], 0.0, delta=REL * abs(s_bi))
                self.assertAlmostEqual(vm, abs(s_bi), delta=REL * abs(s_bi))
            check_balance_zero(self, eq, abs(s_bi), abs(s_bi))

    def test_linear_gradient_nonuniform_and_refinement(self):
        """T(x) = T_ref + g * x on traction-free cube has exact zero-stress quadratic u.

        u_x = 0.5 alpha g (x^2 - y^2 - z^2), u_y = alpha g x y, u_z = alpha g x z.
        Verify convergence under mesh refinement n = 2, 4, 8.
        """
        e, nu, alpha, grad = 200e9, 0.3, 12e-6, 100.0
        u_errors = []
        s_errors = []
        for n in (2, 4, 8):
            points, cells = cube_mesh(n, n, n, 1.0, 1.0, 1.0)
            # Prescribe exact rigid-body-removing 6 dofs at (0,0,0), (1,0,0), (0,1,0).
            # At (0,0,0): u=(0,0,0). At (1,0,0): uy=0, uz=0. At (0,1,0): uz=0.
            fixes = minimal_cube_supports(points)
            temps = [20.0 + grad * x for (x, _, _) in points]
            text = model_text(
                points, cells, fixes, {}, e=e, nu=nu,
                expansion=(alpha, 20.0), temperatures=temps,
            )
            proc = run_solid(text)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            nodes, elems, eq, _ = parse_output(proc.stdout)
            max_u_err = 0.0
            for i, (x, y, z) in enumerate(points):
                _, disp, _ = nodes[i]
                ux_ex = 0.5 * alpha * grad * (x * x - y * y - z * z)
                uy_ex = alpha * grad * x * y
                uz_ex = alpha * grad * x * z
                err = math.sqrt(
                    (disp[0] - ux_ex) ** 2 + (disp[1] - uy_ex) ** 2 + (disp[2] - uz_ex) ** 2
                )
                max_u_err = max(max_u_err, err)
            # Uniform Kuhn cube: all T4 have identical volume, so RMS von Mises is the exact L2 stress norm.
            rms_vm = math.sqrt(sum(vm * vm for _, vm in elems.values()) / len(elems))
            u_errors.append(max_u_err)
            s_errors.append(rms_vm)
            check_balance_zero(self, eq, e * alpha * grad, e * alpha * grad, tol=1e-8)

        # T4 exhibits shear locking on coarse meshes, so the max-norm displacement
        # error ratio improves monotonically toward O(h^2) as h -> 0 (~0.46 then ~0.39),
        # while stress error drops in O(h) (< 0.65).
        r1 = u_errors[1] / u_errors[0]
        r2 = u_errors[2] / u_errors[1]
        self.assertLess(r1, 0.55)
        self.assertLess(r2, 0.45)
        self.assertLess(r2, r1)
        self.assertLess(s_errors[1], s_errors[0] * 0.65)
        self.assertLess(s_errors[2], s_errors[1] * 0.65)

    def test_discrete_bipyramid_expansion_element_override(self):
        """Independent rational T4 bipyramid with global alpha=12e-6 and override 6e-6."""
        nodes = [
            (0.0, 0.0, 0.0),    # O
            (0.06, 0.0, 0.0),   # X
            (0.0, 0.06, 0.0),   # Y
            (0.0, 0.0, 0.12),   # A
            (0.0, 0.0, -0.06),  # B
        ]
        cells = [
            (0, 1, 2, 3),  # OXYA
            (0, 2, 1, 4),  # OYXB
        ]
        fixes = {(n, a): 0.0 for n in (0, 1, 2) for a in range(3)}
        temps = [28.0, 28.0, 28.0, 124.0, -20.0]
        text = model_text(
            nodes, cells, fixes, {}, e=200e9, nu=0.3,
            expansion=(12e-6, 20.0), expansion_elements={1: 6e-6},
            temperatures=temps,
        )
        s_top = float(Q(-768, 7) * 10**6)
        s_bot = float(Q(48, 7) * 10**6)
        r_xy = float(Q(-892800, 7))
        for options in ((), ("--direct",)):
            proc = run_solid(text, options)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out_nodes, out_elems, eq, _ = parse_output(proc.stdout)
            # Element 0 (OXYA): compression
            s0, vm0 = out_elems[0]
            self.assertAlmostEqual(s0[0], s_top, delta=abs(s_top) * 1e-10)
            self.assertAlmostEqual(s0[1], s_top, delta=abs(s_top) * 1e-10)
            for k in range(2, 6):
                self.assertAlmostEqual(s0[k], 0.0, delta=abs(s_top) * 1e-10)
            self.assertAlmostEqual(vm0, abs(s_top), delta=abs(s_top) * 1e-10)
            # Element 1 (OYXB): tension
            s1, vm1 = out_elems[1]
            self.assertAlmostEqual(s1[0], s_bot, delta=abs(s_top) * 1e-10)
            self.assertAlmostEqual(s1[1], s_bot, delta=abs(s_top) * 1e-10)
            for k in range(2, 6):
                self.assertAlmostEqual(s1[k], 0.0, delta=abs(s_top) * 1e-10)
            self.assertAlmostEqual(vm1, abs(s_bot), delta=abs(s_top) * 1e-10)
            # Apex displacements
            uz_a = float(Q(120, 1000) * (Q(12, 10**6) * 32 - 2 * Q(3, 10) * Q(-768, 7) / 200000))
            uz_b = float(Q(-60, 1000) * (Q(6, 10**6) * (-4) - 2 * Q(3, 10) * Q(48, 7) / 200000))
            self.assertAlmostEqual(out_nodes[3][1][2], uz_a, delta=abs(uz_a) * 1e-10)
            self.assertAlmostEqual(out_nodes[4][1][2], uz_b, delta=abs(uz_a) * 1e-10)
            for axis in (0, 1):
                self.assertAlmostEqual(out_nodes[3][1][axis], 0.0, delta=abs(uz_a) * 1e-10)
                self.assertAlmostEqual(out_nodes[4][1][axis], 0.0, delta=abs(uz_a) * 1e-10)
            # Reactions
            self.assertAlmostEqual(out_nodes[1][2][0], r_xy, delta=abs(r_xy) * 1e-10)
            self.assertAlmostEqual(out_nodes[2][2][1], r_xy, delta=abs(r_xy) * 1e-10)
            self.assertAlmostEqual(out_nodes[0][2][0], -r_xy, delta=abs(r_xy) * 1e-10)
            self.assertAlmostEqual(out_nodes[0][2][1], -r_xy, delta=abs(r_xy) * 1e-10)
            check_balance_zero(self, eq, abs(r_xy), abs(r_xy) * 0.12)

    def test_superposition_and_fractions(self):
        """Mechanical load + thermal expansion obeys superposition; fractions scale only mech."""
        points, cells = cube_mesh(1, 1, 1, 1.0, 1.0, 1.0)
        fixes = minimal_cube_supports(points)
        load_node = next(i for i, p in enumerate(points) if p == (1.0, 1.0, 1.0))
        forces = {(load_node, 0): 1e6}
        temps = [70.0] * len(points)

        t_mech = model_text(points, cells, fixes, forces, e=200e9, nu=0.3)
        t_therm = model_text(
            points, cells, fixes, {}, e=200e9, nu=0.3,
            expansion=(12e-6, 20.0), temperatures=temps,
        )
        t_both = model_text(
            points, cells, fixes, forces, e=200e9, nu=0.3,
            expansion=(12e-6, 20.0), temperatures=temps,
        )
        t_frac = model_text(
            points, cells, fixes, forces, e=200e9, nu=0.3,
            expansion=(12e-6, 20.0), temperatures=temps, fractions=[0.5, 1.0],
        )
        t_half = model_text(
            points, cells, fixes, forces, e=200e9, nu=0.3,
            expansion=(12e-6, 20.0), temperatures=temps, fractions=[0.5],
        )
        t_half_ref = model_text(
            points, cells, fixes, {(load_node, 0): 0.5e6}, e=200e9, nu=0.3,
            expansion=(12e-6, 20.0), temperatures=temps,
        )

        p_m = run_solid(t_mech)
        p_t = run_solid(t_therm)
        p_b = run_solid(t_both)
        p_f = run_solid(t_frac)
        p_h = run_solid(t_half)
        p_hr = run_solid(t_half_ref)
        for p in (p_m, p_t, p_b, p_f, p_h, p_hr):
            self.assertEqual(p.returncode, 0, p.stderr)

        nm, em, _, _ = parse_output(p_m.stdout)
        nt, et, _, _ = parse_output(p_t.stdout)
        nb, eb, _, _ = parse_output(p_b.stdout)
        nf, ef, _, _ = parse_output(p_f.stdout)
        nh, eh, eqh, _ = parse_output(p_h.stdout)
        nhr, ehr, eqhr, _ = parse_output(p_hr.stdout)

        u_scale = max(abs(v) for _, d, _ in nb.values() for v in d)
        s_scale = max(vm for _, vm in eb.values())
        f_scale = 1e6
        for i in nb:
            for a in range(3):
                self.assertAlmostEqual(nb[i][1][a], nm[i][1][a] + nt[i][1][a], delta=REL * u_scale)
                self.assertEqual(nf[i][1][a], nb[i][1][a])
                self.assertAlmostEqual(nh[i][1][a], nhr[i][1][a], delta=REL * u_scale)
                self.assertAlmostEqual(nh[i][2][a], nhr[i][2][a], delta=REL * f_scale)
        for e_id in eh:
            for k in range(6):
                self.assertAlmostEqual(eh[e_id][0][k], ehr[e_id][0][k], delta=REL * s_scale)
            self.assertAlmostEqual(eh[e_id][1], ehr[e_id][1], delta=REL * s_scale)
        check_balance_zero(self, eqh, f_scale, f_scale)


class TestSolidThermoelasticNumericalAndCompatibility(unittest.TestCase):

    def setUp(self):
        self.assertTrue(BINARY.is_file(), f"missing built binary: {BINARY}")

    def test_24_node_permutations_with_cancelling_temperatures(self):
        """All 24 permutations of a T4 with T=[1e20, -1e20, 4.0, 0.0], T_ref=0 give exact mean 1 K."""
        nodes = [
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        ]
        fixes = {(i, a): 0.0 for i in range(4) for a in range(3)}
        temps = [1e20, -1e20, 4.0, 0.0]
        expected_s = -200e9 * 1e-5 * 1.0 / (1.0 - 2.0 * 0.3)

        baseline = None
        for perm in itertools.permutations((0, 1, 2, 3)):
            text = model_text(
                nodes, [perm], fixes, {}, e=200e9, nu=0.3,
                expansion=(1e-5, 0.0), temperatures=temps,
            )
            proc = run_solid(text, ("--direct",))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            _, elems, _, _ = parse_output(proc.stdout)
            stress, vm = elems[0]
            if baseline is None:
                baseline = stress
            for a in range(3):
                self.assertAlmostEqual(stress[a], expected_s, delta=abs(expected_s) * 1e-12)
                self.assertEqual(stress[a], baseline[a])
            self.assertAlmostEqual(vm, 0.0, delta=abs(expected_s) * 1e-12)

    def test_element_permutation_and_force_cancellation(self):
        """Two symmetric T4 elements with opposing huge thermal forces + 1 N mechanical load."""
        nodes = [
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (0.0, 0.0, -1.0),
        ]
        # Fix O, Y, A, B completely and hold X in y, z so only X.x is free.
        fixes = {}
        for n in (0, 2, 3, 4):
            for a in range(3):
                fixes[(n, a)] = 0.0
        fixes[(1, 1)] = 0.0
        fixes[(1, 2)] = 0.0
        # Element 0 (OXYA) has +1e12 K, Element 1 (OYXB) has -1e12 K: their thermal fx on X cancel!
        # Only the 1 N mechanical force on X survives.
        temps = [0.0, 0.0, 0.0, 4e12, -4e12]
        cells_a = [(0, 1, 2, 3), (0, 2, 1, 4)]
        cells_b = [(0, 2, 1, 4), (0, 1, 2, 3)]
        forces = {(1, 0): 1.0}

        # Reference: pure mechanical 1 N with zero temperature
        t_ref = model_text(nodes, cells_a, fixes, forces, e=1000.0, nu=0.0)
        p_ref = run_solid(t_ref, ("--direct",))
        self.assertEqual(p_ref.returncode, 0, p_ref.stderr)
        n_ref, _, _, _ = parse_output(p_ref.stdout)
        ux_ref = n_ref[1][1][0]
        self.assertGreater(ux_ref, 0.0)

        for cells in (cells_a, cells_b):
            text = model_text(
                nodes, cells, fixes, forces, e=1000.0, nu=0.0,
                expansion=(1e-3, 0.0), temperatures=temps,
            )
            for options in ((), ("--direct",)):
                proc = run_solid(text, options)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                out_nodes, _, _, _ = parse_output(proc.stdout)
                self.assertAlmostEqual(out_nodes[1][1][0], ux_ref, delta=abs(ux_ref) * 1e-10)

    def test_extreme_scales_and_reference_offset_cancellation(self):
        """Tiny thermal strain with huge E, and large offset T=1e308 == T_ref."""
        nodes = [
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        ]
        cells = [(0, 1, 2, 3)]
        fixes = {(i, a): 0.0 for i in range(4) for a in range(3)}

        # Case 1: E=1e200, alpha=1e-200, dT=1.0, nu=0 -> sigma_ii = -1 Pa
        text1 = model_text(
            nodes, cells, fixes, {}, e=1e200, nu=0.0,
            expansion=(1e-200, 0.0), temperatures=[1.0] * 4,
        )
        p1 = run_solid(text1, ("--direct",))
        self.assertEqual(p1.returncode, 0, p1.stderr)
        _, e1, _, _ = parse_output(p1.stdout)
        for a in range(3):
            self.assertAlmostEqual(e1[0][0][a], -1.0, delta=1e-12)

        # Case 2: T = 1e308, T_ref = 1e308 -> exact zero dT, zero stress
        text2 = model_text(
            nodes, cells, fixes, {}, e=200e9, nu=0.3,
            expansion=(1e-5, 1e308), temperatures=[1e308] * 4,
        )
        p2 = run_solid(text2, ("--direct",))
        self.assertEqual(p2.returncode, 0, p2.stderr)
        _, e2, _, _ = parse_output(p2.stdout)
        for s in e2[0][0]:
            self.assertEqual(s, 0.0)
        self.assertEqual(e2[0][1], 0.0)

        # Case 3: Large temperature offset T=300.001, T_ref=300.0 -> dT=0.001
        text3 = model_text(
            nodes, cells, fixes, {}, e=200e9, nu=0.3,
            expansion=(12e-6, 300.0), temperatures=[300.001] * 4,
        )
        p3 = run_solid(text3, ("--direct",))
        self.assertEqual(p3.returncode, 0, p3.stderr)
        _, e3, _, _ = parse_output(p3.stdout)
        expected = -200e9 * 12e-6 * 0.001 / 0.4
        for a in range(3):
            self.assertAlmostEqual(e3[0][0][a], expected, delta=abs(expected) * 1e-10)

        # Case 4: Exact sum overflow fallback: T=1.7e308, T_ref=-1.7e308 -> dT=3.4e308 in Wide
        text4 = model_text(
            nodes, cells, fixes, {}, e=1.0, nu=0.0,
            expansion=(1e-305, -1.7e308), temperatures=[1.7e308] * 4,
        )
        p4 = run_solid(text4, ("--direct",))
        self.assertEqual(p4.returncode, 0, p4.stderr)
        _, e4, _, _ = parse_output(p4.stdout)
        for a in range(3):
            self.assertAlmostEqual(e4[0][0][a], -3400.0, delta=3400.0 * 1e-12)

    def test_compatibility_without_expansion(self):
        """Pure elastic model with alpha=0 or T=T_ref matches model without expansion."""
        points, cells = cube_mesh(1, 1, 1, 1.0, 1.0, 1.0)
        fixes = minimal_cube_supports(points)
        load_node = next(i for i, p in enumerate(points) if p == (1.0, 1.0, 1.0))
        forces = {(load_node, 0): 1e5, (load_node, 2): -5e4}

        t_plain = model_text(points, cells, fixes, forces, e=200e9, nu=0.3)
        t_zero_dt = model_text(
            points, cells, fixes, forces, e=200e9, nu=0.3,
            expansion=(12e-6, 20.0), temperatures=[20.0] * len(points),
        )
        p_plain = run_solid(t_plain, ("--direct",))
        p_zero = run_solid(t_zero_dt, ("--direct",))
        self.assertEqual(p_plain.returncode, 0, p_plain.stderr)
        self.assertEqual(p_zero.returncode, 0, p_zero.stderr)
        n1, e1, _, _ = parse_output(p_plain.stdout)
        n2, e2, _, _ = parse_output(p_zero.stdout)
        u_scale = max(abs(v) for _, d, _ in n1.values() for v in d)
        s_scale = max(vm for _, vm in e1.values())
        for i in n1:
            for a in range(3):
                self.assertAlmostEqual(n1[i][1][a], n2[i][1][a], delta=1e-12 * u_scale)
        for i in e1:
            for a in range(6):
                self.assertAlmostEqual(e1[i][0][a], e2[i][0][a], delta=1e-11 * s_scale)


class TestSolidThermoelasticRefusals(unittest.TestCase):

    def setUp(self):
        self.assertTrue(BINARY.is_file(), f"missing built binary: {BINARY}")
        self.nodes = [
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        ]
        self.cells = [(0, 1, 2, 3)]
        self.fixes = {(0, 0): 0.0, (0, 1): 0.0, (0, 2): 0.0, (1, 1): 0.0, (1, 2): 0.0, (2, 2): 0.0}
        self.temps = [30.0, 30.0, 30.0, 30.0]

    def assert_rejected(self, text, expected_code=2, fragment=None):
        proc = run_solid(text)
        self.assertEqual(proc.returncode, expected_code, f"stdout={proc.stdout!r} stderr={proc.stderr!r}")
        self.assertEqual(proc.stdout, "")
        self.assertNotEqual(proc.stderr.strip(), "")
        if fragment is not None:
            self.assertIn(fragment, proc.stderr)

    def test_unsupported_combinations_refused(self):
        # expansion + hyperelastic
        self.assert_rejected(
            model_text(self.nodes, self.cells, self.fixes, {},
                       expansion=(1e-5, 20.0), temperatures=self.temps,
                       extra_lines=("hyperelastic",)),
            2, "hyperelastic",
        )
        # expansion + plastic
        self.assert_rejected(
            model_text(self.nodes, self.cells, self.fixes, {},
                       expansion=(1e-5, 20.0), temperatures=self.temps,
                       extra_lines=("plastic 250e6 1e9",)),
            2, "plastic",
        )
        # expansion + plastic_element
        self.assert_rejected(
            model_text(self.nodes, self.cells, self.fixes, {},
                       expansion=(1e-5, 20.0), temperatures=self.temps,
                       extra_lines=("plastic_element 1 250e6 1e9",)),
            2, "plastic",
        )
        # expansion + friction (node 3 has no fix)
        self.assert_rejected(
            model_text(self.nodes, self.cells, self.fixes, {},
                       expansion=(1e-5, 20.0), temperatures=self.temps,
                       extra_lines=("friction 4 0.0 0.2",)),
            2, "friction",
        )

    def test_incomplete_duplicates_and_bounds_refused(self):
        # Missing temperature for node 4
        t_missing = model_text(
            self.nodes, self.cells, self.fixes, {},
            expansion=(1e-5, 20.0), temperatures=None,
            extra_lines=("temperature 1 30", "temperature 2 30", "temperature 3 30"),
        )
        self.assert_rejected(t_missing, 2, "missing temperature")

        # Temperature without expansion
        t_no_exp = model_text(
            self.nodes, self.cells, self.fixes, {},
            expansion=None, temperatures=self.temps,
        )
        self.assert_rejected(t_no_exp, 2, "'temperature' requires an 'expansion'")

        # expansion_element without expansion
        t_no_exp_elem = model_text(
            self.nodes, self.cells, self.fixes, {},
            expansion=None, expansion_elements={0: 2e-5},
        )
        self.assert_rejected(t_no_exp_elem, 2, "'expansion_element' requires an 'expansion'")

        # Duplicate expansion
        self.assert_rejected(
            model_text(self.nodes, self.cells, self.fixes, {},
                       expansion=(1e-5, 20.0), temperatures=self.temps,
                       extra_lines=("expansion 2e-5 20.0",)),
            2, "expansion is given twice",
        )

        # Duplicate expansion_element
        self.assert_rejected(
            model_text(self.nodes, self.cells, self.fixes, {},
                       expansion=(1e-5, 20.0), temperatures=self.temps,
                       extra_lines=("expansion_element 1 2e-5", "expansion_element 1 3e-5")),
            2, "given twice",
        )

        # Duplicate temperature
        self.assert_rejected(
            model_text(self.nodes, self.cells, self.fixes, {},
                       expansion=(1e-5, 20.0), temperatures=self.temps,
                       extra_lines=("temperature 1 40.0",)),
            2, "already given",
        )

        # Out-of-bounds element id in expansion_element
        self.assert_rejected(
            model_text(self.nodes, self.cells, self.fixes, {},
                       expansion=(1e-5, 20.0), temperatures=self.temps,
                       extra_lines=("expansion_element 2 2e-5",)),
            2, "element does not exist",
        )
        self.assert_rejected(
            model_text(self.nodes, self.cells, self.fixes, {},
                       expansion=(1e-5, 20.0), temperatures=self.temps,
                       extra_lines=("expansion_element 0 2e-5",)),
            2,
        )

        # Out-of-bounds node id in temperature
        self.assert_rejected(
            model_text(self.nodes, self.cells, self.fixes, {},
                       expansion=(1e-5, 20.0), temperatures=self.temps,
                       extra_lines=("temperature 5 30.0",)),
            2, "node does not exist",
        )

        # Wrong field counts and non-finite / subnormal values (assert exact diagnostic)
        for bad, fragment in (
            ("expansion 1e-5", "expected: expansion alpha_per_K T_ref"),
            ("expansion 1e-5 20 30", "expected: expansion alpha_per_K T_ref"),
            ("expansion nan 20", "not finite"),
            ("expansion 1e-5 inf", "not finite"),
            ("expansion 1e-320 20", "outside the normal f64 range"),
            ("expansion_element 1", "expected: expansion_element id alpha_per_K"),
            ("expansion_element 1 2e-5 3", "expected: expansion_element id alpha_per_K"),
            ("expansion_element 1 nan", "not finite"),
            ("temperature 1", "expected: temperature node T"),
            ("temperature 1 20 30", "expected: temperature node T"),
            ("temperature 1 nan", "not finite"),
        ):
            self.assert_rejected(
                model_text(self.nodes, self.cells, self.fixes, {}, extra_lines=(bad,)),
                2, fragment,
            )

    def test_stress_overflow_refused(self):
        """Stresses overflowing f64 must fail cleanly with code 1 and empty stdout."""
        fixes = {(i, a): 0.0 for i in range(4) for a in range(3)}
        text = model_text(
            self.nodes, self.cells, fixes, {}, e=1e200, nu=0.3,
            expansion=(1e100, 0.0), temperatures=[1e100] * 4,
        )
        self.assert_rejected(text, 1)


if __name__ == "__main__":
    unittest.main()
