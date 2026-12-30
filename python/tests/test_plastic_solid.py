"""Tests of 3D small-strain von Mises plasticity in SolidModel.

Covers:
- SolidModel API: positional compatibility, global plastic law, per-T4 and
  CellGroup overrides, SI text emission, atomic validation, and explicit
  refusal of incompatibilities with hyperelasticity and friction.
- Strict parsing and verification of solid plastic Newton diagnostics and final
  equilibrium against the `solid/README.md` contract without inventing fields
  absent from the binary.
- Independent exact analytical oracle (using `fractions.Fraction`) verifying
  the energy balance at slope breakpoints for both the short cycle (0.002 -> 0,
  elastic unloading) and the long cycle (0.004 -> 0, reverse plastic yielding).
- Real `solid` binary execution on the single-T4 short and long uniaxial cycles,
  heterogeneous T4 / CellGroup overrides, PCG vs LDLt agreement, VTU export,
  linear non-regression, and the documented example script.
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
from fractions import Fraction as F
from pathlib import Path
from types import MappingProxyType

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory.results import ThermalResult, read_mechanical  # noqa: E402

def validate_vtu(*args, **kwargs):
    import runpy
    saved = sys.path[:]
    try:
        verify = runpy.run_path(
            str(Path(__file__).resolve().with_name("test_vtu_chain.py"))
        )["validate_vtu"]
    finally:
        sys.path[:] = saved
    return verify(*args, **kwargs)

E_PA = 200e9
NU = 0.3
SY_PA = 250e6
H_PA = 2e9
L_M = 0.10
B_M = 0.03
C_M = 0.02
AREA_M2 = B_M * C_M / 6.0
REL = 1e-8


def analytical_t4_cycle(peak_strain):
    """Exact uniaxial T4 cycle in SI units (Pa, m, N, J) using rational arithmetic."""
    e = F(200_000_000_000)
    h = F(2_000_000_000)
    y = F(250_000_000)
    nu = F(3, 10)
    length = F(1, 10)
    width = F(3, 100)
    height = F(2, 100)
    area = width * height / 6
    volume = length * area

    ep = (e * peak_strain - y) / (e + h)
    if ep <= 0:
        raise ValueError("peak_strain must exceed initial yield strain")
    s_peak = y + h * ep
    reversal = peak_strain - 2 * s_peak / e
    points = [
        (F(0), F(0), F(0), F(0)),
        (y / e, y, F(0), F(0)),
        (peak_strain, s_peak, ep, ep),
    ]
    if reversal > 0:
        points.append((reversal, -s_peak, ep, ep))
        reverse_flow = e * reversal / (e + h)
    else:
        reverse_flow = F(0)
    points.append((F(0), -e * (ep - reverse_flow),
                   ep - reverse_flow, ep + reverse_flow))

    states = []
    work = F(0)
    for i, (strain, stress, signed_ep, p) in enumerate(points):
        if i:
            prev_strain, prev_stress, _, prev_p = points[i - 1]
            work += (strain - prev_strain) * (stress + prev_stress) / 2
            if p < prev_p:
                raise AssertionError("accumulated plastic strain decreased")
        if stress != e * (strain - signed_ep):
            raise AssertionError("Hooke law violated")
        if abs(stress) > y + h * p:
            raise AssertionError("yield condition violated")
        if work != stress ** 2 / (2 * e) + h * p ** 2 / 2 + y * p:
            raise AssertionError("energy balance violated")
        lateral = -nu * stress / e - signed_ep / 2
        if strain + 2 * lateral != (1 - 2 * nu) * stress / e:
            raise AssertionError("volumetric relation violated")
        states.append({
            "fraction": strain / peak_strain,
            "strain": strain,
            "stress_Pa": stress,
            "reaction_N": stress * area,
            "uy3_m": lateral * width,
            "uz4_m": lateral * height,
            "signed_ep": signed_ep,
            "p": p,
            "work_J": work * volume,
        })
    return states


def make_single_t4_mesh():
    points = [
        (0.0, 0.0, 0.0),
        (L_M, 0.0, 0.0),
        (0.0, B_M, 0.0),
        (0.0, 0.0, C_M),
    ]
    cells = [(0, 1, 2, 3)]
    return catory.Mesh(points, cells)


def make_uniaxial_t4_model(peak_strain, fractions=None):
    mesh = make_single_t4_mesh()
    model = catory.SolidModel(
        mesh, E_PA, NU,
        fractions=fractions,
        plastic=(SY_PA, H_PA),
    )
    model.fix(0, ux=0.0, uy=0.0, uz=0.0)
    model.fix(1, ux=peak_strain * L_M, uy=0.0, uz=0.0)
    model.fix(2, ux=0.0, uz=0.0)
    model.fix(3, ux=0.0, uy=0.0)
    return model, mesh


def recover_t4_plastic_strain(mesh, result, young, poisson):
    """Independent post-processing of 3D plastic strain from observable u and sigma."""
    recovered = []
    equivalent = []
    nodes = mesh.points
    u = result.displacement
    for cell_index, tet in enumerate(mesh.cells):
        a, b, c, d = tet
        x0, y0, z0 = nodes[a]
        e1 = (nodes[b][0] - x0, nodes[b][1] - y0, nodes[b][2] - z0)
        e2 = (nodes[c][0] - x0, nodes[c][1] - y0, nodes[c][2] - z0)
        e3 = (nodes[d][0] - x0, nodes[d][1] - y0, nodes[d][2] - z0)
        det = (
            e1[0] * (e2[1] * e3[2] - e2[2] * e3[1])
            - e1[1] * (e2[0] * e3[2] - e2[2] * e3[0])
            + e1[2] * (e2[0] * e3[1] - e2[1] * e3[0])
        )
        # Inverse of [e1; e2; e3] gives gradients of N_b, N_c, N_d.
        g1 = (
            (e2[1] * e3[2] - e2[2] * e3[1]) / det,
            (e2[2] * e3[0] - e2[0] * e3[2]) / det,
            (e2[0] * e3[1] - e2[1] * e3[0]) / det,
        )
        g2 = (
            (e3[1] * e1[2] - e3[2] * e1[1]) / det,
            (e3[2] * e1[0] - e3[0] * e1[2]) / det,
            (e3[0] * e1[1] - e3[1] * e1[0]) / det,
        )
        g3 = (
            (e1[1] * e2[2] - e1[2] * e2[1]) / det,
            (e1[2] * e2[0] - e1[0] * e2[2]) / det,
            (e1[0] * e2[1] - e1[1] * e2[0]) / det,
        )
        du1 = tuple(u[b][k] - u[a][k] for k in range(3))
        du2 = tuple(u[c][k] - u[a][k] for k in range(3))
        du3 = tuple(u[d][k] - u[a][k] for k in range(3))

        grad = [
            [
                g1[j] * du1[i] + g2[j] * du2[i] + g3[j] * du3[i]
                for j in range(3)
            ]
            for i in range(3)
        ]
        exx = grad[0][0]
        eyy = grad[1][1]
        ezz = grad[2][2]
        exy = 0.5 * (grad[0][1] + grad[1][0])
        eyz = 0.5 * (grad[1][2] + grad[2][1])
        ezx = 0.5 * (grad[2][0] + grad[0][2])

        sxx, syy, szz, sxy, syz, szx = result.stress[cell_index]
        el_xx = (sxx - poisson * (syy + szz)) / young
        el_yy = (syy - poisson * (sxx + szz)) / young
        el_zz = (szz - poisson * (sxx + syy)) / young
        el_xy = (1.0 + poisson) / young * sxy
        el_yz = (1.0 + poisson) / young * syz
        el_zx = (1.0 + poisson) / young * szx

        ep_xx = exx - el_xx
        ep_yy = eyy - el_yy
        ep_zz = ezz - el_zz
        ep_xy = exy - el_xy
        ep_yz = eyz - el_yz
        ep_zx = ezx - el_zx
        norm = (
            ep_xx * ep_xx + ep_yy * ep_yy + ep_zz * ep_zz
            + 2.0 * (ep_xy * ep_xy + ep_yz * ep_yz + ep_zx * ep_zx)
        )
        recovered.append((ep_xx, ep_yy, ep_zz, ep_xy, ep_yz, ep_zx))
        equivalent.append(math.sqrt(2.0 / 3.0 * norm))
    return recovered, equivalent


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


HEADER = "# element id sxx_Pa syy_Pa szz_Pa sxy_Pa syz_Pa szx_Pa von_mises_Pa"
STATE_HEADER = HEADER + " epxx_p epyy_p epzz_p gxy_p gyz_p gzx_p p"
STATE = "0.00075 -0.000375 -0.000375 0 0 0 0.00075"
DIAG = ("# fraction 1.0: iteration 0 residual_norm 1.0\n"
        "# fraction 1.0: iteration 1 residual_norm 0.0\n"
        "# fraction 1.0: newton iterations 1 accepted_residual_norm 0.0\n")


def synthetic_t4_stdout(iterations=1, residual=0.0, sxx=250e6, r2x=25000.0):
    """Minimal valid `solid` stdout for the unit-T4 mesh in mocked tests."""
    return (
        "# catory solid: nodes 4 elements 1 dofs 12\n"
        "# dofs total 12 free 2\n"
        f"# solver cg jacobi iterations {iterations} relative_residual {residual!r}\n"
        "# equilibrium sum_fx_N 0.0 sum_fy_N 0.0 sum_fz_N 0.0 "
        "sum_mx_Nm 0.0 sum_my_Nm 0.0 sum_mz_Nm 0.0\n"
        "# node id x_m y_m z_m ux_m uy_m uz_m rx_N ry_N rz_N\n"
        f"node 1 0.0 0.0 0.0 0.0 0.0 0.0 {-r2x!r} 0.0 0.0\n"
        f"node 2 {L_M!r} 0.0 0.0 0.0002 0.0 0.0 {r2x!r} 0.0 0.0\n"
        f"node 3 0.0 {B_M!r} 0.0 0.0 -2.25e-5 0.0 0.0 0.0 0.0\n"
        f"node 4 0.0 0.0 {C_M!r} 0.0 0.0 -1.5e-5 0.0 0.0 0.0\n"
        f"{STATE_HEADER}\n"
        f"element 1 {sxx!r} 0.0 0.0 0.0 0.0 0.0 {abs(sxx)!r} {STATE}\n"
    )


class Close:
    def close(self, got, want, scale, rel=REL):
        self.assertLessEqual(
            abs(got - want), rel * max(abs(scale), abs(want), 1e-300),
            f"got {got!r}, want {want!r}, scale {scale!r}")


class AnalyticalReferenceTests(Close, unittest.TestCase):
    """Exact rational verification of the 0.002 and 0.004 uniaxial T4 cycles."""

    def test_short_cycle_0002_exact_values_and_energy_balance(self):
        states = analytical_t4_cycle(F(2, 1000))
        self.assertEqual(len(states), 4)
        peak = states[2]
        unloaded = states[3]
        expected_p = F(400 - 250, 202_000)
        self.assertEqual(peak["p"], expected_p)
        self.assertEqual(unloaded["p"], peak["p"])
        self.assertEqual(unloaded["signed_ep"], peak["signed_ep"])
        self.close(float(peak["stress_Pa"]), 251.4851485e6, 250e6, 1e-8)
        self.close(float(unloaded["stress_Pa"]), -148.5148515e6, 250e6, 1e-8)
        self.close(float(unloaded["reaction_N"]), -14851.485149, 25000.0, 1e-8)
        self.assertLess(unloaded["uy3_m"], 0)
        self.assertLess(unloaded["uz4_m"], 0)

    def test_long_cycle_0004_reverse_yielding_and_energy_balance(self):
        short_states = analytical_t4_cycle(F(2, 1000))
        long_states = analytical_t4_cycle(F(4, 1000))
        self.assertEqual(len(long_states), 5)
        peak = long_states[2]
        onset = long_states[3]
        unloaded = long_states[4]
        self.assertGreater(onset["strain"], 0)
        self.assertEqual(onset["stress_Pa"], -peak["stress_Pa"])
        self.assertGreater(unloaded["p"], peak["p"])
        self.assertLess(unloaded["signed_ep"], peak["signed_ep"])
        self.assertEqual(
            unloaded["stress_Pa"], -(F(250_000_000) + F(2_000_000_000) * unloaded["p"]))
        self.close(float(unloaded["stress_Pa"]), -258.308009e6, 250e6, 1e-8)
        self.close(float(unloaded["reaction_N"]), -25830.800902, 25000.0, 1e-8)
        # Both cycles end in compression at zero axial displacement, with larger
        # residual compressive magnitude and larger permanent lateral contraction
        # on the long cycle.
        self.assertLess(unloaded["stress_Pa"], short_states[-1]["stress_Pa"])
        self.assertLess(unloaded["uy3_m"], short_states[-1]["uy3_m"])
        self.assertLess(unloaded["uz4_m"], short_states[-1]["uz4_m"])


class SolidPlasticApiTests(unittest.TestCase):
    """Offline tests of SolidModel plasticity API, compatibility and atomicity."""

    def setUp(self):
        self.mesh = catory.box(1.0, 1.0, 1.0, 1, 1, 1)

    def test_positional_compatibility_preserved(self):
        m_lin = catory.SolidModel(self.mesh, E_PA, NU, (0.5, 1.0))
        self.assertEqual(m_lin.fractions, (0.5, 1.0))
        self.assertFalse(m_lin.hyperelastic)
        self.assertEqual(m_lin.frictions, {})
        self.assertIsNone(m_lin.plastic)
        self.assertEqual(m_lin.plastic_elements, {})

        m_hyp = catory.SolidModel(self.mesh, E_PA, NU, (0.5, 1.0), True)
        self.assertTrue(m_hyp.hyperelastic)
        self.assertIsNone(m_hyp.plastic)

        m_fric = catory.SolidModel(
            self.mesh, E_PA, NU, (1.0,), False, {0: (0.0, 0.25)})
        self.assertEqual(m_fric.frictions, {0: (0.0, 0.25)})
        self.assertIsNone(m_fric.plastic)

        m_plas = catory.SolidModel(
            self.mesh, E_PA, NU, (0.5, 1.0), False, None,
            (SY_PA, H_PA), {1: (300e6, 5e9)})
        self.assertEqual(m_plas.plastic, (SY_PA, H_PA))
        self.assertEqual(m_plas.plastic_elements, {1: (300e6, 5e9)})
        self.assertEqual(m_plas.fractions, (0.5, 1.0))

    def test_to_text_emits_si_plastic_overrides_and_fractions(self):
        model = catory.SolidModel(
            self.mesh, E_PA, NU,
            fractions=(0.5, 1.0, 0.0),
            plastic=(SY_PA, H_PA),
            plastic_elements=MappingProxyType({2: (300e6, 5e9)}),
        )
        lines = model.to_text().splitlines()
        self.assertIn(f"material {E_PA!r} {NU!r}", lines)
        self.assertIn(f"plastic {SY_PA!r} {H_PA!r}", lines)
        self.assertIn("plastic_element 3 300000000.0 5000000000.0", lines)
        self.assertIn("fractions 0.5 1.0 0.0", lines)
        self.assertEqual(model.plastic, (SY_PA, H_PA))
        self.assertEqual(model.plastic_elements, {2: (300e6, 5e9)})
        # Defensive copy on plastic_elements property.
        copy = model.plastic_elements
        copy[0] = (1.0, 0.0)
        self.assertNotIn(0, model.plastic_elements)

        # CellGroup assignment, idempotent repeats, and atomic conflict refusal.
        group = self.mesh.cell_group([0, 1])
        model.assign_plastic(group, (260e6, 1e9))
        self.assertEqual(model.plastic_elements[0], (260e6, 1e9))
        self.assertEqual(model.plastic_elements[1], (260e6, 1e9))
        model.plastic_element(0, (260e6, 1e9))
        model.assign_plastic(group, (260e6, 1e9))
        before = model.to_text()
        with self.assertRaises(catory.ModelError):
            model.plastic_element(0, (270e6, 1e9))
        self.assertEqual(model.to_text(), before)
        # Conflict on second cell of a group must not mutate the first cell.
        overlap = self.mesh.cell_group([3, 1])
        with self.assertRaises(catory.ModelError):
            model.assign_plastic(overlap, (280e6, 1e9))
        self.assertNotIn(3, model.plastic_elements)
        self.assertEqual(model.to_text(), before)

        # Linear model text remains free of plastic statements.
        linear = catory.SolidModel(self.mesh, E_PA, NU)
        text = linear.to_text()
        self.assertNotIn("plastic", text)
        self.assertNotIn("fractions", text)

    def test_incompatibilities_with_hyperelastic_and_friction_are_atomic(self):
        with self.assertRaises(catory.ModelError):
            catory.SolidModel(self.mesh, E_PA, NU, hyperelastic=True,
                              plastic=(SY_PA, H_PA))
        with self.assertRaises(catory.ModelError):
            catory.SolidModel(self.mesh, E_PA, NU, hyperelastic=True,
                              plastic_elements={0: (SY_PA, H_PA)})
        with self.assertRaises(catory.ModelError):
            catory.SolidModel(self.mesh, E_PA, NU,
                              frictions={0: (0.0, 0.2)},
                              plastic=(SY_PA, H_PA))

        plastic_model = catory.SolidModel(self.mesh, E_PA, NU, plastic=(SY_PA, H_PA))
        before = plastic_model.to_text()
        with self.assertRaises(catory.ModelError):
            plastic_model.hyperelastic = True
        with self.assertRaises(catory.ModelError):
            plastic_model.friction(0, 0.0, 0.2)
        self.assertFalse(plastic_model.hyperelastic)
        self.assertEqual(plastic_model.frictions, {})
        self.assertEqual(plastic_model.to_text(), before)

        hyper_model = catory.SolidModel(self.mesh, E_PA, NU, hyperelastic=True)
        before_h = hyper_model.to_text()
        with self.assertRaises(catory.ModelError):
            hyper_model.plastic = (SY_PA, H_PA)
        with self.assertRaises(catory.ModelError):
            hyper_model.plastic_element(0, (SY_PA, H_PA))
        with self.assertRaises(catory.ModelError):
            hyper_model.assign_plastic(self.mesh.cell_group([0]), (SY_PA, H_PA))
        self.assertIsNone(hyper_model.plastic)
        self.assertEqual(hyper_model.to_text(), before_h)

        fric_model = catory.SolidModel(self.mesh, E_PA, NU, frictions={0: (0.0, 0.2)})
        before_f = fric_model.to_text()
        with self.assertRaises(catory.ModelError):
            fric_model.plastic = (SY_PA, H_PA)
        with self.assertRaises(catory.ModelError):
            fric_model.plastic_element(0, (SY_PA, H_PA))
        with self.assertRaises(catory.ModelError):
            fric_model.assign_plastic(self.mesh.cell_group([0]), (SY_PA, H_PA))
        self.assertIsNone(fric_model.plastic)
        self.assertEqual(fric_model.to_text(), before_f)

    def test_validation_and_removal_rules_are_atomic(self):
        bad_laws = (
            {SY_PA, H_PA}, frozenset((SY_PA, H_PA)),
            (0.0, 1.0), (-1.0, 1.0), (1.0, -1.0),
            (math.nan, 1.0), (1.0, math.inf),
            (1.0,), (1.0, 2.0, 3.0), "12", b"12", True,
        )
        for law in bad_laws:
            with self.subTest(law=law), self.assertRaises(catory.ModelError):
                catory.SolidModel(self.mesh, E_PA, NU, plastic=law)

        with self.assertRaises(catory.ModelError) as caught:
            catory.SolidModel(self.mesh, E_PA, NU, plastic_elements={0: (SY_PA, H_PA)})
        self.assertIn("plastic_element requires a global plastic", str(caught.exception))

        for bad_overrides in ("01", b"01", {0}, 42, [(0, (SY_PA, H_PA)), (0, (SY_PA, H_PA))],
                              [(0, (SY_PA, H_PA), 1)], ["01"]):
            with self.subTest(overrides=bad_overrides), self.assertRaises(catory.ModelError):
                catory.SolidModel(self.mesh, E_PA, NU, plastic=(SY_PA, H_PA),
                                  plastic_elements=bad_overrides)

        other_mesh = catory.box(1.0, 1.0, 1.0, 1, 1, 1)
        model = catory.SolidModel(self.mesh, E_PA, NU, plastic=(SY_PA, H_PA))
        before = model.to_text()
        for call in (
            lambda: model.plastic_element(99, (SY_PA, H_PA)),
            lambda: model.plastic_element(-1, (SY_PA, H_PA)),
            lambda: model.plastic_element(True, (SY_PA, H_PA)),
            lambda: setattr(model, "plastic", (0.0, 1.0)),
            lambda: setattr(model, "plastic", (1.0, -1.0)),
            lambda: setattr(model, "plastic", (math.nan, 1.0)),
            lambda: model.assign_plastic("xmin", (SY_PA, H_PA)),
            lambda: model.assign_plastic(other_mesh.cell_group([0]), (SY_PA, H_PA)),
        ):
            with self.subTest(call=call), self.assertRaises(catory.ModelError):
                call()
            self.assertEqual(model.to_text(), before)

        # Removing plastic law is refused while overrides exist, allowed once absent.
        model.plastic_element(0, (300e6, 0.0))
        with self.assertRaises(catory.ModelError):
            model.plastic = None
        self.assertEqual(model.plastic, (SY_PA, H_PA))

        plain_plastic = catory.SolidModel(self.mesh, E_PA, NU, plastic=(SY_PA, H_PA))
        plain_plastic.plastic = None
        self.assertIsNone(plain_plastic.plastic)
        self.assertNotIn("plastic", plain_plastic.to_text())


class SolidPlasticDiagnosticsTests(unittest.TestCase):
    """Strict stderr/stdout contract tests using a fake binary (no Blood run)."""

    def solve_with(self, model, diag_text, reply_text, rejection=None, *,
                   direct=False, call_log=None):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "reply").write_text(reply_text, encoding="utf-8")
            (folder / "diag").write_text(diag_text, encoding="utf-8")
            fake = folder / "fake-solid"
            log_line = f'echo call >> "{call_log}"\n' if call_log is not None else ""
            flag_check = (
                'saw_plastic=0\n'
                'for arg in "$@"; do\n'
                '  if [ "$arg" = "--plastic-state" ]; then saw_plastic=1; fi\n'
                'done\n'
                '[ "$saw_plastic" = 1 ] || exit 1\n'
            )
            if rejection is not None:
                flag_check = (
                    'for arg in "$@"; do\n'
                    '  if [ "$arg" = "--plastic-state" ]; then\n'
                    f"    echo '{rejection}' >&2\n"
                    '    exit 2\n'
                    '  fi\n'
                    'done\n'
                )
            fake.write_text(
                '#!/bin/sh\n' + log_line + flag_check + 'cat "$(dirname "$0")/reply"\n'
                'cat "$(dirname "$0")/diag" >&2\n',
                encoding="utf-8",
            )
            fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
            return model.solve(binary=fake, direct=direct)

    def test_legacy_usage_only(self):
        model, mesh = make_uniaxial_t4_model(.002)
        usage = "solid: usage: solid [--direct[=MiB]] MODEL_FILE"
        old = synthetic_t4_stdout().replace(STATE_HEADER, HEADER).replace(" " + STATE, "")
        with tempfile.TemporaryDirectory() as folder:
            calls = Path(folder) / "calls.log"
            result = self.solve_with(model, DIAG, old, usage, call_log=calls)
            self.assertEqual(len(calls.read_text(encoding="utf-8").splitlines()), 2)
        self.assertEqual(result.plastic_strain, [])
        self.assertEqual(result.equivalent_plastic_strain, [])
        self.assertEqual(result.accumulated_plastic_strain, [])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "legacy.vtu"
            result.write_vtu(path)
            _, arrays = read_vtu(path)
            self.assertNotIn("plastic_strain", arrays)
            self.assertNotIn("equivalent_plastic_strain", arrays)
        # Legacy fallback also works with direct=True.
        old_direct = old.replace(
            "# solver cg jacobi iterations 1 relative_residual 0.0",
            "# solver ldlt rcm iterations 1 relative_residual 0.0 factor_bytes 1024",
        )
        with tempfile.TemporaryDirectory() as folder:
            calls = Path(folder) / "calls_direct.log"
            res_direct = self.solve_with(
                model, DIAG, old_direct, usage, direct=True, call_log=calls)
            self.assertEqual(len(calls.read_text(encoding="utf-8").splitlines()), 2)
        self.assertEqual((res_direct.method, res_direct.factor_bytes), ("ldlt", 1024))
        self.assertEqual(res_direct.plastic_strain, [])
        self.assertEqual(res_direct.equivalent_plastic_strain, [])
        # Extra usage text or a genuine model rejection (code 2, line N) must NOT retry.
        for bad_rej in (usage + " extra", "solid: line 1: unknown keyword 'bad'"):
            with tempfile.TemporaryDirectory() as folder, \
                    self.subTest(rejection=bad_rej), \
                    self.assertRaises(catory.InputRejected):
                calls = Path(folder) / "calls_noretry.log"
                try:
                    self.solve_with(model, DIAG, old, bad_rej, call_log=calls)
                finally:
                    self.assertEqual(
                        len(calls.read_text(encoding="utf-8").splitlines()), 1)
        for bad in (old.replace(HEADER, STATE_HEADER), old.replace(HEADER, "# element id"),
                    synthetic_t4_stdout().replace(STATE_HEADER, HEADER)):
            with self.assertRaises(catory.OutputError):
                read_mechanical("solid", mesh, bad)
        with self.assertRaisesRegex(catory.OutputError, "3D"):
            read_mechanical("plane", catory.rectangle(1, 1, 1, 1), "",
                            expect_plastic_state=True)

    def test_state_mutations(self):
        model, _ = make_uniaxial_t4_model(.002)
        # Lower yield makes replacing cumulative p by the net norm inadmissible.
        model.plastic = (240e6, 2e9)
        state = "0.00075 -0.000375 -0.000375 0.001 0.002 -0.003 0.006"
        good = (synthetic_t4_stdout().replace(STATE, state)
                .replace("0.0 -2.25e-5", "3e-5 -2.25e-5")
                .replace("0.0 0.0 -1.5e-5", "-6e-5 4e-5 -1.5e-5"))
        result = self.solve_with(model, DIAG, good)
        self.assertEqual(result.plastic_strain[0][3:], (.0005, .001, -.0015))
        self.assertEqual(result.accumulated_plastic_strain, [.006])
        net = math.sqrt(.00075**2 + (.001**2 + .002**2 + .003**2) / 3)
        bad = [
            (good.replace(STATE_HEADER, ""), "missing solid plastic element header"),
            (good.replace(STATE_HEADER, HEADER), "unexpected solid element header"),
            (good.replace("gxy_p gyz_p", "gyz_p gxy_p"), "unexpected solid element header"),
            (good.replace(STATE_HEADER, STATE_HEADER + "\n" + STATE_HEADER),
             "unexpected solid element header"),
            (good.replace(STATE_HEADER, "") + STATE_HEADER + "\n",
             "unexpected solid element header"),
            (good.replace(" " + state, ""), "unexpected line in solver output"),
            (good.replace("250000000.0 " + state, "100 " + state), "wrong von Mises stress"),
            (good.replace("0.0002 ", "0.0003 "), "elastoplastic stress"),
            (good.replace("0.002 -0.003", "-0.003 0.002"), "elastoplastic stress"),
            (good.replace("0.001 0.002 -0.003", "-0.003 0.002 0.001"), "elastoplastic stress"),
            (good.replace("0.001 ", "0.002 "), "elastoplastic stress"),
            (good.replace("0.006", "-1"), "negative accumulated plastic strain"),
            (good.replace("0.006", "nan"), "invalid number"),
            (good.replace("0.006", "inf"), "invalid number"),
            (good.replace("0.006", "1_0"), "invalid number"),
            (good.replace("0.006", "1e-999"), "underflow"),
        ]
        for reply, reason in bad:
            with self.subTest(reason=reason), self.assertRaisesRegex(catory.OutputError, reason):
                self.solve_with(model, DIAG, reply)
        for token, reason in (("0", "invalid plastic strain"),
                              ("0.001", "below net strain"),
                              (repr(net), "yield condition"),
                              ("0.004", "yield condition")):
            with self.subTest(p=token), self.assertRaisesRegex(catory.OutputError, reason):
                self.solve_with(model, DIAG, good.replace("0.006", token))
        with self.assertRaisesRegex(catory.OutputError, "plastic trace"):
            self.solve_with(model, DIAG, good.replace("-0.000375", "-0.00037", 1))
        with self.assertRaisesRegex(catory.OutputError, "elastoplastic stress"):
            self.solve_with(model, DIAG, good.replace("0.001 0.002", "0.002 0.001"))

    def test_implicit_explicit_repeated_fractions_and_timing(self):
        # Implicit fraction (1.0,)
        model, _ = make_uniaxial_t4_model(0.002, fractions=None)
        reply = synthetic_t4_stdout(iterations=2, residual=1e-15)
        diag = (
            "# fraction 1.0: iteration 0 residual_norm 1.0\n"
            "# fraction 1.0: iteration 1 residual_norm 1e-6\n"
            "# fraction 1.0: iteration 2 residual_norm 1e-15\n"
            "# fraction 1.0: newton iterations 2 accepted_residual_norm 1e-15\n"
            "timing tasks=1 parse_ns=1 assembly_ns=2 supports_ns=3 "
            "solve_ns=4 total_ns=10\n"
        )
        result = self.solve_with(model, diag, reply)
        self.assertEqual(len(result.fraction_history), 1)
        self.assertIs(result.fractions, result.fraction_history)
        record = result.fraction_history[0]
        self.assertIsInstance(record, catory.SolidFractionRecord)
        self.assertEqual(record, catory.SolidFractionRecord(1.0, 2, 1e-15))
        self.assertEqual(result.plastic_strain, [(.00075, -.000375, -.000375, 0, 0, 0)])
        self.assertEqual(result.equivalent_plastic_strain, [.00075])

        # Explicit repeated fractions (1.0, 1.0, 0.0) including 0-iteration step
        model_rep, _ = make_uniaxial_t4_model(0.002, fractions=(1.0, 1.0, 0.0))
        reply_rep = synthetic_t4_stdout(iterations=0, residual=0.0)
        diag_rep = (
            "# fraction 1.0: iteration 0 residual_norm 1.0\n"
            "# fraction 1.0: iteration 1 residual_norm 1e-15\n"
            "# fraction 1.0: newton iterations 1 accepted_residual_norm 1e-15\n"
            "# fraction 1.0: iteration 0 residual_norm 0.0\n"
            "# fraction 1.0: newton iterations 0 accepted_residual_norm 0.0\n"
            "# fraction 0.0: iteration 0 residual_norm 0.0\n"
            "# fraction 0.0: newton iterations 0 accepted_residual_norm 0.0\n"
        )
        res_rep = self.solve_with(model_rep, diag_rep, reply_rep)
        self.assertEqual(
            res_rep.fraction_history,
            (
                catory.SolidFractionRecord(1.0, 1, 1e-15),
                catory.SolidFractionRecord(1.0, 0, 0.0),
                catory.SolidFractionRecord(0.0, 0, 0.0),
            ),
        )

    def test_refuses_truncated_inconsistent_and_malformed_histories(self):
        model, _ = make_uniaxial_t4_model(0.002, fractions=(1.0, 0.0))
        reply = synthetic_t4_stdout(iterations=1, residual=1e-15)
        good = (
            "# fraction 1.0: iteration 0 residual_norm 1.0\n"
            "# fraction 1.0: iteration 1 residual_norm 1e-15\n"
            "# fraction 1.0: newton iterations 1 accepted_residual_norm 1e-15\n"
            "# fraction 0.0: iteration 0 residual_norm 1.0\n"
            "# fraction 0.0: iteration 1 residual_norm 1e-15\n"
            "# fraction 0.0: newton iterations 1 accepted_residual_norm 1e-15\n"
        )
        self.assertEqual(len(self.solve_with(model, good, reply).fraction_history), 2)

        bad_diags = {
            "empty": "",
            "truncated_missing_second_fraction": "\n".join(good.splitlines()[:3]) + "\n",
            "truncated_mid_fraction": "\n".join(good.splitlines()[:5]) + "\n",
            "missing_trace": (
                "# fraction 1.0: newton iterations 0 accepted_residual_norm 0.0\n"
                "# fraction 0.0: iteration 0 residual_norm 1.0\n"
                "# fraction 0.0: iteration 1 residual_norm 1e-15\n"
                "# fraction 0.0: newton iterations 1 accepted_residual_norm 1e-15\n"
            ),
            "skipped_iteration": good.replace("iteration 1 residual_norm", "iteration 2 residual_norm", 1),
            "repeated_iteration": (
                "# fraction 1.0: iteration 0 residual_norm 1.0\n" + good
            ),
            "inconsistent_iteration_count": good.replace(
                "newton iterations 1", "newton iterations 2", 1),
            "inconsistent_residual": good.replace(
                "accepted_residual_norm 1e-15", "accepted_residual_norm 2e-15", 1),
            "wrong_fraction": good.replace("fraction 1.0", "fraction 0.5"),
            "extra_summary": good + (
                "# fraction 0.0: iteration 0 residual_norm 0.0\n"
                "# fraction 0.0: newton iterations 0 accepted_residual_norm 0.0\n"
            ),
            "trailing_iteration": good + "# fraction 0.0: iteration 0 residual_norm 0.0\n",
            "blank_line": good + "\n",
            "chatter": good + "chatter\n",
            "invented_reaction_fields": good.replace(
                "accepted_residual_norm 1e-15",
                "accepted_residual_norm 1e-15 sum_rx_N 0.0 sum_ry_N 0.0 sum_rz_N 0.0", 1),
            "hyperelastic_state": good + (
                "# fraction 0.0: hyperelastic energy_J 0.0 min_J 1.0 max_J 1.0\n"
            ),
            "failure_diag_line": good + (
                "# fraction 0.0: iteration 1 newton_failure_diag failing_dofs=1 "
                "loaded_failing_dofs=0 above_noise_failing_dofs=1 worst_dof=0 "
                "worst_node=1 worst_comp=0 abs_r=1.0 allowed=1e-12 noise=1e-15 "
                "external=0.0 terms=1.0\n"
            ),
            "numeric_separator": good.replace("1.0", "1_0", 1),
            "underflow": good.replace("1e-15", "1e-999", 1),
            "non_finite_nan": good.replace("1e-15", "nan", 1),
            "non_finite_inf": good.replace("1e-15", "inf", 1),
            "negative_residual": good.replace("1e-15", "-1e-15", 1),
            "too_many_iterations": (
                "\n".join(
                    f"# fraction 1.0: iteration {k} residual_norm 1e-15"
                    for k in range(52)
                ) + "\n"
                "# fraction 1.0: newton iterations 51 accepted_residual_norm 1e-15\n"
                "# fraction 0.0: iteration 0 residual_norm 1.0\n"
                "# fraction 0.0: iteration 1 residual_norm 1e-15\n"
                "# fraction 0.0: newton iterations 1 accepted_residual_norm 1e-15\n"
            ),
            "timing_before_end": (
                "timing tasks=1 parse_ns=1 assembly_ns=2 supports_ns=3 "
                "solve_ns=4 total_ns=10\n" + good
            ),
            "duplicate_timing": good + (
                "timing tasks=1 parse_ns=1 assembly_ns=2 supports_ns=3 "
                "solve_ns=4 total_ns=10\n"
                "timing tasks=1 parse_ns=1 assembly_ns=2 supports_ns=3 "
                "solve_ns=4 total_ns=10\n"
            ),
        }
        for name, bad in bad_diags.items():
            with self.subTest(name=name), self.assertRaises(catory.OutputError):
                self.solve_with(model, bad, reply)

        # Solver line mismatch (iterations or residual) must raise OutputError.
        for bad_reply in (
            synthetic_t4_stdout(iterations=2, residual=1e-15),
            synthetic_t4_stdout(iterations=1, residual=2e-15),
        ):
            with self.subTest(reply=bad_reply.splitlines()[2]), \
                    self.assertRaises(catory.OutputError):
                self.solve_with(model, good, bad_reply)

        # Large load on a fixed dof with near-zero internal force: cancellation
        # between reaction and external load must not falsely trip balance check.
        m_cancel, _ = make_uniaxial_t4_model(0.002, fractions=(1.0,))
        m_cancel.force(0, fy=1000.0)
        cancel_reply = (
            "# catory solid: nodes 4 elements 1 dofs 12\n"
            "# dofs total 12 free 2\n"
            "# solver cg jacobi iterations 1 relative_residual 1e-15\n"
            "# equilibrium sum_fx_N 0.0 sum_fy_N -2.1e-12 sum_fz_N 0.0 "
            "sum_mx_Nm 0.0 sum_my_Nm 0.0 sum_mz_Nm 0.0\n"
            "# node id x_m y_m z_m ux_m uy_m uz_m rx_N ry_N rz_N\n"
            "node 1 0.0 0.0 0.0 0.0 0.0 0.0 -25000.0 -1000.0000000000022 0.0\n"
            f"node 2 {L_M!r} 0.0 0.0 0.0002 0.0 0.0 25000.0 0.0 0.0\n"
            f"node 3 0.0 {B_M!r} 0.0 0.0 -2.25e-5 0.0 0.0 0.0 0.0\n"
            f"node 4 0.0 0.0 {C_M!r} 0.0 0.0 -1.5e-5 0.0 0.0 0.0\n"
            f"{STATE_HEADER}\n"
            f"element 1 250000000.0 0.0 0.0 0.0 0.0 0.0 250000000.0 {STATE}\n"
        )
        cancel_diag = (
            "# fraction 1.0: iteration 0 residual_norm 1.0\n"
            "# fraction 1.0: iteration 1 residual_norm 1e-15\n"
            "# fraction 1.0: newton iterations 1 accepted_residual_norm 1e-15\n"
        )
        self.assertEqual(
            len(self.solve_with(m_cancel, cancel_diag, cancel_reply).fraction_history),
            1,
        )

        # Equilibrium mismatch on any force or moment component must raise OutputError.
        eq_line = next(line for line in reply.splitlines()
                       if line.startswith("# equilibrium "))
        for field in ("sum_fx_N", "sum_fy_N", "sum_fz_N",
                      "sum_mx_Nm", "sum_my_Nm", "sum_mz_Nm"):
            mutated = re.sub(rf"{field} \S+", f"{field} 123.0", eq_line)
            with self.subTest(equilibrium=field), \
                    self.assertRaises(catory.OutputError):
                self.solve_with(model, good, reply.replace(eq_line, mutated))


class RealSolidUniaxialCycleTests(Close, unittest.TestCase):
    """End-to-end tests against the real `solid` binary."""

    def check_fields(self, result, tensors, accumulated):
        self.assertIs(result.accumulated_plastic_strain, result.equivalent_plastic_strain)
        self.assertEqual(len(result.plastic_strain), len(tensors))
        self.assertEqual(len(result.accumulated_plastic_strain), len(accumulated))
        for actual, expected in zip(result.plastic_strain, tensors):
            self.assertEqual(len(actual), 6)
            for a, b in zip(actual, expected):
                self.close(a, b, .001)
        for a, b in zip(result.accumulated_plastic_strain, accumulated):
            self.close(a, b, .001)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "accepted.vtu"
            result.write_vtu(path)
            validate_vtu(path, dim=3, expected_plastic_strain=tensors,
                         expected_equivalent_plastic_strain=accumulated)

    def check_uniaxial(self, result, ref):
        ep = float(ref["signed_ep"])
        self.check_fields(result, [(ep, -ep/2, -ep/2, 0, 0, 0)], [float(ref["p"])])

    def test_cycle_pure_shear(self):
        for index, (i, j) in enumerate(((0, 1), (1, 2), (2, 0)), 3):
            for fractions, flow in (((1.,), .003), ((.125, 1., 1., 0., 1.), .007)):
                with self.subTest(plane=(i, j), fractions=fractions):
                    mesh = make_single_t4_mesh()
                    model = catory.SolidModel(mesh, E_PA, .25, fractions=fractions,
                                              plastic=(80e6 * math.sqrt(3), 0.))
                    for n, point in enumerate(mesh.points):
                        u = [0., 0., 0.]
                        u[i] = .004 * point[j]
                        k = 3 - i - j
                        if n == k + 1:
                            u[k] = None  # free normal displacement outside the shear plane
                        model.fix(n, *u)
                    result = model.solve()
                    for axis, value in enumerate(result.stress[0]):
                        self.close(value, 80e6 if axis == index else 0., 80e6)
                    ep = tuple(.0015 if axis == index else 0. for axis in range(6))
                    self.check_fields(result, [ep], [flow / math.sqrt(3)])

    def test_mixed_free_center(self):
        length = .12
        points = [(0., 0., 0.), (length, 0., 0.), (0., length, 0.), (0., 0., length),
                  (length/4,)*3]
        cells = [tuple(4 if i == j else i for i in range(4)) for j in range(4)]
        mesh = catory.Mesh(points, cells)
        matrix = ((1, 2, 4), (2, 2, -3), (4, -3, -3))
        sy, hardening = 80e6 * math.sqrt(3), 24e9
        fractions = (.125, 1., 1., 0., 1., .875)
        model = catory.SolidModel(mesh, E_PA, .25, fractions=fractions,
                                  plastic=(sy, hardening))
        for n, point in enumerate(points[:4]):
            model.fix(n, *(sum(a*x for a, x in zip(row, point))/3000 for row in matrix))
        direction = (1, 2, -3, 2, -3, 4)
        amplitude = 3310 / 1331 / 12000
        ep = tuple(amplitude*x for x in direction)
        p = 6830 / 1331 * .001 / math.sqrt(3)
        stress = 160e9 * (fractions[-1]/3000 - amplitude)
        results = [model.solve(), model.solve(direct=True)]
        self.assertEqual([r.method for r in results], ["cg", "ldlt"])
        for result in results:
            self.check_fields(result, [ep]*4, [p]*4)
            for e, values in enumerate(result.stress):
                for actual, x in zip(values, direction):
                    self.close(actual, stress*x, 100e6)
                self.assertGreater(result.accumulated_plastic_strain[e],
                                   math.sqrt(2/3) * math.hypot(*ep, *ep[3:]))
                self.assertGreater(result.accumulated_plastic_strain[e],
                                   (result.von_mises[e] - sy) / hardening)
            for a, b in zip(result.displacement[4], (61.25e-6, 8.75e-6, -17.5e-6)):
                self.close(a, b, 1e-4)
            for value in result.reaction[4]:
                self.close(value, 0, 1e5)
            # Integrate the uniform stress against the parent tetrahedron gradients.
            for n, reaction in enumerate(result.reaction[:4]):
                for value, row in zip(reaction, matrix):
                    coefficient = -sum(row) if n == 0 else row[n-1]
                    self.close(value, coefficient * stress * length**2 / 6, 1e5)

    def test_short_cycle_0002_peak_and_elastic_unloading(self):
        oracle = analytical_t4_cycle(F(2, 1000))
        peak_ref = oracle[2]
        unloaded_ref = oracle[3]

        # Implicit fraction (1.0,) matches explicit (1.0,).
        m_implicit, mesh = make_uniaxial_t4_model(0.002, fractions=None)
        r_implicit = m_implicit.solve()
        m_peak, _ = make_uniaxial_t4_model(0.002, fractions=(1.0,))
        r_peak = m_peak.solve()
        self.check_uniaxial(r_implicit, peak_ref)
        self.check_uniaxial(r_peak, peak_ref)

        self.assertEqual(len(r_implicit.fraction_history), 1)
        self.assertIsInstance(r_implicit.fraction_history[0], catory.SolidFractionRecord)
        self.assertEqual(r_implicit.fraction_history[0].fraction, 1.0)
        self.assertGreater(r_implicit.fraction_history[0].newton_iterations, 0)
        self.assertLessEqual(r_implicit.fraction_history[0].accepted_residual_norm, 1e-8)
        self.assertEqual(r_implicit.stress, r_peak.stress)
        self.assertEqual(r_implicit.displacement, r_peak.displacement)
        self.assertEqual(r_implicit.reaction, r_peak.reaction)

        # Peak state at strain 0.002: sigma_xx = 251.4851485 MPa, p = 150/202000.
        sxx, syy, szz, sxy, syz, szx = r_peak.stress[0]
        self.close(sxx, float(peak_ref["stress_Pa"]), 250e6)
        for comp in (syy, szz, sxy, syz, szx):
            self.close(comp, 0.0, 250e6)
        self.close(r_peak.von_mises[0], float(peak_ref["stress_Pa"]), 250e6)
        self.close(r_peak.reaction[1][0], float(peak_ref["reaction_N"]), 25000.0)
        self.close(r_peak.reaction[0][0], -float(peak_ref["reaction_N"]), 25000.0)
        self.close(r_peak.displacement[2][1], float(peak_ref["uy3_m"]), 1e-4)
        self.close(r_peak.displacement[3][2], float(peak_ref["uz4_m"]), 1e-4)

        ep_peak, p_peak = recover_t4_plastic_strain(mesh, r_peak, E_PA, NU)
        self.close(p_peak[0], float(peak_ref["p"]), float(peak_ref["p"]), 1e-7)
        self.close(ep_peak[0][0], float(peak_ref["signed_ep"]), float(peak_ref["p"]), 1e-7)
        self.close(ep_peak[0][1], -0.5 * float(peak_ref["signed_ep"]), float(peak_ref["p"]), 1e-7)
        self.close(ep_peak[0][2], -0.5 * float(peak_ref["signed_ep"]), float(peak_ref["p"]), 1e-7)

        # Unloading to zero displacement: elastic unloading to -148.5148515 MPa.
        m_unload, _ = make_uniaxial_t4_model(0.002, fractions=(1.0, 0.0))
        r_unload = m_unload.solve()
        self.check_uniaxial(r_unload, unloaded_ref)
        self.assertEqual([r.fraction for r in r_unload.fraction_history], [1.0, 0.0])
        for rec in r_unload.fraction_history:
            self.assertIsInstance(rec, catory.SolidFractionRecord)
            self.assertLessEqual(rec.accepted_residual_norm, 1e-8)

        sxx_u, syy_u, szz_u, sxy_u, syz_u, szx_u = r_unload.stress[0]
        self.close(sxx_u, float(unloaded_ref["stress_Pa"]), 250e6)
        for comp in (syy_u, szz_u, sxy_u, syz_u, szx_u):
            self.close(comp, 0.0, 250e6)
        self.close(r_unload.von_mises[0], abs(float(unloaded_ref["stress_Pa"])), 250e6)
        self.close(r_unload.reaction[1][0], float(unloaded_ref["reaction_N"]), 25000.0)
        self.close(r_unload.displacement[2][1], float(unloaded_ref["uy3_m"]), 1e-4)
        self.close(r_unload.displacement[3][2], float(unloaded_ref["uz4_m"]), 1e-4)

        ep_u, p_u = recover_t4_plastic_strain(mesh, r_unload, E_PA, NU)
        self.close(p_u[0], float(unloaded_ref["p"]), float(unloaded_ref["p"]), 1e-7)
        self.close(ep_u[0][0], float(unloaded_ref["signed_ep"]), float(unloaded_ref["p"]), 1e-7)

        # Multi-step path (0.5, 1.0, 0.0) lands on the same elastic-unloaded state.
        m_multi, _ = make_uniaxial_t4_model(0.002, fractions=(0.5, 1.0, 0.0))
        r_multi = m_multi.solve()
        self.assertEqual([r.fraction for r in r_multi.fraction_history], [0.5, 1.0, 0.0])
        self.close(r_multi.stress[0][0], float(unloaded_ref["stress_Pa"]), 250e6)
        self.close(r_multi.reaction[1][0], float(unloaded_ref["reaction_N"]), 25000.0)

        # PCG and direct LDLt agree.
        r_direct = m_unload.solve(direct=True)
        self.check_uniaxial(r_direct, unloaded_ref)
        self.assertEqual((r_unload.method, r_unload.factor_bytes), ("cg", 0))
        self.assertEqual(r_direct.method, "ldlt")
        self.assertGreater(r_direct.factor_bytes, 0)
        self.close(r_direct.stress[0][0], r_unload.stress[0][0], 250e6, 1e-8)
        self.close(r_direct.reaction[1][0], r_unload.reaction[1][0], 25000.0, 1e-8)

        # Check the stress and plastic tensor labels in the same XML piece.
        with tempfile.TemporaryDirectory() as folder:
            vtu_path = Path(folder) / "short_unload.vtu"
            r_unload.write_vtu(vtu_path)
            piece, arrays = read_vtu(vtu_path)
            self.assertEqual(int(piece.get("NumberOfPoints")), 4)
            self.assertEqual(int(piece.get("NumberOfCells")), 1)
            self.close(arrays["stress_Pa"][1][0], float(unloaded_ref["stress_Pa"]), 250e6)
            self.assertEqual(arrays["plastic_strain"][2], ["XX", "YY", "ZZ", "XY", "YZ", "XZ"])

    def test_long_cycle_0004_reverse_yielding_vs_short_cycle(self):
        short_oracle = analytical_t4_cycle(F(2, 1000))
        long_oracle = analytical_t4_cycle(F(4, 1000))

        m_short, _ = make_uniaxial_t4_model(0.002, fractions=(1.0, 0.0))
        r_short = m_short.solve()

        m_long_peak, _ = make_uniaxial_t4_model(0.004, fractions=(1.0,))
        r_long_peak = m_long_peak.solve()

        m_long_unload, mesh = make_uniaxial_t4_model(0.004, fractions=(1.0, 0.0))
        r_long_unload = m_long_unload.solve()
        self.check_uniaxial(r_long_peak, long_oracle[2])
        self.check_uniaxial(r_long_unload, long_oracle[-1])
        self.assertGreater(r_long_unload.accumulated_plastic_strain[0],
                           abs(r_long_unload.plastic_strain[0][0]))

        # Peak of long cycle
        self.close(r_long_peak.stress[0][0], float(long_oracle[2]["stress_Pa"]), 250e6)
        self.close(r_long_peak.reaction[1][0], float(long_oracle[2]["reaction_N"]), 25000.0)
        self.close(r_long_peak.displacement[2][1], float(long_oracle[2]["uy3_m"]), 1e-4)
        self.close(r_long_peak.displacement[3][2], float(long_oracle[2]["uz4_m"]), 1e-4)

        # Unloaded state of long cycle: reverse plastic flow despite non-negative fractions.
        unloaded_ref = long_oracle[-1]
        self.close(r_long_unload.stress[0][0], float(unloaded_ref["stress_Pa"]), 250e6)
        self.close(r_long_unload.reaction[1][0], float(unloaded_ref["reaction_N"]), 25000.0)
        self.close(r_long_unload.displacement[2][1], float(unloaded_ref["uy3_m"]), 1e-4)
        self.close(r_long_unload.displacement[3][2], float(unloaded_ref["uz4_m"]), 1e-4)
        # Stress sign and observable comparison against short cycle.
        self.assertGreater(r_long_peak.stress[0][0], 0.0)
        self.assertLess(r_short.stress[0][0], 0.0)
        self.assertLess(r_long_unload.stress[0][0], r_short.stress[0][0])
        self.assertLess(r_long_unload.reaction[1][0], r_short.reaction[1][0])
        self.assertLess(r_long_unload.displacement[2][1], r_short.displacement[2][1])
        self.assertLess(r_long_unload.displacement[3][2], r_short.displacement[3][2])
        # Reverse yielding brings |sigma_xx| above initial yield and above peak yield.
        self.assertGreater(abs(r_long_unload.stress[0][0]), r_long_peak.stress[0][0])
        self.assertLess(abs(r_short.stress[0][0]), SY_PA)
        # Observable isotropic-hardening check: (|sigma_xx| - sy) / H = p_accumulated > p_net.
        p_acc_observable = (abs(r_long_unload.stress[0][0]) - SY_PA) / H_PA
        self.close(p_acc_observable, float(unloaded_ref["p"]), float(unloaded_ref["p"]), 1e-7)
        _, p_net = recover_t4_plastic_strain(mesh, r_long_unload, E_PA, NU)
        self.close(p_net[0], float(unloaded_ref["signed_ep"]), float(unloaded_ref["p"]), 1e-7)
        self.assertGreater(p_acc_observable, p_net[0])
        # Short cycle reference sanity.
        self.close(r_short.stress[0][0], float(short_oracle[-1]["stress_Pa"]), 250e6)

    def test_heterogeneous_overrides_by_element_and_cell_group(self):
        # Three independent unit tetrahedra in parallel:
        # - cell 0 uses global soft yield (250 MPa, 2 GPa) and yields;
        # - cell 1 uses a per-element override via plastic_element() (300 MPa, 4 GPa)
        #   and yields less;
        # - cell 2 uses a high yield override via assign_plastic(CellGroup)
        #   (1 GPa, 2 GPa) and stays purely elastic.
        points = [
            (0.0, 0.0, 0.0), (L_M, 0.0, 0.0), (0.0, B_M, 0.0), (0.0, 0.0, C_M),
            (0.0, 1.0, 0.0), (L_M, 1.0, 0.0), (0.0, 1.0 + B_M, 0.0), (0.0, 1.0, C_M),
            (0.0, 2.0, 0.0), (L_M, 2.0, 0.0), (0.0, 2.0 + B_M, 0.0), (0.0, 2.0, C_M),
        ]
        cells = [(0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11)]
        mesh = catory.Mesh(points, cells)
        model = catory.SolidModel(
            mesh, E_PA, NU,
            fractions=(1.0,),
            plastic=(SY_PA, H_PA),
        )
        model.plastic_element(1, (300e6, 4e9))
        hard_group = mesh.cell_group([2])
        model.assign_plastic(hard_group, (1e9, H_PA))

        for base in (0, 4, 8):
            model.fix(base, ux=0.0, uy=0.0, uz=0.0)
            model.fix(base + 1, ux=0.002 * L_M, uy=0.0, uz=0.0)
            model.fix(base + 2, ux=0.0, uz=0.0)
            model.fix(base + 3, ux=0.0, uy=0.0)

        result = model.solve()
        oracle_peak = analytical_t4_cycle(F(2, 1000))[2]
        ep_mid = (E_PA * 0.002 - 300e6) / (E_PA + 4e9)
        s_mid = 300e6 + 4e9 * ep_mid
        expected = [float(oracle_peak["p"]), ep_mid, 0.]
        self.check_fields(result, [(p, -p/2, -p/2, 0, 0, 0) for p in expected], expected)
        # Cell 0: global (250 MPa, 2 GPa); Cell 1: plastic_element (300 MPa, 4 GPa);
        # Cell 2: CellGroup (1 GPa, 2 GPa), purely elastic at E * 0.002 = 400 MPa.
        self.close(result.stress[0][0], float(oracle_peak["stress_Pa"]), 250e6)
        self.close(result.stress[1][0], s_mid, 300e6)
        self.close(result.stress[2][0], E_PA * 0.002, 400e6)
        _, p_cells = recover_t4_plastic_strain(mesh, result, E_PA, NU)
        self.close(p_cells[0], float(oracle_peak["p"]), float(oracle_peak["p"]), 1e-7)
        self.close(p_cells[1], ep_mid, ep_mid, 1e-7)
        self.close(p_cells[2], 0.0, 1e-3, 1e-9)

    def test_linear_solid_non_regression(self):
        mesh = make_single_t4_mesh()
        model = catory.SolidModel(mesh, E_PA, NU, fractions=(0.5, 1.0))
        model.fix(0, ux=0.0, uy=0.0, uz=0.0)
        model.fix(1, ux=0.002 * L_M, uy=0.0, uz=0.0)
        model.fix(2, ux=0.0, uz=0.0)
        model.fix(3, ux=0.0, uy=0.0)
        result = model.solve()
        self.assertEqual([r.fraction for r in result.fraction_history], [0.5, 1.0])
        for rec in result.fraction_history:
            self.assertIsInstance(rec, catory.SolidFractionRecord)
            self.assertEqual(rec.newton_iterations, 0)
        self.close(result.stress[0][0], E_PA * 0.002, 400e6)
        self.check_empty(result)

    def check_empty(self, result):
        self.assertEqual(result.plastic_strain, [])
        self.assertEqual(result.equivalent_plastic_strain, [])
        self.assertEqual(result.accumulated_plastic_strain, [])

    def test_other_solid_paths_omit_plastic_fields(self):
        mesh = make_single_t4_mesh()
        for hyperelastic in (False, True):
            model = catory.SolidModel(mesh, E_PA, NU, hyperelastic=hyperelastic)
            model.fix(0, 0., 0., 0.)
            model.fix(1, .0002, 0., 0.)
            model.fix(2, ux=0., uz=0.)
            model.fix(3, ux=0., uy=0.)
            if not hyperelastic:
                temperature = ThermalResult(mesh, [310.]*4, [0.]*4, [(0.,)*3],
                                            "K", 0, 0., {}, "cg", 0)
                model.thermal_expansion(temperature, alpha=1e-5, reference=300.)
            self.check_empty(model.solve())
        mesh = catory.Mesh([(0., 0., 0.), (0., 0., 1.), (1., 0., 1.), (0., 1., 1.)],
                           [(0, 1, 2, 3)])
        contact = catory.SolidModel(mesh, 3000., 0., fractions=(.125, .25, .5, 1.))
        contact.clamp([1, 2, 3])
        contact.friction(0, gap_m=.2, mu=.25)
        contact.force(0, fx=120., fy=160., fz=-400.)
        self.check_empty(contact.solve())

    def test_example_script_end_to_end(self):
        script = PACKAGE / "examples" / "plastic_solid_cycle.py"
        with tempfile.TemporaryDirectory() as folder:
            json_path = Path(folder) / "summary.json"
            vtu_path = Path(folder) / "final.vtu"
            env = dict(os.environ, PYTHONPATH=str(PACKAGE))
            done = subprocess.run(
                [sys.executable, str(script), str(json_path), str(vtu_path)],
                cwd=folder, env=env, capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(done.stderr, "")
            rows = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual([r["label"] for r in rows],
                             ["short_peak", "short_unload", "long_peak", "long_unload"])
            by_label = {r["label"]: r for r in rows}
            for label, peak in (("short", 2), ("long", 4)):
                oracle = analytical_t4_cycle(F(peak, 1000))
                for suffix, ref in (("peak", oracle[2]), ("unload", oracle[-1])):
                    row = by_label[f"{label}_{suffix}"]
                    ep = float(ref["signed_ep"])
                    self.assertEqual(len(row["plastic_strain"]), 6)
                    for a, b in zip(row["plastic_strain"], (ep, -ep/2, -ep/2, 0, 0, 0)):
                        self.close(a, b, .001)
                    self.close(row["equivalent_plastic_strain"], float(ref["p"]), .001)
            final = by_label["long_unload"]
            validate_vtu(vtu_path, dim=3, expected_plastic_strain=[final["plastic_strain"]],
                         expected_equivalent_plastic_strain=[final["equivalent_plastic_strain"]])
            self.close(by_label["short_peak"]["sigma_xx_Pa"], 251.4851485e6, 250e6)
            self.close(by_label["short_unload"]["sigma_xx_Pa"], -148.5148515e6, 250e6)
            self.close(by_label["short_unload"]["reaction_node2_x_N"], -14851.485149, 25000.0)
            self.close(by_label["long_unload"]["sigma_xx_Pa"], -258.308009e6, 250e6)
            self.close(by_label["long_unload"]["reaction_node2_x_N"], -25830.800902, 25000.0)
            piece, arrays = read_vtu(vtu_path)
            self.assertEqual(int(piece.get("NumberOfCells")), 1)
            self.close(arrays["stress_Pa"][1][0], -258.308009e6, 250e6)


if __name__ == "__main__":
    unittest.main()
