"""Offline manufactured witnesses for nested tie audits. No solver calls."""
from collections import Counter
import math
from pathlib import Path
import sys
from types import SimpleNamespace as Row
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))
try:
    from tie2d_nested import nested
finally:
    sys.path.pop(0)


class GeometryTests(unittest.TestCase):
    def test_fixed_boundary_and_parents(self):
        levels = nested.verify_geometry()
        self.assertEqual([(r["j_start"], r["free_dofs"]) for r in levels],
                         [(2, 33), (6, 245), (18, 2033)])
        for flip in (False, True):
            for nx, ny in nested.LEVELS:
                case = nested.case_for(nx, ny, flip)
                self.assertEqual(case.driven, [(j*(nx+1)+nx, 0)
                                               for j in range(2*ny//3, ny+1)])
                if nx < 36:
                    owners = nested.children(nx, ny, flip)
                    self.assertEqual(Counter(owners), {i: 9 for i in range(2*nx*ny)})
                    self.assertEqual(owners[0], 0)

    def test_display_binary(self):
        self.assertEqual(nested.display_binary(nested.ROOT/"build/reinforced"),
                         "reinforced/build/reinforced")
        ext = Path("/", "home", "example", "." + "t3", "worktrees", "demo", "build", "solver")
        name = nested.display_binary(ext)
        self.assertEqual(name, "<external>/solver")
        self.assertNotIn("/" + "home/", name)
        self.assertNotIn("." + "t3/", name)


def betti_step():
    # Right trace (0, U/2, U, U) has mean 2U/3, mean square 5U²/9.
    nodes = [Row(ux=q*i/4) for q in (0., 2e-5, 4e-5, 4e-5) for i in range(5)]
    g = Row(driven_x=22050*2/3 + 3150*0.75, energy_concrete=0.441*5/9,
            energy_steel=0.063*0.75**2)
    g.energy_total = g.energy_concrete+g.energy_steel
    return {"node": nodes, "global": [g], "steel": [Row(length=0.1, strain=3.75e-5)
                                                   for _ in range(8)]}


class BettiTests(unittest.TestCase):
    def test_nonuniform_trace(self):
        result = nested.audit_betti(4, 3, betti_step())
        self.assertAlmostEqual(result["bar_ux"], 3e-5)
        self.assertAlmostEqual(result["steel_elongation"], 3e-5)
        self.assertAlmostEqual(result["floor_c"], 0.245)
        self.assertAlmostEqual(result["floor_s"], 0.063*0.75**2)
        self.assertAlmostEqual(result["betti_residual"], 0.)

    def test_corruption(self):
        for kind, field, value, reason in (
                ("global", "driven_x", 0., "Betti reaction"),
                ("steel", "strain", 0., "steel elongation"),
                ("global", "energy_concrete", 0., "concrete floor"),
                ("global", "energy_steel", 0., "steel floor"),
                ("global", "energy_total", 0.51, "affine ceiling")):
            with self.subTest(field=field):
                step = betti_step()
                setattr(step[kind][0], field, value)
                with self.assertRaisesRegex(AssertionError, reason):
                    nested.audit_betti(4, 3, step)


def strain_step(nx, ny, shear=0., steel=0.):
    # The common uniaxial state is orthogonal to pure shear and steel increments.
    axial = 0.5*30e9*0.8*0.15*0.098*1e-10
    dc = 0.5*12.5e9*0.8*0.15*0.098*shear**2
    ds = 0.5*210e9*3e-4*0.8*steel**2
    return {"global": [Row(energy_total=axial+dc+ds)],
            "concrete": [Row(exx=1e-5, eyy=-2e-6, gxy=shear)]*(2*nx*ny),
            "steel": [Row(strain=steel)]*(2*nx)}


class GalerkinTests(unittest.TestCase):
    def test_orthogonality(self):
        for nx, ny in nested.LEVELS[:2]:
            fine = strain_step(3*nx, 3*ny)
            for flip in (False, True):
                same = nested.audit_galerkin(nx, ny, flip, strain_step(nx, ny), fine)
                self.assertEqual(same["rel_energy_norm"], 0.)
                coarse = strain_step(nx, ny, 2e-5, 1e-5)
                r = nested.audit_galerkin(nx, ny, flip, coarse, fine)
                self.assertAlmostEqual(r["dw_concrete"], 0.0294)
                self.assertAlmostEqual(r["dw_steel"], 0.00252)
                self.assertAlmostEqual(r["galerkin_mismatch"], 0.)
                self.assertAlmostEqual(r["rel_energy_norm"], math.sqrt(0.03192/0.01764))

    def test_energy_errors(self):
        coarse, fine = strain_step(4, 3), strain_step(12, 9)
        for delta, reason in ((-0.001, "monotonicity"), (0.001, "Galerkin mismatch")):
            coarse["global"][0].energy_total = fine["global"][0].energy_total+delta
            with self.assertRaisesRegex(AssertionError, reason):
                nested.audit_galerkin(4, 3, False, coarse, fine)


class CriteriaTests(unittest.TestCase):
    def test_inclusive_one_percent(self):
        r = nested.evaluate_frozen_criteria(dict(standard=[105, 101, 100],
                                                 flipped=[105, 101, 100]))
        self.assertTrue(r["stabilized_1pct"])
        self.assertEqual(r["standard"]["rel_last"], 0.01)
        self.assertIn("passed", r["conclusion"])

    def test_negative_results(self):
        for series, failed in (([102, 101, 100], "diffs_decreasing"),
                               ([106, 102, 100], "last_step_le_1pct"),
                               ([110, 105, 104], "orientation_le_1pct")):
            with self.subTest(failed=failed):
                r = nested.evaluate_frozen_criteria(dict(standard=[105, 101, 100],
                                                         flipped=series))
                self.assertFalse((r if failed in r else r["flipped"])[failed])
                self.assertFalse(r["stabilized_1pct"])
                self.assertIn("NOT established", r["conclusion"])


if __name__ == "__main__":
    unittest.main()
