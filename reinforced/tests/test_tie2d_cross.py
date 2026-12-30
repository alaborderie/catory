"""Offline witnesses for the Lot 3 diagnostics. No solver invocation."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as Row
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"validation/tie2d_cross"))
try:
    import cross
finally:
    sys.path.pop(0)

tie = cross.tie


def manufactured(nx, ny, flip, extra_shear=0.):
    case = cross.nested.case_for(nx, ny, flip)
    triangles, segments = tie.mesh(case)
    dx, dy = 0.8/nx, 0.15/ny
    e, curvature, nu = 2e-5, 3e-4, 0.2
    coords = [(float(x), float(y)-0.075) for x, y in case.nodes]
    nodes = [Row(ux=x*(e+curvature*z), uy=-nu*e*z-curvature*(x*x+nu*z*z)/2
                 + extra_shear*x, fx=0.) for x, z in coords]
    concrete, owners = [], {}
    for tri in triangles:
        # The right-angle vertex is the median in each coordinate.
        x = sorted(coords[n][0] for n in tri)[1]
        z = sorted(coords[n][1] for n in tri)[1]
        xm, zm = [(min(q)+max(q))/2 for q in zip(*(coords[n] for n in tri))]
        xx, yy = e+curvature*z, -nu*(e+curvature*zm)
        gamma = curvature*(x-xm)+extra_shear
        owners[tri] = xx
        concrete.append(Row(exx=xx, eyy=yy, gxy=gamma,
                            sxx=30e9*(xx+nu*yy)/(1-nu**2),
                            syy=30e9*(yy+nu*xx)/(1-nu**2), sxy=12.5e9*gamma))
    steel = [Row(strain=owners[tri], stress=210e9*owners[tri]) for tri, _, _ in segments]
    kc, ks = 441e6, 63e6
    force = (kc+ks)*e
    # Sum the row midpoint second moments analytically.
    moment = -curvature*(kc*((0.15**2-dy**2)/12+dy**2/(4*(1-nu**2))
                             +dx**2/(8*(1+nu))) + ks*dy**2/4)
    top = -(moment+0.025*force)/0.05
    nodes[case.right[-1]].fx = top
    nodes[case.right[2*ny//3]].fx = force-top
    return {"node": nodes, "concrete": concrete, "steel": steel,
            "global": [Row(driven_x=force)]}


class Sections(unittest.TestCase):
    def test_manufactured_mutations(self):
        grids = ((4, 3), (12, 9), (36, 27), (36, 9), (12, 27))
        for nx, ny in grids:
            for flip in (False, True):
                with self.subTest(grid=(nx, ny), flip=flip):
                    step = manufactured(nx, ny, flip)
                    worst = cross.audit_sections(nx, ny, flip, step)
                    self.assertLessEqual(max(worst.values()), 1e-11)
                    elem, bar = step["concrete"][-1], step["steel"][-1]
                    mutations = [
                        (elem, "eyy", "eyy"), (elem, "gxy", "gxy"),
                        (elem, "sxy", "sxy"), (bar, "strain", "steel_strain"),
                        (bar, "stress", "steel_stress"), (step["node"][-1], "fx", "section_M"),
                        (elem, "exx", "exx"), (elem, "sxx", "sxx"), (elem, "syy", "syy"),
                        (step["global"][0], "driven_x", "section_N"),
                    ]
                    for row, field, check in mutations:
                        with self.subTest(check=check):
                            old = getattr(row, field)
                            setattr(row, field, old+1.)
                            try:
                                with self.assertRaisesRegex(AssertionError, "^"+check+":"):
                                    cross.audit_sections(nx, ny, flip, step)
                            finally:
                                setattr(row, field, old)
                    with self.assertRaisesRegex(AssertionError, "^section_V:"):
                        cross.audit_sections(nx, ny, flip, manufactured(nx, ny, flip, 1e-6))
                    step["steel"].pop()
                    with self.assertRaisesRegex(AssertionError, "field sizes"):
                        cross.audit_sections(nx, ny, flip, step)

    def test_bending(self):
        for nx, ny in cross.GRIDS.values():
            mode = cross.audit_bending_mode(nx, ny, False)
            self.assertEqual(mode, cross.audit_bending_mode(nx, ny, True))
            exact = {key: Fraction(v) for key, v in mode["exact"].items()}
            dx, dy = Fraction(4, 5*nx), Fraction(3, 20*ny)
            excess = 441000000*(dy**2*Fraction(17, 96)+dx**2*Fraction(5, 48))
            excess += 63000000*dy**2/4
            self.assertEqual(exact["axial"], 0)
            self.assertEqual(exact["D_h"]-exact["D"], excess)
            self.assertEqual(mode["excess_ratio"], float(excess/exact["D"]))
            self.assertEqual(mode["shear_share"], float(exact["shear"]/excess))

    def test_signed(self):
        nodes = [Row(ux=0., uy=0., fx=0., fy=0., fxc=0., fxs=0., fyc=0., fys=0.)
                 for _ in range(20)]
        for i, f in ((14, 120.), (19, -20.), (4, 1e-9)):
            nodes[i].fx = nodes[i].fxc = f
        g = Row(driven_x=100., residual_max=1e-9, energy_concrete=0., energy_steel=0.,
                energy_total=0., tangent_condensed=0.)
        step = {"node": nodes, "global": [g]}
        result = cross.audit_signed_reactions(4, 3, step)
        self.assertEqual((result["driven_x_pos"], result["driven_x_neg"]), (120., 20.))
        self.assertAlmostEqual(result["driven_mz"], -1.5)
        self.assertAlmostEqual(result["free_right_mz"], 7.5e-11, places=14)
        self.assertAlmostEqual(result["neg_lower_bound"], 20., places=5)
        g.driven_x += 1
        with self.assertRaisesRegex(AssertionError, "signed_balance"):
            cross.audit_signed_reactions(4, 3, step)
        g.driven_x -= 1
        nodes[19].fxc -= 1
        with self.assertRaisesRegex(AssertionError, "negative_lower_bound"):
            cross.audit_signed_reactions(4, 3, step)


class Factorial(unittest.TestCase):
    def test_frozen_rules(self):
        x, y = (100, 70, 90, 60), (100, 90, 70, 60)
        mixed = "mixed_or_indeterminate"
        for standard, flipped, expected in (
                (x, x, "X_dominant"), (y, y, "Y_dominant"), (x, y, mixed),
                (x, (100, 60, 80, 60), mixed),  # large interaction
                (x, (100, 130, 110, 140), mixed),  # reversed signs
                (x, (100, 77, 83, 60), mixed),  # insufficient ratio
                ((100, 80, 90, 70), (100, 80, 90, 70), "X_dominant")):
            result = cross.evaluate_factorial(dict(standard=standard, flipped=flipped))
            self.assertEqual(result["classification"], expected)
            for row in result["by_orientation"].values():
                self.assertEqual(row["X"]+row["Y"], row["A"]-row["D"])

    def test_guard(self):
        for nx, ny in cross.CROSSED:
            cross.guard_solve(nx, ny, True)
            with self.assertRaises(AssertionError):
                cross.guard_solve(nx, ny, False)
        for grid in ((4, 3), (12, 9), (36, 27), (108, 81)):
            with self.assertRaises(AssertionError):
                cross.guard_solve(*grid, True)


class Provenance(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.binary = Path(folder.name)/"fixture"
        self.binary.write_bytes(b"fixture")
        self.path = Path(folder.name)/"reference.json"
        self.report = dict(status="complete", dry_run=False,
                           binary="reinforced/build/reinforced",
                           binary_sha256=hashlib.sha256(b"fixture").hexdigest(),
                           levels=[cross.level(12, 9), cross.level(36, 27)], runs=[])
        for _ in range(3):
            solved = {f"{name}_{grid}": {"sparse": dict.fromkeys(cross.FIELDS+cross.RESIDUALS, 1.)}
                      for name in cross.ORIENTATIONS for grid in ("12x9", "36x27")}
            self.report["runs"].append(dict(solved=solved))

    def load(self):
        self.path.write_text(json.dumps(self.report))
        return cross.load_lot2_references(self.path, self.binary)

    def test_reuse(self):
        result = self.load()
        self.assertEqual(result["lot2_sha256"], hashlib.sha256(self.path.read_bytes()).hexdigest())
        self.assertEqual(result["references"]["flipped"]["D"]["driven_x"], 1.)

    def test_binary(self):
        self.binary.write_bytes(b"changed")
        with self.assertRaisesRegex(cross.ProvenanceError, "SHA-256"):
            self.load()
        self.binary.unlink()
        with self.assertRaises(cross.ProvenanceError):
            self.load()

    def test_repetitions(self):
        row = self.report["runs"][2]["solved"]["flipped_36x27"]["sparse"]
        for field in cross.FIELDS:
            row[field] += 1e-12
            with self.assertRaisesRegex(cross.ProvenanceError, field):
                self.load()
            row[field] = 1.

    def test_incomplete(self):
        for key, bad in (("status", "partial"), ("dry_run", True), ("runs", [])):
            old = self.report[key]
            self.report[key] = bad
            with self.assertRaises(cross.ProvenanceError):
                self.load()
            self.report[key] = old
        self.report["levels"][0]["free_dofs"] += 1
        with self.assertRaises(cross.ProvenanceError):
            self.load()


if __name__ == "__main__":
    unittest.main()
