"""Cross-section geometric properties: formulas, limits, integration, refusals."""

import dataclasses
from fractions import Fraction
import json
import math
from pathlib import Path
import sys
import unittest

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory.errors import ModelError  # noqa: E402
from catory.frame2d import FrameMember2D, solve_frame_2d  # noqa: E402
from catory.frame3d import FrameMember3D, solve_frame_3d  # noqa: E402
from catory.sections import (CrossSection, circle_section,  # noqa: E402
                             hollow_rectangle_section, i_beam_section,
                             rectangle_section, t_section, tube_section)
from catory.truss import TrussMember, solve_truss_2d  # noqa: E402


def rectangle_torsion(side_a, side_b):
    """Independent Saint-Venant rectangle torsion constant."""
    short, long = (side_a, side_b) if side_a <= side_b else (side_b, side_a)
    ratio = short / long
    if ratio <= 1e-18:
        return short ** 3 * long / 3.0
    argument = math.pi / (2.0 * ratio)
    total = math.fsum(
        math.tanh(n * argument) / n ** 5 for n in range(1, 4001, 2))
    return short ** 3 * long * (
        1.0 / 3.0 - (64.0 / math.pi ** 5) * ratio * total)


class SectionCase(unittest.TestCase):
    def assertClose(self, actual, expected, rel=1e-12, abs_tol=1e-15):
        self.assertTrue(
            math.isclose(actual, expected, rel_tol=rel, abs_tol=abs_tol),
            f"{actual!r} != {expected!r} (rel={rel}, abs={abs_tol})")

    def assertNormalPositive(self, value):
        self.assertIs(type(value), float)
        self.assertTrue(math.isfinite(value), value)
        self.assertGreaterEqual(value, sys.float_info.min)
        self.assertGreater(value, 0.0)

    def check_section(self, section, shape, height, width):
        self.assertIsInstance(section, CrossSection)
        self.assertEqual(section.shape, shape)
        for name in (
            "area_m2", "iy_m4", "iz_m4", "j_torsion_m4", "wy_el_m3",
            "wz_el_m3", "ry_m", "rz_m", "centroid_z_m", "height_m",
            "width_m",
        ):
            with self.subTest(field=name):
                self.assertNormalPositive(getattr(section, name))
        self.assertClose(section.height_m, height, rel=1e-14)
        self.assertClose(section.width_m, width, rel=1e-14)
        self.assertClose(
            section.ry_m, math.sqrt(section.iy_m4 / section.area_m2),
            rel=1e-14)
        self.assertClose(
            section.rz_m, math.sqrt(section.iz_m4 / section.area_m2),
            rel=1e-14)
        y_max = max(section.centroid_z_m,
                    section.height_m - section.centroid_z_m)
        self.assertClose(section.wy_el_m3, section.iy_m4 / y_max, rel=1e-14)
        self.assertClose(
            section.wz_el_m3, section.iz_m4 / (section.width_m / 2.0),
            rel=1e-14)


class TestRectangle(SectionCase):
    def test_exact_properties(self):
        b, h = 0.2, 0.4
        s = rectangle_section(width_m=b, height_m=h)
        self.check_section(s, "rectangle", h, b)
        self.assertClose(s.area_m2, b * h, rel=1e-15)
        self.assertClose(s.iy_m4, b * h ** 3 / 12.0, rel=1e-15)
        self.assertClose(s.iz_m4, h * b ** 3 / 12.0, rel=1e-15)
        self.assertClose(s.wy_el_m3, b * h ** 2 / 6.0, rel=1e-15)
        self.assertClose(s.wz_el_m3, h * b ** 2 / 6.0, rel=1e-15)
        self.assertClose(s.ry_m, h / math.sqrt(12.0), rel=1e-15)
        self.assertClose(s.rz_m, b / math.sqrt(12.0), rel=1e-15)
        self.assertClose(s.centroid_z_m, h / 2.0, rel=1e-15)
        # Height is the strong axis when h >= b.
        self.assertGreater(s.iy_m4, s.iz_m4)

    def test_square_saint_venant_torsion(self):
        side = 1.7
        s = rectangle_section(width_m=side, height_m=side)
        factor = s.j_torsion_m4 / side ** 4
        self.assertClose(factor, 0.140577014955155, rel=1e-12)
        terms = [
            math.tanh(n * math.pi / 2.0) / n ** 5
            for n in range(1, 20001, 2)
        ]
        expected = side ** 4 * (
            1.0 / 3.0 - (64.0 / math.pi ** 5) * math.fsum(terms))
        self.assertClose(s.j_torsion_m4, expected, rel=1e-13)

    def test_rectangle_torsion_aspect_ratio(self):
        b, h = 0.05, 0.2
        s = rectangle_section(width_m=b, height_m=h)
        a, long = b, h
        ratio = a / long
        total = math.fsum(
            math.tanh(n * math.pi * long / (2.0 * a)) / n ** 5
            for n in range(1, 4001, 2)
        )
        expected = a ** 3 * long * (
            1.0 / 3.0 - (64.0 / math.pi ** 5) * ratio * total)
        self.assertClose(s.j_torsion_m4, expected, rel=1e-12)

    def test_thin_strip_torsion_limit(self):
        b, h = 1e-3, 1.0
        s = rectangle_section(width_m=b, height_m=h)
        stripped = s.j_torsion_m4 / (h * b ** 3)
        self.assertClose(stripped, 1.0 / 3.0, rel=1e-3)
        terms = [
            math.tanh(n * math.pi * h / (2.0 * b)) / n ** 5
            for n in range(1, 101, 2)
        ]
        expected = b ** 3 * h * (
            1.0 / 3.0 - (64.0 / math.pi ** 5) * (b / h) * math.fsum(terms))
        self.assertClose(s.j_torsion_m4, expected, rel=1e-12)

    def test_orientation_is_order_independent(self):
        wide = rectangle_section(width_m=0.3, height_m=0.1)
        tall = rectangle_section(width_m=0.1, height_m=0.3)
        self.assertClose(wide.area_m2, tall.area_m2, rel=1e-15)
        self.assertClose(wide.iy_m4, tall.iz_m4, rel=1e-15)
        self.assertClose(wide.iz_m4, tall.iy_m4, rel=1e-15)
        self.assertClose(wide.j_torsion_m4, tall.j_torsion_m4, rel=1e-14)
        self.assertLess(wide.iy_m4, wide.iz_m4)


class TestHollowRectangle(SectionCase):
    def test_regular_geometry(self):
        b, h, t = 0.2, 0.4, 0.01
        s = hollow_rectangle_section(
            width_m=b, height_m=h, wall_thickness_m=t)
        self.check_section(s, "hollow_rectangle", h, b)
        bi, hi = b - 2 * t, h - 2 * t
        self.assertClose(s.area_m2, b * h - bi * hi, rel=1e-13)
        self.assertClose(s.iy_m4, (b * h ** 3 - bi * hi ** 3) / 12.0,
                         rel=1e-13)
        self.assertClose(s.iz_m4, (h * b ** 3 - hi * bi ** 3) / 12.0,
                         rel=1e-13)
        am = (b - t) * (h - t)
        pm = 2 * (b + h - 2 * t)
        self.assertClose(s.j_torsion_m4, 4 * am ** 2 * t / pm, rel=1e-13)
        self.assertClose(s.centroid_z_m, h / 2.0, rel=1e-15)

    def test_thin_wall_no_cancellation(self):
        b, h, t = 0.3, 0.5, 1e-10
        s = hollow_rectangle_section(
            width_m=b, height_m=h, wall_thickness_m=t)
        bf, hf, tf = Fraction(b), Fraction(h), Fraction(t)
        bi, hi = bf - 2 * tf, hf - 2 * tf
        expected_area = 2 * tf * (bf + hf - 2 * tf)
        expected_iy = (bf * hf ** 3 - bi * hi ** 3) / 12
        expected_iz = (hf * bf ** 3 - hi * bi ** 3) / 12
        am = (bf - tf) * (hf - tf)
        pm = 2 * (bf + hf - 2 * tf)
        expected_j = 4 * am ** 2 * tf / pm
        self.assertClose(s.area_m2, float(expected_area), rel=1e-14)
        self.assertClose(s.iy_m4, float(expected_iy), rel=1e-14)
        self.assertClose(s.iz_m4, float(expected_iz), rel=1e-14)
        self.assertClose(s.j_torsion_m4, float(expected_j), rel=1e-14)
        self.check_section(s, "hollow_rectangle", h, b)

    def test_invalid_walls(self):
        for kwargs in (
            dict(width_m=0.2, height_m=0.4, wall_thickness_m=0.1),
            dict(width_m=0.2, height_m=0.4, wall_thickness_m=0.2),
            dict(width_m=0.2, height_m=0.4, wall_thickness_m=0.25),
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ModelError):
                    hollow_rectangle_section(**kwargs)


class TestCircleAndTube(SectionCase):
    def test_circle_exact(self):
        d = 0.25
        s = circle_section(diameter_m=d)
        self.check_section(s, "circle", d, d)
        self.assertClose(s.area_m2, math.pi * d ** 2 / 4.0, rel=1e-15)
        self.assertClose(s.iy_m4, math.pi * d ** 4 / 64.0, rel=1e-15)
        self.assertClose(s.iz_m4, math.pi * d ** 4 / 64.0, rel=1e-15)
        self.assertEqual(s.iy_m4, s.iz_m4)
        self.assertClose(s.j_torsion_m4, math.pi * d ** 4 / 32.0,
                         rel=1e-15)
        self.assertClose(s.j_torsion_m4, 2.0 * s.iy_m4, rel=1e-15)
        self.assertClose(s.centroid_z_m, d / 2.0, rel=1e-15)
        self.assertClose(s.ry_m, d / 4.0, rel=1e-15)
        self.assertClose(s.wy_el_m3, math.pi * d ** 3 / 32.0, rel=1e-15)

    def test_tube_regular_geometry(self):
        d, t = 0.4, 0.02
        s = tube_section(outer_diameter_m=d, wall_thickness_m=t)
        self.check_section(s, "tube", d, d)
        inner = d - 2 * t
        area = math.pi * (d ** 2 - inner ** 2) / 4.0
        iy = math.pi * (d ** 4 - inner ** 4) / 64.0
        self.assertClose(s.area_m2, area, rel=1e-14)
        self.assertClose(s.iy_m4, iy, rel=1e-14)
        self.assertClose(s.iz_m4, iy, rel=1e-14)
        self.assertClose(s.j_torsion_m4, 2.0 * iy, rel=1e-14)
        self.assertClose(s.centroid_z_m, d / 2.0, rel=1e-15)

    def test_tube_thin_wall_against_exact_fraction(self):
        d, t = 1.0, 1e-10
        s = tube_section(outer_diameter_m=d, wall_thickness_m=t)
        df, tf = Fraction(d), Fraction(t)
        inner = df - 2 * tf
        expected_area = math.pi / 4.0 * float(4 * tf * (df - tf))
        expected_iy = math.pi / 64.0 * float(
            (df - inner) * (df + inner) * (df ** 2 + inner ** 2))
        self.assertClose(s.area_m2, expected_area, rel=1e-14)
        self.assertClose(s.iy_m4, expected_iy, rel=1e-14)
        self.assertClose(s.iz_m4, expected_iy, rel=1e-14)
        self.assertClose(s.j_torsion_m4, 2.0 * expected_iy, rel=1e-14)
        self.assertEqual(s.j_torsion_m4, 2.0 * s.iy_m4)
        # Naive D^4 - d^4 in float would lose about 7 digits here.
        naive = math.pi / 64.0 * (d ** 4 - (d - 2.0 * t) ** 4)
        self.assertFalse(math.isclose(naive, s.iy_m4, rel_tol=1e-10))

    def test_tube_invalid_walls(self):
        for t in (0.2, 0.25, 0.3):
            with self.subTest(t=t):
                with self.assertRaises(ModelError):
                    tube_section(outer_diameter_m=0.4, wall_thickness_m=t)


class TestIBeam(SectionCase):
    def test_exact_properties(self):
        h, bf, tw, tf = 0.4, 0.2, 0.01, 0.02
        s = i_beam_section(
            height_m=h, flange_width_m=bf,
            web_thickness_m=tw, flange_thickness_m=tf)
        self.check_section(s, "i_beam", h, bf)
        web_h = h - 2 * tf
        area = 2 * bf * tf + web_h * tw
        iy = 2 * (
            bf * tf ** 3 / 12.0
            + bf * tf * (h / 2.0 - tf / 2.0) ** 2
        ) + tw * web_h ** 3 / 12.0
        iz = (2 * tf * bf ** 3 + web_h * tw ** 3) / 12.0
        j = 2.0 * rectangle_torsion(bf, tf) + rectangle_torsion(tw, web_h)
        self.assertClose(s.area_m2, area, rel=1e-14)
        self.assertClose(s.iy_m4, iy, rel=1e-14)
        self.assertClose(s.iz_m4, iz, rel=1e-14)
        self.assertClose(s.j_torsion_m4, j, rel=1e-14)
        self.assertClose(s.centroid_z_m, h / 2.0, rel=1e-15)

    def test_thin_web_against_exact_fraction(self):
        h, bf, tw, tf = 0.4, 0.2, 0.2 * 1e-10, 0.02
        s = i_beam_section(
            height_m=h, flange_width_m=bf,
            web_thickness_m=tw, flange_thickness_m=tf)
        hf, bff, twf, tff = (
            Fraction(h), Fraction(bf), Fraction(tw), Fraction(tf))
        web_h = hf - 2 * tff
        expected_iy = 2 * (
            bff * tff ** 3 / 12
            + bff * tff * (hf / 2 - tff / 2) ** 2
        ) + twf * web_h ** 3 / 12
        expected_iz = (2 * tff * bff ** 3 + web_h * twf ** 3) / 12
        expected_j = (
            2.0 * rectangle_torsion(float(bff), float(tff))
            + rectangle_torsion(float(twf), float(web_h)))
        self.assertClose(s.iy_m4, float(expected_iy), rel=1e-14)
        self.assertClose(s.iz_m4, float(expected_iz), rel=1e-14)
        self.assertClose(s.j_torsion_m4, float(expected_j), rel=1e-14)

    def test_invalid_geometry(self):
        base = dict(height_m=0.4, flange_width_m=0.2,
                    web_thickness_m=0.01, flange_thickness_m=0.02)
        for name, value in (
            ("web_thickness_m", 0.2),
            ("web_thickness_m", 0.25),
            ("flange_thickness_m", 0.2),
            ("flange_thickness_m", 0.3),
        ):
            kwargs = dict(base)
            kwargs[name] = value
            with self.subTest(name=name, value=value):
                with self.assertRaises(ModelError):
                    i_beam_section(**kwargs)


class TestTSection(SectionCase):
    def test_centroid_and_parallel_axis(self):
        h, bf, tw, tf = 0.3, 0.12, 0.01, 0.02
        s = t_section(
            height_m=h, flange_width_m=bf,
            web_thickness_m=tw, flange_thickness_m=tf)
        self.check_section(s, "t_section", h, bf)
        web_h = h - tf
        a_flange = bf * tf
        a_web = tw * web_h
        area = a_flange + a_web
        y_flange = h - tf / 2.0
        y_web = web_h / 2.0
        centroid = (a_flange * y_flange + a_web * y_web) / area
        iy = (
            bf * tf ** 3 / 12.0
            + a_flange * (centroid - y_flange) ** 2
            + tw * web_h ** 3 / 12.0
            + a_web * (centroid - y_web) ** 2
        )
        iz = (tf * bf ** 3 + web_h * tw ** 3) / 12.0
        j = rectangle_torsion(bf, tf) + rectangle_torsion(tw, web_h)
        self.assertClose(s.area_m2, area, rel=1e-14)
        self.assertClose(s.centroid_z_m, centroid, rel=1e-14)
        self.assertClose(s.iy_m4, iy, rel=1e-13)
        self.assertClose(s.iz_m4, iz, rel=1e-14)
        self.assertClose(s.j_torsion_m4, j, rel=1e-14)
        self.assertClose(
            s.wy_el_m3, iy / max(centroid, h - centroid), rel=1e-13)
        self.assertGreater(s.centroid_z_m, h / 2.0)

    def test_centroid_matches_closed_form(self):
        h, bf, tw, tf = 0.3, 0.12, 0.01, 0.02
        s = t_section(
            height_m=h, flange_width_m=bf,
            web_thickness_m=tw, flange_thickness_m=tf)
        a_f, a_w = bf * tf, tw * (h - tf)
        expected = (a_f * (h - tf / 2.0)
                    + a_w * (h - tf) / 2.0) / (a_f + a_w)
        self.assertClose(s.centroid_z_m, expected, rel=1e-14)

    def test_invalid_geometry(self):
        base = dict(height_m=0.3, flange_width_m=0.12,
                    web_thickness_m=0.01, flange_thickness_m=0.02)
        for name, value in (
            ("web_thickness_m", 0.12),
            ("web_thickness_m", 0.13),
            ("flange_thickness_m", 0.3),
            ("flange_thickness_m", 0.35),
        ):
            kwargs = dict(base)
            kwargs[name] = value
            with self.subTest(name=name, value=value):
                with self.assertRaises(ModelError):
                    t_section(**kwargs)
        # A thick flange with a shorter web is still geometrically valid.
        valid = t_section(
            height_m=0.3, flange_width_m=0.12,
            web_thickness_m=0.01, flange_thickness_m=0.25)
        self.check_section(valid, "t_section", 0.3, 0.12)


class TestTorsionPhysAndExtremeScales(SectionCase):
    def assertTorsionBound(self, section):
        self.assertGreater(section.j_torsion_m4, 0.0)
        self.assertLessEqual(
            section.j_torsion_m4,
            (section.iy_m4 + section.iz_m4) * (1.0 + 1e-12))

    def test_thick_web_i_beam_and_t_section_torsion(self):
        kwargs = dict(
            height_m=1.0, flange_width_m=1.0,
            web_thickness_m=0.99, flange_thickness_m=0.01)
        square = rectangle_section(width_m=1.0, height_m=1.0)
        for factory in (i_beam_section, t_section):
            with self.subTest(factory=factory.__name__):
                s = factory(**kwargs)
                self.assertGreater(s.j_torsion_m4, 0.0)
                self.assertLessEqual(
                    s.j_torsion_m4, s.iy_m4 + s.iz_m4)
                self.assertLessEqual(
                    s.j_torsion_m4, square.j_torsion_m4)
                self.assertClose(
                    s.j_torsion_m4, 0.135, rel=5e-2)

    def test_torsion_bound_over_extreme_aspect_ratios(self):
        cases = []
        for short, long in (
            (1e-4, 1.0), (1.0, 1e-4), (0.5, 1.0), (1.0, 1.0),
            (1e-3, 1e3),
        ):
            cases.append(("rectangle", rectangle_section, dict(
                width_m=short, height_m=long)))
            cases.append(("circle", circle_section, dict(
                diameter_m=long)))
            for t_factor in (1e-4, 0.1, 0.49):
                t = min(short, long) * t_factor
                cases.append(("hollow_rectangle", hollow_rectangle_section,
                              dict(width_m=short, height_m=long,
                                   wall_thickness_m=t)))
                cases.append(("tube", tube_section, dict(
                    outer_diameter_m=short, wall_thickness_m=t)))
            for h_ratio in (1e-3, 1.0, 1e3):
                height = short * h_ratio
                for bf_ratio in (1e-3, 1.0, 1e3):
                    bf = short * bf_ratio
                    for tw_factor in (1e-4, 0.99):
                        for tf_factor in (1e-4,):
                            args = dict(
                                height_m=height, flange_width_m=bf,
                                web_thickness_m=bf * tw_factor,
                                flange_thickness_m=height * tf_factor)
                            cases.append(("i_beam", i_beam_section, args))
                            args_t = dict(args)
                            args_t["flange_thickness_m"] = (
                                height * 0.49)
                            cases.append(("t_section", t_section, args_t))
        for shape, factory, kwargs in cases:
            with self.subTest(shape=shape, kwargs=kwargs):
                s = factory(**kwargs)
                self.assertTorsionBound(s)

    def test_extreme_tiny_wall_ratios_are_representable(self):
        diameter = 1e10
        wall = 1e-300
        s = tube_section(
            outer_diameter_m=diameter, wall_thickness_m=wall)
        self.check_section(s, "tube", diameter, diameter)
        df, tf = Fraction(diameter), Fraction(wall)
        inner = df - 2 * tf
        expected_area = math.pi / 4.0 * float(4 * tf * (df - tf))
        expected_iy = math.pi / 64.0 * float(
            (df - inner) * (df + inner) * (df ** 2 + inner ** 2))
        self.assertClose(s.area_m2, expected_area, rel=1e-13)
        self.assertClose(s.iy_m4, expected_iy, rel=1e-13)
        self.assertClose(s.iz_m4, expected_iy, rel=1e-13)
        self.assertClose(s.j_torsion_m4, 2.0 * expected_iy, rel=1e-13)
        self.assertTorsionBound(s)

        side = 1e10
        box = hollow_rectangle_section(
            width_m=side, height_m=side, wall_thickness_m=wall)
        self.check_section(box, "hollow_rectangle", side, side)
        bf, hf, tf = Fraction(side), Fraction(side), Fraction(wall)
        bi, hi = bf - 2 * tf, hf - 2 * tf
        expected_area = 2 * tf * (bf + hf - 2 * tf)
        expected_iy = (bf * hf ** 3 - bi * hi ** 3) / 12
        expected_iz = (hf * bf ** 3 - hi * bi ** 3) / 12
        am = (bf - tf) * (hf - tf)
        pm = 2 * (bf + hf - 2 * tf)
        expected_j = 4 * am ** 2 * tf / pm
        self.assertClose(box.area_m2, float(expected_area), rel=1e-13)
        self.assertClose(box.iy_m4, float(expected_iy), rel=1e-13)
        self.assertClose(box.iz_m4, float(expected_iz), rel=1e-13)
        self.assertClose(box.j_torsion_m4, float(expected_j), rel=1e-13)
        self.assertTorsionBound(box)


class TestIntegrationWithSolvers(SectionCase):
    def test_frame_2d_cantilever(self):
        length = 2.0
        young = 210e9
        load = 1500.0
        section = rectangle_section(width_m=0.05, height_m=0.10)
        result = solve_frame_2d(
            [(0.0, 0.0), (length, 0.0)],
            [FrameMember2D(0, 1, young, section.area_m2, section.iz_m4)],
            fixed_dofs={(0, "x"): 0.0, (0, "y"): 0.0, (0, "rz"): 0.0},
            nodal_forces={(1, "y"): load},
        )
        self.assertClose(
            result.displacements[1][1],
            load * length ** 3 / (3.0 * young * section.iz_m4),
            rel=1e-11)
        self.assertClose(
            result.displacements[1][2],
            load * length ** 2 / (2.0 * young * section.iz_m4),
            rel=1e-11)
        self.assertLessEqual(result.relative_residual, 1e-10)

    def test_frame_3d_with_section_properties(self):
        length = 2.0
        young = 210e9
        shear = 80e9
        section = i_beam_section(
            height_m=0.20, flange_width_m=0.10,
            web_thickness_m=0.008, flange_thickness_m=0.012)
        member = FrameMember3D(
            0, 1, young, shear, section.area_m2,
            section.iy_m4, section.iz_m4, section.j_torsion_m4)
        fixed = {(0, axis): 0.0 for axis in range(6)}

        axial = solve_frame_3d(
            [(0.0, 0.0, 0.0), (length, 0.0, 0.0)], [member],
            fixed_dofs=fixed, nodal_forces={(1, "x"): 1000.0})
        self.assertClose(
            axial.displacements[1][0],
            1000.0 * length / (young * section.area_m2), rel=1e-11)

        in_y = solve_frame_3d(
            [(0.0, 0.0, 0.0), (length, 0.0, 0.0)], [member],
            fixed_dofs=fixed, nodal_forces={(1, "y"): 1000.0})
        self.assertClose(
            in_y.displacements[1][1],
            1000.0 * length ** 3 / (3.0 * young * section.iz_m4),
            rel=1e-11)
        self.assertClose(
            in_y.displacements[1][5],
            1000.0 * length ** 2 / (2.0 * young * section.iz_m4),
            rel=1e-11)

        in_z = solve_frame_3d(
            [(0.0, 0.0, 0.0), (length, 0.0, 0.0)], [member],
            fixed_dofs=fixed, nodal_forces={(1, "z"): 1000.0})
        self.assertClose(
            in_z.displacements[1][2],
            1000.0 * length ** 3 / (3.0 * young * section.iy_m4),
            rel=1e-11)
        self.assertClose(
            in_z.displacements[1][4],
            -1000.0 * length ** 2 / (2.0 * young * section.iy_m4),
            rel=1e-11)

        torsion = solve_frame_3d(
            [(0.0, 0.0, 0.0), (length, 0.0, 0.0)], [member],
            fixed_dofs=fixed, nodal_forces={(1, "rx"): 1000.0})
        self.assertClose(
            torsion.displacements[1][3],
            1000.0 * length / (shear * section.j_torsion_m4),
            rel=1e-11)

    def test_truss_member_area(self):
        length = 3.0
        young = 70e9
        load = 5000.0
        section = hollow_rectangle_section(
            width_m=0.1, height_m=0.1, wall_thickness_m=0.005)
        result = solve_truss_2d(
            [(0.0, 0.0), (length, 0.0)],
            [TrussMember(0, 1, young, section.area_m2)],
            fixed_dofs=[(0, "x"), (0, "y"), (1, "y")],
            nodal_forces={(1, "x"): load},
        )
        self.assertClose(
            result.displacements[1][0],
            load * length / (young * section.area_m2), rel=1e-11)


class TestValidationAndHardening(SectionCase):
    def test_invalid_dimensions(self):
        bad_values = (
            0.0, -0.0, -1.0, float("nan"), float("inf"), float("-inf"),
            True, False, "1.0", None, 1 + 2j,
        )
        for value in bad_values:
            with self.subTest(factory="rectangle", value=repr(value)):
                with self.assertRaises(ModelError):
                    rectangle_section(width_m=value, height_m=1.0)
                with self.assertRaises(ModelError):
                    rectangle_section(width_m=1.0, height_m=value)
            with self.subTest(factory="circle", value=repr(value)):
                with self.assertRaises(ModelError):
                    circle_section(diameter_m=value)
            with self.subTest(factory="tube wall", value=repr(value)):
                with self.assertRaises(ModelError):
                    tube_section(
                        outer_diameter_m=1.0, wall_thickness_m=value)

    def test_overflow_and_underflow_refused(self):
        for name, call in (
            ("rectangle huge", lambda: rectangle_section(
                width_m=1e100, height_m=1e100)),
            ("rectangle tiny", lambda: rectangle_section(
                width_m=1e-100, height_m=1e-100)),
            ("circle huge", lambda: circle_section(diameter_m=1e100)),
            ("circle tiny", lambda: circle_section(diameter_m=1e-100)),
            ("hollow huge", lambda: hollow_rectangle_section(
                width_m=1e100, height_m=2e100, wall_thickness_m=4e99)),
            ("hollow tiny", lambda: hollow_rectangle_section(
                width_m=1e-100, height_m=2e-100, wall_thickness_m=1e-110)),
            ("tube huge", lambda: tube_section(
                outer_diameter_m=1e100, wall_thickness_m=4e99)),
            ("tube tiny", lambda: tube_section(
                outer_diameter_m=1e-100, wall_thickness_m=1e-110)),
            ("i-beam huge", lambda: i_beam_section(
                height_m=1e100, flange_width_m=1e100,
                web_thickness_m=1e99, flange_thickness_m=1e99)),
            ("t-section tiny", lambda: t_section(
                height_m=1e-100, flange_width_m=1e-100,
                web_thickness_m=1e-110, flange_thickness_m=1e-110)),
        ):
            with self.subTest(case=name):
                with self.assertRaises(ModelError):
                    call()

    def test_subnormal_underflow_refused(self):
        with self.assertRaises(ModelError):
            rectangle_section(width_m=1e-160, height_m=1e-160)
        with self.assertRaises(ModelError):
            circle_section(diameter_m=1e-160)

    def test_moderate_extreme_scale_has_ratio_consistency(self):
        base = rectangle_section(width_m=0.2, height_m=0.4)
        factor = 1e20
        scaled = rectangle_section(
            width_m=0.2 * factor, height_m=0.4 * factor)
        self.assertClose(scaled.area_m2 / base.area_m2,
                         factor ** 2, rel=1e-13)
        self.assertClose(scaled.iy_m4 / base.iy_m4,
                         factor ** 4, rel=1e-13)
        self.assertClose(scaled.j_torsion_m4 / base.j_torsion_m4,
                         factor ** 4, rel=1e-13)
        self.assertClose(scaled.wy_el_m3 / base.wy_el_m3,
                         factor ** 3, rel=1e-13)
        self.assertClose(scaled.ry_m / base.ry_m, factor, rel=1e-13)
        self.assertClose(scaled.centroid_z_m / base.centroid_z_m,
                         factor, rel=1e-13)

    def test_strict_json_and_immutability(self):
        section = rectangle_section(width_m=0.2, height_m=0.4)
        data = section.to_dict()
        self.assertEqual(set(data), {
            "shape", "area_m2", "iy_m4", "iz_m4", "j_torsion_m4",
            "wy_el_m3", "wz_el_m3", "ry_m", "rz_m", "centroid_z_m",
            "height_m", "width_m",
        })
        self.assertEqual(data["shape"], "rectangle")
        encoded = json.dumps(data, allow_nan=False, sort_keys=True)
        self.assertEqual(json.loads(encoded), data)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            section.area_m2 = 1.0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            section.shape = "circle"

    def test_tampered_section_rejected_by_to_dict(self):
        cases = (
            ("area_m2", float("nan")),
            ("iy_m4", float("inf")),
            ("iz_m4", float("-inf")),
            ("j_torsion_m4", True),
            ("wy_el_m3", 1),
            ("wz_el_m3", 10 ** 400),
            ("ry_m", -1.0),
            ("rz_m", 0.0),
            ("centroid_z_m", 1e-320),
            ("height_m", 1e-320),
            ("width_m", float("nan")),
            ("shape", "hexagon"),
        )
        for name, value in cases:
            with self.subTest(field=name, value=repr(value)):
                section = rectangle_section(width_m=0.2, height_m=0.4)
                object.__setattr__(section, name, value)
                with self.assertRaises(ModelError):
                    section.to_dict()

    def test_direct_construction_validation(self):
        good = rectangle_section(width_m=0.2, height_m=0.4).to_dict()
        with self.assertRaises(ModelError):
            CrossSection(**{**good, "area_m2": float("nan")})
        with self.assertRaises(ModelError):
            CrossSection(**{**good, "centroid_z_m": 0.9})
        with self.assertRaises(ModelError):
            CrossSection(**{**good, "shape": "unknown"})
        with self.assertRaises(ModelError):
            CrossSection(**{**good, "area_m2": True})

    def test_public_exports(self):
        for name in (
            "CrossSection", "rectangle_section", "hollow_rectangle_section",
            "circle_section", "tube_section", "i_beam_section",
            "t_section",
        ):
            with self.subTest(name=name):
                self.assertTrue(hasattr(catory, name), name)
                self.assertIn(name, catory.__all__)
                self.assertIs(
                    getattr(catory, name), globals()[name])


if __name__ == "__main__":
    unittest.main()
