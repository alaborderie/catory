"""Checks on the information allowed to enter the one-parameter fit."""

import math
import sys
import unittest
from unittest.mock import patch
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
sys.path.insert(0, str(PACKAGE / "studies" / "notched_beam"))
import catory  # noqa: E402
import peak_fit  # noqa: E402
from peak_fit import fit  # noqa: E402


class PeakFit(unittest.TestCase):
    def setUp(self):
        meta = dict(specimen="Ep134", role="calibration")
        self.record = dict(**meta, samples=[[0.], [2.], [1.]])
        self.reference = dict(**meta, at2=(100., .01, 1e-5), history=[
            dict(force_N=f, travel_m=t) for f, t in zip((1., 5., 3.), (.01, .02, .03))])

    def test_scale_and_square(self):
        result = fit(self.record, self.reference)
        self.assertAlmostEqual(result["scale"], .4)
        self.assertAlmostEqual(result["gc_J_m2"], 16.)
        self.assertAlmostEqual(result["travel_m"], .012)

    def test_controls_excluded_from_either_argument(self):
        for item in (self.record, self.reference):
            for key, value in (("role", "same_size_check"), ("specimen", "Ep121")):
                old = item[key]
                item[key] = value
                with self.assertRaisesRegex(ValueError, "Ep134"):
                    fit(self.record, self.reference)
                item[key] = old

    def test_positive_interior_peak_required(self):
        for values in ((1., 2., 2.), (2., 1., 0.), (0., math.nan, 0.), (-2., 0., -1.)):
            record = dict(self.record, samples=[[v] for v in values])
            with self.assertRaisesRegex(ValueError, "peak"):
                fit(record, self.reference)

    def test_controls_share_frozen_parameters_and_fail_without_metrics(self):
        def extract(archive, specimen):
            if specimen == "Ep134":
                return dict(self.record, archive_sha256="test")
            return dict(specimen=specimen, role="control")

        for pcg in (True, False):
            with self.subTest(pcg=pcg), patch.object(peak_fit, "extract", extract), \
                    patch.object(peak_fit, "run_case") as solve, \
                    patch.object(peak_fit, "summarize", return_value={"solved": True}):
                solve.side_effect = [self.reference, {}, {}, catory.SolveFailed("limit")]
                result = peak_fit.study("archive", None, 45, pcg)
                self.assertEqual(len(result["cases"]), 3)
                failure = result["cases"][-1]
                self.assertEqual(failure, dict(specimen="Ep121", role="control",
                                               solved=False, method="pcg" if pcg else "direct",
                                               failure="limit"))
                calls = solve.call_args_list[1:]
                self.assertEqual([call.args[0]["specimen"] for call in calls],
                                 ["Ep134", "Ep235", "Ep121"])
                self.assertEqual([call.kwargs["direct"] for call in calls], [True, True, not pcg])
                for call in calls:
                    self.assertAlmostEqual(call.args[1], 16.)
                    self.assertAlmostEqual(call.args[2], .012)

    def test_bad_output_is_never_a_failed_control(self):
        with patch.object(peak_fit, "extract", return_value=dict(self.record, archive_sha256="test")), \
                patch.object(peak_fit, "run_case") as solve, \
                patch.object(peak_fit, "summarize", return_value={"solved": True}):
            solve.side_effect = [self.reference, {}, catory.OutputError("malformed history")]
            with self.assertRaises(catory.OutputError):
                peak_fit.study("archive", None, 45, False)
