"""Synthetic checks for the standalone notched beam HTML animation.

These tests never start a solver or a server.  They validate the generated
document, embedded payload, input rejection and script escaping on a tiny
hand-built mesh.
"""

import copy
import json
import re
import sys
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE / "studies" / "notched_beam"))
import animation  # noqa: E402

# Small notched beam: a 0.4 m x 0.1 m beam with a centred 0.04 m x 0.04 m
# rectangular notch open at the bottom.  Six triangles, ten points.
POINTS = [
    (-0.20, 0.00), (-0.02, 0.00), (0.02, 0.00), (0.20, 0.00),
    (-0.20, 0.10), (-0.02, 0.04), (0.02, 0.04), (0.20, 0.10),
    (-0.02, 0.10), (0.02, 0.10),
]
CELLS = [
    (0, 1, 5), (0, 5, 4),
    (2, 3, 7), (2, 7, 6),
    (5, 6, 9), (5, 9, 8),
]


def damage_profile(peak):
    values = [0.0] * len(POINTS)
    values[5] = peak
    values[6] = 0.5 * peak
    values[8] = 0.25 * peak
    values[9] = 0.75 * peak
    values[4] = 0.1 * peak
    values[7] = 0.1 * peak
    return values


def history():
    return [
        dict(
            travel_m=1.0e-6, force_N=120.0, cmod_m=0.5e-6,
            elastic_J=0.000060, fracture_J=0.000001,
            work_trapezoid_J=0.000061, damage=damage_profile(0.0),
        ),
        dict(
            travel_m=5.0e-6, force_N=600.0, cmod_m=2.5e-6,
            elastic_J=0.001500, fracture_J=0.000200,
            work_trapezoid_J=0.001700, damage=damage_profile(0.4),
        ),
        dict(
            travel_m=10.0e-6, force_N=900.0, cmod_m=4.0e-6,
            elastic_J=0.003000, fracture_J=0.001000,
            work_trapezoid_J=0.004000, damage=damage_profile(1.0),
        ),
    ]


def extract_payload(document):
    marker = '<script id="payload" type="application/json">'
    start = document.index(marker) + len(marker)
    end = document.index("</script>", start)
    return document[start:end]


class RenderDocument(unittest.TestCase):
    def test_optional_platen_readout(self):
        rows = history()
        for row in rows:
            row["pad_gap_m"] = [0., 0.]
        rows[-1]["pad_gap_m"][0] = 1.25e-6
        document = animation.render(POINTS, CELLS, rows)
        self.assertIn("2/2 · 0.000 µm", document)
        last = json.loads(extract_payload(document))["history"][-1]
        self.assertEqual(last["pad_closed"], 1)
        self.assertEqual(last["max_gap_um"], 1.25)
        for gaps in ([], [0.], [0., -1.], [0., float("nan")]):
            rows[-1]["pad_gap_m"] = gaps
            with self.assertRaises(ValueError):
                animation.render(POINTS, CELLS, rows)
        del rows[-1]["pad_gap_m"]
        with self.assertRaises(ValueError):
            animation.render(POINTS, CELLS, rows)

    def test_renders_standalone_english_html(self):
        document = animation.render(POINTS, CELLS, history())
        self.assertIsInstance(document, str)
        self.assertTrue(document.startswith("<!DOCTYPE html>"))
        self.assertIn('<html lang="en">', document)
        for text in (
            "Notched beam damage animation",
            "Undeformed notched beam",
            "equal x/y scale",
            "mean of its three nodal damage values",
            "Damage",
            "Force (kN)",
            "CMOD (µm)",
            "Prescribed displacement (µm)",
            "Elastic energy (J)",
            "Fracture energy (J)",
            "Trapezoidal work (J)",
            "Maximum nodal damage",
            "Illustrative simulation only",
            "no fracture or rupture validation",
            "Play",
            "Previous step",
            "Next step",
        ):
            self.assertIn(text, document, text)
        for tick in (">0<", ">0.25<", ">0.5<", ">0.75<", ">1<"):
            self.assertIn(tick, document)

    def test_controls_and_synchronisation_hooks_present(self):
        document = animation.render(POINTS, CELLS, history())
        for control in (
            'id="beamCanvas"',
            'id="curveCanvas"',
            'id="playButton"',
            'id="prevButton"',
            'id="nextButton"',
            'id="stepSlider"',
            'type="range" min="0" max="2" step="1" value="0"',
            'id="xAxis"',
            'value="cmod"',
            'value="travel"',
        ):
            self.assertIn(control, document, control)
        for script_hook in (
            "setIndex", "drawBeam", "drawCurve", "updateReadouts",
            "startPlayback", "stopPlayback", "setInterval", "clearInterval",
            "Pause", "curveCanvas.addEventListener(\"click\"",
        ):
            self.assertIn(script_hook, document, script_hook)

    def test_no_external_resources_or_network_calls(self):
        document = animation.render(POINTS, CELLS, history())
        lowered = document.lower()
        for forbidden in (
            "http://", "https://", "<link", "src=", "@import", "url(",
            "fetch(", "xmlhttprequest", "websocket", "import(",
            "cdn.", "googleapis", "font-face",
        ):
            self.assertNotIn(forbidden, lowered, forbidden)
        self.assertEqual(document.count("<script"), 2)
        self.assertEqual(document.count("</script>"), 2)

    def test_payload_roundtrip_and_initial_readouts(self):
        frames = history()
        document = animation.render(POINTS, CELLS, frames)
        payload = json.loads(extract_payload(document))
        self.assertEqual(
            payload["points"],
            [[float(x), float(y)] for x, y in POINTS],
        )
        self.assertEqual(
            payload["cells"],
            [list(cell) for cell in CELLS],
        )
        self.assertEqual(len(payload["history"]), len(frames))
        for got, expected in zip(payload["history"], frames):
            for key in ("travel_m", "force_N", "cmod_m", "elastic_J",
                        "fracture_J", "work_trapezoid_J"):
                self.assertEqual(got[key], expected[key])
            self.assertEqual(got["damage"], expected["damage"])
        self.assertEqual(
            [stop["t"] for stop in payload["colormap"]],
            [0.0, 0.25, 0.5, 0.75, 1.0],
        )
        self.assertIn('id="indForce">0.120<', document)
        self.assertIn('id="indCmod">0.500<', document)
        self.assertIn('id="indTravel">1.000<', document)
        self.assertIn('id="indElastic">0.000060<', document)
        self.assertIn('id="indFracture">0.000001<', document)
        self.assertIn('id="indWork">0.000061<', document)
        self.assertIn('id="indMaxDamage">0.0000<', document)
        self.assertIn("Step 1 of 3", document)
        self.assertNotRegex(document, r"__[A-Z]+__")

    def test_single_frame_history(self):
        document = animation.render(POINTS, CELLS, history()[:1])
        self.assertIn("Step 1 of 1", document)
        self.assertIn('max="0"', document)

    def test_deterministic_and_extreme_damage_values(self):
        frames = history()
        first = animation.render(POINTS, CELLS, frames)
        second = animation.render(POINTS, CELLS, frames)
        self.assertEqual(first, second)
        for value in (0.0, 1.0):
            frame = history()[0]
            frame["damage"] = [value] * len(POINTS)
            document = animation.render(POINTS, CELLS, [frame])
            self.assertEqual(len(json.loads(extract_payload(document))["points"]),
                             len(POINTS))

    def test_accepts_tuples_extra_fields_and_preserves_inputs(self):
        frames = history()
        frames[0]["left_N"] = 60.0
        frames[1]["maximum_at_m"] = (-0.02, 0.04)
        points = tuple(tuple(point) for point in POINTS)
        cells = tuple(tuple(cell) for cell in CELLS)
        snapshot = copy.deepcopy(frames)
        document = animation.render(points, cells, tuple(frames))
        self.assertEqual(frames, snapshot)
        payload = json.loads(extract_payload(document))
        self.assertNotIn("left_N", payload["history"][0])
        self.assertNotIn("maximum_at_m", payload["history"][1])
        integer_points = [(0, 0), (1, 0), (0, 1)]
        integer_frame = dict(
            travel_m=0, force_N=0, cmod_m=0, elastic_J=0,
            fracture_J=0, work_trapezoid_J=0, damage=(0, 1, 0),
        )
        self.assertIn("<!DOCTYPE html>",
                      animation.render(integer_points, [(0, 1, 2)],
                                       [integer_frame]))


class InputValidation(unittest.TestCase):
    def good_history(self):
        return history()

    def assert_rejected(self, points=POINTS, cells=CELLS, frames=None):
        if frames is None:
            frames = self.good_history()
        with self.assertRaises(ValueError):
            animation.render(points, cells, frames)

    def test_bad_points(self):
        for bad in (
            [], [(0, 0), (1, 0)], "abc", None, 5,
            [(0, 0), (1, 0), (0, float("nan"))],
            [(0, 0), (1, 0), (0, float("inf"))],
            [(0, 0), (1, 0), (True, 0)],
            [(0, 0), (1, 0), (0, "1")],
            [(0, 0), (1, 0), (0, 0, 0)],
            [(0, 0), (1, 0), 5],
            [(0, 0), (1, 0), {"x": 0, "y": 1}],
        ):
            with self.subTest(points=bad):
                self.assert_rejected(points=bad)

    def test_bad_cells(self):
        for bad in (
            [], [(0, 1)], [(0, 1, 2, 3)], "01",
            [(0, 1, -1)], [(0, 1, 10)], [(0, 1, 1)],
            [(0, 1, True)], [(0, 1, 2.0)], [(0, 1, "2")],
            None, 3,
        ):
            with self.subTest(cells=bad):
                self.assert_rejected(cells=bad)

    def test_bad_history_structure_and_fields(self):
        frame = history()[0]
        self.assert_rejected(frames=[])
        self.assert_rejected(frames="abc")
        self.assert_rejected(frames=[5])
        for field in ("travel_m", "force_N", "cmod_m", "elastic_J",
                      "fracture_J", "work_trapezoid_J", "damage"):
            missing = copy.deepcopy(frame)
            del missing[field]
            with self.subTest(missing=field):
                self.assert_rejected(frames=[missing])
        for field in ("travel_m", "force_N", "cmod_m", "elastic_J",
                      "fracture_J", "work_trapezoid_J"):
            for bad in (float("nan"), float("inf"), -float("inf"),
                        True, "1", None):
                broken = copy.deepcopy(frame)
                broken[field] = bad
                with self.subTest(field=field, value=bad):
                    self.assert_rejected(frames=[broken])

    def test_bad_damage(self):
        frame = history()[0]
        for bad in (
            [0.0] * (len(POINTS) - 1),
            [0.0] * (len(POINTS) + 1),
            "not-a-list",
            None,
            [0.0] * len(POINTS),  # replaced below for non-numeric tests
        ):
            broken = copy.deepcopy(frame)
            broken["damage"] = bad
            if isinstance(bad, list) and len(bad) == len(POINTS):
                broken["damage"][0] = float("nan")
            with self.subTest(damage=bad):
                self.assert_rejected(frames=[broken])
        for bad_value in (float("nan"), float("inf"), -0.01, 1.01, True, "0"):
            broken = copy.deepcopy(frame)
            broken["damage"][0] = bad_value
            with self.subTest(value=bad_value):
                self.assert_rejected(frames=[broken])


class SafeSerialization(unittest.TestCase):
    def test_script_escaping_helpers(self):
        raw = {"text": "</script><&>\u2028\u2029"}
        encoded = animation._safe_json(raw)
        for dangerous in ("<", ">", "&", "\u2028", "\u2029"):
            self.assertNotIn(dangerous, encoded)
        self.assertIn("\\u003c/script\\u003e", encoded)
        self.assertEqual(json.loads(encoded), raw)
        with self.assertRaises(ValueError):
            animation._safe_json({"value": float("nan")})

    def test_payload_cannot_close_script(self):
        document = animation.render(POINTS, CELLS, history())
        payload = extract_payload(document)
        self.assertNotIn("</script", payload.lower())
        self.assertNotIn("<", payload)
        self.assertNotIn(">", payload)
        markers = re.findall(r"__[A-Z]+__", document)
        self.assertEqual(markers, [])


if __name__ == "__main__":
    unittest.main()
