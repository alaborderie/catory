"""Light offline tests for the minimal-history replay lot."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import generate_minimal as generator  # noqa: E402
import replay  # noqa: E402

parent = generator.parent


def find_keys(value, target):
    found = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key == target:
                found.append(key)
            found.extend(find_keys(item, target))
    elif isinstance(value, list):
        for item in value:
            found.extend(find_keys(item, target))
    return found


def source_case(specimen, *, method="direct", h_m=0.01, role=None,
                gc=9.51638246386917):
    row = {
        "force_N": 100.0,
        "cmod_m": 1e-6,
        "travel_m": 1e-6,
        "left_N": 50.0,
        "right_N": 50.0,
        "tensile_pad_N": 0.0,
        "max_damage": 0.1,
        "pad_gap_m": [0.0, 0.0],
        "work_trapezoid_J": 1e-4,
        "elastic_J": 5e-5,
        "fracture_J": 1e-5,
        "work_gap_J": 4e-5,
        "mechanical_residual": 1e-11,
        "damage_residual": 1e-11,
        "force_imbalance_N": 0.0,
        "gap_rel_stored": 4e-5 / 6e-5,
    }
    return {
        "specimen": specimen,
        "role": role or parent.EXPECTED_ROLES[specimen],
        "geometry_m": parent._expected_geometry(specimen),
        "h_m": h_m,
        "spectral": True,
        "at2": [gc, 0.01, 1e-5],
        "method": method,
        "requested_width_m": 0.02,
        "bilateral_loading": False,
        "history": [copy.deepcopy(row), copy.deepcopy(row)],
        "points": [[0.0, 0.0], [1.0, 0.0]],
        "cells": [[0, 1, 0]],
        "illustrative": True,
    }


def source_fit():
    return {
        "archive_sha256": parent.SHA256,
        "parameters": {
            "scale": 0.308, "gc_J_m2": 9.516, "travel_m": 3.084e-5,
            "extra": 1.0,
        },
        "cases": [
            {
                "specimen": "Ep134", "role": "calibration", "solved": True,
                "predicted_peak_N": 1712.0, "observed_peak_N": 1712.59,
                "observed_cmod_at_peak_m": 4.97e-5,
                "metrics": {"bias_N": -435.0, "rms_N": 769.8},
                "extra": "ignored",
            },
            {"specimen": "Ep235", "role": "same_size_check"},
        ],
        "extra": True,
    }


class ReplayTests(unittest.TestCase):
    def assert_invalid(self, function, *args, **kwargs):
        with self.assertRaises(ValueError):
            function(*args, **kwargs)

    def test_committed_minimal_file_links_and_clean_payload(self):
        path = replay.MINIMAL_PATH
        self.assertEqual(parent._sha256_file(path), replay.MINIMAL_SHA256)
        text = path.read_text()
        for forbidden in ('"/tmp', '"/home', '"samples"', '"points"',
                          '"cells"', '"damage"', '"member"'):
            self.assertNotIn(forbidden, text)
        bundle = replay.load_minimal()
        manifest, results = replay._validate_provenance_results(
            replay.PROVENANCE_PATH, replay.RESULTS_PATH)
        self.assertTrue(
            replay.validate_minimal_bundle(bundle, manifest, results))
        self.assertEqual(bundle["schema"], generator.SCHEMA)
        self.assertEqual(bundle["archive_sha256"], parent.SHA256)
        self.assertEqual(bundle["provenance_manifest_sha256"],
                         results["inputs"]["provenance_manifest_sha256"])
        self.assertEqual(set(bundle["entries"]),
                         set(parent.PROVENANCE_EXTERNAL_KEYS))
        self.assertEqual(len(bundle["entries"]), 10)
        self.assertEqual(bundle["schema"], generator.SCHEMA)
        self.assertEqual(set(bundle["extractor"]),
                         set(generator.EXTRACTOR_FIELDS))
        self.assertEqual(bundle["extractor"]["script_sha256"],
                         parent._sha256_file(Path(generator.__file__)))
        self.assertEqual(bundle["extractor"]["raw_source_sha256_field"],
                         "source_file_sha256")
        self.assertEqual(bundle["extractor"]["extract_payload_sha256_field"],
                         "payload_sha256")
        self.assertEqual(bundle["linked_committed_h8"]["provenance_key"],
                         "Ep121-h8-direct")
        self.assertEqual(parent._sha256_file(replay.H8_PATH),
                         bundle["linked_committed_h8"]["sha256"])
        for key, entry in bundle["entries"].items():
            provenance = manifest["inputs"][key]
            self.assertEqual(entry["source_file_sha256"],
                             provenance["sha256"])
            self.assertEqual(entry["solver_sha256"],
                             provenance["solver_sha256"])
            self.assertEqual(entry["payload_sha256"],
                             generator.payload_sha256(entry["payload"]))
            if key != "fit-report":
                self.assertEqual(set(entry["payload"]["history"][0]),
                                 set(parent.FULL_HISTORY_FIELDS))
            for forbidden in ("samples", "points", "cells", "damage"):
                self.assertEqual(
                    find_keys(entry["payload"], forbidden), [])
        fit_payload = bundle["entries"]["fit-report"]["payload"]
        self.assertEqual([case["specimen"]
                          for case in fit_payload["cases"]], ["Ep134"])
        self.assertEqual(set(fit_payload["parameters"]),
                         set(generator.FIT_PARAMETER_FIELDS))
        for forbidden in ("observed_cmod_at_peak_m", "common_cmod_m",
                          "metrics", "bias_N", "rms_N",
                          "observed_peak_N"):
            self.assertEqual(find_keys(fit_payload, forbidden), [])
        self.assertEqual(set(fit_payload["cases"][0]),
                         set(generator.FIT_CASE_FIELDS))
        self.assertNotIn("observed_peak_N", fit_payload["cases"][0])

    def test_corruption_and_permutation_refused(self):
        bundle_text = replay.MINIMAL_PATH.read_text()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "minimal.json"
            path.write_text(bundle_text.replace(
                '"Ep121-h10-direct"', '"Ep121-h10-direct "', 1))
            self.assert_invalid(
                replay.load_minimal, path, replay.MINIMAL_SHA256)
            path.write_text(bundle_text[:-2])
            self.assert_invalid(
                replay.load_minimal, path, replay.MINIMAL_SHA256)
            path.write_text(bundle_text + " ")
            self.assert_invalid(
                replay.load_minimal, path, replay.MINIMAL_SHA256)
            absent = Path(folder) / "absent.json"
            self.assert_invalid(
                replay.load_minimal, absent, replay.MINIMAL_SHA256)
            fake_archive = Path(folder) / "fake.zip"
            fake_archive.write_bytes(b"not the verified archive")
            self.assert_invalid(
                replay.replay_report, fake_archive)
        manifest, results = replay._validate_provenance_results(
            replay.PROVENANCE_PATH, replay.RESULTS_PATH)
        base = replay.load_minimal()

        def mutation(function):
            candidate = copy.deepcopy(base)
            function(candidate)
            return candidate

        def swap_payloads(first, second):
            def apply(candidate):
                entries = candidate["entries"]
                entries[first]["payload"], entries[second]["payload"] = (
                    entries[second]["payload"], entries[first]["payload"])
                for key in (first, second):
                    entries[key]["payload_sha256"] = (
                        generator.payload_sha256(entries[key]["payload"]))
            return apply

        cases = [
            mutation(lambda b: b["entries"]["Ep235-h10-direct"].__setitem__(
                "provenance_key", "Ep121-h10-direct")),
            mutation(lambda b: b["entries"]["Ep235-h10-direct"].__setitem__(
                "source_file_sha256", "0" * 64)),
            mutation(lambda b: b["entries"]["Ep235-h10-direct"].__setitem__(
                "solver_sha256", "1" * 64)),
            mutation(lambda b: b["entries"]["Ep235-h10-direct"].__setitem__(
                "payload_sha256", "2" * 64)),
            mutation(lambda b: b["entries"]["Ep235-h10-direct"]["payload"]
                     ["history"][0].__setitem__("force_N", 999.0)),
            mutation(lambda b: b["entries"].pop("Ep121-h15-direct")),
            mutation(lambda b: b["linked_committed_h8"].__setitem__(
                "solver_sha256", "3" * 64)),
            mutation(lambda b: b.__setitem__(
                "provenance_manifest_sha256", "4" * 64)),
            mutation(lambda b: b.__setitem__("extra", "field")),
            mutation(lambda b: b["extractor"].__setitem__(
                "script_sha256", "5" * 64)),
            mutation(lambda b: b["extractor"].__setitem__(
                "script", "other.py")),
            mutation(swap_payloads("Ep121-h20-direct",
                                   "Ep121-h15-direct")),
            mutation(swap_payloads("Ep121-h10-direct",
                                   "Ep121-h10-pcg")),
            mutation(swap_payloads("Ep235-h10-direct",
                                   "Ep121-h10-direct")),
            mutation(swap_payloads("Ep134-reference",
                                   "Ep134-calibration")),
        ]
        for candidate in cases:
            self.assert_invalid(
                replay.validate_minimal_bundle, candidate, manifest, results)
        observed = copy.deepcopy(base)
        fit_case = observed["entries"]["fit-report"]["payload"]["cases"][0]
        fit_case["observed_peak_N"] = 1712.59
        observed["entries"]["fit-report"]["payload_sha256"] = (
            generator.payload_sha256(observed["entries"]["fit-report"]["payload"]))
        with self.assertRaises(ValueError) as context:
            replay.validate_minimal_bundle(observed, manifest, results)
        self.assertIn("observed_peak_N", str(context.exception))

    def test_generator_whitelists_and_refuses_source_mismatch(self):
        data = source_case("Ep121", method="direct", h_m=0.015)
        minimal = generator.minimal_case(data, "test")
        self.assertEqual(set(minimal),
                         set(generator.CASE_TOP_FIELDS) | {"history"})
        self.assertEqual(set(minimal["geometry_m"]),
                         set(parent.GEOMETRY_FIELDS))
        self.assertEqual(set(minimal["history"][0]),
                         set(parent.FULL_HISTORY_FIELDS))
        self.assertNotIn("points", minimal)
        self.assertNotIn("cells", minimal)
        self.assertNotIn("gap_rel_stored", minimal["history"][0])
        fit_minimal = generator.minimal_fit_report(source_fit(), "fit")
        self.assertEqual([case["specimen"]
                          for case in fit_minimal["cases"]], ["Ep134"])
        self.assertNotIn("extra", fit_minimal)
        for forbidden in ("observed_cmod_at_peak_m", "metrics", "bias_N",
                          "rms_N", "common_cmod_m", "observed_peak_N"):
            self.assertEqual(find_keys(fit_minimal, forbidden), [])
        self.assertIn("predicted_peak_N",
                      fit_minimal["cases"][0])
        broken = copy.deepcopy(data)
        del broken["history"][0]["force_N"]
        self.assert_invalid(generator.minimal_case, broken, "broken")
        broken_fit = source_fit()
        broken_fit["archive_sha256"] = "0" * 64
        self.assert_invalid(generator.minimal_fit_report, broken_fit, "fit")
        duplicate_fit = source_fit()
        duplicate_fit["cases"].append(copy.deepcopy(
            duplicate_fit["cases"][0]))
        self.assert_invalid(
            generator.minimal_fit_report, duplicate_fit, "fit")

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            paths = {}
            for index, key in enumerate(parent.PROVENANCE_EXTERNAL_KEYS):
                path = folder / f"case-{index}.json"
                if key == "fit-report":
                    payload = source_fit()
                elif key == "Ep134-reference":
                    payload = source_case("Ep134", gc=100.0)
                elif key == "Ep134-calibration":
                    payload = source_case("Ep134")
                else:
                    payload = source_case("Ep121")
                path.write_text(json.dumps(payload))
                paths[key] = path
            inputs = {}
            for key in parent.PROVENANCE_EXTERNAL_KEYS:
                inputs[key] = {
                    "role": "r",
                    "kind": "preserved_external",
                    "sha256": parent._sha256_file(paths[key]),
                    "solver_sha256": "e" * 64,
                }
            inputs["Ep121-h8-direct"] = {
                "role": "h8_direct_aggregate",
                "kind": "committed_in_repository",
                "sha256": "f" * 64,
                "solver_sha256": "d" * 64,
                "input_sha256": "c" * 64,
            }
            manifest_document = {
                "schema": parent.PROVENANCE_SCHEMA,
                "note": "synthetic test manifest",
                "archive_sha256": parent.SHA256,
                "inputs": inputs,
            }
            provenance_path = folder / "provenance.json"
            provenance_path.write_text(json.dumps(manifest_document))
            manifest = parent.load_provenance(provenance_path)
            bundle = generator.build_bundle(
                manifest, provenance_path, paths)
            self.assertEqual(len(bundle["entries"]), 10)
            self.assertEqual(bundle["extractor"]["script_sha256"],
                             parent._sha256_file(Path(generator.__file__)))
            encoded = generator.encode_bundle(bundle)
            self.assertEqual(encoded, generator.encode_bundle(
                json.loads(encoded)))
            paths["Ep235-h10-direct"].write_text("{\"changed\": true}")
            self.assert_invalid(
                generator.build_bundle, manifest, provenance_path, paths)
            paths["Ep235-h10-direct"].unlink()
            missing = dict(paths)
            missing.pop("Ep235-h10-direct")
            self.assert_invalid(
                generator.build_bundle, manifest, provenance_path, missing)


if __name__ == "__main__":
    unittest.main()
