"""Tests du comparateur reproductible ui/compare/run.py."""

import csv
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ui import examples, solver  # noqa: E402
from ui.compare import run as compare  # noqa: E402

import catory  # noqa: E402
from catory import engine as catory_engine  # noqa: E402

BUSY_MARKER = "verrou partagé est occupé"
WAIT_TIMEOUT_S = 600.0


def _run_cli(args, env=None, timeout=120):
    return subprocess.run(
        [sys.executable, "ui/compare/run.py", *args],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True,
        timeout=timeout)


def _run_cli_wait(args, env=None):
    """Réessaie seulement si le verrou partagé est occupé, sans le prendre."""
    deadline = time.monotonic() + WAIT_TIMEOUT_S
    while True:
        proc = _run_cli(args, env=env)
        if proc.returncode == 0:
            return proc
        if BUSY_MARKER in proc.stderr and time.monotonic() < deadline:
            time.sleep(1.0)
            continue
        return proc


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _re_decimal(token):
    if token == "-1":
        return True
    if token.startswith(("+", "-")):
        token = token[1:]
    if not token or token == ".":
        return False
    head, dot, tail = token.partition(".")
    if not head and not tail:
        return False
    return all(c.isdigit() for c in head) and (
        not dot or all(c.isdigit() for c in tail))


def _assert_catory1_strict(raw_bytes):
    text = raw_bytes.decode("ascii")
    if "\r" in text or not text.endswith("\n"):
        raise AssertionError("fins de ligne LF strictes attendues")
    lines = text.split("\n")[:-1]
    if not lines or lines[0] != "CATORY 1" or lines[-1] != "END":
        raise AssertionError("en-tête CATORY 1 ou marqueur END absent")
    for line in lines:
        if line == "" or line != line.strip() or "  " in line or "\t" in line:
            raise AssertionError(f"espacement invalide : {line!r}")
        for token in line.split(" "):
            if token not in ("CATORY", "NODES", "CELLS", "FRAMES", "FRAME",
                             "END") and not _re_decimal(token):
                raise AssertionError(f"jeton non décimal : {token!r}")


def _analytic_elastic_frame(displacement_um):
    """Solution analytique exacte de la bande élastique en traction uniaxiale."""
    _mesh, nodes_mm, _cells = examples.geometry(examples.ELASTIC_ID)
    length_mm = examples.ELASTIC_LENGTH * 1000.0
    area_m2 = examples.ELASTIC_HEIGHT * examples.ELASTIC_THICKNESS
    stiffness_n_per_m = (
        examples.ELASTIC_YOUNG * area_m2 / examples.ELASTIC_LENGTH)
    force_n = stiffness_n_per_m * (displacement_um * 1e-6)
    u_um = [
        [
            displacement_um * (x_mm / length_mm),
            -examples.ELASTIC_POISSON * (displacement_um / length_mm) * y_mm,
        ]
        for x_mm, y_mm in nodes_mm
    ]
    return {
        "displacement_um": float(displacement_um),
        "force_n": float(force_n),
        "u_um": u_um,
        "damage": None,
    }


def _synthetic_at2_frame(displacement_um, force_n, ux_scale, dmg_base):
    _mesh, nodes_mm, _cells = examples.geometry(examples.DAMAGE_ID)
    count = len(nodes_mm)
    return {
        "displacement_um": float(displacement_um),
        "force_n": float(force_n),
        "u_um": [[ux_scale * (i + 1), -0.1 * ux_scale * i] for i in range(count)],
        "damage": [min(1.0, max(0.0, dmg_base + 0.01 * i)) for i in range(count)],
    }


def _fake_binary_info():
    return {
        "name": "plane",
        "origin": "source_tree",
        "path": "plane/build/plane",
        "sha256": "0" * 64,
        "bytes": 1234,
    }


class MatchingAndAnalyticalTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(prefix="catory-compare-unit-"))
        self.addCleanup(shutil.rmtree, self.temp, ignore_errors=True)

    def test_match_step_nearest_boundaries_and_no_extrapolation(self):
        b_steps = [25.0, 50.0, 75.0, 100.0]
        # Hors plage basse et haute -> None sans extrapolation
        self.assertIsNone(compare.match_step(24.999999, b_steps))
        self.assertIsNone(compare.match_step(0.0, b_steps))
        self.assertIsNone(compare.match_step(100.000001, b_steps))
        self.assertIsNone(compare.match_step(200.0, b_steps))
        # Bornes exactes incluses
        self.assertEqual(compare.match_step(25.0, b_steps), 0)
        self.assertEqual(compare.match_step(100.0, b_steps), 3)
        # Plus proche strict
        self.assertEqual(compare.match_step(37.0, b_steps), 0)
        self.assertEqual(compare.match_step(38.0, b_steps), 1)
        self.assertEqual(compare.match_step(88.0, b_steps), 3)

    def test_match_step_single_point_range(self):
        self.assertEqual(compare.match_step(50.0, [50.0]), 0)
        self.assertIsNone(compare.match_step(49.999, [50.0]))
        self.assertIsNone(compare.match_step(50.001, [50.0]))

    def test_match_step_tie_break_smaller_displacement_then_first_index(self):
        # Équidistant entre 50 et 100 -> plus petit (50) gagne même si après
        self.assertEqual(compare.match_step(75.0, [50.0, 100.0]), 0)
        self.assertEqual(compare.match_step(75.0, [100.0, 50.0]), 1)
        # Même déplacement imposé -> premier indice gagne
        self.assertEqual(compare.match_step(50.0, [50.0, 50.0]), 0)
        self.assertEqual(compare.match_step(75.0, [100.0, 50.0, 50.0]), 1)
        # Combiné
        self.assertEqual(compare.match_step(75.0, [100.0, 50.0, 100.0, 50.0]), 1)

    def test_regression_floating_bounds_13_2_vs_39_6(self):
        # A=13.2, B=39.6 : pas 3 (indice 2) vaut 13.2*0.75 = 9.899999999999999,
        # borne basse de B vaut 39.6*0.25 = 9.9 -> apparié à 9.9 (pas hors plage)
        a_steps = [13.2 * f for f in examples.STEPS]
        b_steps = [39.6 * f for f in examples.STEPS]
        self.assertEqual(a_steps[2], 9.899999999999999)
        self.assertEqual(b_steps[0], 9.9)
        self.assertIsNone(compare.match_step(a_steps[0], b_steps))
        self.assertIsNone(compare.match_step(a_steps[1], b_steps))
        self.assertEqual(compare.match_step(a_steps[2], b_steps), 0)
        self.assertEqual(compare.match_step(a_steps[3], b_steps), 0)

        res_a = {"frames": [_analytic_elastic_frame(d) for d in a_steps]}
        res_b = {"frames": [_analytic_elastic_frame(d) for d in b_steps]}
        rows, summary = compare.compare_results(examples.ELASTIC_ID, res_a, res_b)
        self.assertEqual(summary["matched_frames"], 2)
        self.assertEqual(summary["unavailable_frames"], 2)
        r2 = rows[2]
        self.assertEqual(r2["status"], compare.STATUS_MATCHED)
        self.assertEqual(r2["b_frame_index"], 0)
        self.assertEqual(r2["a_displacement_um"], 9.899999999999999)
        self.assertEqual(r2["b_displacement_um"], 9.9)
        # Valeurs brutes conservées pour l'écart
        self.assertEqual(r2["delta_displacement_um"], 9.9 - 9.899999999999999)

    def test_regression_floating_tie_12_4_vs_24_8(self):
        # A=12.4, B=24.8 : pas 3 (indice 2) vaut 12.4*0.75 = 9.3, équidistant
        # de 6.2 et 12.4 à l'arrondi près -> choisit 6.2 (indice 0)
        a_steps = [12.4 * f for f in examples.STEPS]
        b_steps = [24.8 * f for f in examples.STEPS]
        self.assertEqual(a_steps[2], 9.3)
        self.assertEqual(b_steps[0], 6.2)
        self.assertEqual(b_steps[1], 12.4)
        self.assertEqual(compare.match_step(a_steps[2], b_steps), 0)

        res_a = {"frames": [_analytic_elastic_frame(d) for d in a_steps]}
        res_b = {"frames": [_analytic_elastic_frame(d) for d in b_steps]}
        rows, _summary = compare.compare_results(examples.ELASTIC_ID, res_a, res_b)
        r2 = rows[2]
        self.assertEqual(r2["status"], compare.STATUS_MATCHED)
        self.assertEqual(r2["b_frame_index"], 0)
        self.assertEqual(r2["b_displacement_um"], 6.2)
        self.assertEqual(r2["delta_displacement_um"], 6.2 - 9.3)

    def test_analytical_elastic_signed_deltas_positive_and_negative(self):
        # A = [40, 80, 120, 160], B = [25, 50, 75, 100]
        # A[0]=40 -> B[1]=50 (delta_d = +10)
        # A[1]=80 -> B[2]=75 (delta_d = -5)
        # A[2]=120 -> hors plage B
        # A[3]=160 -> hors plage B
        res_a = {"frames": [_analytic_elastic_frame(d) for d in (40, 80, 120, 160)]}
        res_b = {"frames": [_analytic_elastic_frame(d) for d in (25, 50, 75, 100)]}

        rows, summary = compare.compare_results(examples.ELASTIC_ID, res_a, res_b)
        self.assertEqual(summary["a_frames"], 4)
        self.assertEqual(summary["b_frames"], 4)
        self.assertEqual(summary["matched_frames"], 2)
        self.assertEqual(summary["unavailable_frames"], 2)
        self.assertEqual(summary["b_computed_range_um"], [25.0, 100.0])

        # Pas 0 : B - A = +10 um -> dF = +4200 N, dux_max = +10 um, duy_min = -0.6 um
        r0 = rows[0]
        self.assertEqual(r0["status"], compare.STATUS_MATCHED)
        self.assertEqual(r0["b_frame_index"], 1)
        self.assertAlmostEqual(r0["delta_displacement_um"], 10.0, places=12)
        self.assertAlmostEqual(r0["delta_force_n"], 4200.0, places=9)
        self.assertAlmostEqual(r0["delta_ux_min_um"], 0.0, places=12)
        self.assertAlmostEqual(r0["delta_ux_max_um"], 10.0, places=12)
        self.assertAlmostEqual(r0["delta_ux_max_abs_signed_um"], 10.0, places=12)
        # Contraction de Poisson : uy = -0.3 * (d / 1000) * 200 = -0.06 * d
        self.assertAlmostEqual(r0["delta_uy_min_um"], -0.6, places=12)
        self.assertAlmostEqual(r0["delta_uy_max_um"], 0.0, places=12)
        self.assertAlmostEqual(r0["delta_uy_max_abs_signed_um"], -0.6, places=12)
        self.assertIsNone(r0["delta_damage_min"])
        self.assertIsNone(r0["delta_damage_max"])
        self.assertIsNone(r0["delta_damage_max_abs_signed"])
        self.assertIsNone(r0["delta_damage_max_abs_node"])

        # Pas 1 : B - A = -5 um -> dF = -2100 N, dux_min = -5 um, duy_max = +0.3 um
        r1 = rows[1]
        self.assertEqual(r1["status"], compare.STATUS_MATCHED)
        self.assertEqual(r1["b_frame_index"], 2)
        self.assertAlmostEqual(r1["delta_displacement_um"], -5.0, places=12)
        self.assertAlmostEqual(r1["delta_force_n"], -2100.0, places=9)
        self.assertAlmostEqual(r1["delta_ux_min_um"], -5.0, places=12)
        self.assertAlmostEqual(r1["delta_ux_max_um"], 0.0, places=12)
        self.assertAlmostEqual(r1["delta_ux_max_abs_signed_um"], -5.0, places=12)
        self.assertAlmostEqual(r1["delta_uy_min_um"], 0.0, places=12)
        self.assertAlmostEqual(r1["delta_uy_max_um"], 0.3, places=12)
        self.assertAlmostEqual(r1["delta_uy_max_abs_signed_um"], 0.3, places=12)

        # Pas 2 et 3 : hors plage B, aucune extrapolation
        for idx in (2, 3):
            row = rows[idx]
            self.assertEqual(row["status"], compare.STATUS_OUT_OF_RANGE)
            self.assertIsNone(row["b_frame_index"])
            self.assertIsNone(row["b_displacement_um"])
            self.assertIsNone(row["b_force_n"])
            self.assertIsNone(row["delta_displacement_um"])
            self.assertIsNone(row["delta_force_n"])
            self.assertIsNone(row["delta_ux_min_um"])
            self.assertIsNone(row["delta_damage_min"])

    def test_synthetic_at2_signed_damage_and_no_percentages(self):
        # A = [75, 150], B = [75, 75] -> premier indice B (0) choisi pour 75
        res_a = {
            "frames": [
                _synthetic_at2_frame(75.0, 1.2, 2.0, 0.30),
                _synthetic_at2_frame(150.0, 0.8, 4.0, 0.60),
            ]
        }
        res_b = {
            "frames": [
                _synthetic_at2_frame(75.0, 1.0, 1.5, 0.25),
                _synthetic_at2_frame(75.0, 1.5, 3.0, 0.50),
            ]
        }
        out_dir = self.temp / "at2-synth"
        manifest = compare.write_bundle(
            examples.DAMAGE_ID, 150.0, 75.0, res_a, res_b, out_dir,
            _fake_binary_info())

        csv_text = (out_dir / "comparison.csv").read_text(encoding="ascii")
        manifest_text = (out_dir / "manifest.json").read_text(encoding="utf-8")
        # Aucun pourcentage trompeur
        self.assertNotIn("%", csv_text)
        self.assertNotIn("percent", csv_text.lower())
        self.assertNotIn("pct", csv_text.lower())
        self.assertFalse(manifest["comparison_rules"]["percentages"])
        self.assertTrue(manifest["checks"]["no_percentages"])
        self.assertNotIn("%", manifest_text)

        reader = list(csv.DictReader(io.StringIO(csv_text)))
        self.assertEqual(len(reader), 2)
        self.assertEqual(reader[0]["status"], compare.STATUS_MATCHED)
        self.assertEqual(reader[0]["b_frame_index"], "0")
        self.assertAlmostEqual(float(reader[0]["delta_force_n"]), -0.2, places=12)
        self.assertAlmostEqual(float(reader[0]["delta_damage_min"]), -0.05, places=12)
        self.assertAlmostEqual(float(reader[0]["delta_damage_max"]), -0.05, places=12)
        self.assertAlmostEqual(
            float(reader[0]["delta_damage_max_abs_signed"]), -0.05, places=12)
        self.assertEqual(reader[1]["status"], compare.STATUS_OUT_OF_RANGE)
        self.assertEqual(reader[1]["b_frame_index"], "")
        self.assertEqual(reader[1]["delta_damage_min"], "")


class ErrorAndAtomicityTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(prefix="catory-compare-err-"))
        self.addCleanup(shutil.rmtree, self.temp, ignore_errors=True)

    def test_cli_usage_and_input_validation_errors(self):
        out = self.temp / "never-created"
        cases = [
            ([], 2, "usage"),
            (["at2-strip"], 2, "usage"),
            (["at2-strip", "300", "150"], 2, "usage"),
            (["at2-strip", "300", "150", str(out), "extra"], 2, "usage"),
            (["inconnu", "300", "150", str(out)], 1, "exemple inconnu"),
            (["at2-strip", "nan", "150", str(out)], 1, "A_UM"),
            (["at2-strip", "300", "inf", str(out)], 1, "B_UM"),
            (["at2-strip", "abc", "150", str(out)], 1, "A_UM"),
            (["at2-strip", "19", "150", str(out)], 1, "A_UM"),
            (["at2-strip", "300", "301", str(out)], 1, "B_UM"),
            (["elastic-strip", "9", "100", str(out)], 1, "A_UM"),
            (["elastic-strip", "100", "501", str(out)], 1, "B_UM"),
            (["elastic-strip", "100", "200", "."], 1, "OUTPUT_DIR"),
            (["elastic-strip", "100", "200", ".."], 1, "OUTPUT_DIR"),
            (["elastic-strip", "100", "200", "/"], 1, "OUTPUT_DIR"),
        ]
        for args, expected_code, marker in cases:
            proc = _run_cli(args)
            self.assertEqual(proc.returncode, expected_code, (args, proc))
            self.assertIn(marker, proc.stderr, (args, proc))
            self.assertTrue(proc.stderr.startswith("erreur : "), proc.stderr)
            self.assertEqual(proc.stdout, "")
            self.assertFalse(out.exists())

    def test_refuses_to_overwrite_existing_targets(self):
        # 1. Répertoire non vide
        non_empty = self.temp / "existing-dir"
        non_empty.mkdir()
        sentinel = non_empty / "keep.txt"
        sentinel.write_text("INTACT\n", encoding="ascii")

        # 2. Répertoire vide
        empty_dir = self.temp / "empty-dir"
        empty_dir.mkdir()

        # 3. Fichier régulier
        regular_file = self.temp / "existing-file"
        regular_file.write_text("FICHIER\n", encoding="ascii")

        # 4. Lien symbolique cassé
        broken_link = self.temp / "broken-link"
        broken_link.symlink_to(self.temp / "missing-target")

        for target in (non_empty, empty_dir, regular_file, broken_link):
            proc = _run_cli(["elastic-strip", "200", "100", str(target)])
            self.assertEqual(proc.returncode, 1, (target, proc))
            self.assertIn("existe déjà", proc.stderr)
            self.assertEqual(proc.stdout, "")

        self.assertEqual(sentinel.read_text(encoding="ascii"), "INTACT\n")
        self.assertEqual(list(empty_dir.iterdir()), [])
        self.assertEqual(regular_file.read_text(encoding="ascii"), "FICHIER\n")
        self.assertTrue(broken_link.is_symlink())

    def test_missing_binary_error_without_partial_output(self):
        out = self.temp / "missing-bin"
        env = dict(os.environ)
        env["CATORY_PLANE"] = str(self.temp / "nonexistent-plane")
        proc = _run_cli(["elastic-strip", "200", "100", str(out)], env=env)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("introuvable", proc.stderr)
        self.assertEqual(proc.stdout, "")
        self.assertFalse(out.exists())

    def test_solver_failure_on_a_or_b_leaves_no_partial_output(self):
        good_a = {"frames": [_analytic_elastic_frame(100.0)]}
        for side_effect, label in (
            ([solver.SolverBusy("verrou occupé")], "A"),
            ([good_a, solver.SolverBusy("verrou occupé")], "B"),
            ([good_a, solver.SolverNonConvergent("non convergence")], "B"),
            ([good_a, solver.InvalidOutput("sortie invalide")], "B"),
        ):
            out = self.temp / f"fail-{label}-{len(side_effect)}"
            with mock.patch.object(
                    compare, "resolve_binary_info",
                    return_value=_fake_binary_info()):
                with mock.patch.object(
                        compare.solver, "solve", side_effect=side_effect):
                    code = compare.main(
                        ["elastic-strip", "200", "100", str(out)])
            self.assertEqual(code, 1)
            self.assertFalse(out.exists())
            leftovers = [p for p in self.temp.iterdir()
                         if p.name.startswith(f".{out.name}.")]
            self.assertEqual(leftovers, [])

    def test_output_size_bound_leaves_no_output_and_no_temp(self):
        res_a = {"frames": [_analytic_elastic_frame(100.0)]}
        res_b = {"frames": [_analytic_elastic_frame(50.0)]}
        out = self.temp / "too-big"
        with self.assertRaises(compare.OutputError):
            compare.write_bundle(
                examples.ELASTIC_ID, 100.0, 50.0, res_a, res_b, out,
                _fake_binary_info(), max_bytes=32)
        self.assertFalse(out.exists())
        leftovers = [p for p in self.temp.iterdir()
                     if p.name.startswith(f".{out.name}.")]
        self.assertEqual(leftovers, [])

    def test_binary_mutation_during_a_or_b_refused_without_publishing(self):
        good_a = {"frames": [_analytic_elastic_frame(100.0)]}
        good_b = {"frames": [_analytic_elastic_frame(50.0)]}

        # Mutation pendant A : B ne doit pas être lancé, rien n'est publié
        fake_bin_a = self.temp / "fake-plane-a"
        fake_bin_a.write_bytes(b"#!/bin/sh\n# version 1\n")
        fake_bin_a.chmod(0o755)
        out_a = self.temp / "mutated-a"
        calls_a = []

        def solve_mutating_a(*args, **kwargs):
            calls_a.append(args)
            fake_bin_a.write_bytes(b"#!/bin/sh\n# version 2 mutated\n")
            return good_a

        with mock.patch.object(
                compare.solver, "solve", side_effect=solve_mutating_a):
            with self.assertRaises(compare.CompareError) as caught:
                compare.run(
                    "elastic-strip", "200", "100", str(out_a),
                    binary=fake_bin_a)
        self.assertIn("modifié pendant le calcul A", str(caught.exception))
        self.assertEqual(len(calls_a), 1)
        self.assertFalse(out_a.exists())
        self.assertEqual(
            [p for p in self.temp.iterdir() if p.name.startswith(f".{out_a.name}.")],
            [])

        # Mutation pendant B : rien n'est publié
        fake_bin_b = self.temp / "fake-plane-b"
        fake_bin_b.write_bytes(b"#!/bin/sh\n# version 1\n")
        fake_bin_b.chmod(0o755)
        out_b = self.temp / "mutated-b"
        calls_b = []

        def solve_mutating_b(*args, **kwargs):
            calls_b.append(args)
            if len(calls_b) == 1:
                return good_a
            fake_bin_b.write_bytes(b"#!/bin/sh\n# version 2 mutated\n")
            return good_b

        with mock.patch.object(
                compare.solver, "solve", side_effect=solve_mutating_b):
            with self.assertRaises(compare.CompareError) as caught:
                compare.run(
                    "elastic-strip", "200", "100", str(out_b),
                    binary=fake_bin_b)
        self.assertIn("modifié pendant le calcul B", str(caught.exception))
        self.assertEqual(len(calls_b), 2)
        self.assertFalse(out_b.exists())
        self.assertEqual(
            [p for p in self.temp.iterdir() if p.name.startswith(f".{out_b.name}.")],
            [])

    def test_keyboard_interrupt_during_write_cleans_staging(self):
        res_a = {"frames": [_analytic_elastic_frame(100.0)]}
        res_b = {"frames": [_analytic_elastic_frame(50.0)]}

        # Interruption pendant l'écriture dans le répertoire de staging
        out1 = self.temp / "sigint-stage"
        with mock.patch.object(
                compare, "_write_bytes_fsync", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                compare.write_bundle(
                    examples.ELASTIC_ID, 100.0, 50.0, res_a, res_b, out1,
                    _fake_binary_info())
        self.assertFalse(out1.exists())
        self.assertEqual(
            [p for p in self.temp.iterdir() if p.name.startswith(f".{out1.name}.")],
            [])

        # Interruption pendant la publication (après os.mkdir(out_path))
        out2 = self.temp / "sigint-publish"
        real_replace = os.replace
        replace_calls = {"n": 0}

        def interrupting_replace(src, dst):
            replace_calls["n"] += 1
            if replace_calls["n"] == 2:
                raise KeyboardInterrupt
            return real_replace(src, dst)

        with mock.patch.object(os, "replace", side_effect=interrupting_replace):
            with self.assertRaises(KeyboardInterrupt):
                compare.write_bundle(
                    examples.ELASTIC_ID, 100.0, 50.0, res_a, res_b, out2,
                    _fake_binary_info())
        self.assertFalse(out2.exists())
        self.assertEqual(
            [p for p in self.temp.iterdir() if p.name.startswith(f".{out2.name}.")],
            [])


class RealBloodAndReproducibilityTests(unittest.TestCase):
    """Vrais calculs Blood via ui.solver et reproductibilité octet pour octet."""

    @classmethod
    def setUpClass(cls):
        cls.temp = Path(tempfile.mkdtemp(prefix="catory-compare-real-"))
        cls.addClassCleanup(shutil.rmtree, cls.temp, ignore_errors=True)
        cls.resolved_binary = catory_engine.find_binary("plane")
        cls.binary_sha = _sha256_bytes(cls.resolved_binary.read_bytes())

        cls.at2_1 = cls.temp / "at2-run1"
        cls.at2_2 = cls.temp / "at2-run2"
        cls.at2_offset = cls.temp / "at2-offset"
        cls.el_1 = cls.temp / "elastic-run1"
        cls.el_offset = cls.temp / "elastic-offset"

        for args in (
            ["at2-strip", "300", "150", str(cls.at2_1)],
            ["at2-strip", "300", "150", str(cls.at2_2)],
            ["at2-strip", "200", "150", str(cls.at2_offset)],
            ["elastic-strip", "200", "100", str(cls.el_1)],
            ["elastic-strip", "160", "100", str(cls.el_offset)],
        ):
            proc = _run_cli_wait(args)
            if proc.returncode != 0:
                raise AssertionError(
                    f"CLI réelle en échec ({args}) : {proc.stderr}")
            if proc.stdout != "":
                raise AssertionError(
                    f"stdout non vide ({args}) : {proc.stdout!r}")

    def _check_bundle_integrity(self, directory, expected_id, expected_a,
                                expected_b):
        entries = sorted(p.name for p in directory.iterdir())
        self.assertEqual(entries, sorted(compare.OUTPUT_FILES))

        _assert_catory1_strict((directory / "a.txt").read_bytes())
        _assert_catory1_strict((directory / "b.txt").read_bytes())

        manifest = json.loads(
            (directory / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema_version"], compare.SCHEMA_VERSION)
        self.assertEqual(manifest["parameters"]["example_id"], expected_id)
        self.assertEqual(manifest["parameters"]["a_um"], expected_a)
        self.assertEqual(manifest["parameters"]["b_um"], expected_b)
        self.assertEqual(manifest["binary"]["sha256"], self.binary_sha)
        self.assertFalse(manifest["comparison_rules"]["percentages"])

        for name in ("a.txt", "b.txt", "comparison.csv"):
            raw = (directory / name).read_bytes()
            meta = manifest["outputs"][name]
            self.assertEqual(meta["bytes"], len(raw))
            self.assertEqual(meta["sha256"], _sha256_bytes(raw))

        csv_bytes = (directory / "comparison.csv").read_bytes()
        csv_text = csv_bytes.decode("ascii")
        self.assertNotIn("\r", csv_text)
        self.assertNotIn("%", csv_text)
        rows = list(csv.DictReader(io.StringIO(csv_text)))
        return manifest, rows

    def test_real_at2_300_vs_150_and_byte_reproducibility(self):
        manifest1, rows1 = self._check_bundle_integrity(
            self.at2_1, examples.DAMAGE_ID, 300.0, 150.0)
        self._check_bundle_integrity(
            self.at2_2, examples.DAMAGE_ID, 300.0, 150.0)

        # Reproductibilité octet pour octet sur les 4 fichiers
        for name in compare.OUTPUT_FILES:
            self.assertEqual(
                (self.at2_1 / name).read_bytes(),
                (self.at2_2 / name).read_bytes(),
                f"divergence reproductibilité sur {name}")

        # A = {75, 150, 225, 300}, B = {37.5, 75, 112.5, 150}
        self.assertEqual(manifest1["summary"]["matched_frames"], 2)
        self.assertEqual(manifest1["summary"]["unavailable_frames"], 2)
        self.assertEqual(
            manifest1["summary"]["b_computed_range_um"], [37.5, 150.0])
        self.assertEqual(len(rows1), 4)

        self.assertEqual(rows1[0]["status"], compare.STATUS_MATCHED)
        self.assertEqual(rows1[0]["b_frame_index"], "1")
        self.assertEqual(float(rows1[0]["delta_displacement_um"]), 0.0)
        self.assertTrue(math.isfinite(float(rows1[0]["delta_force_n"])))
        self.assertTrue(math.isfinite(float(rows1[0]["delta_damage_min"])))

        self.assertEqual(rows1[1]["status"], compare.STATUS_MATCHED)
        self.assertEqual(rows1[1]["b_frame_index"], "3")
        self.assertEqual(float(rows1[1]["delta_displacement_um"]), 0.0)
        self.assertTrue(math.isfinite(float(rows1[1]["delta_force_n"])))
        self.assertTrue(math.isfinite(float(rows1[1]["delta_damage_max"])))

        for idx in (2, 3):
            self.assertEqual(rows1[idx]["status"], compare.STATUS_OUT_OF_RANGE)
            self.assertEqual(rows1[idx]["b_frame_index"], "")
            self.assertEqual(rows1[idx]["delta_force_n"], "")
            self.assertEqual(rows1[idx]["delta_damage_min"], "")

    def test_real_at2_200_vs_150_offset_signed_deltas(self):
        manifest, rows = self._check_bundle_integrity(
            self.at2_offset, examples.DAMAGE_ID, 200.0, 150.0)
        # A = {50, 100, 150, 200}, B = {37.5, 75, 112.5, 150}
        # 50 -> 37.5 (delta -12.5, plus petit en égalité? 12.5 vs 25 -> 37.5 strict)
        # 100 -> 112.5 (delta +12.5, dist 12.5 vs 25 -> 112.5 strict)
        # 150 -> 150 (delta 0)
        # 200 -> hors plage B
        self.assertEqual(manifest["summary"]["matched_frames"], 3)
        self.assertEqual(manifest["summary"]["unavailable_frames"], 1)
        self.assertEqual(rows[0]["status"], compare.STATUS_MATCHED)
        self.assertEqual(rows[0]["b_frame_index"], "0")
        self.assertAlmostEqual(float(rows[0]["delta_displacement_um"]), -12.5, places=12)
        self.assertEqual(rows[1]["status"], compare.STATUS_MATCHED)
        self.assertEqual(rows[1]["b_frame_index"], "2")
        self.assertAlmostEqual(float(rows[1]["delta_displacement_um"]), 12.5, places=12)
        self.assertEqual(rows[2]["status"], compare.STATUS_MATCHED)
        self.assertEqual(rows[2]["b_frame_index"], "3")
        self.assertAlmostEqual(float(rows[2]["delta_displacement_um"]), 0.0, places=12)
        self.assertEqual(rows[3]["status"], compare.STATUS_OUT_OF_RANGE)
        self.assertEqual(rows[3]["b_frame_index"], "")

    def test_real_elastic_200_vs_100_exact_match(self):
        manifest, rows = self._check_bundle_integrity(
            self.el_1, examples.ELASTIC_ID, 200.0, 100.0)
        self.assertEqual(manifest["summary"]["matched_frames"], 2)
        self.assertEqual(manifest["summary"]["unavailable_frames"], 2)
        self.assertEqual(len(rows), 4)

        # A = {50, 100, 150, 200}, B = {25, 50, 75, 100}
        for a_idx, b_idx in ((0, 1), (1, 3)):
            row = rows[a_idx]
            self.assertEqual(row["status"], compare.STATUS_MATCHED)
            self.assertEqual(row["b_frame_index"], str(b_idx))
            self.assertEqual(float(row["delta_displacement_um"]), 0.0)
            self.assertAlmostEqual(float(row["delta_force_n"]), 0.0, places=6)
            self.assertAlmostEqual(
                float(row["delta_u_norm_max_um"]), 0.0, places=9)
            self.assertEqual(row["delta_damage_min"], "")
        for idx in (2, 3):
            self.assertEqual(rows[idx]["status"], compare.STATUS_OUT_OF_RANGE)
            self.assertEqual(rows[idx]["b_frame_index"], "")

    def test_real_elastic_160_vs_100_analytical_signed_deltas(self):
        _manifest, rows = self._check_bundle_integrity(
            self.el_offset, examples.ELASTIC_ID, 160.0, 100.0)
        # Pas 0 : A=40 -> B=50 (delta_d = +10, delta_F = +4200 N)
        self.assertEqual(rows[0]["status"], compare.STATUS_MATCHED)
        self.assertEqual(rows[0]["b_frame_index"], "1")
        self.assertAlmostEqual(
            float(rows[0]["delta_displacement_um"]), 10.0, places=12)
        self.assertAlmostEqual(
            float(rows[0]["delta_force_n"]), 4200.0, places=3)
        self.assertAlmostEqual(
            float(rows[0]["delta_ux_max_abs_signed_um"]), 10.0, places=9)
        self.assertAlmostEqual(
            float(rows[0]["delta_uy_max_abs_signed_um"]), -0.6, places=9)
        # Pas 1 : A=80 -> B=75 (delta_d = -5, delta_F = -2100 N)
        self.assertEqual(rows[1]["status"], compare.STATUS_MATCHED)
        self.assertEqual(rows[1]["b_frame_index"], "2")
        self.assertAlmostEqual(
            float(rows[1]["delta_displacement_um"]), -5.0, places=12)
        self.assertAlmostEqual(
            float(rows[1]["delta_force_n"]), -2100.0, places=3)
        self.assertAlmostEqual(
            float(rows[1]["delta_ux_max_abs_signed_um"]), -5.0, places=9)
        self.assertAlmostEqual(
            float(rows[1]["delta_uy_max_abs_signed_um"]), 0.3, places=9)


if __name__ == "__main__":
    unittest.main()
