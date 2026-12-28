"""Tests du contrat texte de l'adaptateur ui/bridge/run.py."""

import math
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
from ui.bridge import run as bridge  # noqa: E402

BUSY_MARKER = "verrou partagé est occupé"
WAIT_TIMEOUT_S = 600.0


def _run_cli(args, timeout=70):
    return subprocess.run(
        [sys.executable, "ui/bridge/run.py", *args],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=timeout)


def _run_cli_wait(args):
    """Réessaie seulement si le verrou partagé est occupé, sans le prendre."""
    deadline = time.monotonic() + WAIT_TIMEOUT_S
    while True:
        proc = _run_cli(args)
        if proc.returncode == 0:
            return proc
        if BUSY_MARKER in proc.stderr and time.monotonic() < deadline:
            time.sleep(0.2)
            continue
        return proc


def _real_solve_wait(example_id, load_um):
    """Appel réel via ui.solver, qui prend lui-même le verrou partagé."""
    deadline = time.monotonic() + WAIT_TIMEOUT_S
    while True:
        try:
            return solver.solve(example_id, load_um)
        except solver.SolverBusy:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.2)


def parse_contract(text):
    """Analyse stricte du contrat, sans tolérer de jeton supplémentaire."""
    if "\r" in text:
        raise AssertionError("CR interdit")
    if not text.endswith("\n"):
        raise AssertionError("saut de ligne final manquant")
    lines = text.split("\n")[:-1]
    if any(line == "" or line != line.strip() or "  " in line or "\t" in line
           for line in lines):
        raise AssertionError("ligne vide, espace parasite ou tabulation")
    for line in lines:
        line.encode("ascii")
        for token in line.split(" "):
            if token not in ("CATORY", "NODES", "CELLS", "FRAMES", "FRAME",
                             "END") and not re_decimal(token):
                raise AssertionError(f"jeton non décimal : {token!r}")

    def take():
        if not lines:
            raise AssertionError("fichier tronqué")
        return lines.pop(0)

    header = take().split(" ")
    if header != ["CATORY", "1"]:
        raise AssertionError(f"en-tête invalide : {header}")
    head = take().split(" ")
    if len(head) != 2 or head[0] != "NODES":
        raise AssertionError("section NODES invalide")
    node_count = int(head[1])
    nodes = []
    for _ in range(node_count):
        parts = take().split(" ")
        if len(parts) != 2:
            raise AssertionError("nœud sans deux coordonnées")
        nodes.append((float(parts[0]), float(parts[1])))
    head = take().split(" ")
    if len(head) != 2 or head[0] != "CELLS":
        raise AssertionError("section CELLS invalide")
    cell_count = int(head[1])
    cells = []
    for _ in range(cell_count):
        parts = take().split(" ")
        if len(parts) != 3:
            raise AssertionError("cellule sans trois indices")
        if any(not token.isdigit() for token in parts):
            raise AssertionError("indice de cellule non entier positif")
        cells.append(tuple(int(token) for token in parts))
    head = take().split(" ")
    if len(head) != 2 or head[0] != "FRAMES":
        raise AssertionError("section FRAMES invalide")
    frame_count = int(head[1])
    frames = []
    for _ in range(frame_count):
        head = take().split(" ")
        if len(head) != 3 or head[0] != "FRAME":
            raise AssertionError("en-tête FRAME invalide")
        displacement = float(head[1])
        force = float(head[2])
        frame_nodes = []
        for _ in range(node_count):
            parts = take().split(" ")
            if len(parts) != 3:
                raise AssertionError("ligne nodale invalide")
            frame_nodes.append(tuple(float(token) for token in parts))
        frames.append({
            "displacement_um": displacement,
            "force_n": force,
            "nodes": frame_nodes,
        })
    if take() != "END":
        raise AssertionError("marqueur END absent")
    if lines:
        raise AssertionError("lignes après END")
    return {
        "nodes": nodes,
        "cells": cells,
        "frames": frames,
    }


def re_decimal(token):
    """Vrai pour un décimal fini sans exposant, signe admis."""
    if token in ("-1",):
        return True
    if token.startswith(("+", "-")):
        token = token[1:]
    if not token or token == ".":
        return False
    head, dot, tail = token.partition(".")
    if not head and not tail:
        return False
    return all(character.isdigit() for character in head) and (
        not dot or all(character.isdigit() for character in tail))


def fake_result(example_id, damage=True):
    _mesh, nodes, _cells = examples.geometry(example_id)
    count = len(nodes)
    frame = {
        "displacement_um": 25.0 if damage else 100.0,
        "force_n": 0.5 if damage else 42000.0,
        "u_um": [[float(index), -0.0] for index in range(count)],
        "damage": (
            [0.1 + index * 0.01 for index in range(count)]
            if damage else None),
    }
    return {"frames": [frame]}


class NumberAndValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(prefix="catory-bridge-test-"))
        self.addCleanup(shutil.rmtree, self.temp, ignore_errors=True)

    def test_format_number_roundtrip_and_no_exponent(self):
        values = [0.0, -0.0, 1.0, -1.5, 1e-5, 1e-7, 123.456,
                  0.053249, 41999.99999999, 1e20, 1e-20,
                  math.nextafter(1.0, 2.0)]
        for value in values:
            text = bridge.format_number(value, "essai")
            self.assertNotIn("e", text.lower())
            self.assertEqual(float(text), value)
            text.encode("ascii")

    def test_format_number_rejects_non_finite_and_bool(self):
        for value in (math.nan, math.inf, -math.inf, True, "1"):
            with self.assertRaises(bridge.ResultError):
                bridge.format_number(value, "essai")

    def test_parse_load_rejects_non_finite_and_garbage(self):
        for text in ("nan", "NaN", "inf", "-inf", "abc", "", "1_000", "0x10"):
            with self.assertRaises(bridge.InputError):
                bridge.parse_load(text)
        self.assertEqual(bridge.parse_load("100"), 100.0)
        self.assertEqual(bridge.parse_load("1e2"), 100.0)

    def test_aliases_and_unknown_id(self):
        self.assertEqual(bridge.resolve_example("elastic-strip"),
                         examples.ELASTIC_ID)
        self.assertEqual(bridge.resolve_example("at2-strip"),
                         examples.DAMAGE_ID)
        with self.assertRaises(bridge.InputError):
            bridge.resolve_example("inconnu")

    def test_geometry_validation_order_indices_and_non_finite(self):
        good = fake_result("elastic-strip", damage=False)
        bad_geometries = [
            ([[math.nan, 0.0], [1.0, 0.0], [0.0, 1.0]], [[0, 1, 2]]),
            ([[0.0, math.inf], [1.0, 0.0], [0.0, 1.0]], [[0, 1, 2]]),
            ([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], [[0, 1, 3]]),
            ([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], [[0, 1, 2, 0]]),
            ([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], [[0, 1, -1]]),
            ([], []),
        ]
        for nodes, cells in bad_geometries:
            output = self.temp / "bad.txt"
            with mock.patch.object(
                    examples, "geometry",
                    return_value=(None, nodes, cells)):
                with self.assertRaises(bridge.ResultError):
                    bridge.write_result(
                        examples.ELASTIC_ID, 100.0, good, output)
            self.assertFalse(output.exists())

    def test_invalid_results_rejected_without_partial_output(self):
        cases = []
        elastic = examples.ELASTIC_ID
        at2 = examples.DAMAGE_ID
        nan_u = fake_result(elastic, damage=False)
        nan_u["frames"][0]["u_um"][0][0] = math.nan
        cases.append((elastic, nan_u))

        inf_force = fake_result(elastic, damage=False)
        inf_force["frames"][0]["force_n"] = math.inf
        cases.append((elastic, inf_force))

        negative_force = fake_result(elastic, damage=False)
        negative_force["frames"][0]["force_n"] = -1.0
        cases.append((elastic, negative_force))

        bad_length = fake_result(elastic, damage=False)
        bad_length["frames"][0]["u_um"].pop()
        cases.append((elastic, bad_length))

        damage_on_elastic = fake_result(elastic, damage=True)
        cases.append((elastic, damage_on_elastic))

        missing_damage = fake_result(at2, damage=False)
        cases.append((at2, missing_damage))

        nan_damage = fake_result(at2, damage=True)
        nan_damage["frames"][0]["damage"][0] = math.nan
        cases.append((at2, nan_damage))

        range_damage = fake_result(at2, damage=True)
        range_damage["frames"][0]["damage"][0] = 1.1
        cases.append((at2, range_damage))

        extra_field = fake_result(elastic, damage=False)
        extra_field["frames"][0]["extra"] = 1
        cases.append((elastic, extra_field))

        cases.append((elastic, {"frames": []}))

        for index, (example_id, bad) in enumerate(cases):
            output = self.temp / f"bad-{index}.txt"
            output.write_text("ANCIEN\n", encoding="ascii")
            with self.assertRaises(bridge.ResultError):
                bridge.write_result(example_id, 100.0, bad, output)
            self.assertEqual(output.read_text(encoding="ascii"), "ANCIEN\n")
            leftovers = list(self.temp.glob(f".bad-{index}.txt.*"))
            self.assertEqual(leftovers, [])

    def test_output_bound_keeps_old_file_and_cleans_temp(self):
        output = self.temp / "limit.txt"
        output.write_text("ANCIEN\n", encoding="ascii")
        result = fake_result("elastic-strip", damage=False)
        with self.assertRaises(bridge.OutputError):
            bridge.write_result(
                examples.ELASTIC_ID, 100.0, result, output, max_bytes=20)
        self.assertEqual(output.read_text(encoding="ascii"), "ANCIEN\n")
        self.assertEqual(list(self.temp.glob(".limit.txt.*")), [])

    def test_atomic_replace_writes_complete_file(self):
        output = self.temp / "ok.txt"
        output.write_text("ANCIEN\n", encoding="ascii")
        result = fake_result("elastic-strip", damage=False)
        bridge.write_result(examples.ELASTIC_ID, 100.0, result, output)
        data = output.read_bytes()
        data.decode("ascii")
        self.assertNotIn(b"\r", data)
        self.assertTrue(data.endswith(b"END\n"))
        self.assertEqual(list(self.temp.glob(".ok.txt.*")), [])
        parsed = parse_contract(data.decode("ascii"))
        self.assertEqual(len(parsed["frames"]), 1)

    def test_solver_errors_are_mapped_in_french(self):
        output = self.temp / "error.txt"
        for exception, expected in (
            (solver.SolverBusy("calcul déjà en cours : occupé"), "occupé"),
            (solver.SolverUnavailable("binaire absent"), "absent"),
            (solver.SolverNonConvergent("non convergence"), "convergence"),
            (solver.SolveRejected("charge invalide"), "charge invalide"),
            (solver.InvalidOutput("sortie invalide"), "sortie invalide"),
        ):
            with mock.patch.object(
                    bridge.solver, "solve", side_effect=exception):
                with self.assertRaises(bridge.BridgeError) as caught:
                    bridge.run("elastic-strip", "100", str(output))
            self.assertIn(expected, str(caught.exception))
            self.assertFalse(output.exists())
        with mock.patch.object(
                bridge.solver, "solve",
                side_effect=RuntimeError("inattendu")):
            code = bridge.main(
                ["elastic-strip", "100", str(output)])
        self.assertEqual(code, 1)
        self.assertFalse(output.exists())

    def test_cli_usage_and_input_errors(self):
        cases = [
            ([], 2, "usage"),
            (["elastic-strip"], 2, "usage"),
            (["inconnu", "100", str(self.temp / "x.txt")], 1,
             "exemple inconnu"),
            (["elastic-strip", "nan", str(self.temp / "x.txt")], 1,
             "LOAD_UM"),
            (["elastic-strip", "inf", str(self.temp / "x.txt")], 1,
             "LOAD_UM"),
            (["elastic-strip", "abc", str(self.temp / "x.txt")], 1,
             "LOAD_UM"),
            (["elastic-strip", "9", str(self.temp / "x.txt")], 1,
             "load_um"),
            (["at2-strip", "301", str(self.temp / "x.txt")], 1,
             "load_um"),
        ]
        for args, expected_code, marker in cases:
            proc = _run_cli(args)
            self.assertEqual(proc.returncode, expected_code, (args, proc))
            self.assertIn(marker, proc.stderr, (args, proc))
            self.assertTrue(proc.stderr.startswith("erreur : "), proc.stderr)
            self.assertEqual(proc.stdout, "")
            if args:
                self.assertFalse((self.temp / "x.txt").exists())

    def test_cli_busy_lock_message_without_heavy_solve(self):
        output = self.temp / "busy.txt"
        with mock.patch.object(
                bridge.solver, "solve",
                side_effect=solver.SolverBusy(
                    "calcul déjà en cours : le verrou partagé est occupé")):
            code = bridge.main(["elastic-strip", "100", str(output)])
        self.assertEqual(code, 1)
        self.assertFalse(output.exists())


class RealSolveTests(unittest.TestCase):
    """Concordance avec les vrais calculs ui.solver/ui.examples."""

    @classmethod
    def setUpClass(cls):
        cls.temp = Path(tempfile.mkdtemp(prefix="catory-bridge-real-"))
        cls.addClassCleanup(shutil.rmtree, cls.temp, ignore_errors=True)
        cls.cases = {}
        for name, cli_id, example_id, load in (
            ("elastic", "elastic-strip", examples.ELASTIC_ID, 100.0),
            ("at2", "at2-strip", examples.DAMAGE_ID, 300.0),
        ):
            output = cls.temp / f"{name}.txt"
            proc = _run_cli_wait(
                [cli_id, str(int(load)), str(output)])
            if proc.returncode != 0:
                raise AssertionError(
                    f"CLI réelle en échec ({name}) : {proc.stderr}")
            raw = output.read_bytes()
            text = raw.decode("ascii")
            parsed = parse_contract(text)
            direct = _real_solve_wait(example_id, load)
            cls.cases[name] = {
                "example_id": example_id,
                "load": load,
                "raw": raw,
                "parsed": parsed,
                "direct": direct,
            }

    def assert_close(self, left, right, label, rel=1e-12, abs_=1e-12):
        if not math.isclose(left, right, rel_tol=rel, abs_tol=abs_):
            self.fail(f"{label} : {left!r} != {right!r}")

    def test_real_elastic_contract_geometry_units_and_nodes(self):
        case = self.cases["elastic"]
        parsed = case["parsed"]
        _mesh, nodes_mm, cells = examples.geometry(examples.ELASTIC_ID)
        self.assertEqual(parsed["nodes"], [tuple(pair) for pair in nodes_mm])
        self.assertEqual(nodes_mm[0], [0.0, 0.0])
        self.assertEqual(nodes_mm[4], [1000.0, 0.0])
        self.assertEqual(parsed["cells"], [tuple(cell) for cell in cells])
        self.assertEqual(len(parsed["frames"]), 4)
        for frame in parsed["frames"]:
            self.assertEqual(len(frame["nodes"]), len(nodes_mm))
            for ux, uy, damage in frame["nodes"]:
                self.assertEqual(damage, -1.0)
                self.assertTrue(math.isfinite(ux))
                self.assertTrue(math.isfinite(uy))
            for node_index in (0, 5):
                self.assertEqual(frame["nodes"][node_index][0], 0.0)
            right_x = [node_index for node_index, (x, _y) in
                       enumerate(parsed["nodes"]) if x == 1000.0]
            self.assertEqual(right_x, [4, 9])
            for node_index in right_x:
                self.assert_close(
                    frame["nodes"][node_index][0],
                    frame["displacement_um"], "ux au bord droit")
        last = parsed["frames"][-1]
        self.assert_close(last["displacement_um"], 100.0, "déplacement")
        self.assert_close(last["force_n"], 42000.0, "force", abs_=1e-4)

    def test_real_elastic_matches_direct_result(self):
        case = self.cases["elastic"]
        self._assert_matches_direct(case)

    def test_real_at2_contract_geometry_damage_and_concordance(self):
        case = self.cases["at2"]
        parsed = case["parsed"]
        _mesh, nodes_mm, cells = examples.geometry(examples.DAMAGE_ID)
        self.assertEqual(parsed["nodes"], [tuple(pair) for pair in nodes_mm])
        self.assertEqual(parsed["cells"], [tuple(cell) for cell in cells])
        self.assertEqual(len(parsed["frames"]), 4)
        previous_max = -1.0
        for frame in parsed["frames"]:
            self.assertEqual(len(frame["nodes"]), len(nodes_mm))
            damages = [record[2] for record in frame["nodes"]]
            self.assertTrue(all(0.0 <= value <= 1.0 for value in damages))
            self.assertTrue(all(value != -1.0 for value in damages))
            self.assertGreater(max(damages), previous_max)
            previous_max = max(damages)
            for ux, uy, _damage in frame["nodes"]:
                self.assertTrue(math.isfinite(ux))
                self.assertTrue(math.isfinite(uy))
        self._assert_matches_direct(case)

    def _assert_matches_direct(self, case):
        parsed = case["parsed"]
        direct = case["direct"]
        self.assertEqual(len(parsed["frames"]), len(direct["frames"]))
        for frame_index, (got, expected) in enumerate(
                zip(parsed["frames"], direct["frames"])):
            self.assert_close(
                got["displacement_um"], expected["displacement_um"],
                f"déplacement frame {frame_index}")
            self.assert_close(
                got["force_n"], expected["force_n"],
                f"force frame {frame_index}")
            damage = expected["damage"]
            for node_index, ((ux, uy, got_damage),
                             (exp_ux, exp_uy)) in enumerate(
                    zip(got["nodes"], expected["u_um"])):
                self.assert_close(
                    ux, exp_ux,
                    f"ux frame {frame_index} nœud {node_index}")
                self.assert_close(
                    uy, exp_uy,
                    f"uy frame {frame_index} nœud {node_index}")
                expected_damage = -1.0 if damage is None else damage[node_index]
                self.assert_close(
                    got_damage, expected_damage,
                    f"damage frame {frame_index} nœud {node_index}")


if __name__ == "__main__":
    unittest.main()
