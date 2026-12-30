"""Tests légers du pont `ui/editor/solve.py` : aucun solveur réel, aucun build.

Les tests simulés utilisent un faux `catory.PlaneModel`, un verrou temporaire et
des fixtures hôte/cgroups. Les essais réels Blood sont dans `RealSolveTests`,
désactivés par défaut et exécutables séparément sous réservation avec
`CATORY_EDITOR_REAL_TESTS=1`.
"""

import contextlib
import fcntl
import io
import math
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ui.editor import (  # noqa: E402
    Constraint, EditorModel, ElasticMaterial, Groups, ModelError, NodalForce,
    Node, OutputError, Triangle, import_gmsh,
)
from ui.editor import model as editor_model  # noqa: E402
from ui.editor import run as editor_run  # noqa: E402
from ui.editor import solve as editor_solve  # noqa: E402
from ui.editor.solve import (  # noqa: E402
    InputError, LockError, PreflightError, ResultError, SolveError,
)

EDITOR_RUN = REPO_ROOT / "ui" / "editor" / "run.py"
EXAMPLE_MSH = REPO_ROOT / "ui" / "editor" / "examples" / "traction_strip.msh"
EXAMPLE_SCRIPT = REPO_ROOT / "ui" / "editor" / "examples" / "traction_strip.py"
REAL_ENABLED = os.environ.get("CATORY_EDITOR_REAL_TESTS") == "1"


def sample_model():
    return EditorModel(
        [Node(1, 0.0, 0.0), Node(2, 1.0, 0.0),
         Node(3, 0.0, 1.0), Node(4, 1.0, 1.0)],
        [Triangle(1, 1, 2, 4), Triangle(2, 1, 4, 3)],
        ElasticMaterial(210e9, 0.3),
        0.01,
        constraints=[
            Constraint(1, "x", 0.0),
            Constraint(1, "y", 0.0),
            Constraint(4, "x", 0.001),
        ],
        forces=[
            NodalForce(2, "x", 100.0),
            NodalForce(2, "x", 50.5),
            NodalForce(3, "y", -2.0),
        ],
        groups=Groups(nodes={"left": (1, 3)}, edges={"bas": ((1, 2),)},
                      cells={"body": (1, 2)}),
    )


def articulated_model(*, chain=False):
    nodes = [Node(1, 0, 0), Node(2, -1, 0), Node(3, 0, -1),
             Node(4, 1, 0), Node(5, 0, 1)]
    cells = [Triangle(1, 1, 2, 3), Triangle(2, 1, 4, 5)]
    supports = [(2, "x"), (2, "y"), (3, "y")]
    if chain:
        nodes.extend([Node(6, 2, 0), Node(7, 2, 1)])
        cells.append(Triangle(3, 4, 6, 7))
        # Ces deux appuis bloquent la même somme de rotations.
        supports.extend([(6, "y"), (7, "y")])
    return EditorModel(
        nodes, cells, ElasticMaterial(210e9, 0.3), 0.01,
        constraints=[Constraint(n, axis, 0.0) for n, axis in supports],
        forces=[NodalForce(5, "x", 100.0)])


def fake_result(model, *, iterations=7, residual=1e-9):
    count = len(model.nodes)
    cells = len(model.triangles)
    return SimpleNamespace(
        displacement=[[0.0, 0.0] for _ in range(count)],
        reaction=[[-1.0 * (i + 1), 0.5 * i] for i in range(count)],
        stress=[[4.0, 0.0, 0.0] for _ in range(cells)],
        von_mises=[4.0 for _ in range(cells)],
        iterations=iterations,
        residual=residual,
    )


class FakePlaneModel:
    instances = []
    result = None
    error = None

    def __init__(self, mesh, young, poisson, thickness, plane_strain=False):
        type(self).instances.append(self)
        self.mesh = mesh
        self.young = young
        self.poisson = poisson
        self.thickness = thickness
        self.plane_strain = plane_strain
        self.calls = []
        self.solve_kwargs = None

    def fix(self, node, ux=None, uy=None, uz=None):
        self.calls.append(("fix", node, ux, uy, uz))

    def force(self, node, fx=None, fy=None, fz=None):
        self.calls.append(("force", node, fx, fy, fz))

    def solve(self, **kwargs):
        self.solve_kwargs = kwargs
        if type(self).error is not None:
            raise type(self).error
        return type(self).result


def plane_class(result=None, error=None):
    return type("FakePlaneLocal", (FakePlaneModel,), {
        "instances": [], "result": result, "error": error,
    })


def lock_is_held(path):
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        else:
            fcntl.flock(fd, fcntl.LOCK_UN)
            return False
    finally:
        os.close(fd)


class FactorAndScaleTests(unittest.TestCase):
    def test_parse_factor_accepts_ascii_decimals_and_zero(self):
        for text, expected in (
                ("0", 0.0), ("-0", 0.0), ("+0.0", 0.0), ("0e-400", 0.0),
                (".5", 0.5), ("1", 1.0), ("+2.5", 2.5), ("1e-3", 1e-3)):
            with self.subTest(text=text):
                self.assertEqual(editor_solve.parse_factor(text), expected)

    def test_parse_factor_rejects_dangerous_tokens_unicode_and_underflow(self):
        bad = [
            "", " ", " 1", "1 ", "NaN", "nan", "Inf", "inf", "-inf",
            "1_000", "0x10", "1,5", "abc",
            "\u0661", "\uff11", "1\u0662", "1\uff0e5", "\u22121",
            "1e-400", "1e-320", "1e-308", "-1e-400",
            "-1", "-0.5", "1e400", "9" * 2000,
        ]
        for text in bad:
            with self.subTest(text=text[:20]):
                with self.assertRaises(SolveError):
                    editor_solve.parse_factor(text)

    def test_scaled_loads_scales_nonzero_values_and_keeps_zero_supports(self):
        model = sample_model()
        constraints, forces = editor_solve.scaled_loads(model, 0.5)
        self.assertEqual(constraints, [
            (1, "x", 0.0), (1, "y", 0.0), (4, "x", 0.0005)])
        self.assertEqual(forces, [
            (2, "x", 50.0), (2, "x", 25.25), (3, "y", -1.0)])
        constraints0, forces0 = editor_solve.scaled_loads(model, 0.0)
        self.assertTrue(all(value == 0.0 for _, _, value in constraints0))
        self.assertTrue(all(value == 0.0 for _, _, value in forces0))
        for label, item in (
                ("déplacement imposé", (1, "x", 0.0)),
                ("charge", (2, "x", 0.0))):
            self.assertFalse(math.copysign(1.0, item[2]) < 0.0, label)

    def test_scaled_loads_refuses_underflow_and_overflow(self):
        tiny = sys.float_info.min
        model = sample_model()
        model.constraints = [Constraint(1, "x", tiny)]
        model.forces = []
        with self.assertRaises(InputError):
            editor_solve.scaled_loads(model, 0.5)
        model = sample_model()
        model.constraints = [Constraint(1, "x", 0.0)]
        model.forces = [NodalForce(2, "x", 1e308)]
        with self.assertRaises(InputError):
            editor_solve.scaled_loads(model, 10.0)

    def test_interactive_size_limits_are_enforced(self):
        model = sample_model()
        with mock.patch.object(editor_solve, "MAX_INTERACTIVE_NODES", 3):
            with self.assertRaises(InputError):
                editor_solve.check_interactive_size(model)
        with mock.patch.object(editor_solve, "MAX_INTERACTIVE_TRIANGLES", 1):
            with self.assertRaises(InputError):
                editor_solve.check_interactive_size(model)
        self.assertEqual(editor_solve.MAX_INTERACTIVE_NODES, 20_000)
        self.assertEqual(editor_solve.MAX_INTERACTIVE_TRIANGLES, 4_000)


class ResultFormatTests(unittest.TestCase):
    def test_format_result_exact_contract_zero_based_and_ascii(self):
        model = sample_model()
        result = fake_result(model, iterations=7, residual=1e-9)
        result.displacement[1] = [-0.0, 0.0005]
        text = editor_solve.format_result(model, result)
        self.assertEqual(text, (
            "CATORY-EDITOR-RESULT 1\n"
            "NODES 4\n"
            "0.0 0.0\n"
            "1.0 0.0\n"
            "0.0 1.0\n"
            "1.0 1.0\n"
            "CELLS 2\n"
            "0 1 3\n"
            "0 3 2\n"
            "SOLVE 7 1e-09\n"
            "DISPLACEMENTS 4\n"
            "0.0 0.0\n"
            "0.0 0.0005\n"
            "0.0 0.0\n"
            "0.0 0.0\n"
            "REACTIONS 4\n"
            "-1.0 0.0\n"
            "-2.0 0.5\n"
            "-3.0 1.0\n"
            "-4.0 1.5\n"
            "STRESSES 2\n"
            "4.0 0.0 0.0 4.0\n"
            "4.0 0.0 0.0 4.0\n"
            "END\n"))
        text.encode("ascii")
        self.assertNotIn("\r", text)

    def test_invalid_results_rejected_before_any_output(self):
        model = sample_model()
        good = fake_result(model)

        def mutate(change):
            result = fake_result(model)
            change(result)
            return result

        cases = [
            None,
            mutate(lambda r: setattr(r, "iterations", -1)),
            mutate(lambda r: setattr(r, "iterations", True)),
            mutate(lambda r: setattr(r, "iterations", 1.5)),
            mutate(lambda r: setattr(r, "residual", math.nan)),
            mutate(lambda r: setattr(r, "residual", math.inf)),
            mutate(lambda r: setattr(r, "residual", -1e-9)),
            mutate(lambda r: setattr(r, "residual", True)),
            mutate(lambda r: setattr(r, "displacement", [[0.0, 0.0]])),
            mutate(lambda r: setattr(r, "reaction", [[0.0]])),
            mutate(lambda r: setattr(r, "stress", [[0.0, 0.0]])),
            mutate(lambda r: setattr(r, "von_mises", [0.0])),
            mutate(lambda r: r.displacement.__setitem__(0, [0.0, math.nan])),
            mutate(lambda r: r.displacement.__setitem__(0, [True, 0.0])),
            mutate(lambda r: r.reaction.__setitem__(0, [0.0, "1"])),
            mutate(lambda r: r.stress.__setitem__(0, [0.0, 0.0, math.inf])),
            mutate(lambda r: r.von_mises.__setitem__(0, math.nan)),
            mutate(lambda r: r.von_mises.__setitem__(0, -4.0)),
            mutate(lambda r: r.von_mises.__setitem__(0, -1e-12)),
            mutate(lambda r: r.von_mises.__setitem__(0, 4.0001)),
            mutate(lambda r: r.von_mises.__setitem__(0, 0.0)),
            mutate(lambda r: r.stress.__setitem__(1, [0.0, 0.0, 0.0])),
            SimpleNamespace(),
        ]
        for index, result in enumerate(cases):
            with self.subTest(index=index):
                with self.assertRaises(ResultError):
                    editor_solve.format_result(model, result)
        self.assertEqual(
            editor_solve.validate_result(model, good)["iterations"], 7)

    def test_von_mises_consistency_tolerance_and_overflow_safe_normalization(self):
        model = sample_model()
        # Tolérance relative 1e-10 : un écart d'arrondi de 5e-11 passe.
        rounded = fake_result(model)
        rounded.stress = [[4.0, 0.0, 0.0], [4.0, 0.0, 0.0]]
        rounded.von_mises = [4.0 * (1.0 + 5e-11), 4.0]
        data = editor_solve.validate_result(model, rounded)
        self.assertEqual(len(data["von_mises"]), 2)
        # Contraintes à 1e200 : sxx² déborderait, la forme normalisée reste finie.
        huge = fake_result(model)
        huge.stress = [[1e200, 0.0, 1e200], [1e200, 1e200, 0.0]]
        huge.von_mises = [2e200, 1e200]
        data = editor_solve.validate_result(model, huge)
        self.assertEqual(data["stresses"][0], (1e200, 0.0, 1e200))
        # Une combinaison dont le von Mises dépasserait f64 est refusée.
        overflowing = fake_result(model)
        overflowing.stress = [[1e308, 0.0, 1e308], [0.0, 0.0, 0.0]]
        overflowing.von_mises = [1e308, 0.0]
        with self.assertRaises(ResultError):
            editor_solve.validate_result(model, overflowing)
        # Valeur cohérente mais de signe négatif ou trop éloignée : refus.
        for value in (-4.0, 0.0, 4.0 + 1e-3):
            bad = fake_result(model)
            bad.von_mises[0] = value
            with self.subTest(value=value):
                with self.assertRaises(ResultError):
                    editor_solve.validate_result(model, bad)


class PathAndModelTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(prefix="catory-editor-solve-"))
        self.addCleanup(shutil.rmtree, self.temp, ignore_errors=True)
        self.model_path = self.temp / "model.json"
        sample_model().save(self.model_path)

    def test_collisions_aliases_links_and_output_directory_refused(self):
        original = self.model_path.read_bytes()
        result = self.temp / "result.txt"
        alias_symlink = self.temp / "alias.json"
        alias_symlink.symlink_to(self.model_path)
        alias_hard = self.temp / "hard.json"
        os.link(self.model_path, alias_hard)
        sub = self.temp / "sub"
        sub.mkdir()
        for target in (
                self.model_path, alias_symlink, alias_hard,
                sub / ".." / "model.json"):
            with self.subTest(target=target):
                with self.assertRaises(OutputError) as caught:
                    editor_solve.solve_command(
                        self.model_path, "1", target)
                self.assertIn("collision", str(caught.exception))
                self.assertEqual(self.model_path.read_bytes(), original)
        with self.assertRaises(OutputError):
            editor_solve.solve_command(self.model_path, "1", self.temp)
        self.assertEqual(self.model_path.read_bytes(), original)
        self.assertFalse(result.exists())

    def test_result_colliding_with_shared_lock_refused(self):
        lock = self.temp / "heavy.lock"
        with mock.patch.object(editor_solve, "LOCK_PATH", lock):
            with self.assertRaises(OutputError) as caught:
                editor_solve.solve_command(self.model_path, "1", lock)
            self.assertIn("collision", str(caught.exception))
            self.assertFalse(lock.exists())

    def test_model_regular_size_utf8_and_constraint_refusals(self):
        no_constraint = sample_model()
        no_constraint.constraints = []
        path = self.temp / "no_constraint.json"
        no_constraint.save(path)
        with self.assertRaises(InputError) as caught:
            editor_solve.load_model(path)
        self.assertIn("déplacement imposé", str(caught.exception))
        with mock.patch.object(editor_solve, "MAX_MODEL_BYTES", 10):
            with self.assertRaises(InputError):
                editor_solve.load_model(self.model_path)
        with self.assertRaises(InputError):
            editor_solve.load_model(self.temp / "absent.json")
        directory = self.temp / "dir"
        directory.mkdir()
        with self.assertRaises(InputError):
            editor_solve.load_model(directory)
        fifo = self.temp / "fifo"
        if hasattr(os, "mkfifo"):
            os.mkfifo(fifo)
            with self.assertRaises(InputError):
                editor_solve.load_model(fifo)
        bad = self.temp / "bad.json"
        bad.write_bytes(b"\xff\xfe")
        with self.assertRaises(ModelError):
            editor_solve.load_model(bad)


class PreflightFixtures(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(prefix="catory-editor-preflight-"))
        self.addCleanup(shutil.rmtree, self.temp, ignore_errors=True)
        self.root = self.temp / "cgroup"
        self.root.mkdir()
        (self.root / "cgroup.controllers").write_text("memory\n")
        self.parent = self.root / "job"
        self.leaf = self.parent / "leaf"
        self.leaf.mkdir(parents=True)
        self.level(self.parent, maximum="max", high="max", current=0)
        self.level(self.leaf, maximum="max", high="max", current=0)

    def level(self, node, *, high="max", maximum="max", current=0,
              swap_current="0", swap_max="max"):
        node.mkdir(parents=True, exist_ok=True)
        (node / "memory.max").write_text(str(maximum) + "\n")
        (node / "memory.high").write_text(str(high) + "\n")
        (node / "memory.current").write_text(str(current) + "\n")
        (node / "memory.swap.current").write_text(str(swap_current) + "\n")
        (node / "memory.swap.max").write_text(str(swap_max) + "\n")

    @staticmethod
    def meminfo(available_kib=8 * 1024 * 1024, total_kib=16 * 1024 * 1024):
        return (
            f"MemTotal:       {total_kib} kB\n"
            f"MemAvailable:   {available_kib} kB\n")

    def assert_refused(self, required, **kwargs):
        with self.assertRaises(PreflightError):
            editor_solve.preflight_memory(required, **kwargs)

    def test_host_and_all_ancestor_cgroups_checked_and_swap_excluded(self):
        gib = 1024 ** 3
        self.level(self.parent, maximum=16 * gib, high=12 * gib, current=1 * gib)
        self.level(self.leaf, maximum=8 * gib, high=7 * gib, current=2 * gib)
        text = editor_solve.preflight_memory(
            4 * gib, meminfo_text=self.meminfo(), proc_cgroup_text="0::/job/leaf\n",
            cgroup_root=self.root)
        self.assertEqual(text["effective_available_bytes"], 5 * gib)
        self.assertTrue(text["margin_ok"])
        self.assertTrue(text["swap_excluded"])
        self.assertEqual(len(text["cgroup"]["levels"]), 2)

        # Un ancêtre insuffisant bloque même si hôte et feuille sont larges.
        (self.parent / "memory.max").write_text(str(4 * gib) + "\n")
        (self.parent / "memory.current").write_text(str(1 * gib) + "\n")
        self.assert_refused(
            4 * gib, meminfo_text=self.meminfo(), proc_cgroup_text="0::/job/leaf\n",
            cgroup_root=self.root)
        # Un swap énorme n'est jamais compté comme disponible.
        (self.parent / "memory.max").write_text("max\n")
        self.level(self.leaf, maximum="max", high="max", current=0,
                   swap_current=str(3 * gib), swap_max=str(100 * gib))
        (self.leaf / "memory.max").write_text(str(4 * gib) + "\n")
        (self.leaf / "memory.current").write_text(str(1 * gib) + "\n")
        self.assert_refused(
            4 * gib, meminfo_text=self.meminfo(), proc_cgroup_text="0::/job/leaf\n",
            cgroup_root=self.root)
        self.assert_refused(
            4 * gib, meminfo_text=self.meminfo(available_kib=3 * 1024 * 1024),
            proc_cgroup_text="0::/job/leaf\n", cgroup_root=self.root)

    def test_root_interface_checked_when_present_and_skipped_when_absent(self):
        gib = 1024 ** 3
        self.level(self.leaf, maximum=8 * gib, current=0)
        text = editor_solve.preflight_memory(
            4 * gib, meminfo_text=self.meminfo(), proc_cgroup_text="0::/job/leaf\n",
            cgroup_root=self.root)
        self.assertFalse(text["cgroup"]["mount_root_memory_interface"])
        self.level(self.root, maximum=5 * gib, high="max", current=2 * gib)
        self.assert_refused(
            4 * gib, meminfo_text=self.meminfo(), proc_cgroup_text="0::/job/leaf\n",
            cgroup_root=self.root)
        # Interface partielle à la racine : refus strict, pas de contournement.
        (self.root / "memory.max").unlink()
        self.assert_refused(
            4 * gib, meminfo_text=self.meminfo(), proc_cgroup_text="0::/job/leaf\n",
            cgroup_root=self.root)

    def test_preflight_rejects_malformed_inputs_and_absent_controllers(self):
        self.level(self.leaf, maximum=8 * 1024 ** 3, current=0)
        gib = 1024 ** 3
        bad_meminfo = [
            "MemAvailable: 1 kB\n",
            "MemTotal: 1 kB\n",
            "MemTotal: 1 MiB\nMemAvailable: 1 kB\n",
            "MemTotal: 1 kB\nMemAvailable: 2 kB\n",
            "MemTotal: 0 kB\nMemAvailable: 0 kB\n",
        ]
        for text in bad_meminfo:
            with self.subTest(meminfo=text):
                self.assert_refused(
                    4 * gib, meminfo_text=text,
                    proc_cgroup_text="0::/job/leaf\n", cgroup_root=self.root)
        for text in ("", "1::/\n", "0::/\n0::/job\n", "0::relative\n",
                     "0::/../job\n"):
            with self.subTest(cgroup=text):
                self.assert_refused(
                    4 * gib, meminfo_text=self.meminfo(),
                    proc_cgroup_text=text, cgroup_root=self.root)
        (self.leaf / "memory.max").write_text("8x\n")
        self.assert_refused(
            4 * gib, meminfo_text=self.meminfo(),
            proc_cgroup_text="0::/job/leaf\n", cgroup_root=self.root)
        (self.leaf / "memory.max").unlink()
        self.assert_refused(
            4 * gib, meminfo_text=self.meminfo(),
            proc_cgroup_text="0::/job/leaf\n", cgroup_root=self.root)
        (self.root / "cgroup.controllers").unlink()
        self.assert_refused(
            4 * gib, meminfo_text=self.meminfo(),
            proc_cgroup_text="0::/job/leaf\n", cgroup_root=self.root)

    def test_required_memory_is_at_least_four_gib(self):
        model = sample_model()
        required = editor_solve.required_memory_bytes(model)
        self.assertGreaterEqual(required, 4 * 1024 ** 3)
        self.assertEqual(editor_solve.PREFLIGHT_MIN_BYTES, 4 * 1024 ** 3)
        self.assertGreater(editor_solve.estimate_peak_bytes(model), 0)


class LockedSolveTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(prefix="catory-editor-solvefull-"))
        self.addCleanup(shutil.rmtree, self.temp, ignore_errors=True)
        self.lock = self.temp / "heavy.lock"
        self.model_path = self.temp / "model.json"
        self.model = sample_model()
        self.model.save(self.model_path)
        self.result_path = self.temp / "result.txt"
        self.patches = [
            mock.patch.object(editor_solve, "LOCK_PATH", self.lock),
        ]
        for patcher in self.patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_fake(self, plane, *, factor="1", preflight=None):
        calls = []

        def fake_preflight(required):
            calls.append(("preflight", required, lock_is_held(self.lock)))
            if preflight is not None:
                return preflight(required)
            return {"required_bytes": required}

        with mock.patch.object(editor_solve, "preflight_memory",
                               side_effect=fake_preflight), \
                mock.patch.object(editor_solve.catory, "PlaneModel", plane):
            editor_solve.solve_command(
                self.model_path, factor, self.result_path)
        return calls

    def test_success_holds_single_lock_around_preflight_and_solver(self):
        result = fake_result(self.model)
        plane = plane_class(result=result)
        locked_during_solve = []
        inherited_lock = []
        original_solve = plane.solve
        test_lock = self.lock

        def solving(self, **kwargs):
            locked_during_solve.append(lock_is_held(test_lock))
            passed = kwargs.get("pass_fds")
            if isinstance(passed, tuple) and len(passed) == 1:
                info = os.fstat(passed[0])
                lock_info = os.stat(test_lock)
                inherited_lock.append(
                    (stat.S_ISREG(info.st_mode), info.st_ino == lock_info.st_ino,
                     info.st_dev == lock_info.st_dev))
            else:
                inherited_lock.append(None)
            return original_solve(self, **kwargs)

        plane.solve = solving
        preflight_calls = []
        with mock.patch.object(editor_solve, "preflight_memory",
                               side_effect=lambda required: preflight_calls.append(
                                   (required, lock_is_held(self.lock))) or {}), \
                mock.patch.object(editor_solve.catory, "PlaneModel", plane):
            editor_solve.solve_command(self.model_path, "0.5", self.result_path)
        self.assertEqual(preflight_calls[0][1], True)
        self.assertEqual(locked_during_solve, [True])
        self.assertEqual(inherited_lock, [(True, True, True)])
        self.assertFalse(lock_is_held(self.lock))
        self.assertEqual(len(plane.instances), 1)
        instance = plane.instances[0]
        self.assertEqual(instance.young, 210e9)
        self.assertEqual(instance.poisson, 0.3)
        self.assertEqual(instance.thickness, 0.01)
        self.assertEqual(instance.mesh.points, [
            (0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)])
        self.assertEqual(instance.mesh.cells, [(0, 1, 3), (0, 3, 2)])
        self.assertEqual(instance.calls, [
            ("fix", 0, 0.0, None, None),
            ("fix", 0, None, 0.0, None),
            ("fix", 3, 0.0005, None, None),
            ("force", 1, 50.0, None, None),
            ("force", 1, 25.25, None, None),
            ("force", 2, None, -1.0, None),
        ])
        self.assertEqual(
            set(instance.solve_kwargs), {"timeout", "pass_fds"})
        self.assertEqual(instance.solve_kwargs["timeout"],
                         editor_solve.SOLVE_TIMEOUT_S)
        self.assertEqual(len(instance.solve_kwargs["pass_fds"]), 1)
        self.assertTrue(self.result_path.exists())
        self.assertTrue(self.result_path.read_text(encoding="ascii").startswith(
            "CATORY-EDITOR-RESULT 1\n"))

    def test_heavy_lock_takes_once_and_releases(self):
        real_flock = fcntl.flock
        ops = []

        def recording_flock(fd, operation):
            ops.append(operation)
            return real_flock(fd, operation)

        with mock.patch.object(editor_solve.fcntl, "flock",
                               new=recording_flock):
            with editor_solve.heavy_lock():
                probe = os.open(self.lock, os.O_RDWR | os.O_CREAT, 0o666)
                try:
                    with self.assertRaises(BlockingIOError):
                        real_flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                finally:
                    os.close(probe)
        self.assertEqual(ops, [fcntl.LOCK_EX | fcntl.LOCK_NB])
        self.assertFalse(lock_is_held(self.lock))

    def test_busy_lock_is_refused_without_preflight_or_solver(self):
        self.result_path.write_text("ancien\n", encoding="utf-8")
        holder = open(self.lock, "a+", encoding="utf-8")
        self.addCleanup(holder.close)
        fcntl.flock(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        plane = plane_class(result=fake_result(self.model))
        stdout = io.StringIO()
        stderr = io.StringIO()
        with mock.patch.object(editor_solve, "preflight_memory",
                               side_effect=AssertionError("préflight appelé")), \
                mock.patch.object(editor_solve.catory, "PlaneModel", plane):
            with contextlib.redirect_stdout(stdout), \
                    contextlib.redirect_stderr(stderr):
                code = editor_run.main([
                    "solve", str(self.model_path), "1", str(self.result_path)])
        self.assertEqual(code, 1)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("erreur :", stderr.getvalue())
        self.assertIn("occupé", stderr.getvalue())
        self.assertEqual(plane.instances, [])
        self.assertEqual(self.result_path.read_text(encoding="utf-8"),
                         "ancien\n")
        fcntl.flock(holder.fileno(), fcntl.LOCK_UN)
        self.assertFalse(lock_is_held(self.lock))

    def test_real_run_solve_busy_refusal_is_single_call_without_retry(self):
        holder = open(self.lock, "a+", encoding="utf-8")
        self.addCleanup(holder.close)
        fcntl.flock(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        refusal = subprocess.CompletedProcess(
            [sys.executable], 1, "", "erreur : verrou partagé est occupé\n")
        calls = []

        def fake_run(args, **kwargs):
            calls.append((args, kwargs))
            probe = os.open(self.lock, os.O_RDWR)
            try:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(probe)
            return refusal

        with mock.patch.object(subprocess, "run", side_effect=fake_run):
            proc = RealSolveTests.run_solve(
                self.model_path, "1", self.result_path)
        self.assertIs(proc, refusal)
        self.assertEqual(len(calls), 1)
        args, kwargs = calls[0]
        self.assertEqual(args, [
            sys.executable, str(EDITOR_RUN), "solve", str(self.model_path),
            "1", str(self.result_path)])
        self.assertEqual(kwargs, {
            "cwd": REPO_ROOT, "capture_output": True, "text": True,
            "timeout": 240})
        self.assertFalse(self.result_path.exists())
        fcntl.flock(holder.fileno(), fcntl.LOCK_UN)
        self.assertFalse(lock_is_held(self.lock))

    def test_parent_death_keeps_lock_until_fake_child_exits(self):
        pidfile = self.temp / "solver.pid"
        stopfile = self.temp / "stop"
        fake = self.temp / "fakeplane"
        fake.write_text(
            f"#!{sys.executable}\n"
            "import os, pathlib, time\n"
            f"pathlib.Path({str(pidfile)!r}).write_text(str(os.getpid()))\n"
            f"stop = pathlib.Path({str(stopfile)!r})\n"
            "while not stop.exists():\n"
            "    time.sleep(0.01)\n"
            "raise SystemExit(1)\n",
            encoding="utf-8")
        fake.chmod(0o755)
        bridge = (
            "import sys, pathlib\n"
            f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
            "import ui.editor.solve as S\n"
            f"S.LOCK_PATH = pathlib.Path({str(self.lock)!r})\n"
            "S.preflight_memory = lambda required: {}\n"
            "from ui.editor import run\n"
            f"sys.exit(run.main(['solve', {str(self.model_path)!r}, "
            f"'1', {str(self.result_path)!r}]))\n")
        env = {**os.environ, "CATORY_PLANE": str(fake)}
        proc = subprocess.Popen(
            [sys.executable, "-c", bridge], cwd=REPO_ROOT, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        child_pid = None

        def cleanup():
            if child_pid is not None:
                try:
                    os.kill(child_pid, signal.SIGKILL)
                except OSError:
                    pass
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=10)
            for stream in (proc.stdout, proc.stderr):
                if stream is not None and not stream.closed:
                    stream.close()

        self.addCleanup(cleanup)
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if pidfile.exists():
                text = pidfile.read_text(encoding="utf-8").strip()
                if text:
                    child_pid = int(text)
                    break
            if proc.poll() is not None:
                _out, err = proc.communicate(timeout=5)
                self.fail(f"pont terminé trop tôt : {err}")
            time.sleep(0.01)
        self.assertIsNotNone(child_pid, "faux solveur non lancé")
        self.assertTrue(lock_is_held(self.lock))
        proc.send_signal(signal.SIGTERM)
        self.assertEqual(proc.wait(timeout=10), -signal.SIGTERM)
        os.kill(child_pid, 0)
        self.assertTrue(lock_is_held(self.lock))
        concurrent = subprocess.run(
            [sys.executable, "-c", bridge], cwd=REPO_ROOT, env=env,
            capture_output=True, text=True, timeout=30)
        self.assertEqual(concurrent.returncode, 1)
        self.assertEqual(concurrent.stdout, "")
        self.assertIn("occupé", concurrent.stderr)
        self.assertFalse(self.result_path.exists())
        self.assertTrue(lock_is_held(self.lock))
        stopfile.write_text("stop", encoding="utf-8")
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.01)
        else:
            self.fail("faux solveur toujours vivant")
        child_pid = None
        self.assertFalse(lock_is_held(self.lock))

    def test_solver_failures_release_lock_and_preserve_target(self):
        import catory as real_catory
        failures = [
            real_catory.BinaryNotFoundError("absent"),
            real_catory.InputRejected("refus", 2, "mauvais modèle"),
            real_catory.SolveFailed("échec", 1, "non convergence"),
            real_catory.SolverError("délai dépassé"),
            real_catory.OutputError("sortie invalide"),
            OSError("panne"),
            ValueError("valeur"),
        ]
        for error in failures:
            with self.subTest(error=type(error).__name__):
                self.result_path.write_text("ancien\n", encoding="utf-8")
                plane = plane_class(error=error)
                calls = []
                with mock.patch.object(
                        editor_solve, "preflight_memory",
                        side_effect=lambda required: calls.append(required) or {}), \
                        mock.patch.object(
                            editor_solve.catory, "PlaneModel", plane):
                    with self.assertRaises(SolveError):
                        editor_solve.solve_command(
                            self.model_path, "1", self.result_path)
                self.assertEqual(len(calls), 1)
                self.assertTrue(plane.instances)
                self.assertFalse(lock_is_held(self.lock))
                self.assertEqual(
                    self.result_path.read_text(encoding="utf-8"), "ancien\n")
                self.assertEqual(
                    sorted(p.name for p in self.temp.iterdir()),
                    ["heavy.lock", "model.json", "result.txt"])

    def test_invalid_model_or_factor_or_size_never_takes_lock(self):
        no_constraint = sample_model()
        no_constraint.constraints = []
        bad_model = self.temp / "bad.json"
        no_constraint.save(bad_model)
        with mock.patch.object(
                editor_solve, "preflight_memory",
                side_effect=AssertionError("préflight appelé")), \
                mock.patch.object(
                    editor_solve.catory, "PlaneModel",
                    side_effect=AssertionError("solveur appelé")):
            for model_path, factor in (
                    (self.model_path, "-1"),
                    (self.model_path, "1e-400"),
                    (self.model_path, "\u0661"),
                    (bad_model, "1"),
                    (self.temp / "absent.json", "1")):
                with self.subTest(model=model_path.name, factor=factor):
                    with self.assertRaises(SolveError):
                        editor_solve.solve_command(
                            model_path, factor, self.result_path)
            with mock.patch.object(editor_solve, "MAX_INTERACTIVE_TRIANGLES", 1):
                with self.assertRaises(InputError):
                    editor_solve.solve_command(
                        self.model_path, "1", self.result_path)
        self.assertFalse(lock_is_held(self.lock))

    def test_free_rotation_and_disconnected_supports_refused_before_lock(self):
        # 1) Bande traction_strip importée avec rotation libre autour du nœud 1.
        strip = import_gmsh(
            EXAMPLE_MSH, unit="mm", E_Pa=210e9, nu=0.3, thickness_m=0.01)
        strip.fix(1, "x", 0.0)
        strip.fix(1, "y", 0.0)
        strip.fix(2, "x", 0.0)
        strip_path = self.temp / "strip_free_rot.json"
        strip.save(strip_path)

        # 2) Maillage à deux composantes disjointes : la seconde a une rotation libre.
        split = EditorModel(
            [Node(1, 0.0, 0.0), Node(2, 0.0, 1.0), Node(3, 0.0, 4.0),
             Node(4, 1.0, 0.0), Node(5, 1.0, 1.0), Node(6, 1.0, 4.0)],
            [Triangle(1, 1, 4, 2), Triangle(2, 3, 5, 6)],
            ElasticMaterial(210e9, 0.3),
            0.01,
            constraints=[
                Constraint(1, "x", 0.0), Constraint(1, "y", 0.0),
                Constraint(2, "x", 0.0),
                Constraint(3, "x", 0.0), Constraint(3, "y", 0.0),
                Constraint(6, "x", 0.0),
            ],
        )
        split_path = self.temp / "split_free_rot.json"
        split.save(split_path)

        self.result_path.write_text("ancien\n", encoding="utf-8")
        with mock.patch.object(
                editor_solve, "heavy_lock",
                side_effect=AssertionError("verrou appelé")), \
                mock.patch.object(
                    editor_solve, "preflight_memory",
                    side_effect=AssertionError("préflight appelé")), \
                mock.patch.object(
                    editor_solve.catory, "PlaneModel",
                    side_effect=AssertionError("solveur appelé")):
            for path, expected_fragment in (
                    (strip_path, "rotation"),
                    (split_path, "composante du nœud 3")):
                with self.subTest(model=path.name):
                    with self.assertRaises(ModelError) as caught:
                        editor_solve.solve_command(
                            path, "1", self.result_path)
                    self.assertIn(expected_fragment, str(caught.exception))
                    stdout = io.StringIO()
                    stderr = io.StringIO()
                    with contextlib.redirect_stdout(stdout), \
                            contextlib.redirect_stderr(stderr):
                        code = editor_run.main([
                            "solve", str(path), "1", str(self.result_path)])
                    self.assertEqual(code, 1)
                    self.assertEqual(stdout.getvalue(), "")
                    self.assertIn("erreur :", stderr.getvalue())
                    self.assertIn(expected_fragment, stderr.getvalue())
        self.assertFalse(self.lock.exists())
        self.assertEqual(
            self.result_path.read_text(encoding="utf-8"), "ancien\n")

    def test_articulation_refused_before_lock_preflight_and_output(self):
        with mock.patch.object(editor_solve, "heavy_lock") as lock, \
                mock.patch.object(editor_solve, "preflight_memory") as preflight, \
                mock.patch.object(editor_solve.catory, "PlaneModel") as plane:
            for chain in (False, True):
                articulated_model(chain=chain).save(self.model_path)
                for existing in (False, True):
                    for cli in (False, True):
                        with self.subTest(chain=chain, existing=existing, cli=cli):
                            if existing:
                                self.result_path.write_bytes(b"ancien\n")
                            else:
                                self.result_path.unlink(missing_ok=True)
                            if cli:
                                stdout, stderr = io.StringIO(), io.StringIO()
                                with contextlib.redirect_stdout(stdout), \
                                        contextlib.redirect_stderr(stderr):
                                    code = editor_run.main([
                                        "solve", str(self.model_path), "1",
                                        str(self.result_path)])
                                self.assertEqual(code, 1)
                                self.assertEqual(stdout.getvalue(), "")
                                message = stderr.getvalue()
                                self.assertIn("erreur :", message)
                            else:
                                with self.assertRaises(ModelError) as caught:
                                    editor_solve.solve_command(
                                        self.model_path, "1", self.result_path)
                                message = str(caught.exception)
                            self.assertIn("articulation", message)
                            self.assertIn("nœud", message)
                            lock.assert_not_called()
                            preflight.assert_not_called()
                            plane.assert_not_called()
                            self.assertFalse(self.lock.exists())
                            if existing:
                                self.assertEqual(self.result_path.read_bytes(),
                                                 b"ancien\n")
                            else:
                                self.assertFalse(self.result_path.exists())

    def test_invalid_result_and_atomic_write_failure_preserve_target(self):
        self.result_path.write_text("ancien\n", encoding="utf-8")
        bad = fake_result(self.model)
        bad.displacement[0] = [math.nan, 0.0]
        plane = plane_class(result=bad)
        with self.assertRaises(ResultError):
            self.run_fake(plane)
        self.assertEqual(self.result_path.read_text(encoding="utf-8"),
                         "ancien\n")
        self.assertFalse(lock_is_held(self.lock))

        plane = plane_class(result=fake_result(self.model))
        real_replace = editor_model.os.replace

        def fail_replace(source, target):
            if Path(target) == self.result_path:
                raise OSError("panne disque")
            return real_replace(source, target)

        with mock.patch.object(editor_model.os, "replace",
                               side_effect=fail_replace):
            with self.assertRaises(OutputError):
                self.run_fake(plane)
        self.assertEqual(self.result_path.read_text(encoding="utf-8"),
                         "ancien\n")
        self.assertEqual(
            sorted(p.name for p in self.temp.iterdir()),
            ["heavy.lock", "model.json", "result.txt"])

    def test_cli_hook_usage_invalid_factor_and_collision_without_solver(self):
        result = self.temp / "out.txt"
        valid = subprocess.run(
            [sys.executable, str(EDITOR_RUN), "solve", str(self.model_path),
             "1"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(valid.returncode, 2)
        self.assertEqual(valid.stdout, "")
        self.assertIn("erreur :", valid.stderr)
        extra = subprocess.run(
            [sys.executable, str(EDITOR_RUN), "solve", str(self.model_path),
             "1", str(result), "extra"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(extra.returncode, 2)
        bad_factor = subprocess.run(
            [sys.executable, str(EDITOR_RUN), "solve", str(self.model_path),
             "\u0661", str(result)],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(bad_factor.returncode, 1)
        self.assertEqual(bad_factor.stdout, "")
        self.assertIn("erreur :", bad_factor.stderr)
        self.assertFalse(result.exists())
        collision = subprocess.run(
            [sys.executable, str(EDITOR_RUN), "solve", str(self.model_path),
             "1", str(self.model_path)],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(collision.returncode, 1)
        self.assertIn("collision", collision.stderr)
        self.assertTrue(self.model_path.exists())


def parse_result_contract(text):
    if "\r" in text or not text.endswith("\n"):
        raise AssertionError("sauts de ligne invalides")
    lines = text.split("\n")[:-1]
    for line in lines:
        line.encode("ascii")
        if not line or line != line.strip() or "  " in line or "\t" in line:
            raise AssertionError(f"ligne non canonique : {line!r}")
    index = 0

    def take(want=None):
        nonlocal index
        line = lines[index]
        index += 1
        fields = line.split(" ")
        if want is not None and len(fields) != want:
            raise AssertionError(f"champs invalides : {line!r}")
        return fields

    if take() != ["CATORY-EDITOR-RESULT", "1"]:
        raise AssertionError("en-tête résultat invalide")
    nodes_head = take(2)
    if nodes_head[0] != "NODES":
        raise AssertionError("section NODES attendue")
    nodes = [tuple(float(v) for v in take(2)) for _ in range(int(nodes_head[1]))]
    cells_head = take(2)
    if cells_head[0] != "CELLS":
        raise AssertionError("section CELLS attendue")
    cells = []
    for _ in range(int(cells_head[1])):
        fields = take(3)
        if any(not token.isdigit() for token in fields):
            raise AssertionError("indice de cellule invalide")
        cells.append(tuple(int(token) for token in fields))
    solve_head = take(3)
    if solve_head[0] != "SOLVE":
        raise AssertionError("ligne SOLVE attendue")
    iterations = int(solve_head[1])
    residual = float(solve_head[2])
    if iterations < 0 or not math.isfinite(residual) or residual < 0.0:
        raise AssertionError("diagnostic SOLVE invalide")
    result = {"nodes": nodes, "cells": cells, "iterations": iterations,
              "residual": residual}
    for name, width in (("DISPLACEMENTS", 2), ("REACTIONS", 2),
                        ("STRESSES", 4)):
        head = take(2)
        if head[0] != name or int(head[1]) != (
                len(nodes) if name != "STRESSES" else len(cells)):
            raise AssertionError(f"section {name} invalide")
        rows = [tuple(float(v) for v in take(width))
                for _ in range(int(head[1]))]
        if any(not math.isfinite(v) for row in rows for v in row):
            raise AssertionError(f"nombre non fini dans {name}")
        result[name.lower()] = rows
    if take() != ["END"] or index != len(lines):
        raise AssertionError("fin END invalide")
    return result


@unittest.skipUnless(
    REAL_ENABLED,
    "tests réels Blood plane désactivés : définir "
    "CATORY_EDITOR_REAL_TESTS=1 et réserver le verrou partagé")
class RealSolveTests(unittest.TestCase):
    """Calculs réels traction_strip, A/B et refus, séparés des tests légers."""

    @classmethod
    def setUpClass(cls):
        cls.temp = Path(tempfile.mkdtemp(prefix="catory-editor-real-"))
        cls.addClassCleanup(shutil.rmtree, cls.temp, ignore_errors=True)
        proc = subprocess.run(
            [sys.executable, str(EXAMPLE_SCRIPT), str(cls.temp)],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            raise AssertionError(f"exemple traction_strip : {proc.stderr}")
        cls.model_path = cls.temp / "model.json"

    @classmethod
    def run_solve(cls, model_path, factor, output):
        return subprocess.run(
            [sys.executable, str(EDITOR_RUN), "solve", str(model_path),
             str(factor), str(output)],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=240)

    def solve_ok(self, factor, name):
        output = self.temp / name
        proc = self.run_solve(self.model_path, factor, output)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, "")
        self.assertEqual(proc.stderr, "")
        raw = output.read_bytes()
        text = raw.decode("ascii")
        return parse_result_contract(text), raw

    def test_real_tangential_support_balances_horizontal_force(self):
        model = articulated_model()
        model.fix(4, "y", 0.0)
        path = self.temp / "tangential.json"
        output = self.temp / "tangential.txt"
        model.save(path)
        proc = self.run_solve(path, "1", output)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, "")
        self.assertEqual(proc.stderr, "")
        parsed = parse_result_contract(output.read_text(encoding="ascii"))
        self.assertEqual(parsed["nodes"], [(n.x_m, n.y_m) for n in model.nodes])
        self.assertEqual(parsed["cells"], [(0, 1, 2), (0, 3, 4)])
        self.assertGreaterEqual(parsed["iterations"], 0)
        self.assertGreaterEqual(parsed["residual"], 0.0)
        reactions = parsed["reactions"]
        self.assertAlmostEqual(math.fsum(rx for rx, _ in reactions) + 100.0,
                               0.0, delta=1e-6)
        self.assertAlmostEqual(math.fsum(ry for _, ry in reactions),
                               0.0, delta=1e-6)

    def test_real_traction_strip_analytic_and_contract(self):
        parsed, _raw = self.solve_ok("1", "result-a.txt")
        model = EditorModel.load(self.model_path)
        self.assertEqual(
            parsed["nodes"],
            [(node.x_m, node.y_m) for node in model.nodes])
        self.assertEqual(
            parsed["cells"],
            [(t.n1 - 1, t.n2 - 1, t.n3 - 1) for t in model.triangles])
        self.assertGreaterEqual(parsed["iterations"], 0)
        self.assertGreaterEqual(parsed["residual"], 0.0)
        # Solution analytique de la bande en traction : sigma=21 MPa,
        # ux(1 m)=1e-4 m, uy(0,2 m)=-6e-6 m.
        displacement = parsed["displacements"]
        self.assertAlmostEqual(displacement[1][0], 1e-4, places=11)
        self.assertAlmostEqual(displacement[3][0], 1e-4, places=11)
        self.assertAlmostEqual(displacement[1][1], 0.0, places=11)
        self.assertAlmostEqual(displacement[3][1], -6e-6, places=10)
        self.assertAlmostEqual(displacement[2][0], 0.0, places=12)
        self.assertAlmostEqual(displacement[2][1], -6e-6, places=10)
        self.assertAlmostEqual(displacement[0][0], 0.0, places=12)
        self.assertAlmostEqual(displacement[0][1], 0.0, places=12)
        reactions = parsed["reactions"]
        self.assertAlmostEqual(
            reactions[0][0] + reactions[2][0], -42000.0, delta=1e-4)
        self.assertAlmostEqual(reactions[0][1], 0.0, delta=1e-4)
        for index in (1, 3):
            self.assertAlmostEqual(reactions[index][0], 0.0, delta=1e-4)
            self.assertAlmostEqual(reactions[index][1], 0.0, delta=1e-4)
        for sxx, syy, sxy, vm in parsed["stresses"]:
            self.assertAlmostEqual(sxx, 21e6, delta=1.0)
            self.assertAlmostEqual(syy, 0.0, delta=1.0)
            self.assertAlmostEqual(sxy, 0.0, delta=1.0)
            self.assertAlmostEqual(vm, 21e6, delta=1.0)

    def test_real_traction_strip_compression_pressure_and_witness(self):
        model = import_gmsh(
            EXAMPLE_MSH, unit="mm", E_Pa=210e9, nu=0.3, thickness_m=0.01)
        model.fix_group("left", "x", 0.0)
        model.fix_group("bottom_left", "y", 0.0)
        model.pressure_group("right", 21e6, unit="Pa")
        comp_path = self.temp / "compression.json"
        comp_out = self.temp / "compression.txt"
        model.save(comp_path)
        proc = self.run_solve(comp_path, "1", comp_out)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        parsed = parse_result_contract(comp_out.read_bytes().decode("ascii"))

        def check_compression(parsed):
            expected = [(0.0, 0.0), (-1e-4, 0.0),
                        (0.0, 6e-6), (-1e-4, 6e-6)]
            self.assertEqual(len(parsed["displacements"]), 4)
            for i, (ux, uy) in enumerate(expected):
                dx, dy = parsed["displacements"][i]
                self.assertAlmostEqual(dx, ux, places=11)
                self.assertAlmostEqual(dy, uy, places=11)
            reactions = parsed["reactions"]
            self.assertAlmostEqual(
                reactions[0][0] + reactions[2][0], 42000.0, delta=1e-4)
            for i, (rx, ry) in enumerate(reactions):
                self.assertAlmostEqual(ry, 0.0, delta=1e-4)
                if i in (1, 3):
                    self.assertAlmostEqual(rx, 0.0, delta=1e-4)
            self.assertEqual(len(parsed["stresses"]), 2)
            for sxx, syy, sxy, vm in parsed["stresses"]:
                self.assertAlmostEqual(sxx, -21e6, delta=1.0)
                self.assertAlmostEqual(syy, 0.0, delta=1.0)
                self.assertAlmostEqual(sxy, 0.0, delta=1.0)
                self.assertAlmostEqual(vm, 21e6, delta=1.0)

        check_compression(parsed)
        witness = parsed.copy()
        witness["stresses"] = [
            (-sxx, syy, sxy, vm) for sxx, syy, sxy, vm in parsed["stresses"]]
        with self.assertRaises(AssertionError):
            check_compression(witness)

    def test_real_mixed_persistent_pressure_and_frozen_witness(self):
        def strip():
            model = import_gmsh(
                EXAMPLE_MSH, unit="mm", E_Pa=210e9, nu=0.3, thickness_m=0.01)
            model.fix_group("left", "x", 0.0)
            model.fix_group("bottom_left", "y", 0.0)
            return model

        mixed_a = strip()
        mixed_a.add_pressure("p", "right", 21e6)
        for node in (2, 4):
            mixed_a.force(node, "x", 4200.0)
        path_a = self.temp / "mixed-a.json"
        mixed_a.save(path_a)
        mixed_b = EditorModel.load(path_a)
        mixed_b.set_thickness(0.02)
        path_b = self.temp / "mixed-b.json"
        mixed_b.save(path_b)
        frozen = strip()
        frozen.pressure_group("right", 21e6)
        frozen.set_thickness(0.02)
        path_frozen = self.temp / "frozen.json"
        frozen.save(path_frozen)

        def solve(path):
            output = path.with_suffix(".txt")
            proc = self.run_solve(path, "1", output)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            return parse_result_contract(output.read_bytes().decode("ascii"))

        def check(parsed, rx_left, sigma, ux, uy, energy):
            displacement = parsed["displacements"]
            reactions = parsed["reactions"]
            self.assertEqual(len(displacement), 4)
            self.assertEqual(len(reactions), 4)
            for i, (dx, dy) in enumerate(displacement):
                self.assertAlmostEqual(dx, ux if i in (1, 3) else 0.0, places=11)
                self.assertAlmostEqual(dy, uy if i in (2, 3) else 0.0, places=11)
                rx, ry = reactions[i]
                self.assertAlmostEqual(rx, rx_left / 2 if i in (0, 2) else 0.0,
                                       delta=1e-4)
                self.assertAlmostEqual(ry, 0.0, delta=1e-4)
            self.assertAlmostEqual(reactions[0][0] + reactions[2][0], rx_left,
                                   delta=1e-4)
            self.assertEqual(len(parsed["stresses"]), 2)
            for sxx, syy, sxy, von_mises in parsed["stresses"]:
                self.assertAlmostEqual(sxx, sigma, delta=1.0)
                self.assertAlmostEqual(syy, 0.0, delta=1.0)
                self.assertAlmostEqual(sxy, 0.0, delta=1.0)
                self.assertAlmostEqual(von_mises, abs(sigma), delta=1.0)
            # Deux forces horizontales égales sur le bord droit.
            half_work = 0.5 * sum(
                (-rx_left / 2) * displacement[i][0] for i in (1, 3))
            self.assertAlmostEqual(half_work, energy, delta=1e-6)

        check(solve(path_a), 33600, -16.8e6, -8e-5, 4.8e-6, 1.344)
        expected_b = (75600, -18.9e6, -9e-5, 5.4e-6, 3.402)
        check(solve(path_b), *expected_b)
        witness = solve(path_frozen)
        check(witness, 42000, -10.5e6, -5e-5, 3e-6, 1.05)
        with self.assertRaises(AssertionError):
            check(witness, *expected_b)
        with self.assertRaises(AssertionError):
            check(witness, 84000, -21e6, -1e-4, 6e-6, 4.2)

    def test_real_traction_strip_ab_linearity(self):
        a, raw_a = self.solve_ok("1", "ab-a.txt")
        b, raw_b = self.solve_ok("0.5", "ab-b.txt")
        self.assertNotEqual(raw_a, raw_b)
        self.assertEqual(a["nodes"], b["nodes"])
        self.assertEqual(a["cells"], b["cells"])
        for name in ("displacements", "reactions", "stresses"):
            for row_a, row_b in zip(a[name], b[name]):
                for va, vb in zip(row_a, row_b):
                    self.assertAlmostEqual(vb, 0.5 * va, delta=max(
                        abs(va) * 1e-11, 1e-12))

    def test_real_cli_refusals_leave_no_partial_output(self):
        output = self.temp / "refus.txt"
        output.write_text("ancien\n", encoding="utf-8")
        for factor in ("-1", "1e-400", "\u0661", "nan"):
            with self.subTest(factor=factor):
                proc = subprocess.run(
                    [sys.executable, str(EDITOR_RUN), "solve",
                     str(self.model_path), factor, str(output)],
                    cwd=REPO_ROOT, capture_output=True, text=True, timeout=30)
                self.assertEqual(proc.returncode, 1)
                self.assertEqual(proc.stdout, "")
                self.assertIn("erreur :", proc.stderr)
                self.assertEqual(output.read_text(encoding="utf-8"),
                                 "ancien\n")
        no_constraint = EditorModel.load(self.model_path)
        no_constraint.constraints = []
        bad_model = self.temp / "no-constraint.json"
        no_constraint.save(bad_model)
        missing = self.temp / "missing.txt"
        proc = subprocess.run(
            [sys.executable, str(EDITOR_RUN), "solve", str(bad_model),
             "1", str(missing)],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("déplacement imposé", proc.stderr)
        self.assertFalse(missing.exists())


if __name__ == "__main__":
    unittest.main()
