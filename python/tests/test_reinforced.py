"""Tests of the installed `catory.reinforced` interface.

Covers:
- Python >= 3.9 syntax/AST compatibility and package surface;
- byte-for-byte parity between `catory._reinforced_pilot` and `reinforced/pilot.py`
  (preserving the pinned SHA-256 of `reinforced/pilot.py`);
- exception hierarchy bridging `catory.errors` and `pilot` exceptions;
- binary discovery via `catory.engine.find_binary("reinforced", binary)` and
  `CATORY_REINFORCED` / `CATORY_HOME` (never `PATH` or CWD);
- units, input validation and refusals across all four paths;
- truncated stdout, stderr on exit 0, exit status 1/2 and timeout handling;
- historical `pilot` and `tie2d_adapter` backwards compatibility;
- full old-vs-new parity on the real Blood `reinforced` binary across all four
  paths (`solve`, `solve_bar`, `solve_bar_mesh`, `solve_coupled_tie`),
  loading-unloading-reloading cycles, analytical references, Mazars tension
  limits and the 256-node coupled solver cap.
"""
from __future__ import annotations

import ast
import dataclasses
import hashlib
import math
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import catory
import catory.reinforced as reinforced
from catory import _reinforced_pilot as packaged_pilot

REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_PILOT = REPO_ROOT / "reinforced" / "pilot.py"
REPO_ADAPTER = REPO_ROOT / "reinforced" / "tie2d_adapter.py"
PINNED_PILOT_SHA256 = (
    "b321806395bd0016527b7b45b33638b7798ec967245106c84adb46dba9e470d0"
)


def _load_repo_pilot():
    import importlib.util

    spec = importlib.util.spec_from_file_location("_repo_reinforced_pilot", REPO_PILOT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


def _structured_mesh(nx: int, ny: int, width: float, height: float):
    nodes = [
        (width * i / nx, height * j / ny)
        for j in range(ny + 1)
        for i in range(nx + 1)
    ]
    triangles = []
    for j in range(ny):
        for i in range(nx):
            n0 = j * (nx + 1) + i
            n1 = n0 + 1
            n2 = n0 + (nx + 1)
            n3 = n2 + 1
            triangles.extend(((n0, n1, n3), (n0, n3, n2)))
    return nodes, triangles


def _make_fake_binary(folder: Path, script_body: str, name: str = "fake_reinforced") -> Path:
    path = folder / name
    path.write_text("#!/bin/sh\n" + script_body + "\n", encoding="utf-8")
    path.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
    return path


def _close(got: float, want: float, scale: float = 1.0, tol: float = 1e-10) -> bool:
    return abs(got - want) <= tol * max(abs(got), abs(want), abs(scale), 1e-300)


class StaticAndPackagingTests(unittest.TestCase):
    def test_public_api_surface(self):
        expected = {
            "MAZARS_LOADING_REL",
            "Concrete", "Steel", "Section", "StepRecord", "Result",
            "Triangle", "Rebar", "BarStepRecord", "BarResult",
            "MeshBarSegment", "MeshBarSegmentStep", "MeshBarStepRecord",
            "MeshBarResult", "partition_bar", "format_mesh_bar_model",
            "solve_bar_mesh",
            "ElasticConcrete", "MazarsConcrete", "CoupledTieModel",
            "CoupledConcreteElementStep", "CoupledSteelSegmentStep",
            "CoupledNodeStep", "CoupledStepRecord", "CoupledResult",
            "format_coupled_model", "solve_coupled_tie",
            "BinaryNotFoundError", "OutputError",
            "InputRejected", "SolveFailed", "PilotError",
            "find_binary",
            "format_model", "solve", "format_bar_model", "solve_bar",
        }
        self.assertTrue(expected.issubset(set(reinforced.__all__)))
        for name in expected:
            self.assertTrue(hasattr(reinforced, name), f"missing {name}")

    def test_python_39_ast_compatibility(self):
        targets = [
            Path(reinforced.__file__).resolve(),
            Path(packaged_pilot.__file__).resolve(),
        ]
        example = REPO_ROOT / "python" / "examples" / "reinforced_tie.py"
        if example.is_file():
            targets.append(example)
        for path in targets:
            source = path.read_text(encoding="utf-8")
            ast.parse(source, filename=str(path), feature_version=(3, 9))

    def test_packaged_pilot_matches_repo_pilot_bytes_and_pinned_sha(self):
        packaged_bytes = Path(packaged_pilot.__file__).resolve().read_bytes()
        packaged_sha = hashlib.sha256(packaged_bytes).hexdigest()
        self.assertEqual(packaged_sha, PINNED_PILOT_SHA256)
        if REPO_PILOT.is_file():
            repo_bytes = REPO_PILOT.read_bytes()
            self.assertEqual(packaged_bytes, repo_bytes)
            self.assertEqual(
                hashlib.sha256(repo_bytes).hexdigest(), PINNED_PILOT_SHA256,
            )

    def test_exception_hierarchy(self):
        self.assertIs(reinforced.BinaryNotFoundError, catory.BinaryNotFoundError)
        self.assertTrue(issubclass(reinforced.PilotError, packaged_pilot.PilotError))
        self.assertTrue(issubclass(reinforced.PilotError, catory.CatoryError))
        self.assertTrue(issubclass(reinforced.InputRejected, reinforced.PilotError))
        self.assertTrue(issubclass(reinforced.InputRejected, packaged_pilot.InputRejected))
        self.assertTrue(issubclass(reinforced.InputRejected, catory.InputRejected))
        self.assertTrue(issubclass(reinforced.InputRejected, catory.SolverError))
        self.assertTrue(issubclass(reinforced.InputRejected, catory.CatoryError))
        self.assertTrue(issubclass(reinforced.SolveFailed, reinforced.PilotError))
        self.assertTrue(issubclass(reinforced.SolveFailed, packaged_pilot.SolveFailed))
        self.assertTrue(issubclass(reinforced.SolveFailed, catory.SolveFailed))
        self.assertTrue(issubclass(reinforced.SolveFailed, catory.SolverError))
        self.assertTrue(issubclass(reinforced.SolveFailed, catory.CatoryError))
        self.assertTrue(issubclass(reinforced.OutputError, reinforced.PilotError))
        self.assertTrue(issubclass(reinforced.OutputError, packaged_pilot.PilotError))
        self.assertTrue(issubclass(reinforced.OutputError, catory.OutputError))
        self.assertTrue(issubclass(reinforced.OutputError, catory.CatoryError))

        err = reinforced.InputRejected("bad model", returncode=2, stderr="bad model")
        self.assertEqual(err.returncode, 2)
        self.assertEqual(err.stderr, "bad model")
        self.assertEqual(str(err), "bad model")

    def test_historical_pilot_and_tie2d_adapter_import(self):
        if not (REPO_PILOT.is_file() and REPO_ADAPTER.is_file()):
            return
        import subprocess

        python_dir = str(REPO_ROOT / "python")
        reinforced_dir = str(REPO_ROOT / "reinforced")

        # 1. Standalone isolated import of catory.reinforced without CWD or reinforced/.
        standalone = (
            "import sys\n"
            f"sys.path.insert(0, {python_dir!r})\n"
            "import catory.reinforced as r\n"
            "assert 'pilot' not in sys.modules\n"
            "assert 'tie2d_adapter' not in sys.modules\n"
            "assert hasattr(r, 'solve_coupled_tie')\n"
        )
        with tempfile.TemporaryDirectory() as neutral_cwd:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", standalone],
                cwd=neutral_cwd, capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

        # 2. Coexistence in BOTH import orders without mutating historical pilot.
        for order in ("pilot_first", "catory_first"):
            if order == "pilot_first":
                imports = (
                    "import pilot\n"
                    "import tie2d_adapter\n"
                    "orig = (pilot.PilotError, pilot.InputRejected, pilot.SolveFailed, pilot.CoupledResult, pilot.MAZARS_LOADING_REL)\n"
                    "import catory\n"
                    "import catory.reinforced as r\n"
                )
            else:
                imports = (
                    "import catory\n"
                    "import catory.reinforced as r\n"
                    "assert 'pilot' not in sys.modules\n"
                    "import pilot\n"
                    "import tie2d_adapter\n"
                    "orig = (pilot.PilotError, pilot.InputRejected, pilot.SolveFailed, pilot.CoupledResult, pilot.MAZARS_LOADING_REL)\n"
                )
            code = (
                "import sys\n"
                "from pathlib import Path\n"
                f"sys.path.insert(0, {python_dir!r})\n"
                f"sys.path.insert(0, {reinforced_dir!r})\n"
                + imports
                + "assert (pilot.PilotError, pilot.InputRejected, pilot.SolveFailed, pilot.CoupledResult, pilot.MAZARS_LOADING_REL) == orig\n"
                + "assert pilot.PilotError.__module__ == 'pilot'\n"
                + "assert pilot.InputRejected.__module__ == 'pilot'\n"
                + "assert pilot.SolveFailed.__module__ == 'pilot'\n"
                + "assert issubclass(pilot.InputRejected, pilot.PilotError)\n"
                + "assert issubclass(pilot.SolveFailed, pilot.PilotError)\n"
                + "assert not issubclass(pilot.PilotError, catory.CatoryError)\n"
                + "assert pilot.PilotError is not r.PilotError\n"
                + "assert pilot.InputRejected is not r.InputRejected\n"
                + "assert pilot.SolveFailed is not r.SolveFailed\n"
                + f"assert Path(pilot.__file__).resolve() == Path({str(REPO_PILOT.resolve())!r})\n"
                + "assert tie2d_adapter.pilot is pilot\n"
                + "assert pilot.MAZARS_LOADING_REL == r.MAZARS_LOADING_REL\n"
            )
            with tempfile.TemporaryDirectory() as neutral_cwd:
                proc = subprocess.run(
                    [sys.executable, "-I", "-c", code],
                    cwd=neutral_cwd, capture_output=True, text=True, check=False,
                )
                self.assertEqual(proc.returncode, 0, f"{order}: {proc.stderr}")


class BinaryDiscoveryTests(unittest.TestCase):
    def test_explicit_argument_and_env_precedence(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            explicit = _make_fake_binary(root, "exit 0", "explicit_bin")
            env_bin = _make_fake_binary(root, "exit 0", "env_bin")
            home_dir = root / "home_repo"
            home_bin_dir = home_dir / "reinforced" / "build"
            home_bin_dir.mkdir(parents=True)
            home_bin = _make_fake_binary(home_bin_dir, "exit 0", "reinforced")
            path_dir = root / "path_dir"
            path_dir.mkdir()
            _make_fake_binary(path_dir, "exit 0", "reinforced")

            with mock.patch.dict(
                os.environ,
                {
                    "CATORY_REINFORCED": str(env_bin),
                    "CATORY_HOME": str(home_dir),
                    "PATH": str(path_dir),
                },
                clear=True,
            ):
                self.assertEqual(
                    reinforced.find_binary(explicit), explicit.resolve(),
                )
                self.assertEqual(reinforced.find_binary(), env_bin.resolve())

            with mock.patch.dict(
                os.environ,
                {"CATORY_HOME": str(home_dir), "PATH": str(path_dir)},
                clear=True,
            ):
                self.assertEqual(reinforced.find_binary(), home_bin.resolve())

            # Non-executable explicit binary must fail with BinaryNotFoundError.
            non_exec = root / "not_executable"
            non_exec.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            non_exec.chmod(stat.S_IRUSR | stat.S_IWUSR)
            with self.assertRaises(catory.BinaryNotFoundError):
                reinforced.find_binary(non_exec)

            # Invalid CATORY_REINFORCED must fail, never fall back to CATORY_HOME or PATH.
            with mock.patch.dict(
                os.environ,
                {
                    "CATORY_REINFORCED": str(root / "missing"),
                    "CATORY_HOME": str(home_dir),
                    "PATH": str(path_dir),
                },
                clear=True,
            ):
                with self.assertRaises(catory.BinaryNotFoundError):
                    reinforced.find_binary()


class ValidationAndFakeBinaryTests(unittest.TestCase):
    def setUp(self):
        self.concrete = reinforced.Concrete(30e9, 1e-4, 0.8, 12000.0)
        self.steel = reinforced.Steel(210e9, 500e6, 2e9)
        self.section = reinforced.Section(0.01, 0.0005)
        self.triangle = reinforced.Triangle(0.0, 0.0, 2.0, 0.0, 0.0, 2.0)
        self.rebar = reinforced.Rebar(0.0005, 0.2, 0.2, 1.2, 0.6)

    def test_units_and_input_validation_refusals(self):
        with self.assertRaises(ValueError):
            reinforced.Concrete(0.0, 1e-4, 0.8, 12000.0)
        with self.assertRaises(ValueError):
            reinforced.Concrete(30e9, 0.0, 0.8, 12000.0)
        with self.assertRaises(ValueError):
            reinforced.Concrete(30e9, 1e-4, 1.1, 12000.0)
        with self.assertRaises(ValueError):
            reinforced.Concrete(30e9, 1e-4, 0.8, -1.0)
        with self.assertRaises(ValueError):
            reinforced.Concrete(math.nan, 1e-4, 0.8, 12000.0)
        with self.assertRaises(ValueError):
            reinforced.Steel(-1.0, 500e6, 2e9)
        with self.assertRaises(ValueError):
            reinforced.Steel(210e9, 0.0, 2e9)
        with self.assertRaises(ValueError):
            reinforced.Steel(210e9, 500e6, -1.0)
        with self.assertRaises(ValueError):
            reinforced.Section(0.0, 0.0005)
        with self.assertRaises(ValueError):
            reinforced.Section(0.01, -1e-4)
        with self.assertRaises(ValueError):
            reinforced.ElasticConcrete(30e9, 0.5)
        with self.assertRaises(ValueError):
            reinforced.ElasticConcrete(30e9, -1.0)
        with self.assertRaises(ValueError):
            reinforced.MazarsConcrete(30e9, 0.0, 0.0, 0.8, 10000.0)
        with self.assertRaises(ValueError):
            reinforced.Triangle(0.0, 0.0, 1.0, 0.0, 2.0, 0.0)
        with self.assertRaises(ValueError):
            reinforced.Rebar(0.0, 0.0, 0.0, 1.0, 0.0)
        with self.assertRaises(ValueError):
            reinforced.solve(self.concrete, self.steel, self.section, [])
        with self.assertRaises(ValueError):
            reinforced.solve(
                self.concrete, self.steel, self.section, [1e-4], timeout=0.0,
            )
        with self.assertRaises(ValueError):
            reinforced.solve(
                self.concrete, self.steel, self.section, [1e-4], timeout=True,
            )
        with self.assertRaises(ValueError):
            reinforced.solve(
                self.concrete, self.steel, self.section, [1e-4], timeout=10**400,
            )
        with self.assertRaises(ValueError):
            reinforced.solve_bar(
                self.steel, self.triangle,
                reinforced.Rebar(5e-4, -1.0, 0.0, 0.5, 0.5),
                [(0, 0, 1e-4, 0, 0, 0)],
            )
        nodes, tris = _structured_mesh(2, 2, 1.0, 1.0)
        with self.assertRaises(ValueError):
            reinforced.CoupledTieModel(
                reinforced.ElasticConcrete(30e9, 0.0),
                self.steel, 0.1, "local_net_volume",
                nodes, tris, reinforced.Rebar(3e-4, 0.0, 0.5, 1.0, 0.5),
                fixed=((0, 0),), driven=((0, 0),),
            )
        with self.assertRaises(ValueError):
            reinforced.CoupledTieModel(
                reinforced.ElasticConcrete(30e9, 0.0),
                self.steel, 0.0, "local_net_volume",
                nodes, tris, reinforced.Rebar(3e-4, 0.0, 0.5, 1.0, 0.5),
                fixed=((0, 0), (0, 1)), driven=((2, 0),),
            )

    def test_truncated_output_stderr_and_exit_codes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)

            # Empty stdout on exit 0 -> OutputError (also PilotError & CatoryError).
            empty_bin = _make_fake_binary(root, "exit 0", "empty")
            with self.assertRaises(reinforced.OutputError) as ctx:
                reinforced.solve(
                    self.concrete, self.steel, self.section, [1e-5],
                    binary=empty_bin,
                )
            self.assertIsInstance(ctx.exception, reinforced.PilotError)
            self.assertIsInstance(ctx.exception, catory.OutputError)

            # Missing trailing newline -> OutputError.
            no_nl = _make_fake_binary(
                root,
                "printf '# reinforced uniaxial tie\\n# concrete\\n# steel\\n# section\\n# columns step'",
                "no_nl",
            )
            with self.assertRaises(reinforced.OutputError):
                reinforced.solve(
                    self.concrete, self.steel, self.section, [1e-5],
                    binary=no_nl,
                )

            # Truncated mid-output (with trailing newline) -> parser PilotError wrapped as OutputError.
            trunc_lines = _make_fake_binary(
                root,
                "printf '# reinforced uniaxial tie\\n# concrete 30e9\\n# steel 210e9\\n# section 0.01\\n"
                "# columns step strain concrete_damage concrete_stress_Pa concrete_tangent_Pa "
                "concrete_regime concrete_energy_J_m3 steel_stress_Pa steel_yield_Pa "
                "steel_plastic_strain steel_alpha steel_tangent_Pa steel_dissipation_J_m3 "
                "steel_energy_J_m3 steel_regime concrete_force_N steel_force_N force_N tangent_N\\n'",
                "trunc_lines",
            )
            with self.assertRaises(reinforced.OutputError) as ctx_trunc:
                reinforced.solve(
                    self.concrete, self.steel, self.section, [1e-5],
                    binary=trunc_lines,
                )
            self.assertIsInstance(ctx_trunc.exception, reinforced.PilotError)
            self.assertIsInstance(ctx_trunc.exception, catory.OutputError)

            # Unexpected stderr on exit 0 -> OutputError.
            stderr_ok = _make_fake_binary(
                root,
                "printf 'warning\\n' >&2\nprintf '# reinforced uniaxial tie\\n'\nexit 0",
                "stderr_ok",
            )
            with self.assertRaises(reinforced.OutputError):
                reinforced.solve(
                    self.concrete, self.steel, self.section, [1e-5],
                    binary=stderr_ok,
                )

            # Exit code 2 -> InputRejected (both reinforced and catory).
            reject_bin = _make_fake_binary(
                root, "echo 'reinforced: invalid model' >&2\nexit 2", "reject",
            )
            with self.assertRaises(reinforced.InputRejected) as ctx2:
                reinforced.solve(
                    self.concrete, self.steel, self.section, [1e-5],
                    binary=reject_bin,
                )
            self.assertIsInstance(ctx2.exception, catory.InputRejected)
            self.assertEqual(ctx2.exception.returncode, 2)

            # Exit code 1 -> SolveFailed (both reinforced and catory).
            fail_bin = _make_fake_binary(
                root, "echo 'reinforced: newton failed' >&2\nexit 1", "fail",
            )
            with self.assertRaises(reinforced.SolveFailed) as ctx1:
                reinforced.solve(
                    self.concrete, self.steel, self.section, [1e-5],
                    binary=fail_bin,
                )
            self.assertIsInstance(ctx1.exception, catory.SolveFailed)
            self.assertEqual(ctx1.exception.returncode, 1)

            # Timeout -> SolveFailed with returncode=None.
            slow_bin = _make_fake_binary(root, "sleep 2\nexit 0", "slow")
            with self.assertRaises(reinforced.SolveFailed) as ctxt:
                reinforced.solve(
                    self.concrete, self.steel, self.section, [1e-5],
                    binary=slow_bin, timeout=0.05,
                )
            self.assertIsNone(ctxt.exception.returncode)

            # Truncated / empty stdout rejected across the other three paths too.
            with self.assertRaises(reinforced.OutputError):
                reinforced.solve_bar(
                    self.steel, self.triangle, self.rebar,
                    [(0, 0, 1e-4, 0, 0, 0)], binary=no_nl,
                )
            nodes, tris = _structured_mesh(2, 2, 1.0, 1.0)
            rebar_m = reinforced.Rebar(3e-4, 0.0, 0.5, 1.0, 0.5)
            with self.assertRaises(reinforced.OutputError):
                reinforced.solve_bar_mesh(
                    self.steel, nodes, tris, rebar_m,
                    [[0.0] * (2 * len(nodes))], binary=no_nl,
                )
            coupled_model = reinforced.CoupledTieModel(
                reinforced.ElasticConcrete(30e9, 0.0),
                self.steel, 0.1, "uniform_smeared_net",
                nodes, tris, rebar_m,
                fixed=((0, 0), (0, 1), (6, 0)), driven=((8, 0),),
            )
            with self.assertRaises(reinforced.OutputError):
                reinforced.solve_coupled_tie(
                    coupled_model, [1e-4], binary=no_nl,
                )

            # D1 regression: non-integer index in coupled # element / # segment header
            # must raise OutputError (CatoryError / PilotError), never raw ValueError.
            bad_coupled_headers = "\n".join([
                "# reinforced coupled T3 concrete + embedded rebar tie: small strain, perfect bond",
                "# concrete elastic Ec_Pa 3e10 nu 0",
                "# steel Es_Pa 2.1e11 fy_Pa 5e8 H_Pa 2e9",
                "# model thickness_m 0.1 formulation uniform_smeared_net nodes 9 elements 8 segments 4 bar_As_m2 0.0003 bar_length_m 1",
                *[f"# node_coord {i} {x} {y}" for i, (x, y) in enumerate(nodes)],
                "# element 0 0 x 4",
                *[f"# element {i} {a} {b} {c}" for i, (a, b, c) in enumerate(tris[1:], 1)],
                *[f"# segment {s} 0 1 2 0 0 1 0 0 1 0 0 1 0 1 0 0 0 0 0 0" for s in range(4)],
                "# concrete_columns " + " ".join(packaged_pilot._COUPLED_CONCRETE_COLUMNS),
                "# steel_columns " + " ".join(packaged_pilot._COUPLED_STEEL_COLUMNS),
                "# node_columns " + " ".join(packaged_pilot._COUPLED_NODE_COLUMNS),
                "# global_columns " + " ".join(packaged_pilot._COUPLED_GLOBAL_COLUMNS),
            ]) + "\n"
            with mock.patch.object(
                reinforced, "_run_reinforced", return_value=bad_coupled_headers,
            ):
                with self.assertRaises(reinforced.OutputError) as ctx_d1:
                    reinforced.solve_coupled_tie(coupled_model, [1e-4])
                self.assertIsInstance(ctx_d1.exception, catory.CatoryError)
                self.assertIsInstance(ctx_d1.exception, reinforced.PilotError)

    def test_strict_1d_tie_headers_and_constitutive_mutations(self):
        base_lines = [
            "# reinforced uniaxial tie: perfect bond, common imposed strain, additive forces",
            "# concrete Ec_Pa 3e10 K0 0.0001 AT 0.8 BT 10000",
            "# steel Es_Pa 2e11 fy_Pa 5e8 H_Pa 2e9",
            "# section Ac_m2 0.01 As_m2 0.001",
            "# columns " + " ".join(packaged_pilot._COLUMNS),
            "step 1 1e-5 0 300000 3e10 elastic 1.5 2e6 5e8 0 0 2e11 0 10 elastic 3000 2000 5000 5e8",
        ]
        c = reinforced.Concrete(3e10, 1e-4, 0.8, 10000.0)
        s = reinforced.Steel(2e11, 5e8, 2e9)
        sec = reinforced.Section(0.01, 0.001)

        def read_lines(lines):
            with mock.patch.object(
                reinforced, "_run_reinforced", return_value="\n".join(lines) + "\n",
            ):
                return reinforced.solve(c, s, sec, [1e-5])

        # Control passes cleanly.
        self.assertEqual(read_lines(base_lines).steps[0].force, 5000.0)

        # All 10 parent-reported mutations + concrete tangent/regime mutations must fail.
        mutations = [
            (1, {3: "1e10"}),                              # wrong concrete Ec header
            (2, {5: "nan"}),                               # malformed steel fy header
            (3, {2: "Ac_mm2"}),                            # wrong section unit key
            (5, {9: "1e9"}),                               # wrong steel yield
            (5, {13: "100"}),                              # spurious steel dissipation
            (5, {14: "-10"}),                              # negative steel energy
            (5, {15: "plastic"}),                          # wrong steel regime
            (5, {8: "0", 17: "0", 18: "3000", 14: "0"}),   # zero steel force, coherent sum
            (5, {12: "0", 19: "3e8"}),                     # zero steel tangent, coherent sum
            (5, {10: "1e-6", 11: "1e-6"}),                 # spurious plastic strain/alpha
            (5, {5: "0", 19: "2e8"}),                      # zero concrete tangent, coherent sum
            (5, {6: "secant"}),                            # wrong concrete regime
        ]
        for line_idx, changes in mutations:
            altered = list(base_lines)
            tokens = altered[line_idx].split()
            for idx, val in changes.items():
                tokens[idx] = val
            altered[line_idx] = " ".join(tokens)
            with self.subTest(line=line_idx, changes=changes):
                with self.assertRaises(reinforced.OutputError):
                    read_lines(altered)

        # Plastic loading + elastic unloading history (synthetic): valid accepted, tampered rejected.
        headers = list(base_lines[:5])
        headers[1] = headers[1].replace("0.0001", "0.01")
        headers[2] = headers[2].replace("2e9", "0")
        rows = [
            "step 1 0.003 0 9e7 3e10 elastic 135000 5e8 5e8 0.0005 0.0005 0 250000 625000 plastic 900000 500000 1400000 3e8",
            "step 2 0.001 0 3e7 3e10 secant 15000 1e8 5e8 0.0005 0.0005 2e11 250000 25000 elastic 300000 100000 400000 5e8",
        ]
        c_el = reinforced.Concrete(3e10, 0.01, 0.8, 10000.0)
        s_pp = reinforced.Steel(2e11, 5e8, 0.0)

        def parse_plastic(cur_rows):
            with mock.patch.object(
                reinforced, "_run_reinforced",
                return_value="\n".join(headers + cur_rows) + "\n",
            ):
                return reinforced.solve(c_el, s_pp, sec, [0.003, 0.001])

        self.assertEqual(parse_plastic(rows).steps[-1].force, 400000.0)
        tampered_rows = list(rows)
        tampered_rows[1] = (
            tampered_rows[1]
            .replace("1e8 5e8 0.0005 0.0005", "2e8 5e8 0 0.0005")
            .replace("25000 elastic", "100000 elastic")
            .replace("100000 400000", "200000 500000")
        )
        with self.assertRaises(reinforced.OutputError):
            parse_plastic(tampered_rows)

    def test_strict_1d_concrete_damage_cycle_and_roundoff(self):
        from itertools import product
        from types import SimpleNamespace

        headers = [
            "# reinforced uniaxial tie: perfect bond, common imposed strain, additive forces",
            "# concrete Ec_Pa 3e10 K0 0.0001 AT 0 BT 0",
            "# steel Es_Pa 2e11 fy_Pa 5e8 H_Pa 2e9",
            "# section Ac_m2 0.01 As_m2 0.001",
            "# columns " + " ".join(packaged_pilot._COLUMNS),
        ]
        # AT=0: sigma = Ec * K0 on active loading past K0, tangent = 0.
        rows = [
            "step 1 1e-4 0 3e6 3e10 elastic 150 2e7 5e8 0 0 2e11 0 1000 elastic 30000 20000 50000 5e8",
            "step 2 2e-4 .5 3e6 0 damage 300 4e7 5e8 0 0 2e11 0 4000 elastic 30000 40000 70000 2e8",
            "step 3 0 .5 0 1.5e10 secant 0 0 5e8 0 0 2e11 0 0 elastic 0 0 0 3.5e8",
            "step 4 -1e-4 .5 -1.5e6 1.5e10 secant 75 -2e7 5e8 0 0 2e11 0 1000 elastic -15000 -20000 -35000 3.5e8",
            "step 5 2e-4 .5 3e6 1.5e10 secant 300 4e7 5e8 0 0 2e11 0 4000 elastic 30000 40000 70000 3.5e8",
        ]
        c0 = reinforced.Concrete(3e10, 1e-4, 0.0, 0.0)
        s0 = reinforced.Steel(2e11, 5e8, 2e9)
        sec0 = reinforced.Section(0.01, 0.001)
        strains = [1e-4, 2e-4, 0.0, -1e-4, 2e-4]

        def read_cycle(cur_rows):
            with mock.patch.object(
                reinforced, "_run_reinforced",
                return_value="\n".join(headers + cur_rows) + "\n",
            ):
                return reinforced.solve(c0, s0, sec0, strains)

        # Control passes cleanly.
        self.assertEqual(read_cycle(rows).steps[-1].force, 70000.0)

        # All 5 concrete damage cycle mutations must fail.
        bad_histories = [
            (0, {6: "damage"}),
            (1, {5: "1.5e10", 19: "3.5e8"}),
            (2, {3: "0", 5: "3e10", 19: "5e8"}),
            (3, {3: "0", 4: "-3e6", 5: "3e10", 7: "150", 16: "-30000", 18: "-50000", 19: "5e8"}),
            (4, {6: "damage", 5: "0", 19: "2e8"}),
        ]
        for step_idx, changes in bad_histories:
            altered = list(rows)
            tokens = altered[step_idx].split()
            for idx, val in changes.items():
                tokens[idx] = val
            altered[step_idx] = " ".join(tokens)
            with self.subTest(step=step_idx + 1, changes=changes):
                with self.assertRaises(reinforced.OutputError):
                    read_cycle(altered)

        # 450 synthetic Blood exp(-arg/2)^2 roundoff states across AT x BT x strain path.
        total_states = 0
        k0 = 1e-4
        ec = 3e10
        path = [
            0.0, -0.001, k0, math.nextafter(k0, 1.0), k0 * 1.0000000001,
            0.00011, 0.0002, 0.001, 0.004, 0.0, 0.001, 0.004, -0.001, 0.01, 0.1,
        ]
        for at, bt in product((0.0, 0.01, 0.5, 0.8, 1.0), (0.0, 1e-8, 100.0, 12000.0, 1e7, 1e9)):
            k = 0.0
            synth_rows = []
            for eps in path:
                loading = eps > k
                k = max(k, eps)
                keep = 1.0
                if k > k0:
                    arg = bt * (k - k0)
                    half = math.exp(-0.5 * arg) if arg <= 1500.0 else 0.0
                    keep = min(1.0, (1.0 - at) * (k0 / k) + (at * half) * half)
                tangent = ec * keep
                if loading and keep < 1.0:
                    tangent -= ec * eps * ((1.0 - at) * (k0 / (k * k)) + at * bt * (half * half))
                synth_rows.append(SimpleNamespace(
                    step=len(synth_rows) + 1,
                    strain=eps,
                    concrete_damage=1.0 - keep,
                    concrete_tangent=tangent,
                    concrete_regime=("damage" if keep < 1.0 else "elastic") if loading else "secant",
                ))
            reinforced._check_concrete_cycle(reinforced.Concrete(ec, k0, at, bt), synth_rows)
            total_states += len(synth_rows)
        self.assertEqual(total_states, 450)


class RealSolverParityAndPhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.binary = reinforced.find_binary()
        cls.repo_pilot = _load_repo_pilot() if REPO_PILOT.is_file() else None

    def test_1d_tie_analytical_cycle_and_parity(self):
        # Closed-form Mazars tension case (E=1000, K0=1e-4, AT=0.5, BT=2000)
        # at 3e-4 (damage) then 1e-4 (unloading/secant) then -1e-4 (compression without crack closure).
        c = reinforced.Concrete(1000.0, 1e-4, 0.5, 2000.0)
        s = reinforced.Steel(2000.0, 1.0, 500.0)
        sec = reinforced.Section(2.0, 0.5)
        strains = (3e-4, 1e-4, -1e-4, 3e-4, 8e-4)

        with tempfile.TemporaryDirectory() as workdir:
            new_res = reinforced.solve(
                c, s, sec, strains, binary=self.binary, workdir=workdir,
            )
            self.assertTrue((Path(workdir) / "model.txt").is_file())
            self.assertTrue((Path(workdir) / "results.txt").is_file())

        # Analytical Mazars check at step 1 (eps = 3e-4).
        kappa = 3e-4
        keep = (1.0 - c.AT) * (c.K0 / kappa) + c.AT * math.exp(-c.BT * (kappa - c.K0))
        self.assertTrue(_close(new_res.steps[0].concrete_damage, 1.0 - keep, 1.0, 1e-12))
        self.assertTrue(_close(new_res.steps[0].concrete_stress, keep * c.Ec * kappa, 1.0, 1e-12))
        self.assertEqual(new_res.steps[0].concrete_regime, "damage")
        # Step 2 unloading & step 3 compression keep the exact same damage (no crack closure).
        self.assertEqual(new_res.steps[1].concrete_regime, "secant")
        self.assertEqual(new_res.steps[2].concrete_regime, "secant")
        self.assertTrue(_close(new_res.steps[1].concrete_damage, 1.0 - keep, 1.0, 1e-12))
        self.assertTrue(_close(new_res.steps[2].concrete_damage, 1.0 - keep, 1.0, 1e-12))
        self.assertTrue(_close(new_res.steps[2].concrete_stress, keep * c.Ec * (-1e-4), 1.0, 1e-12))

        if self.repo_pilot is not None:
            old_res = self.repo_pilot.solve(
                self.repo_pilot.Concrete(1000.0, 1e-4, 0.5, 2000.0),
                self.repo_pilot.Steel(2000.0, 1.0, 500.0),
                self.repo_pilot.Section(2.0, 0.5),
                strains,
                binary=self.binary,
            )
            self.assertEqual(
                [dataclasses.asdict(step) for step in new_res.steps],
                [dataclasses.asdict(step) for step in old_res.steps],
            )

    def test_1d_tie_real_plastic_and_exponential_mazars_cycle(self):
        # Full realistic 1D cycle: exponential Mazars tension damage (AT=0.8, BT=12000)
        # + steel yielding, unloading, reverse compression and reloading (hardening + perfect plasticity).
        concrete = reinforced.Concrete(30e9, 1e-4, 0.8, 12000.0)
        section = reinforced.Section(0.01, 0.0005)
        strains = (5e-5, 2e-4, 5e-4, 3e-3, 1e-3, -3e-3, 0.0, 4e-3)
        for hardening in (2e9, 0.0):
            steel = reinforced.Steel(210e9, 500e6, hardening)
            with self.subTest(H=hardening):
                new_res = reinforced.solve(
                    concrete, steel, section, strains, binary=self.binary,
                )
                self.assertEqual(len(new_res.steps), len(strains))
                self.assertEqual(new_res.steps[0].concrete_regime, "elastic")
                self.assertEqual(new_res.steps[1].concrete_regime, "damage")
                self.assertEqual(new_res.steps[3].steel_regime, "plastic")
                self.assertEqual(new_res.steps[4].steel_regime, "elastic")
                self.assertEqual(new_res.steps[4].concrete_regime, "secant")
                self.assertEqual(new_res.steps[5].steel_regime, "plastic")
                self.assertEqual(new_res.steps[5].concrete_regime, "secant")
                self.assertGreater(new_res.steps[5].steel_dissipation, new_res.steps[3].steel_dissipation)
                self.assertEqual(
                    new_res.steps[4].concrete_damage,
                    new_res.steps[3].concrete_damage,
                )
                self.assertEqual(
                    new_res.steps[5].concrete_damage,
                    new_res.steps[3].concrete_damage,
                )
                if self.repo_pilot is not None:
                    old_res = self.repo_pilot.solve(
                        self.repo_pilot.Concrete(30e9, 1e-4, 0.8, 12000.0),
                        self.repo_pilot.Steel(210e9, 500e6, hardening),
                        self.repo_pilot.Section(0.01, 0.0005),
                        strains,
                        binary=self.binary,
                    )
                    self.assertEqual(
                        [dataclasses.asdict(step) for step in new_res.steps],
                        [dataclasses.asdict(step) for step in old_res.steps],
                    )

    def test_bar_analytical_and_parity(self):
        # Analytical edge-bar reference: As=5e-4, triangle (0,0)-(2,0)-(0,2),
        # bar (0,0)-(2,0), u2x=2e-3 -> eps=1e-3, N=105000 N, f2x=105000 N, K22=5.25e7 N/m.
        steel = reinforced.Steel(210e9, 500e6, 2e9)
        tri = reinforced.Triangle(0.0, 0.0, 2.0, 0.0, 0.0, 2.0)
        rebar = reinforced.Rebar(5e-4, 0.0, 0.0, 2.0, 0.0)
        steps = (
            (0.0, 0.0, 2e-3, 0.0, 0.0, 0.0),
            (0.0, 0.0, 8e-3, 0.0, 0.0, 0.0),  # plastic
            (0.0, 0.0, 4e-3, 0.0, 0.0, 0.0),  # elastic unloading
        )
        new_res = reinforced.solve_bar(steel, tri, rebar, steps, binary=self.binary)
        self.assertTrue(_close(new_res.steps[0].axial_force, 105000.0, 105000.0, 1e-12))
        self.assertTrue(_close(new_res.steps[0].forces[2], 105000.0, 105000.0, 1e-12))
        self.assertTrue(_close(new_res.steps[0].tangent[2 * 6 + 2], 5.25e7, 5.25e7, 1e-12))
        self.assertEqual(new_res.steps[1].steel_regime, "plastic")
        self.assertEqual(new_res.steps[2].steel_regime, "elastic")
        self.assertEqual(
            new_res.steps[2].steel_plastic_strain,
            new_res.steps[1].steel_plastic_strain,
        )

        if self.repo_pilot is not None:
            old_res = self.repo_pilot.solve_bar(
                self.repo_pilot.Steel(210e9, 500e6, 2e9),
                self.repo_pilot.Triangle(0.0, 0.0, 2.0, 0.0, 0.0, 2.0),
                self.repo_pilot.Rebar(5e-4, 0.0, 0.0, 2.0, 0.0),
                steps,
                binary=self.binary,
            )
            self.assertEqual(
                [dataclasses.asdict(step) for step in new_res.steps],
                [dataclasses.asdict(step) for step in old_res.steps],
            )

    def test_bar_mesh_cycle_and_parity(self):
        steel = reinforced.Steel(210e9, 500e6, 2e9)
        nodes = [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (0.0, 1.0)]
        triangles = [(0, 1, 2), (0, 2, 3)]
        rebar = reinforced.Rebar(5e-4, 0.1, 0.2, 1.8, 0.8)
        steps = (
            (0.0, 0.0, 1e-3, 0.0, 1e-3, 0.0, 0.0, 0.0),
            (0.0, 0.0, 8e-3, 0.0, 8e-3, 0.0, 0.0, 0.0),
            (0.0, 0.0, 2e-3, 0.0, 2e-3, 0.0, 0.0, 0.0),
        )
        new_res = reinforced.solve_bar_mesh(
            steel, nodes, triangles, rebar, steps, binary=self.binary,
        )
        self.assertEqual(len(new_res.segments), 2)
        self.assertEqual(len(new_res.steps), 3)
        self.assertEqual(new_res.steps[1].segments[0].steel_regime, "plastic")
        self.assertEqual(new_res.steps[2].segments[0].steel_regime, "elastic")

        if self.repo_pilot is not None:
            old_res = self.repo_pilot.solve_bar_mesh(
                self.repo_pilot.Steel(210e9, 500e6, 2e9),
                nodes, triangles,
                self.repo_pilot.Rebar(5e-4, 0.1, 0.2, 1.8, 0.8),
                steps,
                binary=self.binary,
            )
            self.assertEqual(
                [dataclasses.asdict(step) for step in new_res.steps],
                [dataclasses.asdict(step) for step in old_res.steps],
            )

    def test_coupled_tie_elastic_and_mazars_parity_and_limits(self):
        nodes, triangles = _structured_mesh(4, 3, 0.8, 0.15)
        rebar = reinforced.Rebar(3e-4, 0.0, 0.075, 0.8, 0.075)
        fixed = ((0, 0), (5, 0), (10, 0), (15, 0), (0, 1))
        driven = ((4, 0), (9, 0), (14, 0), (19, 0))
        steel = reinforced.Steel(210e9, 500e6, 2e9)

        # 1. Elastic coupled tie: exact analytical stiffness (Ec*Ac_net + Es*As)/L.
        elastic_loads = (0.0, 8e-4, 2.4e-3, 1.6e-3, 0.0)
        elastic_model = reinforced.CoupledTieModel(
            reinforced.ElasticConcrete(30e9, 0.0),
            steel, 0.1, "uniform_smeared_net",
            nodes, triangles, rebar, fixed, driven,
        )
        el_res = reinforced.solve_coupled_tie(
            elastic_model, elastic_loads, binary=self.binary,
        )
        ac_net = 0.15 * 0.1 - 3e-4
        k_exact = (30e9 * ac_net + 210e9 * 3e-4) / 0.8
        self.assertTrue(_close(el_res.steps[1].tangent_condensed, k_exact, k_exact, 1e-10))
        self.assertTrue(
            _close(el_res.steps[1].reaction_driven_x, k_exact * 8e-4, k_exact * 8e-4, 1e-10),
        )

        # 2. Mazars coupled tie: damage, unloading, reloading, exact parity with repo pilot.
        mazars_loads = (0.0, 4e-5, 2e-4, 8e-4, 2.4e-3, 3.2e-3, 8e-4, 0.0)
        mazars_model = reinforced.CoupledTieModel(
            reinforced.MazarsConcrete(30e9, 0.0, 1e-4, 0.8, 10000.0),
            steel, 0.1, "local_net_volume",
            nodes, triangles, rebar, fixed, driven,
        )
        self.assertFalse(mazars_model.experimental_line_search)
        mz_res = reinforced.solve_coupled_tie(
            mazars_model, mazars_loads, binary=self.binary,
        )
        # Step 2 (u_bar = 2e-4) is on the Mazars softening saddle: negative concrete tangent,
        # reaction 44 250 N for this canonical tie.
        self.assertGreater(mz_res.steps[2].concrete_elements[0].damage, 0.0)
        self.assertEqual(
            mz_res.steps[6].concrete_elements[0].damage,
            mz_res.steps[5].concrete_elements[0].damage,
        )

        if self.repo_pilot is not None:
            old_model = self.repo_pilot.CoupledTieModel(
                self.repo_pilot.MazarsConcrete(30e9, 0.0, 1e-4, 0.8, 10000.0),
                self.repo_pilot.Steel(210e9, 500e6, 2e9),
                0.1, "local_net_volume",
                nodes, triangles,
                self.repo_pilot.Rebar(3e-4, 0.0, 0.075, 0.8, 0.075),
                fixed, driven,
            )
            old_res = self.repo_pilot.solve_coupled_tie(
                old_model, mazars_loads, binary=self.binary,
            )
            self.assertEqual(
                [dataclasses.asdict(step) for step in mz_res.steps],
                [dataclasses.asdict(step) for step in old_res.steps],
            )

    def test_coupled_tie_256_node_limit_refused_by_blood(self):
        # 128 x 1 strip: 258 nodes (> 256 cap) and 256 triangles (<= 2 * 258).
        nodes, triangles = _structured_mesh(128, 1, 12.8, 0.2)
        self.assertGreater(len(nodes), 256)
        rebar = reinforced.Rebar(3e-4, 0.0, 0.1, 12.8, 0.1)
        fixed = ((0, 0), (0, 1), (129, 0))
        driven = ((128, 0), (257, 0))
        model = reinforced.CoupledTieModel(
            reinforced.ElasticConcrete(30e9, 0.0),
            reinforced.Steel(210e9, 500e6, 2e9),
            0.1, "uniform_smeared_net",
            nodes, triangles, rebar, fixed, driven,
        )
        with self.assertRaises(reinforced.InputRejected) as ctx:
            reinforced.solve_coupled_tie(model, [1e-4], binary=self.binary)
        self.assertIsInstance(ctx.exception, catory.InputRejected)
        self.assertEqual(ctx.exception.returncode, 2)


def _support_model(p):
    return p.CoupledTieModel(p.ElasticConcrete(1000,0),p.Steel(2000,500,10),1.2,
        "uniform_smeared_net",[(0,0),(1,0),(0,1)],[(0,1,2)],p.Rebar(.1,0,0,1,0),
        [(0,0),(0,1),(2,0)],[(1,0)])


def _support_text(p, loads):
    lines=['# reinforced coupled T3 concrete + embedded rebar tie: small strain, perfect bond',
           '# concrete elastic Ec_Pa 1000 nu 0','# steel Es_Pa 2000 fy_Pa 500 H_Pa 10',
           '# model thickness_m 1.2 formulation uniform_smeared_net nodes 3 elements 1 segments 1 bar_As_m2 0.1 bar_length_m 1',
           '# node_coord 0 0 0','# node_coord 1 1 0','# node_coord 2 0 1',
           '# element 0 0 1 2','# segment 0 0 1 2 0 0 1 0 0 1 0 0 1 0 1 -1 0 1 0 0 0']
    for name in ['concrete','steel','node','global']:
        lines.append('# '+name+'_columns '+' '.join(getattr(p,'_COUPLED_'+name.upper()+'_COLUMNS')))
    for k,t in enumerate(loads):
        lines.extend([f'concrete {k} 0 .5 1 .5 {t} 0 0 {1000*t} 0 0 0 0 1000 1000 {500*t*t} {250*t*t}',
                      f'steel {k} 0 1 {t} {2000*t} 500 0 0 2000 0 0 {1000*t*t} elastic {200*t} {100*t*t} 0'])
        for i,j in enumerate([-1,1,0]):
            lines.append(f'node {k} {i} {(t if i==1 else 0)} 0 {j*500*t} 0 {j*200*t} 0 {j*700*t} 0')
        lines.append(f'global {k} {t} 2 1 0 0 0 0 700 {250*t*t} {100*t*t} {350*t*t} 0 0 0 0 0 0 {-700*t} {700*t} 0 0 .5 .1')
    return '\n'.join(lines)+'\n'


class PrescribedDisplacementTests(unittest.TestCase):
    """Affine manufactured solution, axial stiffness 500 + 200 N/m."""
    loads = (0., .01, -.02, 0.)

    def setUp(self):
        self.model = _support_model(packaged_pilot)
        self.text = _support_text(packaged_pilot, self.loads)

    def read(self, text):
        with mock.patch.object(reinforced, "_run_reinforced", return_value=text):
            return reinforced.solve_coupled_tie(self.model, iter(self.loads))

    def test_signed_cycle(self):
        result = self.read(self.text)
        self.assertEqual(tuple(s.nodes[1].ux for s in result.steps), self.loads)

    def test_translations(self):
        for step in range(len(self.loads)):
            for axis in (0, 1):
                lines = []
                for row in self.text.splitlines():
                    if row.startswith(f"node {step} "):
                        fields = row.split()
                        fields[3 + axis] = str(float(fields[3 + axis]) + .125)
                        row = " ".join(fields)
                    lines.append(row)
                with self.subTest(step=step, axis=axis):
                    with self.assertRaisesRegex(reinforced.OutputError, "prescribed"):
                        self.read("\n".join(lines) + "\n")

    def test_fixed_only_and_nonfinite(self):
        step = self.read(self.text).steps[1]
        for n, axis in self.model.fixed + self.model.driven:
            values = [math.nan, math.inf, -math.inf]
            if (n, axis) in self.model.fixed:
                values.append(1e-30)
            for value in values:
                nodes = list(step.nodes)
                field = "uy" if axis else "ux"
                nodes[n] = dataclasses.replace(nodes[n], **{field: value})
                record = dataclasses.replace(step, nodes=tuple(nodes))
                with self.subTest(node=n, axis=axis, value=value):
                    with self.assertRaisesRegex(
                        reinforced.OutputError, f"node {n}, axis {axis}"
                    ):
                        reinforced._check_prescribed(
                            self.model, record, self.loads[1]
                        )

    def test_driven_only(self):
        result = self.read(self.text)
        for k, step in enumerate(result.steps):
            target = self.loads[k]
            nodes = list(step.nodes)
            for value, accepted in ((math.nextafter(target, math.inf) if target else -0., True),
                                    (target * (1 + 1e-12) if target else 1e-30, False)):
                nodes[1] = dataclasses.replace(nodes[1], ux=value)
                record = dataclasses.replace(step, nodes=tuple(nodes))
                with self.subTest(step=k, displacement=value):
                    if accepted:
                        reinforced._check_prescribed(self.model, record, target)
                    else:
                        with self.assertRaisesRegex(reinforced.OutputError, "node 1, axis 0"):
                            reinforced._check_prescribed(self.model, record, target)


if __name__ == "__main__":
    unittest.main()
