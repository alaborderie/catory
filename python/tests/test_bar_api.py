"""Simulated and unit tests for `catory.bar` (does not execute `./build/bar`)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from decimal import Decimal
from fractions import Fraction
import math
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from xml.etree import ElementTree as ET

PACKAGE = Path(__file__).resolve().parent.parent
if str(PACKAGE) not in sys.path:
    sys.path.insert(0, str(PACKAGE))

from catory import bar as bar_mod  # noqa: E402
from catory.bar import (  # noqa: E402
    Bar1D,
    BarNode,
    BarResult,
    MAX_ELEMENTS,
    MIN_NORMAL,
    find_binary,
    solve,
)
from catory.errors import (  # noqa: E402
    BinaryNotFoundError,
    InputRejected,
    ModelError,
    OutputError,
    SolveFailed,
    SolverError,
)


def _write_executable(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    script = f"#!{sys.executable}\n{body}\n"
    path.write_text(script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


_EXACT_FAKE_SOLVER = """
from fractions import Fraction
import sys

if len(sys.argv) != 6:
    sys.stderr.write("bar: expected 5 arguments\\n")
    sys.exit(2)

L, A, E, F = (Fraction(float(a)) for a in sys.argv[1:5])
n = int(sys.argv[5])
out = sys.stdout
for i in range(n + 1):
    x = L * i / n
    u = F * x / (E * A)
    r = -F if i == 0 else Fraction(0)
    out.write(f"{i} {float(x)!r} {float(u)!r} {float(r)!r}\\n")
"""


class InputValidationTests(unittest.TestCase):
    def test_rejects_non_numeric_and_bool_parameters(self):
        for bad in ("2.0", b"2.0", memoryview(b"2.0"), True, False, None, [2.0], object()):
            with self.subTest(bad=bad):
                with self.assertRaises(ModelError):
                    Bar1D(bad, 1e-4, 210e9, 1000.0, 4)  # type: ignore[arg-type]
                with self.assertRaises(ModelError):
                    Bar1D(2.0, bad, 210e9, 1000.0, 4)  # type: ignore[arg-type]
                with self.assertRaises(ModelError):
                    Bar1D(2.0, 1e-4, bad, 1000.0, 4)  # type: ignore[arg-type]
                with self.assertRaises(ModelError):
                    Bar1D(2.0, 1e-4, 210e9, bad, 4)  # type: ignore[arg-type]

    def test_rejects_nonzero_decimal_or_fraction_underflowing_to_zero_and_huge_ints(self):
        with self.assertRaises(ModelError):
            Bar1D(1.0, 1.0, 1.0, Decimal("1e-400"), 1)
        with self.assertRaises(ModelError):
            Bar1D(1.0, 1.0, 1.0, Fraction(1, 10**400), 1)
        with self.assertRaises(ModelError):
            Bar1D(10**5000, 1.0, 1.0, 1.0, 1)
        with self.assertRaises(ModelError):
            Bar1D(1.0, 1.0, 1.0, 1.0, 10**5000)
        model = Bar1D(1.0, 1.0, 1.0, 1.0, 1)
        with self.assertRaises(ModelError):
            model.solve(timeout=10**5000)
        with self.assertRaises(ModelError):
            model.solve(max_output_bytes=-(10**5000))

    def test_rejects_non_finite_and_out_of_range_floats(self):
        subnormal = math.ldexp(1.0, -1050)
        self.assertGreater(subnormal, 0.0)
        self.assertLess(subnormal, MIN_NORMAL)

        for bad_pos in (0.0, -0.0, -1.0, float("nan"), float("inf"), float("-inf"), subnormal):
            with self.subTest(bad_pos=bad_pos):
                with self.assertRaises(ModelError):
                    Bar1D(bad_pos, 1e-4, 210e9, 1000.0, 4)
                with self.assertRaises(ModelError):
                    Bar1D(2.0, bad_pos, 210e9, 1000.0, 4)
                with self.assertRaises(ModelError):
                    Bar1D(2.0, 1e-4, bad_pos, 1000.0, 4)

        for bad_force in (float("nan"), float("inf"), float("-inf"), subnormal, -subnormal):
            with self.subTest(bad_force=bad_force):
                with self.assertRaises(ModelError):
                    Bar1D(2.0, 1e-4, 210e9, bad_force, 4)

    def test_accepts_zero_and_normal_boundary_values(self):
        m0 = Bar1D(MIN_NORMAL, MIN_NORMAL, MIN_NORMAL, -0.0, 1)
        self.assertEqual(m0.force_n, 0.0)
        self.assertEqual(m0.argv()[3], "0.0")
        m_max = Bar1D(1.0, 1.0, 1.0, -MIN_NORMAL, MAX_ELEMENTS)
        self.assertEqual(m_max.elements, MAX_ELEMENTS)

    def test_rejects_invalid_element_count(self):
        for bad_n in (0, -1, -100, MAX_ELEMENTS + 1, 2**31, 1.5, True, False, "4"):
            with self.subTest(bad_n=bad_n):
                with self.assertRaises(ModelError):
                    Bar1D(2.0, 1e-4, 210e9, 1000.0, bad_n)  # type: ignore[arg-type]

    def test_rejects_invalid_timeout_and_max_output_bytes(self):
        model = Bar1D(2.0, 1e-4, 210e9, 1000.0, 2)
        for bad_timeout in (0, 0.0, -1.0, float("nan"), float("inf"), True, "1.0"):
            with self.subTest(bad_timeout=bad_timeout):
                with self.assertRaises(ModelError):
                    model.solve(timeout=bad_timeout)  # type: ignore[arg-type]
        for bad_limit in (0, -10, True, 1.5, "1024"):
            with self.subTest(bad_limit=bad_limit):
                with self.assertRaises(ModelError):
                    model.solve(max_output_bytes=bad_limit)  # type: ignore[arg-type]

    def test_rejects_invalid_binary_type(self):
        for bad_bin in (123, 10**5000, True, b"/tmp/bar", object()):
            with self.subTest(bad_bin=bad_bin):
                with self.assertRaises(ModelError):
                    find_binary(bad_bin)  # type: ignore[arg-type]
        with self.assertRaises(BinaryNotFoundError):
            find_binary("")
        with self.assertRaises(BinaryNotFoundError):
            find_binary("   ")


class BinaryResolutionTests(unittest.TestCase):
    def test_priority_order_and_no_fallback_on_explicit_error(self):
        with tempfile.TemporaryDirectory(prefix="catory-bar-res-") as tmp:
            root = Path(tmp)
            arg_bin = _write_executable(root / "arg" / "bar", _EXACT_FAKE_SOLVER)
            env_bin = _write_executable(root / "env" / "bar", _EXACT_FAKE_SOLVER)
            home_dir = root / "home"
            home_bin = _write_executable(home_dir / "build" / "bar", _EXACT_FAKE_SOLVER)
            missing = root / "does-not-exist" / "bar"

            env = {
                "CATORY_BAR": str(env_bin),
                "CATORY_HOME": str(home_dir),
            }
            with mock.patch.dict(os.environ, env, clear=False):
                self.assertEqual(find_binary(arg_bin), arg_bin.resolve())
                self.assertEqual(find_binary(), env_bin.resolve())
                with self.assertRaises(BinaryNotFoundError):
                    find_binary(missing)

            env_bad_bar = {
                "CATORY_BAR": str(missing),
                "CATORY_HOME": str(home_dir),
            }
            with mock.patch.dict(os.environ, env_bad_bar, clear=False):
                with self.assertRaises(BinaryNotFoundError):
                    find_binary()

            env_home_only = {"CATORY_HOME": str(home_dir)}
            with mock.patch.dict(os.environ, env_home_only, clear=True):
                self.assertEqual(find_binary(), home_bin.resolve())

            env_bad_home = {"CATORY_HOME": str(root / "empty-home")}
            with mock.patch.dict(os.environ, env_bad_home, clear=True):
                with self.assertRaises(BinaryNotFoundError):
                    find_binary()

    def test_rejects_directory_and_non_executable_file(self):
        with tempfile.TemporaryDirectory(prefix="catory-bar-perm-") as tmp:
            root = Path(tmp)
            non_exec = root / "bar"
            non_exec.write_text("#!/bin/sh\n", encoding="utf-8")
            non_exec.chmod(0o644)
            with self.assertRaises(BinaryNotFoundError):
                find_binary(non_exec)
            with self.assertRaises(BinaryNotFoundError):
                find_binary(root)
            with self.assertRaises(BinaryNotFoundError):
                find_binary("~nosuchuser_catory_xyz/bar")

    def test_installed_outside_repo_never_uses_path_or_cwd(self):
        with tempfile.TemporaryDirectory(prefix="catory-bar-ext-") as tmp:
            root = Path(tmp)
            site = root / "site_pkg"
            pkg = site / "catory"
            pkg.mkdir(parents=True)
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            shutil.copy2(PACKAGE / "catory" / "errors.py", pkg / "errors.py")
            shutil.copy2(PACKAGE / "catory" / "bar.py", pkg / "bar.py")

            # Create fake executables in PATH and in CWD/build/bar to prove neither is used.
            path_dir = root / "bin_on_path"
            _write_executable(path_dir / "bar", _EXACT_FAKE_SOLVER)
            cwd_dir = root / "workdir"
            _write_executable(cwd_dir / "build" / "bar", _EXACT_FAKE_SOLVER)

            # Also create a valid CATORY_HOME target.
            home_dir = root / "catory_home"
            home_bin = _write_executable(home_dir / "build" / "bar", _EXACT_FAKE_SOLVER)

            probe = (
                "import sys\n"
                "from catory.bar import find_binary, solve\n"
                "from catory.errors import BinaryNotFoundError\n"
                "mode = sys.argv[1]\n"
                "if mode == 'unset':\n"
                "    try:\n"
                "        find_binary()\n"
                "    except BinaryNotFoundError:\n"
                "        sys.exit(0)\n"
                "    sys.exit(1)\n"
                "elif mode == 'home':\n"
                "    r = solve(2.0, 1e-4, 210e9, 1000.0, 2)\n"
                "    assert len(r.nodes) == 3\n"
                "    sys.exit(0)\n"
            )
            base_env = {
                "PATH": str(path_dir),
                "PYTHONPATH": str(site),
            }
            done_unset = subprocess.run(
                [sys.executable, "-c", probe, "unset"],
                cwd=cwd_dir,
                env=base_env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(done_unset.returncode, 0, done_unset.stderr)

            home_env = dict(base_env, CATORY_HOME=str(home_dir))
            done_home = subprocess.run(
                [sys.executable, "-c", probe, "home"],
                cwd=cwd_dir,
                env=home_env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(done_home.returncode, 0, done_home.stderr)
            self.assertTrue(home_bin.is_file())


class SimulatedExecutionTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="catory-bar-sim-")
        self.root = Path(self._tmp.name)
        self.fake_bar = _write_executable(self.root / "fake_bar", _EXACT_FAKE_SOLVER)

    def tearDown(self):
        self._tmp.cleanup()

    def test_traction_compression_zero_and_immutability(self):
        for force in (1000.0, -1000.0, 0.0, -0.0):
            with self.subTest(force=force):
                res = solve(2.0, 1e-4, 210e9, force, 4, binary=self.fake_bar, timeout=10.0)
                self.assertIsInstance(res, BarResult)
                self.assertEqual(len(res.nodes), 5)
                self.assertEqual(res.x_m, (0.0, 0.5, 1.0, 1.5, 2.0))
                expected_tip = force * 2.0 / (210e9 * 1e-4) if force != 0.0 else 0.0
                self.assertAlmostEqual(res.tip_displacement_m, expected_tip, places=15)
                self.assertAlmostEqual(res.support_reaction_n, -force if force != 0.0 else 0.0, places=12)
                self.assertEqual(res.max_free_residual_n, 0.0)
                self.assertLessEqual(res.equilibrium_error_n, 1e-12 * abs(force))
                self.assertEqual(len(res.element_forces_n), 4)
                for axial in res.element_forces_n:
                    self.assertAlmostEqual(axial, 0.0 if force == 0.0 else force, places=9)
                with self.assertRaises(FrozenInstanceError):
                    res.elements = 10  # type: ignore[misc]
                with self.assertRaises(FrozenInstanceError):
                    res.nodes[0].u_m = 1.0  # type: ignore[misc]

    def test_extreme_off_scale_cases_succeed(self):
        cases = (
            (1e200, 1e-200, 1e200, 1e-200, 2, 1.0),
            (1e-200, 1e-200, 1e200, 1e200, 2, 1.0),
            (1e200, 1e-200, 1e200, -1e-200, 2, -1.0),
            (1e-200, 1e-200, 1e200, -1e200, 2, -1.0),
        )
        for length, area, young, force, n, expected_tip in cases:
            with self.subTest(case=(length, area, young, force, n)):
                res = solve(length, area, young, force, n, binary=self.fake_bar)
                self.assertEqual(res.tip_displacement_m, expected_tip)
                self.assertEqual(len(res.element_forces_n), n)
                for axial in res.element_forces_n:
                    self.assertAlmostEqual(axial / force, 1.0, places=12)

    def test_no_shell_metacharacters_in_binary_path(self):
        marker = self.root / "pwned"
        tricky = self.root / f"bar ; touch {marker.name}"
        _write_executable(tricky, _EXACT_FAKE_SOLVER)
        res = solve(1.0, 1.0, 1.0, 1.0, 2, binary=tricky)
        self.assertEqual(res.tip_displacement_m, 1.0)
        self.assertFalse(marker.exists())

    def test_exit_statuses_map_to_catory_errors(self):
        reject_bin = _write_executable(
            self.root / "reject",
            "import sys; sys.stderr.write('bar: bad input\\n'); sys.exit(2)",
        )
        with self.assertRaises(InputRejected) as ctx2:
            solve(1.0, 1.0, 1.0, 1.0, 1, binary=reject_bin)
        self.assertEqual(ctx2.exception.returncode, 2)
        self.assertIn("bad input", ctx2.exception.stderr)

        fail_bin = _write_executable(
            self.root / "fail",
            "import sys; sys.stderr.write('bar: stiffness overflow\\n'); sys.exit(1)",
        )
        with self.assertRaises(SolveFailed) as ctx1:
            solve(1.0, 1.0, 1.0, 1.0, 1, binary=fail_bin)
        self.assertEqual(ctx1.exception.returncode, 1)
        self.assertIn("stiffness overflow", ctx1.exception.stderr)

        weird_bin = _write_executable(
            self.root / "weird",
            "import sys; sys.stderr.write('bar: unexpected\\n'); sys.exit(7)",
        )
        with self.assertRaises(SolverError) as ctx7:
            solve(1.0, 1.0, 1.0, 1.0, 1, binary=weird_bin)
        self.assertNotIsInstance(ctx7.exception, (InputRejected, SolveFailed))
        self.assertEqual(ctx7.exception.returncode, 7)

    def test_signal_termination_reports_negative_returncode(self):
        sig_bin = _write_executable(
            self.root / "sigterm",
            "import os, signal; os.kill(os.getpid(), signal.SIGTERM)",
        )
        with self.assertRaises(SolverError) as ctx:
            solve(1.0, 1.0, 1.0, 1.0, 1, binary=sig_bin)
        self.assertEqual(ctx.exception.returncode, -signal.SIGTERM)
        self.assertIn("SIGTERM", str(ctx.exception))

    def test_timeout_kills_process_and_raises_solver_error(self):
        slow_bin = _write_executable(
            self.root / "slow",
            "import time; time.sleep(30)",
        )
        with self.assertRaises(SolverError) as ctx:
            solve(1.0, 1.0, 1.0, 1.0, 1, binary=slow_bin, timeout=0.15)
        self.assertIsNone(ctx.exception.returncode)
        self.assertIn("timeout", str(ctx.exception))

    def test_bounded_stdout_and_stderr_memory(self):
        flood_stdout = _write_executable(
            self.root / "flood_stdout",
            "import sys\n"
            "chunk = b'0 0 0 0\\n' * 4096\n"
            "for _ in range(1000):\n"
            "    sys.stdout.buffer.write(chunk)\n"
            "    sys.stdout.buffer.flush()\n",
        )
        with self.assertRaises(OutputError):
            solve(1.0, 1.0, 1.0, 1.0, 1, binary=flood_stdout, max_output_bytes=4096, timeout=5.0)

        flood_stderr = _write_executable(
            self.root / "flood_stderr",
            "import sys\n"
            "sys.stderr.buffer.write(b'E' * 200000)\n"
            "sys.stderr.buffer.flush()\n"
            "sys.exit(1)\n",
        )
        with self.assertRaises(SolveFailed) as ctx:
            solve(1.0, 1.0, 1.0, 1.0, 1, binary=flood_stderr, timeout=5.0)
        self.assertLessEqual(len(ctx.exception.stderr), 70000)
        self.assertIn("truncated", ctx.exception.stderr)

    def test_mutated_and_corrupted_outputs_raise_output_error(self):
        good = b"0 0 0 -1000\n1 1 5e-05 0\n2 2.0 0.0001 0\n"
        mutations = {
            "empty": b"",
            "no trailing newline": good[:-1],
            "crlf": good.replace(b"\n", b"\r\n"),
            "header": b"index x u r\n" + good,
            "blank line": good + b"\n",
            "missing node": b"0 0 0 -1000\n1 1 5e-05 0\n",
            "extra node": good + b"3 3 1.5e-4 0\n",
            "one-based index": b"1 0 0 -1000\n2 1 5e-05 0\n3 2 1e-4 0\n",
            "swapped index": b"0 0 0 -1000\n2 1 5e-05 0\n1 2 1e-4 0\n",
            "double space": good.replace(b"1 1 ", b"1  1 "),
            "tab separator": good.replace(b" ", b"\t"),
            "leading space": b" " + good,
            "trailing space": good.replace(b"-1000\n", b"-1000 \n"),
            "non-ascii utf8": good.replace(b"2 2.0", "\u0662 2.0".encode("utf-8")),
            "nul byte": good.replace(b"5e-05", b"5e-05\x00"),
            "nan": good.replace(b"5e-05", b"nan"),
            "inf": good.replace(b"5e-05", b"inf"),
            "duplicate x": b"0 0 0 -1000\n1 0 5e-05 0\n2 2 1e-4 0\n",
            "wrong x": good.replace(b"1 1 ", b"1 1.01 "),
            "wrong u": good.replace(b"5e-05", b"5.1e-05"),
            "wrong reaction sign": good.replace(b"-1000", b"1000"),
            "free residual": good.replace(b"5e-05 0", b"5e-05 1e-2"),
            "broken equilibrium": b"0 0 0 -1000\n1 1 5e-05 0\n2 2 1e-4 1e-3\n",
        }
        for name, payload in mutations.items():
            with self.subTest(mutation=name):
                with self.assertRaises(OutputError):
                    bar_mod._parse_and_validate_output(payload, 2.0, 1e-4, 200e9, 1000.0, 2)

    def test_rejects_oscillating_displacement_at_large_n_synthetically(self):
        n = 100_000
        lines = [
            f"{i} {i / n!r} {(i + 2 * (i % 2)) / n!r} {-1.0 if i == 0 else 0.0!r}\n".encode("ascii")
            for i in range(n + 1)
        ]
        raw = b"".join(lines)
        with self.assertRaises(OutputError):
            bar_mod._parse_and_validate_output(raw, 1.0, 1.0, 1.0, 1.0, n)

    def test_rejects_nonzero_displacement_or_reaction_for_zero_force(self):
        with self.assertRaises(OutputError):
            bar_mod._parse_and_validate_output(
                b"0 0 0 0\n1 2 1e-30 0\n", 2.0, 1e-4, 200e9, 0.0, 1
            )
        with self.assertRaises(OutputError):
            bar_mod._parse_and_validate_output(
                b"0 0 0 1e-30\n1 2 0 0\n", 2.0, 1e-4, 200e9, 0.0, 1
            )
        with self.assertRaises(OutputError):
            bar_mod._parse_and_validate_output(
                b"0 0 0 0\n1 2 1e-400 0\n", 2.0, 1e-4, 200e9, 0.0, 1
            )

    def test_rejects_huge_index_zero_padded_index_and_small_rigid_offset(self):
        with self.assertRaises(OutputError):
            bar_mod._parse_and_validate_output(
                b"9" * 5000 + b" 0 0 0\n1 1 1 0\n", 1.0, 1.0, 1.0, 1.0, 1
            )
        with self.assertRaises(OutputError):
            bar_mod._parse_and_validate_output(
                b"00 0 0 -1\n1 1 1 0\n", 1.0, 1.0, 1.0, 1.0, 1
            )
        with self.assertRaises(OutputError):
            bar_mod._parse_and_validate_output(
                b"0 0 1e-10 -1\n1 1 1.0000000001 0\n", 1.0, 1.0, 1.0, 1.0, 1
            )

    def test_large_finite_timeout_does_not_overflow(self):
        res = solve(1.0, 1.0, 1.0, 1.0, 1, binary=self.fake_bar, timeout=1e300)
        self.assertEqual(res.tip_displacement_m, 1.0)
        res2 = solve(1.0, 1.0, 1.0, 1.0, 1, binary=self.fake_bar, timeout=2147484.0)
        self.assertEqual(res2.tip_displacement_m, 1.0)

    def test_result_properties_do_not_overflow_near_f64_max(self):
        m = sys.float_info.max
        args = (1.0, 1.0, 1e306, m, 3)
        raw = "".join(
            f"{i} {i / 3!r} {m / 1e306 * i / 3!r} {-m if i == 0 else 0.0!r}\n"
            for i in range(4)
        ).encode("ascii")
        nodes = bar_mod._parse_and_validate_output(raw, *args)
        result = BarResult(*args, nodes=nodes)
        forces = result.element_forces_n
        self.assertEqual(len(forces), 3)
        self.assertTrue(all(math.isfinite(f) for f in forces))

        args2 = (1.0, 1.0, 1e306, m, 2)
        raw2 = (
            f"0 0.0 0.0 {-m!r}\n"
            f"1 0.5 {m / 1e306 * 0.5!r} {-1e297!r}\n"
            f"2 1.0 {m / 1e306!r} {1e297!r}\n"
        ).encode("ascii")
        nodes2 = bar_mod._parse_and_validate_output(raw2, *args2)
        result2 = BarResult(*args2, nodes=nodes2)
        self.assertTrue(math.isfinite(result2.equilibrium_error_n))

    def test_example_writes_valid_vtu_under_warnings_as_errors(self):
        example = PACKAGE / "examples" / "bar_1d.py"
        vtu_path = self.root / "bar_1d.vtu"
        env = dict(os.environ, PYTHONPATH=str(PACKAGE), CATORY_BAR=str(self.fake_bar))
        done = subprocess.run(
            [sys.executable, "-W", "error", str(example), str(vtu_path)],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        piece = ET.parse(vtu_path).find("./UnstructuredGrid/Piece")
        self.assertIsNotNone(piece)
        assert piece is not None
        self.assertEqual(int(piece.attrib["NumberOfPoints"]), 5)
        self.assertEqual(int(piece.attrib["NumberOfCells"]), 4)
        for tag, count in (("Points", 5), ("PointData", 5), ("CellData", 4)):
            fields = piece.findall(tag + "/DataArray")
            self.assertGreaterEqual(len(fields), 1)
            for field in fields:
                comp = int(field.get("NumberOfComponents", "1"))
                vals = [float(x) for x in (field.text or "").split()]
                self.assertEqual(len(vals), count * comp)
                self.assertTrue(all(math.isfinite(v) for v in vals))
        cells = {
            f.get("Name"): [int(x) for x in (f.text or "").split()]
            for f in piece.findall("Cells/DataArray")
        }
        self.assertEqual(cells["connectivity"], [0, 1, 1, 2, 2, 3, 3, 4])
        self.assertEqual(cells["offsets"], [2, 4, 6, 8])
        self.assertEqual(cells["types"], [3, 3, 3, 3])


if __name__ == "__main__":
    unittest.main()
