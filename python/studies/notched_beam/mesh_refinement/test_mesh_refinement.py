"""Light mesh-generation proof and mutation tests for the spatial protocol."""

import copy
import fcntl
import json
import os
import select
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
REPO_PYTHON = HERE.parents[2]
for path in (str(HERE), str(STUDY), str(REPO_PYTHON)):
    if path not in sys.path:
        sys.path.insert(0, path)

import catory  # noqa: E402
from mesh_writer import write_mesh  # noqa: E402
import mesh_refinement as study  # noqa: E402
import bending_path  # noqa: E402
import footprint  # noqa: E402


_PROBE = r"""
import fcntl, sys
def check_exclusion(stream):
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return
    sys.exit('missing exclusion')

with open(sys.argv[1], 'rb') as stream:
    check_exclusion(stream)
    print('running', flush=True)
    if sys.stdin.readline() != 'finish\n':
        sys.exit('missing finish signal')
    check_exclusion(stream)
"""


@contextmanager
def _child(command, *, pass_fds=()):
    with subprocess.Popen(command, cwd=HERE, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True, pass_fds=pass_fds,
                          start_new_session=True) as child:
        try:
            yield child
        finally:
            if child.poll() is None:
                # Include any waiting flock wrapper and its Python child.
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait(timeout=3)


_HELPER = """#!/usr/bin/env python3
import os
import time
from pathlib import Path

root = Path(__file__).parent
pending = root / "pending"
pending.write_text(f"{os.getppid()} {os.getpid()}", encoding="ascii")
pending.replace(root / "ready")
deadline = time.monotonic() + 15
while not (root / "finish").exists():
    if time.monotonic() >= deadline:
        raise SystemExit("missing finish signal")
    time.sleep(0.01)
"""


def _synthetic_bending():
    from catory import engine

    lock = Path(sys.argv.pop(1))
    drop = sys.argv.pop(1) == "drop"
    root = lock.parent

    def solve(*, binary, direct, timeout, pass_fds):
        if binary != str(root / "helper") or not direct or len(pass_fds) != 1:
            raise AssertionError("unexpected solver invocation")
        return engine.run_captured(
            "plane", "dummy", binary=binary, workdir=root, timeout=timeout,
            pass_fds=() if drop else pass_fds)

    model = mock.Mock()
    model.mesh.points = [(-.1, 0.), (.1, 0.), (0., study.GEOMETRY["height"])]
    model.solve = solve
    bending_path._LOCK_PATH = lock
    bending_path.extract = lambda *_: {"geometry_m": study.GEOMETRY}
    footprint.beam = lambda *_args, **_kwargs: (model, 0, 1, None, (0, 1))
    bending_path.main()


_LAUNCHER = """
import subprocess, sys
from pathlib import Path
import mesh_refinement as study

lock, *command = sys.argv[1:]
locked, fds = study._locked_launch(command, Path(lock))
if locked != command or len(fds) != 1 or fds[0] < 3:
    raise SystemExit("expected inherited lock")
subprocess.run(locked, pass_fds=fds, check=True, timeout=25)
"""


class LockChainTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.lock = self.root / "private.lock"
        self.argv = ["bending_path.py", str(self.root / "unused.zip"),
                     str(self.root / "out.json")]

    def check_chain(self, *, wrapper=False, drop=False):
        helper = self.root / "helper"
        helper.write_text(_HELPER, encoding="utf-8")
        os.chmod(helper, 0o755)
        frozen = study._run_command(
            Path(self.argv[1]), helper, Path(self.argv[2]), self.root / "cmp.json",
            h=.02, timeout=20)
        command = [sys.executable, "-c",
                   "from test_mesh_refinement import _synthetic_bending; _synthetic_bending()",
                   str(self.lock), "drop" if drop else "keep", *frozen[2:]]
        with ExitStack() as stack:
            if wrapper:
                launch, fds = study._locked_launch(command, self.lock)
                self.assertEqual(launch, ["flock", str(self.lock), *command])
                self.assertEqual(fds, ())
            else:
                owner = stack.enter_context(self.lock.open("wb"))
                fcntl.flock(owner, fcntl.LOCK_EX)
                launch = [sys.executable, "-c", _LAUNCHER, str(self.lock), *command]
                fds = (owner.fileno(),)

            leader = subprocess.Popen(launch, cwd=HERE, pass_fds=fds, start_new_session=True)
            try:
                ready = self.root / "ready"
                deadline = time.monotonic() + 10
                while not ready.exists():
                    self.assertIsNone(leader.poll(), "launcher exited before exec")
                    self.assertLess(time.monotonic(), deadline, "helper did not start")
                    time.sleep(.01)
                parent, child = map(int, ready.read_text(encoding="ascii").split())
                for pid in (parent, child):
                    self.assertEqual(os.getpgid(pid), leader.pid)
                parent_fd = os.pidfd_open(parent)
                stack.callback(os.close, parent_fd)
                child_fd = os.pidfd_open(child)
                stack.callback(os.close, child_fd)
                # Close every other copy without unlocking the shared description.
                leader.kill()
                self.assertEqual(leader.wait(timeout=3), -signal.SIGKILL)
                signal.pidfd_send_signal(parent_fd, signal.SIGKILL)
                self.assertTrue(select.select([parent_fd], [], [], 3)[0])
                if not wrapper:
                    owner.close()

                flags = fcntl.LOCK_EX | fcntl.LOCK_NB
                with self.lock.open("rb") as probe:
                    if drop:
                        fcntl.flock(probe, flags)
                    else:
                        with self.assertRaises(BlockingIOError):
                            fcntl.flock(probe, flags)
                self.assertFalse(select.select([child_fd], [], [], 0)[0])
                (self.root / "finish").touch()
                self.assertTrue(select.select([child_fd], [], [], 3)[0])
                with self.lock.open("rb") as probe:
                    fcntl.flock(probe, flags)
            finally:
                # The leader may already be dead while descendants still run.
                try:
                    os.killpg(leader.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                leader.wait(timeout=3)

    def test_inherited_lock_survives_parents(self):
        self.check_chain()

    def test_wrapped_lock_survives_parents(self):
        self.check_chain(wrapper=True)

    def test_omitting_final_descriptor_releases_lock_while_helper_lives(self):
        self.check_chain(drop=True)

    def assert_refused(self, pattern):
        with mock.patch.object(bending_path, "_LOCK_PATH", self.lock), \
                mock.patch.object(sys, "argv", [*self.argv, "--require-study-lock"]), \
                mock.patch.object(bending_path, "extract") as extract, \
                mock.patch.object(bending_path, "simulate") as simulate:
            with self.assertRaisesRegex(RuntimeError, pattern):
                bending_path.main()
            extract.assert_not_called()
            simulate.assert_not_called()

    def test_refusal_before_extraction(self):
        self.assert_refused("expected inherited exclusive")
        self.lock.touch()
        self.assert_refused("expected inherited exclusive")
        with self.lock.open("rb") as stream:
            self.assert_refused("expected inherited exclusive")
            fcntl.flock(stream, fcntl.LOCK_SH)
            self.assert_refused("shared flock")
        with self.lock.open("wb") as owner:
            fcntl.flock(owner, fcntl.LOCK_EX)
            self.lock.unlink()
            self.lock.touch()
            self.assert_refused("expected inherited exclusive")

    def test_bending_rejects_standard_descriptor_even_if_guard_accepts_it(self):
        with mock.patch.object(study, "_checked_lock",
                               return_value=(study._LockState.EXCLUSIVE, 1)) as check:
            self.assert_refused("expected inherited exclusive")
            check.assert_called_once_with(self.lock)

    def test_production_lock_module_loading(self):
        script = """
import sys
from pathlib import Path
study_dir, python_dir, lock_file, expected_fd = sys.argv[1:]
sys.path.insert(0, python_dir)
sys.path.insert(0, study_dir)
import bending_path
assert "mesh_refinement" not in sys.modules
before = list(sys.path)
bending_path._LOCK_PATH = Path(lock_file)
fds = bending_path._solver_lock_fds()
assert fds == (int(expected_fd),), fds
assert sys.path == before, (before, sys.path)
guard = bending_path._load_lock_module()
assert guard.DEFAULT_LOCK_PATH == Path("/tmp/catory-heavy.lock")
"""
        with self.lock.open("wb") as owner:
            fcntl.flock(owner, fcntl.LOCK_EX)
            fd = owner.fileno()
            subprocess.run(
                [sys.executable, "-c", script, str(STUDY), str(REPO_PYTHON),
                 str(self.lock), str(fd)],
                pass_fds=(fd,), check=True, timeout=8)

    def test_real_model_solve_forwards_pass_fds(self):
        mesh = catory.Mesh([[0., 0.], [1., 0.], [0., 1.]], [[0, 1, 2]])
        model = catory.PlaneModel(mesh, young=1e9, poisson=0.2, thickness=1.)
        model.fix([0, 1], ux=0., uy=0.)
        model.force(2, fy=-1.)
        sentinel = RuntimeError("intercepted engine.run_captured")
        with mock.patch.object(catory.engine, "run_captured",
                               side_effect=sentinel) as run_captured:
            with self.assertRaises(RuntimeError) as ctx:
                model.solve(binary="unused", direct=True, timeout=5, pass_fds=(9,))
            self.assertIs(ctx.exception, sentinel)
            self.assertEqual(run_captured.call_args.kwargs["pass_fds"], (9,))

    def test_exclusive_lock_only_on_stdin(self):
        script = """
import sys, unittest
from pathlib import Path
import mesh_refinement as study

with unittest.TestCase().assertRaisesRegex(RuntimeError, "standard descriptor"):
    study._locked_launch(["unused"], Path(sys.argv[1]))
"""
        with self.lock.open("wb") as owner:
            fcntl.flock(owner, fcntl.LOCK_EX)
            subprocess.run([sys.executable, "-c", script, str(self.lock)],
                           stdin=owner, cwd=HERE, check=True, timeout=8)

    def test_invalid_solver_descriptors(self):
        for fd in (-1, 0, 1, 2, True, 3.0):
            with self.subTest(fd=fd), mock.patch.object(footprint, "beam") as beam, \
                    mock.patch.object(bending_path, "probe") as probe:
                with self.assertRaises(ValueError):
                    bending_path.simulate(
                        {"geometry_m": study.GEOMETRY}, h=.02, width=.02, travel=1e-5,
                        steps=1, gc=100., binary="unused", direct=True, timeout=1,
                        pass_fds=(fd,))
                probe.assert_not_called()
                with self.assertRaises(ValueError):
                    footprint.probe(study.GEOMETRY, .02, .02, pass_fds=(fd,))
                beam.assert_not_called()

    def test_historical_call_without_lock_flag(self):
        with mock.patch.object(sys, "argv", self.argv), \
                mock.patch.object(bending_path, "_solver_lock_fds") as check, \
                mock.patch.object(bending_path, "extract") as extract, \
                mock.patch.object(bending_path, "simulate", return_value={}) as simulate:
            bending_path.main()
            check.assert_not_called()
            extract.assert_called_once()
            simulate.assert_called_once()
            self.assertEqual(simulate.call_args.kwargs["pass_fds"], ())


class PrivateLockTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.lock = Path(directory.name) / "private.lock"
        self.command = [sys.executable, "-c", _PROBE, str(self.lock)]

    def wrapped(self):
        command = study._locked_command(self.command, lock_path=self.lock)
        self.assertEqual(command, ["flock", str(self.lock), *self.command])
        return command

    def ready(self, child, message):
        self.assertTrue(select.select([child.stdout], [], [], 5)[0], message)
        self.assertEqual(child.stdout.readline().strip(), message)

    def finish(self, child):
        child.stdin.write("finish\n")
        child.stdin.flush()
        self.assertEqual(child.wait(timeout=5), 0)

    def assert_excluded(self):
        with self.lock.open("rb") as probe:
            with self.assertRaises(BlockingIOError):
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_missing_closed_and_open_unlocked(self):
        self.wrapped()
        self.lock.touch()
        self.wrapped()
        with self.lock.open("rb"):
            self.wrapped()

    def test_replaced_file(self):
        with self.lock.open("wb") as old:
            fcntl.flock(old, fcntl.LOCK_EX)
            self.lock.unlink()
            self.wrapped()
            self.lock.touch()
            self.wrapped()

    def test_inherited_shared_and_exclusive(self):
        script = """
import subprocess, sys
from pathlib import Path
import mesh_refinement as study
mode, *command = sys.argv[1:]
try:
    locked, pass_fds = study._locked_launch(command, lock_path=Path(command[-1]))
except RuntimeError as exc:
    if mode != 'shared' or 'shared flock' not in str(exc):
        raise
    print('refused', flush=True)
else:
    if mode != 'exclusive' or locked != command:
        sys.exit('unexpected lock decision')
    subprocess.run(locked, check=True, timeout=8, pass_fds=pass_fds)
"""
        for mode, flag in (("shared", fcntl.LOCK_SH), ("exclusive", fcntl.LOCK_EX)):
            with self.subTest(mode=mode), self.lock.open("wb") as owner:
                fcntl.flock(owner, flag)
                command = [sys.executable, "-c", script, mode, *self.command]
                with _child(command, pass_fds=(owner.fileno(),)) as child:
                    if mode == "shared":
                        self.ready(child, "refused")
                        self.assertEqual(child.wait(timeout=5), 0)
                    else:
                        self.ready(child, "running")
                        self.assert_excluded()
                        self.finish(child)
                    self.assert_excluded()

    def test_solve_retains_lock_after_both_wrappers_exit(self):
        intermediate = """
import os, subprocess, sys
from pathlib import Path
import mesh_refinement as study
command, fds = study._locked_launch(sys.argv[1:], Path(sys.argv[-1]))
if command != sys.argv[1:]:
    sys.exit('unexpected flock wrapper')
subprocess.Popen(command, pass_fds=fds)
os._exit(0)
"""
        owner = """
import fcntl, os, subprocess, sys
with open(sys.argv[-1], 'wb') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    subprocess.run(sys.argv[1:], pass_fds=(lock.fileno(),), check=True)
    os._exit(0)
"""
        command = [sys.executable, "-c", owner, sys.executable, "-c",
                   intermediate, *self.command]
        with _child(command) as wrapper:
            self.assertEqual(wrapper.wait(timeout=8), 0)
            # Only the orphaned probe still has the pipes and the lock.
            self.ready(wrapper, "running")
            self.assert_excluded()
            wrapper.stdin.write("finish\n")
            wrapper.stdin.flush()
            self.assertTrue(select.select([wrapper.stdout], [], [], 5)[0])
            self.assertEqual(wrapper.stdout.readline(), "")
            # stdout can close just before the inherited descriptor.
            deadline = time.monotonic() + 3
            with self.lock.open("rb") as probe:
                while True:
                    try:
                        fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if time.monotonic() >= deadline:
                            self.fail("lock still held after probe exit")
                        time.sleep(0.01)

    def refused_without_inheritance(self):
        script = """
import sys
from pathlib import Path
import mesh_refinement as study
try:
    study._locked_command(['probe'], Path(sys.argv[1]))
except RuntimeError as exc:
    print(exc)
else:
    sys.exit('ancestor lock was missed')
"""
        result = subprocess.run(
            [sys.executable, "-c", script, str(self.lock)], cwd=HERE,
            check=True, capture_output=True, text=True, timeout=8)
        return result.stdout

    def test_ancestor_lock_without_inheritance(self):
        for flag in (fcntl.LOCK_EX, fcntl.LOCK_SH):
            with self.subTest(flag=flag), self.lock.open("wb") as owner:
                fcntl.flock(owner, flag)
                self.assertRegex(self.refused_without_inheritance(), r"ancestor .*deadlock")

    def test_exited_acquirer_without_inheritance(self):
        script = """
import fcntl, sys
fcntl.flock(int(sys.argv[1]), fcntl.LOCK_EX)
"""
        with self.lock.open("wb") as owner:
            fd = owner.fileno()
            subprocess.run([sys.executable, "-c", script, str(fd)],
                           pass_fds=(fd,), check=True, timeout=8)
            self.assert_excluded()
            self.assertRegex(self.refused_without_inheritance(),
                             r"ambiguous flock .*acquirer pid \d+ .*deadlock")
            self.assert_excluded()
        with self.lock.open("rb") as probe:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_proc_locks_ignores_waiters_and_unrelated_records(self):
        target = mock.Mock(st_dev=os.makedev(0x10, 0x2a), st_ino=123)
        active = f"1: FLOCK ADVISORY WRITE {os.getpid()} 10:2a:123 0 EOF"
        records = [active.replace("1: ", "1: -> "),
                   active.replace(":123 ", ":124 "),
                   active.replace("FLOCK", "POSIX"),
                   active.replace("FLOCK", "OFDLCK")]
        study._check_proc_locks("\n".join(records), target, self.lock)
        with self.assertRaisesRegex(RuntimeError, "deadlock"):
            study._check_proc_locks(active, target, self.lock)

    def test_unreadable_proc_locks(self):
        for exists in (False, True):
            if exists:
                self.lock.touch()
            with self.subTest(exists=exists), mock.patch.object(
                    Path, "read_text", autospec=True,
                    side_effect=PermissionError("/proc/locks")) as read:
                with self.assertRaisesRegex(RuntimeError, "/proc/locks"):
                    self.wrapped()
                read.assert_called_once_with(Path("/proc/locks"), encoding="ascii")

    def test_symlink_and_fifo(self):
        link = self.lock.with_name("link")
        link.symlink_to(self.lock)
        with self.assertRaisesRegex(RuntimeError, "broken lock symlink"):
            study._locked_command(self.command, link)
        with self.lock.open("wb") as owner:
            fcntl.flock(owner, fcntl.LOCK_EX)
            self.assertTrue(study._lock_held_by_ancestor(link))
        fifo = self.lock.with_name("fifo")
        os.mkfifo(fifo)
        with self.assertRaisesRegex(RuntimeError, "regular file"):
            study._locked_command(self.command, fifo)

    def test_replacement_during_inspection(self):
        self.lock.touch()
        replacement = self.lock.with_name("replacement")
        replacement.touch()
        stats = [self.lock.stat(), replacement.stat()]
        with mock.patch.object(os, "stat", side_effect=stats):
            with self.assertRaisesRegex(RuntimeError, "changed during inspection"):
                self.wrapped()

    def test_run_cases_launch_and_dry_run(self):
        work = self.lock.parent
        (work / "baseline.json").write_text("{}", encoding="utf-8")
        states = study._LockState
        for inspection, fds in (((states.EXCLUSIVE, 9), (9,)),
                                ((states.NO_MATCH, None), ())):
            with self.subTest(inspection=inspection), \
                    mock.patch.object(study, "preflight"), \
                    mock.patch.object(study, "validate_case"), \
                    mock.patch.object(study, "_inspect_lock", return_value=inspection) as inspect, \
                    mock.patch.object(subprocess, "run") as run:
                run.return_value.returncode = 0
                args = ("archive", "binary", work, ["baseline"])
                study.run_cases(*args)
                command = run.call_args.args[0]
                self.assertEqual(command.count("--require-study-lock"), 1)
                self.assertEqual(run.call_args.kwargs["pass_fds"], fds)
                if fds:
                    self.assertEqual(command[0], sys.executable)
                else:
                    self.assertEqual(command[:2], ["flock", str(study.DEFAULT_LOCK_PATH)])
                run.reset_mock()
                inspect.reset_mock()
                with mock.patch("builtins.print") as output:
                    study.run_cases(*args, dry_run=True)
                    output.assert_called_once_with(" ".join(command))
                inspect.assert_called_once_with(study.DEFAULT_LOCK_PATH)
                inspect.side_effect = RuntimeError("ambiguous lock")
                with self.assertRaisesRegex(RuntimeError, "ambiguous lock"):
                    study.run_cases(*args, dry_run=True)
                run.assert_not_called()

    def test_external_owner_blocks_launch(self):
        script = """
import fcntl, sys
with open(sys.argv[1], 'wb') as stream:
    fcntl.flock(stream, fcntl.LOCK_EX)
    print('held', flush=True)
    sys.stdin.readline()
"""
        with _child([sys.executable, "-c", script, str(self.lock)]) as owner:
            self.ready(owner, "held")
            with self.lock.open("rb"), _child(self.wrapped()) as runner:
                self.assertFalse(select.select([runner.stdout], [], [], 0.2)[0])
                self.assertIsNone(runner.poll())
                self.assert_excluded()
                self.finish(owner)
                self.ready(runner, "running")
                self.assert_excluded()
                self.finish(runner)
        with self.lock.open("rb") as probe:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_self_exclusive_and_mixed_descriptors(self):
        with self.lock.open("wb") as owner, self.lock.open("rb") as other:
            fcntl.flock(owner, fcntl.LOCK_EX)
            self.assertEqual(study._locked_command(self.command, self.lock), self.command)
            with _child(self.command) as runner:
                self.ready(runner, "running")
                self.assert_excluded()
                self.finish(runner)
            read = Path.read_text

            def mixed(path, **kwargs):
                if path.name == str(other.fileno()):
                    return "lock: unknown"
                return read(path, **kwargs)

            with mock.patch.object(Path, "read_text", mixed):
                with self.assertRaisesRegex(RuntimeError, "ambiguous"):
                    study._locked_command(self.command, self.lock)

    def test_posix_lock(self):
        with self.lock.open("wb") as stream:
            fcntl.lockf(stream, fcntl.LOCK_EX)
            with self.assertRaisesRegex(RuntimeError, "ambiguous"):
                study._locked_command(self.command, self.lock)

    def test_fdinfo_identity_range_and_owner(self):
        target = mock.Mock(st_dev=os.makedev(0x10, 0x2a), st_ino=123)
        record = f"lock: 1: FLOCK ADVISORY WRITE {os.getpid()} 10:2a:123 0 EOF"
        self.assertIs(study._inspect_fdinfo(record, target), study._LockState.EXCLUSIVE)
        for invalid in (record.replace(":123 ", ":124 "),
                        record.replace("0 EOF", "0 1"),
                        record.replace("FLOCK", "OFDLCK"),
                        "lock: unknown"):
            with self.subTest(record=invalid), self.assertRaises(RuntimeError):
                study._inspect_fdinfo(invalid, target)

    def test_owner_requires_live_ancestry(self):
        records = [b"42 (name ) with spaces) S 20", b"20 (parent) S 0"]
        with mock.patch.object(os, "getpid", return_value=42):
            with mock.patch.object(Path, "read_bytes", side_effect=records):
                study._check_lock_owner(20)
            with mock.patch.object(Path, "read_bytes", side_effect=records):
                with self.assertRaisesRegex(RuntimeError, "live ancestor"):
                    study._check_lock_owner(19)
            with mock.patch.object(Path, "read_bytes",
                                   side_effect=[records[0], b"20 (dead) Z 0"]):
                with self.assertRaisesRegex(RuntimeError, "live ancestor"):
                    study._check_lock_owner(20)

    def test_unsupported_and_unreadable(self):
        with mock.patch.object(sys, "platform", "darwin"):
            with self.assertRaisesRegex(RuntimeError, "Linux"):
                study._locked_command(self.command, self.lock)
        with mock.patch.object(os, "listdir", side_effect=PermissionError):
            with self.assertRaisesRegex(RuntimeError, "procfs"):
                study._locked_command(self.command, self.lock)
        with self.lock.open("wb"), mock.patch.object(
                Path, "read_text", side_effect=PermissionError):
            with self.assertRaisesRegex(RuntimeError, "procfs"):
                study._locked_command(self.command, self.lock)
        with self.assertRaisesRegex(RuntimeError, "regular file"):
            study._locked_command(self.command, self.lock.parent)


def _load_mesh(h):
    dims = {k: v for k, v in study.GEOMETRY.items() if k != "thickness"}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "beam.msh"
        write_mesh(path, h=h, platen_width=study.WIDTH_M, **dims)
        mesh, _ = catory.read_gmsh(path)
    return [list(p) for p in mesh.points], [list(c) for c in mesh.cells]


def synthetic_case(points, cells, *, level):
    h = study.LEVELS[level]
    driven = study._platen_nodes(points)
    base = {
        "specimen": study.SPECIMEN, "method": "direct", "spectral": True,
        "h_m": h, "requested_width_m": study.WIDTH_M,
        "bilateral_loading": False, "driven_nodes": len(driven),
        "driven_span_m": 2.0 * max(abs(points[i][0]) for i in driven),
        "platen_nodes": driven, "at2": [study.GC, study.ELL, study.ETA],
        "geometry_m": dict(study.GEOMETRY),
        "points": points, "cells": cells,
    }
    rows = []
    work = previous_travel = previous_force = 0.0
    for k, fraction in enumerate(study.FRACTIONS, start=1):
        travel = study.TRAVEL_M * fraction
        if k < 18:
            force = 100.0 + 5.0 * k
        elif k == 18:
            force = 220.0
        elif k == 19:
            force = 120.0
        else:
            force = 100.0
        damage = 0.01 * k
        field = [damage] * len(points)
        fracture = study.fracture_energy(base, field)
        elastic = 0.5 * force * travel
        work += (travel - previous_travel) * (force + previous_force) / 2.0
        rows.append({
            "travel_m": travel, "force_N": force, "cmod_m": 1.1 * travel,
            "left_N": 0.5 * force, "right_N": 0.5 * force,
            "elastic_J": elastic, "fracture_J": fracture,
            "work_trapezoid_J": work, "work_gap_J": work - elastic - fracture,
            "force_imbalance_N": 0.0, "mechanical_residual": 1e-12,
            "damage_residual": 1e-11, "tensile_pad_N": 0.0,
            "max_damage": damage, "crown_damage": 0.5 * damage,
            "pad_gap_m": [0.0] * len(driven), "damage": field,
        })
        previous_travel, previous_force = travel, force
    base["history"] = rows
    return base


def _scale_damage(case, factor):
    for row in case["history"]:
        row["damage"] = [min(1.0, factor * value) for value in row["damage"]]
        row["fracture_J"] = study.fracture_energy(case, row["damage"])
        row["work_gap_J"] = (row["work_trapezoid_J"] - row["elastic_J"]
                             - row["fracture_J"])
    return case


def _swap_first_two_points(case):
    points = copy.deepcopy(case["points"])
    cells = copy.deepcopy(case["cells"])
    points[0], points[1] = points[1], points[0]
    mapping = {0: 1, 1: 0}
    cells = [[mapping.get(i, i) for i in cell] for cell in cells]
    case["points"], case["cells"] = points, cells
    return case


class MeshGenerationProofTest(unittest.TestCase):
    def test_all_levels_generate_and_are_comparable(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest = study.mesh_manifest(folder)
        levels = manifest["levels"]
        self.assertEqual(set(levels), set(study.LEVELS))
        self.assertEqual(manifest["shared_protocol"]["steps"], 20)
        self.assertEqual(len(manifest["shared_protocol"]["fractions"]), 20)
        driven_counts = set()
        for name, h in study.LEVELS.items():
            meta = levels[name]
            self.assertEqual(meta["h_m"], h)
            self.assertLessEqual(meta["max_edge_m"], h + 1e-12)
            self.assertEqual(meta["driven_span_m"], study.WIDTH_M)
            self.assertEqual(meta["points_sha256"],
                             study.EXPECTED_MESHES[name]["points_sha256"])
            self.assertEqual(meta["cells_sha256"],
                             study.EXPECTED_MESHES[name]["cells_sha256"])
            self.assertEqual(meta["nodes"], study.EXPECTED_MESHES[name]["nodes"])
            self.assertEqual(meta["triangles"],
                             study.EXPECTED_MESHES[name]["triangles"])
            driven_counts.add(meta["driven_nodes"])
        # The aligned platen keeps a 20 mm span while the candidate count
        # changes with the mesh: a documented discretization difference.
        self.assertEqual(driven_counts, {5, 7})

    def test_meshes_are_not_nested(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest = study.mesh_manifest(folder, ["baseline", "h-0.020"])
            root = Path(folder)
            coarse = root / manifest["levels"]["h-0.020"]["file"]
            fine = root / manifest["levels"]["baseline"]["file"]
            self.assertNotEqual(coarse.read_bytes(), fine.read_bytes())
            self.assertNotEqual(manifest["levels"]["h-0.020"]["nodes"],
                                manifest["levels"]["baseline"]["nodes"])


class ValidationAndSummaryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_points, cls.base_cells = _load_mesh(study.LEVELS["baseline"])
        cls.coarse_points, cls.coarse_cells = _load_mesh(study.LEVELS["h-0.020"])
        cls.baseline = synthetic_case(
            cls.base_points, cls.base_cells, level="baseline")
        cls.coarse = synthetic_case(
            cls.coarse_points, cls.coarse_cells, level="h-0.020")

    def test_accepts_valid_levels_and_builds_spatial_report(self):
        report = study.build_report({
            "baseline": self.baseline, "h-0.020": self.coarse})
        self.assertEqual(report["refinement_axis"], "spatial_mesh_h")
        self.assertEqual(report["protocol"]["steps"], 20)
        self.assertEqual(report["protocol"]["fractions"], list(study.FRACTIONS))
        self.assertEqual(report["protocol"]["reference_commit"],
                         study.REFERENCE_COMMIT)
        self.assertEqual(
            report["protocol"]["historical_binary_sha256"],
            study.HISTORICAL_BINARY_SHA256)
        self.assertEqual(report["cases"]["baseline"]["n_steps"], 20)
        self.assertEqual(report["cases"]["baseline"]["peak"]["sample"], 18)
        self.assertEqual(report["cases"]["baseline"]["peak"]["force_N"], 220.0)
        self.assertEqual(report["cases"]["h-0.020"]["driven_nodes"], 5)
        self.assertEqual(report["cases"]["baseline"]["driven_nodes"], 7)
        comparison = report["comparisons_vs_baseline"]["h-0.020"]
        self.assertEqual(comparison["peak"]["force_difference_N"], 0.0)
        self.assertEqual(comparison["final"]["max_damage_difference"], 0.0)
        self.assertIn("0.9", comparison["common_fractions"])
        self.assertIn("not compared node by node",
                      " ".join(report["limitations"]))

    def test_requires_baseline(self):
        with self.assertRaisesRegex(ValueError, "baseline"):
            study.build_report({"h-0.020": self.coarse})

    def test_rejects_each_protocol_mutation(self):
        mutations = [
            ("specimen", "specimen"),
            ("method", "direct solver"),
            ("spectral", "spectral"),
            ("bilateral_loading", "unilateral"),
            ("requested_width_m", "platen width"),
            ("h_m", "h does not match"),
            ("driven_nodes", "driven node count"),
            ("driven_span_m", "driven span"),
            ("platen_nodes", "platen nodes"),
            ("geometry_m", "geometry"),
            ("at2", "AT2"),
        ]
        for field, message in mutations:
            with self.subTest(field=field):
                case = copy.deepcopy(self.baseline)
                if field == "specimen":
                    case["specimen"] = "Ep134"
                elif field == "method":
                    case["method"] = "pcg"
                elif field == "spectral":
                    case["spectral"] = False
                elif field == "bilateral_loading":
                    case["bilateral_loading"] = True
                elif field == "requested_width_m":
                    case["requested_width_m"] = 0.03
                elif field == "h_m":
                    case["h_m"] = 0.02
                elif field == "driven_nodes":
                    case["driven_nodes"] += 1
                elif field == "driven_span_m":
                    case["driven_span_m"] = 0.03
                elif field == "platen_nodes":
                    case["platen_nodes"] = case["platen_nodes"][:-1]
                elif field == "geometry_m":
                    case["geometry_m"]["thickness"] *= 1.1
                elif field == "at2":
                    case["at2"][0] *= 1.01
                with self.assertRaisesRegex(ValueError, message):
                    study.validate_case(case, name="case", level="baseline")

    def test_rejects_mesh_grid_and_history_mutations(self):
        # Mesh point reordering preserves geometry but changes the mesh hash.
        case = _swap_first_two_points(copy.deepcopy(self.baseline))
        with self.assertRaisesRegex(ValueError, "mesh points changed"):
            study.validate_case(case, name="case", level="baseline")
        # Reverse cell order: geometry checks pass, hash fails.
        case = copy.deepcopy(self.baseline)
        case["cells"] = list(reversed(case["cells"]))
        with self.assertRaisesRegex(ValueError, "mesh cells changed"):
            study.validate_case(case, name="case", level="baseline")
        # Temporal grid mutation.
        case = copy.deepcopy(self.baseline)
        case["history"][4]["travel_m"] *= 1.001
        with self.assertRaisesRegex(ValueError, "fraction grid"):
            study.validate_case(case, name="case", level="baseline")
        # Drop a step: spatial study must keep the frozen 20 steps.
        case = copy.deepcopy(self.baseline)
        case["history"].pop()
        with self.assertRaisesRegex(ValueError, "20 rows"):
            study.validate_case(case, name="case", level="baseline")
        # Change final travel and scale every row so the travel grid is
        # re-interpreted as the same dimensionless fractions.
        case = copy.deepcopy(self.baseline)
        for row in case["history"]:
            row["travel_m"] *= 1.01
        with self.assertRaisesRegex(ValueError, "final travel"):
            study.validate_case(case, name="case", level="baseline")

        # Energy, residual, damage and contact mutations.
        for mutator, message in (
            (lambda c: c["history"][3].__setitem__(
                "mechanical_residual", 1e-9), "residual criterion"),
            (lambda c: c["history"][3].__setitem__(
                "work_trapezoid_J", c["history"][3]["work_trapezoid_J"] + 1e-6),
             "trapezoidal work"),
            (lambda c: c["history"][3].__setitem__(
                "work_gap_J", c["history"][3]["work_gap_J"] + 1e-6),
             "signed work gap"),
            (lambda c: c["history"][3].__setitem__("tensile_pad_N", -1e-12),
             "tensile pad"),
            (lambda c: c["history"][3].__setitem__("tensile_pad_N", 5.0),
             "tensile pad"),
            (lambda c: c["history"][3].__setitem__("force_imbalance_N", 5.0),
             "force imbalance"),
            (lambda c: c["history"][3].__setitem__(
                "left_N", c["history"][3]["left_N"] + 5.0), "force balance"),
            (lambda c: [
                row.update(fracture_J=row["fracture_J"] * 1.5,
                           work_gap_J=row["work_trapezoid_J"]
                           - row["elastic_J"] - row["fracture_J"] * 1.5)
                for row in c["history"]], "fracture energy"),
            (lambda c: [
                row.update(elastic_J=row["elastic_J"] * 2.0,
                           work_gap_J=row["work_trapezoid_J"]
                           - 2.0 * row["elastic_J"] - row["fracture_J"])
                for row in c["history"][5:]], "elastic energy"),
            (lambda c: c["history"][5].__setitem__(
                "damage", [0.0] * len(c["points"])), "irreversible"),
            (lambda c: c["history"][2]["damage"].pop(), "wrong length"),
            (lambda c: c["history"][2]["damage"].__setitem__(0, 1.1), "outside"),
            (lambda c: c["history"][2].pop("force_N"), "missing force_N"),
        ):
            with self.subTest(message=message):
                case = copy.deepcopy(self.baseline)
                mutator(case)
                with self.assertRaisesRegex(ValueError, message):
                    study.validate_case(case, name="case", level="baseline")

    def test_absolute_energy_gap_and_negative_mutation(self):
        # The synthetic case is coherent but its negative agregate gap is
        # large: the absolute maximum must catch it without rejecting it.
        case = _scale_damage(copy.deepcopy(self.coarse), 1.5)
        summary = study.summarize(
            study.validate_case(case, name="case", level="h-0.020"))
        gaps = [row["work_gap_J"]
                / (row["elastic_J"] + row["fracture_J"])
                for row in case["history"]]
        self.assertTrue(max(gaps) < 0.0)
        self.assertAlmostEqual(
            summary["energy"]["max_gap_rel_stored"], max(map(abs, gaps)))
        self.assertLess(summary["energy"]["max_gap_rel_stored_signed"], 0.0)
        wheel = summary["acceptance"]
        self.assertFalse(wheel["global_gap_within_5pct"])
        self.assertAlmostEqual(
            wheel["max_gap_rel_stored_over_path"], max(map(abs, gaps)))
        study.validate_case(case, name="case", level="h-0.020")

    def test_committed_results_report_absolute_gaps(self):
        report = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
        h20 = report["cases"]["h-0.020"]["energy"]
        baseline = report["cases"]["baseline"]["energy"]
        self.assertAlmostEqual(round(h20["max_gap_rel_stored"] * 100, 3),
                               0.056)
        self.assertLess(h20["max_gap_rel_stored_signed"], 0.0)
        self.assertAlmostEqual(round(baseline["max_gap_rel_stored"] * 100, 3),
                               4.942)
        prepeak = report["cases"]["baseline"]["acceptance"]
        self.assertAlmostEqual(
            round(prepeak["max_gap_rel_stored_before_or_at_peak"] * 100, 3),
            0.046)
        self.assertFalse(
            report["cases"]["h-0.020"]["acceptance"]["peak_at_boundary"] is False)
        self.assertEqual(study.RECOMMENDED_TIMEOUT_S["baseline"], 1500.0)

    def test_run_command_is_frozen_and_locked(self):
        command = study._run_command(
            Path("/tmp/archive.zip"), Path("/tmp/plane"),
            Path("/tmp/out.json"), Path("/tmp/cmp.json"),
            h=0.02, timeout=1500.0)
        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory) / "private.lock"
            locked = study._locked_command(command, lock_path=lock)
            self.assertEqual(locked, ["flock", str(lock), *command])
        with mock.patch.object(study, "_inspect_lock",
                               return_value=(study._LockState.NO_MATCH, None)) as inspect:
            self.assertEqual(study._locked_command(command),
                             ["flock", "/tmp/catory-heavy.lock", *command])
            inspect.assert_called_once_with(study.DEFAULT_LOCK_PATH)
        self.assertIn("bending_path.py", " ".join(command))
        self.assertEqual(command.count("--require-study-lock"), 1)
        self.assertEqual([arg for arg in command if arg != "--require-study-lock"], [
            sys.executable, str(STUDY / "bending_path.py"),
            "/tmp/archive.zip", "/tmp/out.json", "--comparison", "/tmp/cmp.json",
            "--specimen", "Ep121", "--unilateral", "--align-pad",
            "--gc", repr(study.GC), "--travel", repr(study.TRAVEL_M),
            "--steps", "20", "--h", "0.02", "--timeout", "1500.0",
            "--binary", "/tmp/plane",
        ])
        self.assertIn("--unilateral", command)
        self.assertIn("--align-pad", command)
        self.assertIn("--specimen", command)
        self.assertIn("--steps", command)
        self.assertIn("--h", command)
        self.assertEqual(command[command.index("--h") + 1], "0.02")
        self.assertEqual(command[command.index("--steps") + 1], "20")
        self.assertEqual(command[command.index("--gc") + 1], repr(study.GC))
        self.assertEqual(
            command[command.index("--travel") + 1], repr(study.TRAVEL_M))

    def test_unknown_level_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown level"):
            study.validate_case(
                copy.deepcopy(self.baseline), name="case", level="fine")


if __name__ == "__main__":
    unittest.main()
