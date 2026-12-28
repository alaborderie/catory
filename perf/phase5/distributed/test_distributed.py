#!/usr/bin/env python3
"""Tests for the local distributed PKx prototype and its process harness."""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import distributed as dist  # noqa: E402
import bench_distributed as bench_dist  # noqa: E402

RANK_BINARY = HERE / "build" / "p5dist"
REFERENCE_BINARY = HERE / "build" / "operator-reference"
REFERENCE_SHA = "6432f9fedc902c20affa2f5d6ba2e1e096256314cee48463d504fe2c8a85c4de"
REFERENCE_SOURCE_SHA = "6512d87c7ce578c080c5d188fdcae258192077d9ba04c6624203214d1b36f3d9"


def temp_entries(base=None):
    base = Path(base) if base is not None else Path(tempfile.gettempdir())
    if not base.is_dir():
        return set()
    return {
        entry.name for entry in base.iterdir()
        if entry.name.startswith("catory-p5dist")
    }


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class DistributedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not RANK_BINARY.is_file():
            raise RuntimeError(f"missing built rank binary: {RANK_BINARY}")
        if not REFERENCE_BINARY.is_file():
            raise RuntimeError(f"missing rebuilt reference binary: {REFERENCE_BINARY}")

    def isolated_base(self):
        td = tempfile.TemporaryDirectory(prefix="catory-dist-test-")
        self.addCleanup(td.cleanup)
        base = Path(td.name)
        previous = tempfile.tempdir
        tempfile.tempdir = str(base)
        self.addCleanup(lambda: setattr(tempfile, "tempdir", previous))
        return base

    def test_custom_tmpdir_in_clean_subprocess_and_cleanup(self):
        with tempfile.TemporaryDirectory(prefix="catory-dist-tmpdir-") as root:
            root = Path(root)
            custom_tmp = root / "tmp"
            home = root / "home"
            custom_tmp.mkdir()
            home.mkdir()
            script = (
                "import json, os, sys\n"
                f"sys.path.insert(0, {str(HERE)!r})\n"
                "import distributed as dist\n"
                "created = []\n"
                "original = dist.tempfile.mkdtemp\n"
                "def recording_mkdtemp(*args, **kwargs):\n"
                "    path = original(*args, **kwargs)\n"
                "    created.append(path)\n"
                "    return path\n"
                "dist.tempfile.mkdtemp = recording_mkdtemp\n"
                "ny = 4\n"
                "bands = dist.balanced_bands(ny, 2)\n"
                "values = dist.make_vector('general', ny)\n"
                f"rank_binary = {str(RANK_BINARY)!r}\n"
                f"reference_binary = {str(REFERENCE_BINARY)!r}\n"
                "reference = dist.run_reference(\n"
                "    reference_binary, ny, 2, values, timeout=10.0)\n"
                "result = dist.run_distributed(\n"
                "    rank_binary, ny, 2, bands, values, timeout=10.0)\n"
                "print(json.dumps({\n"
                "    'created': created,\n"
                "    'remaining': [p for p in created if os.path.exists(p)],\n"
                "    'reference_ok': len(reference['values']) == len(result['values']),\n"
                "    'tempdir': dist.tempfile.gettempdir(),\n"
                "}))\n"
            )
            env = {
                "PATH": os.environ.get("PATH", ""),
                "HOME": str(home),
                "TMPDIR": str(custom_tmp),
            }
            done = subprocess.run(
                [sys.executable, "-I", "-c", script], cwd=home,
                capture_output=True, text=True, env=env, timeout=30,
            )
            self.assertEqual(done.returncode, 0, done.stderr)
            data = json.loads(done.stdout)
            self.assertTrue(data["reference_ok"])
            self.assertEqual(data["tempdir"], str(custom_tmp))
            self.assertEqual(len(data["created"]), 2)
            for path in data["created"]:
                self.assertEqual(Path(path).parent, custom_tmp)
            self.assertEqual(data["remaining"], [])
            self.assertEqual(temp_entries(custom_tmp), set())
            self.assertEqual(list(custom_tmp.iterdir()), [])

    def test_no_hardcoded_temporary_directory_in_library(self):
        source = (HERE / "distributed.py").read_text()
        self.assertNotIn("/tmp/", source)
        self.assertNotIn("TEMPBASE", source)

    def test_leak_detection_mutation(self):
        base = self.isolated_base()
        before = temp_entries(base)
        original_rmtree = shutil.rmtree

        def disabled_cleanup(*args, **kwargs):
            return None

        shutil.rmtree = disabled_cleanup
        try:
            with self.assertRaises(dist.DistributedError):
                dist.run_distributed(
                    RANK_BINARY, 4, 1, dist.balanced_bands(4, 2),
                    dist.make_vector("general", 4), timeout=5.0,
                    rank_binary_override={0: ["/bin/false"]},
                )
            leaked = temp_entries(base) - before
            self.assertEqual(len(leaked), 1, leaked)
        finally:
            shutil.rmtree = original_rmtree
        for entry in base.iterdir():
            if entry.name.startswith("catory-p5dist"):
                original_rmtree(entry, ignore_errors=True)
        self.assertEqual(temp_entries(base), before)

    def test_build_provenance(self):
        self.assertEqual(dist.file_sha256(REFERENCE_BINARY), REFERENCE_SHA)
        self.assertEqual(
            dist.file_sha256(HERE / "reference" / "src" / "main.blood"),
            REFERENCE_SOURCE_SHA,
        )

    def test_partition_validation(self):
        self.assertEqual(dist.balanced_bands(8, 1), [(0, 9)])
        self.assertEqual(dist.balanced_bands(8, 2), [(0, 5), (5, 9)])
        self.assertEqual(dist.balanced_bands(8, 4), [(0, 3), (3, 5), (5, 7), (7, 9)])
        with self.assertRaises(dist.DistributedError):
            dist.validate_bands(8, [(0, 4), (5, 9)])  # gap / wrong lo
        with self.assertRaises(dist.DistributedError):
            dist.validate_bands(8, [(0, 4), (4, 8)])  # missing last row
        with self.assertRaises(dist.DistributedError):
            dist.validate_bands(8, [(0, 0), (0, 9)])  # empty band
        with self.assertRaises(dist.DistributedError):
            dist.validate_bands(8, [(0, 10)])  # past last row
        with self.assertRaises(dist.DistributedError):
            dist.balanced_bands(8, 10)  # more processes than rows

    def test_memory_preflight_strict(self):
        check = bench_dist.preflight_strict(8, processes=4)
        self.assertTrue(check["swap_excluded"])
        self.assertTrue(check["margin_ok"])
        self.assertGreaterEqual(check["required_bytes"], 4 * check["estimated_peak_bytes"] + 1)

    def check_against_reference(self, ny, values, bands, apps=2):
        n = dist.counts(ny)
        reference = dist.run_reference(
            REFERENCE_BINARY, ny, apps, values, timeout=10.0, time_stats=False
        )
        result = dist.run_distributed(
            RANK_BINARY, ny, apps, bands, values, timeout=10.0, time_stats=False
        )
        gap = dist.vector_gap(reference["values"], result["values"])
        self.assertIsNotNone(gap["relative_l2"])
        self.assertLessEqual(gap["relative_l2"], 1e-12)
        self.assertLessEqual(gap["max_over_scale"], 1e-12)
        self.assertEqual(len(result["values"]), n["dofs"])
        for dof in dist.fixed_dofs(ny):
            self.assertEqual(result["values"][dof], 0.0)
        expected_halo = 2 * (len(bands) - 1) * n["row_dofs"] * 8
        self.assertEqual(result["halo_bytes_per_app_total"], expected_halo)
        self.assertEqual(result["halo_bytes_total"], expected_halo * apps)
        for rank in result["ranks"]:
            self.assertEqual(rank["ny"], ny)
            self.assertEqual(rank["apps"], apps)
            self.assertEqual(rank["owned_dofs"], (rank["hi"] - rank["lo"]) * n["row_dofs"])
            self.assertLessEqual(rank["exchange_ns"] + rank["compute_ns"], rank["apply_ns"])
        return result

    def test_small_meshes_partitions_vectors(self):
        partitions = {
            4: [
                [(0, 5)],
                [(0, 3), (3, 5)],
                [(0, 1), (1, 2), (2, 4), (4, 5)],
            ],
            8: [
                [(0, 9)],
                [(0, 5), (5, 9)],
                [(0, 1), (1, 3), (3, 6), (6, 9)],
            ],
            16: [
                [(0, 17)],
                [(0, 9), (9, 17)],
                [(0, 3), (3, 4), (4, 9), (9, 17)],
                [(0, 1), (1, 2), (2, 15), (15, 16), (16, 17)],
            ],
        }
        for ny in (4, 8, 16):
            for kind in ("general", "supports"):
                values = dist.make_vector(kind, ny)
                reference_shas = set()
                for bands in partitions[ny]:
                    result = self.check_against_reference(ny, values, bands)
                    reference_shas.add(result["output_sha256"])
                # Partitioning must not change the element summation order.
                self.assertEqual(len(reference_shas), 1, (ny, kind))
            for bands in partitions[ny]:
                values = dist.make_vector("interface", ny, bands)
                result = self.check_against_reference(ny, values, bands)
                self.assertEqual(len(result["values"]), dist.counts(ny)["dofs"])

    def test_partition_invariance_general_vector(self):
        ny = 32
        values = dist.make_vector("general", ny)
        bands = [
            dist.balanced_bands(ny, 1),
            dist.balanced_bands(ny, 2),
            dist.balanced_bands(ny, 4),
            [(0, 2), (2, 7), (7, 20), (20, 33)],
        ]
        shas = []
        for partition in bands:
            result = dist.run_distributed(
                RANK_BINARY, ny, 3, partition, values, timeout=10.0,
            )
            shas.append(result["output_sha256"])
        self.assertEqual(len(set(shas)), 1)

    def test_direct_cli_rejections(self):
        n = dist.counts(4)
        values = [0.1] * n["dofs"]
        base = self.isolated_base()
        with tempfile.TemporaryDirectory(dir=str(base)) as td:
            path = Path(td) / "v.txt"
            path.write_text("\n".join(repr(v) for v in values) + "\n")
            cases = [
                [str(RANK_BINARY), "3", "1", "0", "5", "-1", "-1", str(path)],
                [str(RANK_BINARY), "4", "0", "0", "5", "-1", "-1", str(path)],
                [str(RANK_BINARY), "4", "1", "2", "2", "-1", "-1", str(path)],
                [str(RANK_BINARY), "4", "1", "0", "5", "3", "-1", str(path)],
                [str(RANK_BINARY), "4", "1", "0", "1", "-1", "3", str(path)],
                [str(RANK_BINARY), "4", "1", "0", "1", "-1", "-1", str(Path(td) / "missing")],
                [str(RANK_BINARY), "4", "1"],
            ]
            bad = Path(td) / "bad.txt"
            bad.write_text("\n".join(["1.0"] * (n["row_dofs"] - 1)) + "\n")
            cases.append([
                str(RANK_BINARY), "4", "1", "0", "1", "-1", "-1", str(bad)
            ])
            for cmd in cases:
                done = subprocess.run(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10,
                )
                self.assertEqual(done.returncode, 2, cmd)
                self.assertEqual(done.stdout, b"", cmd)
                self.assertLess(len(done.stderr), 500, cmd)
                self.assertNotIn(b"blood trap", done.stderr)
                self.assertNotIn(b"backtrace", done.stderr)

    def test_peer_failure_and_cleanup(self):
        ny = 8
        bands = dist.balanced_bands(ny, 2)
        values = dist.make_vector("general", ny)
        base = self.isolated_base()
        before_temp = temp_entries(base)
        before_fds = set(os.listdir("/proc/self/fd"))
        started = time.monotonic()
        with self.assertRaises(dist.DistributedError) as context:
            dist.run_distributed(
                RANK_BINARY, ny, 10, bands, values, timeout=5.0,
                rank_binary_override={0: ["/bin/false"]},
            )
        elapsed = time.monotonic() - started
        self.assertIn("rank 0 exit", str(context.exception))
        self.assertLess(elapsed, 4.0)
        self.assertEqual(temp_entries(base), before_temp)
        self.assertEqual(set(os.listdir("/proc/self/fd")), before_fds)

    def test_timeout_kills_groups_and_cleans(self):
        ny = 8
        bands = dist.balanced_bands(ny, 2)
        values = dist.make_vector("general", ny)
        base = self.isolated_base()
        pidfile = base / "stall.pid"
        script = (
            "import os,time; "
            f"open({str(pidfile)!r},'w').write(str(os.getpid())); "
            "time.sleep(30)"
        )
        before_temp = temp_entries(base)
        before_fds = set(os.listdir("/proc/self/fd"))
        started = time.monotonic()
        with self.assertRaises(dist.DistributedTimeout):
            dist.run_distributed(
                RANK_BINARY, ny, 100000, bands, values, timeout=0.8,
                rank_binary_override={0: [sys.executable, "-c", script]},
            )
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 4.0)
        self.assertTrue(pidfile.is_file())
        pid = int(pidfile.read_text())
        self.assertFalse(pid_alive(pid))
        self.assertEqual(temp_entries(base), before_temp)
        self.assertEqual(set(os.listdir("/proc/self/fd")), before_fds)

    def test_dead_time_leaders_still_kill_rank_groups(self):
        ny = 128
        bands = dist.balanced_bands(ny, 4)
        values = dist.make_vector("general", ny)
        base = self.isolated_base()
        wrapper = base / "rank-wrapper.py"
        wrapper.write_text(
            "#!/usr/bin/env python3\n"
            "import os, sys\n"
            f"base = {str(base)!r}\n"
            f"rank_binary = {str(RANK_BINARY)!r}\n"
            "lo = sys.argv[3]\n"
            "with open(os.path.join(base, f'rank-{lo}.pid'), 'w') as stream:\n"
            "    stream.write(f'{os.getpid()} {os.getppid()}\\n')\n"
            "os.execv(rank_binary, [rank_binary] + sys.argv[1:])\n"
        )
        wrapper.chmod(0o755)
        before_temp = temp_entries(base)
        before_fds = set(os.listdir("/proc/self/fd"))
        outcome = {}

        def worker_run():
            try:
                dist.run_distributed(
                    wrapper, ny, 1_000_000, bands, values,
                    timeout=10.0, time_stats=True,
                )
            except BaseException as error:  # noqa: BLE001
                outcome["error"] = error

        worker = threading.Thread(target=worker_run, daemon=True)
        worker.start()
        rank_pids = {}
        leader_pids = set()
        try:
            deadline = time.monotonic() + 5.0
            while len(rank_pids) < len(bands):
                for lo, _ in bands:
                    path = base / f"rank-{lo}.pid"
                    if lo not in rank_pids and path.is_file():
                        text = path.read_text().strip()
                        if text:
                            pid, leader = (int(v) for v in text.split())
                            rank_pids[lo] = pid
                            leader_pids.add(leader)
                if time.monotonic() > deadline:
                    self.fail("rank leaders did not start")
                time.sleep(0.01)
            self.assertTrue(all(pid_alive(pid) for pid in rank_pids.values()))
            for leader in leader_pids:
                self.assertNotEqual(leader, os.getpid())
                os.kill(leader, signal.SIGKILL)
            worker.join(timeout=5.0)
            self.assertFalse(worker.is_alive())
            self.assertIsInstance(outcome.get("error"), dist.DistributedError)
            end = time.monotonic() + 2.0
            while time.monotonic() < end and any(
                pid_alive(pid) for pid in rank_pids.values()
            ):
                time.sleep(0.01)
            self.assertFalse(any(pid_alive(pid) for pid in rank_pids.values()))
            self.assertEqual(temp_entries(base), before_temp)
            self.assertEqual(set(os.listdir("/proc/self/fd")), before_fds)
        finally:
            for leader in leader_pids:
                try:
                    os.killpg(leader, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
            worker.join(timeout=1.0)

    def test_success_does_not_call_killpg(self):
        ny = 8
        bands = dist.balanced_bands(ny, 4)
        values = dist.make_vector("general", ny)
        base = self.isolated_base()
        before_temp = temp_entries(base)
        before_fds = set(os.listdir("/proc/self/fd"))
        original_killpg = os.killpg

        def forbidden_killpg(*args, **kwargs):
            raise AssertionError("killpg must not run on clean success")

        os.killpg = forbidden_killpg
        try:
            reference = dist.run_reference(
                REFERENCE_BINARY, ny, 2, values, timeout=10.0, time_stats=True,
            )
            result = dist.run_distributed(
                RANK_BINARY, ny, 2, bands, values, timeout=10.0,
                time_stats=True,
            )
        finally:
            os.killpg = original_killpg
        self.assertIn("output_sha256", reference)
        self.assertEqual(result["processes"], 4)
        self.assertEqual(temp_entries(base), before_temp)
        self.assertEqual(set(os.listdir("/proc/self/fd")), before_fds)

    def test_success_cleanup_no_leaks(self):
        ny = 8
        bands = dist.balanced_bands(ny, 4)
        values = dist.make_vector("general", ny)
        base = self.isolated_base()
        before_temp = temp_entries(base)
        before_fds = set(os.listdir("/proc/self/fd"))
        for _ in range(3):
            dist.run_distributed(
                RANK_BINARY, ny, 2, bands, values, timeout=10.0,
            )
        self.assertEqual(temp_entries(base), before_temp)
        self.assertEqual(set(os.listdir("/proc/self/fd")), before_fds)


if __name__ == "__main__":
    unittest.main(verbosity=2)
