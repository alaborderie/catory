#!/usr/bin/env python3
"""The parallel conjugate gradient of plane and solid, run as built binaries.

    make -C plane plane && make -C solid solid
    python3 -m unittest discover -s perf/pcg
"""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]
PLANE = REPOSITORY / "plane" / "build" / "plane"
SOLID = REPOSITORY / "solid" / "build" / "solid"
# A reduction block holds 4096 dofs: a smaller system is never split.
BLOCK = 4096
# The tasks are bounded by the pool width, which follows the CPU quota, not
# os.cpu_count(). Each run sets it, so the expected split does not depend on the
# machine or on the caller's BLOOD_THREADS.
POOL = 4


def plane_model(nx, ny):
    """Cantilever nx by ny: left edge clamped, load on the right edge."""
    node = lambda i, j: j * (nx + 1) + i + 1
    lines = ["thickness 0.01", "material 210e9 0.3"]
    lines += [f"node {node(i, j)} {i / ny!r} {j / ny!r}"
              for j in range(ny + 1) for i in range(nx + 1)]
    element = 0
    for j in range(ny):
        for i in range(nx):
            a, b, c, d = node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)
            for tri in ((a, b, c), (a, c, d)):
                element += 1
                lines.append(f"element {element} {tri[0]} {tri[1]} {tri[2]}")
    for j in range(ny + 1):
        lines += [f"fix {node(0, j)} x 0", f"fix {node(0, j)} y 0", f"force {node(nx, j)} y -100"]
    return "\n".join(lines) + "\n", 2 * (nx + 1) * (ny + 1)


def solid_model(n):
    """Cube of n^3 cells, six tetrahedra each: one face clamped, the other loaded."""
    node = lambda i, j, k: (k * (n + 1) + j) * (n + 1) + i + 1
    lines = ["material 210e9 0.3"]
    lines += [f"node {node(i, j, k)} {i / n!r} {j / n!r} {k / n!r}"
              for k in range(n + 1) for j in range(n + 1) for i in range(n + 1)]
    element = 0
    paths = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
    for k in range(n):
        for j in range(n):
            for i in range(n):
                for path in paths:
                    corner = [i, j, k]
                    nodes = [node(*corner)]
                    for axis in path:
                        corner[axis] += 1
                        nodes.append(node(*corner))
                    element += 1
                    lines.append(f"element {element} " + " ".join(map(str, nodes)))
    for k in range(n + 1):
        for j in range(n + 1):
            lines += [f"fix {node(0, j, k)} {a} 0" for a in "xyz"]
            lines.append(f"force {node(n, j, k)} z -100")
    return "\n".join(lines) + "\n", 3 * (n + 1) ** 3


class SplitSolve(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def run_solver(self, binary, text, **env):
        model = self.folder / "model.txt"
        model.write_text(text)
        clean = {k: v for k, v in os.environ.items() if not k.startswith(("CATORY_", "BLOOD_"))}
        return subprocess.run([str(binary), str(model)], capture_output=True, text=True,
                              env={**clean, "BLOOD_THREADS": str(POOL), **env})

    def check_same_bytes(self, binary, text, dofs):
        self.assertGreater(dofs, 2 * BLOCK, "the model must span several blocks")
        reference = self.run_solver(binary, text, CATORY_THREADS="1")
        self.assertEqual(reference.returncode, 0, reference.stderr)
        # Both models hold three blocks or more.
        for threads, tasks in (("2", 2), ("3", 3), ("16", 3), ("4096", 3)):
            done = self.run_solver(binary, text, CATORY_THREADS=threads,
                                   CATORY_PARALLEL_MIN="0", CATORY_TIMING="1")
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(done.stdout, reference.stdout, f"{threads} threads")
            # The run must really have been split.
            self.assertIn(f"tasks={tasks} ", done.stderr)
        alone = self.run_solver(binary, text, BLOOD_THREADS="1", CATORY_THREADS="4",
                                CATORY_PARALLEL_MIN="0", CATORY_TIMING="1")
        self.assertEqual(alone.stdout, reference.stdout)
        self.assertIn("tasks=1 ", alone.stderr)

    def test_uneven_shares_of_blocks_at_1_2_3_4_8_threads(self):
        # Five blocks: tasks take unequal shares, and 8 threads are bounded to 5.
        text, dofs = plane_model(150, 60)
        self.assertEqual((dofs + BLOCK - 1) // BLOCK, 5)
        reference = None
        for threads, tasks in (("1", 1), ("2", 2), ("3", 3), ("4", 4), ("8", 5)):
            done = self.run_solver(PLANE, text, BLOOD_THREADS="8", CATORY_THREADS=threads,
                                   CATORY_PARALLEL_MIN="0", CATORY_TIMING="1")
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn(f"tasks={tasks} ", done.stderr)
            reference = reference or done.stdout
            self.assertEqual(done.stdout, reference, f"{threads} threads")

    def test_plane_same_bytes_for_every_thread_count(self):
        self.check_same_bytes(PLANE, *plane_model(150, 30))

    def test_solid_same_bytes_for_every_thread_count(self):
        self.check_same_bytes(SOLID, *solid_model(14))

    def test_threshold_keeps_small_systems_on_one_thread(self):
        text, dofs = plane_model(150, 30)
        done = self.run_solver(PLANE, text, CATORY_THREADS="4", CATORY_TIMING="1")
        self.assertLess(dofs, 50000)
        self.assertIn("tasks=1 ", done.stderr)
        done = self.run_solver(PLANE, text, CATORY_THREADS="4", CATORY_TIMING="1",
                               CATORY_PARALLEL_MIN=str(dofs))
        self.assertIn("tasks=3 ", done.stderr)

    def test_one_thread_unless_asked(self):
        text, dofs = plane_model(150, 30)
        done = self.run_solver(PLANE, text, CATORY_TIMING="1", CATORY_PARALLEL_MIN="0")
        self.assertIn("tasks=1 ", done.stderr)

    def test_no_timing_line_unless_asked(self):
        done = self.run_solver(PLANE, plane_model(4, 2)[0])
        self.assertEqual((done.returncode, done.stderr), (0, ""))

    def test_rejected_settings(self):
        text = plane_model(4, 2)[0]
        for binary, name, value in [(PLANE, "CATORY_THREADS", "0"), (PLANE, "CATORY_THREADS", "4097"),
                                    (PLANE, "CATORY_THREADS", "four"), (PLANE, "CATORY_PARALLEL_MIN", "-1"),
                                    (SOLID, "CATORY_THREADS", "0")]:
            with self.subTest(binary=binary.name, name=name, value=value):
                done = self.run_solver(binary, text, **{name: value})
                self.assertEqual(done.returncode, 2)
                self.assertEqual(done.stdout, "")
                self.assertIn(name, done.stderr)


if __name__ == "__main__":
    unittest.main()
