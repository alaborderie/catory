"""Parallel row formatting must give the bytes of the sequential reference.

``CATORY_THREADS=1`` is the reference. Rows are formatted in blocks of 4096, so
the sizes below sit on and around block and round boundaries.
"""

from __future__ import annotations

import os
import subprocess
import unittest

from bar_checks import check_rejection, parse_rows
from test_bar import BAR, TIMEOUT_S, BarTestCase

PHYSICS = ("2", "1e-4", "210e9", "-1000")
BLOCK = 4096


def run(n, **settings):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CATORY_", "BLOOD_"))}
    env.update(settings)
    return subprocess.run(
        [str(BAR), *PHYSICS, str(n)], env=env, capture_output=True, text=True, timeout=TIMEOUT_S
    )


def used_threads(result):
    fields = dict(f.split("=") for f in result.stderr.split()[1:])
    return int(fields["threads"])


class ParallelTests(BarTestCase):
    def test_same_bytes_as_sequential(self):
        # n elements print n + 1 rows.
        for n in (1, BLOCK - 2, BLOCK - 1, BLOCK, 2 * BLOCK, 5 * BLOCK + 1, 100_000):
            reference = run(n, CATORY_THREADS="1")
            self.assertEqual(reference.returncode, 0, reference.stderr)
            rows = parse_rows(reference.stdout)
            self.assertEqual([row[0] for row in rows], list(range(n + 1)))
            for threads in ("2", "3", "4", "8", "16", "4096"):
                with self.subTest(n=n, threads=threads):
                    result = run(n, CATORY_THREADS=threads, CATORY_PARALLEL_MIN="0")
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout, reference.stdout)

    def test_repeated_parallel_runs_are_identical(self):
        first = run(100_000, CATORY_THREADS="8").stdout
        for _ in range(10):
            self.assertEqual(run(100_000, CATORY_THREADS="8").stdout, first)

    def test_threshold_and_thread_count_are_applied(self):
        def used(n, **settings):
            return used_threads(run(n, CATORY_TIMING="1", BLOOD_THREADS="8", **settings))

        self.assertEqual(used(49_998), 1)  # 49999 rows, under the default threshold
        self.assertEqual(used(49_999), 4)  # default threads
        self.assertEqual(used(100_000, CATORY_THREADS="1"), 1)
        self.assertEqual(used(100_000, CATORY_THREADS="6"), 6)
        self.assertEqual(used(100_000, CATORY_THREADS="4096"), 8)  # pool width
        self.assertEqual(used(100_000, CATORY_PARALLEL_MIN="200000"), 1)
        self.assertEqual(used(100, CATORY_PARALLEL_MIN="0"), 1)  # a single block
        # 50000 rows are 13 blocks: the ceiling under a wider pool.
        wide = run(49_999, CATORY_TIMING="1", BLOOD_THREADS="16", CATORY_THREADS="16")
        self.assertEqual(used_threads(wide), 13)

    def test_timing_is_off_by_default_and_never_on_stdout(self):
        self.assertEqual(run(10).stderr, "")
        timed = run(10, CATORY_TIMING="1")
        self.assertEqual(timed.stdout, run(10).stdout)
        self.assertRegex(timed.stderr, r"^timing threads=1( \w+_ns=\d+){6}\n$")

    def test_invalid_settings_are_refused(self):
        for name, value in (
            ("CATORY_THREADS", "0"),
            ("CATORY_THREADS", "4097"),
            ("CATORY_THREADS", "-1"),
            ("CATORY_THREADS", "two"),
            ("CATORY_THREADS", ""),
            ("CATORY_PARALLEL_MIN", "-1"),
            ("CATORY_PARALLEL_MIN", "1.5"),
            ("CATORY_PARALLEL_MIN", str(2**64)),
        ):
            with self.subTest(name=name, value=value):
                result = run(10, **{name: value})
                check_rejection(result)
                self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
