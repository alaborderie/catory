"""``perf/validate_load.py`` must reject bad output, also under ``python -O``."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from test_bar import BAR, TIMEOUT_S

SCRIPT = Path(__file__).resolve().parent.parent / "perf" / "validate_load.py"

# Stands in for ``bar``: the exact solution, then an optional defect.
FAKE = """#!{python}
import os, sys
force, n = float(sys.argv[4]), int(sys.argv[5])
threads = os.environ["CATORY_THREADS"]
with open({log!r}, "a") as log:
    log.write(threads + "\\n")
for i in range(n + 1):
    x = i / n
    u = force / 1e300 * x
    r = -force if i == 0 else 0.0
    {defect}
    print(i, x, u, r)
"""


class ValidateLoadTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)
        self.log = self.scratch / "calls"

    def validate(self, binary):
        return subprocess.run(
            [sys.executable, "-O", "-I", str(SCRIPT), "--binary", str(binary), "--sizes", "4"],
            capture_output=True, text=True, timeout=TIMEOUT_S,
        )

    def fake(self, defect="pass"):
        path = self.scratch / "bar"
        path.write_text(FAKE.format(python=sys.executable, log=str(self.log), defect=defect))
        path.chmod(0o755)
        return path

    def test_every_configuration_runs_under_optimisation(self):
        done = self.validate(self.fake())
        self.assertEqual(done.returncode, 0, done.stderr)
        # One load of each sign, at 1, 2, 4, 8 and 16 threads.
        self.assertEqual(self.log.read_text().split(), ["1", "2", "4", "8", "16"] * 2)

    def test_defects_are_rejected_under_optimisation(self):
        cases = {
            "bytes differ with threads": ("r = r + 1.0 if threads == '8' and i == 4 else r", "differs"),
            "infinite x": ("x = float('inf') if i == 2 else x", "non finite"),
            "nan x": ("x = float('nan') if i == 2 else x", "non finite"),
            # u stays consistent with the wrong x.
            "wrong mesh": ("x = x * x; u = force / 1e300 * x", "x is not"),
            "wrong u": ("u = u * 1.001", "errors too large"),
            "missing row": ("if i == 4: break", "expected 5 rows"),
            "failed run": ("if threads == '2': sys.exit(1)", "non-zero exit status"),
        }
        for name, (defect, message) in cases.items():
            with self.subTest(name):
                done = self.validate(self.fake(defect))
                self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
                self.assertIn(message, done.stderr)

    def test_real_binary(self):
        self.assertTrue(BAR.exists(), "run make bar first")
        done = self.validate(BAR)
        self.assertEqual(done.returncode, 0, done.stderr)


if __name__ == "__main__":
    unittest.main()
