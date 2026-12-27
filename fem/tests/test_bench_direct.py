import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import bench_direct as bench


class Benchmark(unittest.TestCase):
    def test_refused_reference_has_no_comparison(self):
        output = ("# solver ldlt rcm iterations 1 relative_residual 0 factor_bytes 64\n"
                  "node 1 0 0 1 0 0 0\n")
        runs = [(None, "no convergence"), ((0.1, 1, output), None)]
        table = io.StringIO()
        with patch.object(bench, "CASES", (("plane", (1, 1), (1., 1.)),)), \
             patch.object(bench, "measure", side_effect=runs), \
             patch("sys.argv", ["bench_direct.py", "--repeat", "1"]), redirect_stdout(table):
            bench.main()
        self.assertIn("no convergence", table.getvalue())
        self.assertTrue(table.getvalue().rstrip().endswith("| N/A |"), table.getvalue())
