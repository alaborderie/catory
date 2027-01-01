"""Run the standalone engineering examples in isolated Python subprocesses."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

PACKAGE = Path(__file__).resolve().parents[1]
EXAMPLES = PACKAGE / "examples"


class EngineeringExamplesTest(unittest.TestCase):
    def run_example(self, name):
        env = dict(os.environ, PYTHONPATH=str(PACKAGE))
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-B", str(EXAMPLES / name)],
                cwd=directory,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        return result.stdout

    def test_frame_analysis(self):
        stdout = self.run_example("frame_analysis.py")
        for line in (
            "2D cantilever frame, 8 elements",
            "Static tip deflection: 1.269841e-04 m "
            "(Euler-Bernoulli 1.269841e-04 m",
            "First natural frequency: 72.358010 Hz "
            "(Euler-Bernoulli 72.357860 Hz",
            "First Euler buckling load factor: 1.295388e+07 N "
            "(Euler 1.295386e+07 N",
            "Free-vibration energy drift (200 Newmark steps):",
            "Harmonic static tip amplitude: 1.269841e-07 m "
            "(unit-load Euler-Bernoulli 1.269841e-07 m)",
            "Harmonic resonance amplification:",
        ):
            with self.subTest(line=line):
                self.assertIn(line, stdout)

    def test_truss_analysis(self):
        stdout = self.run_example("truss_analysis.py")
        for line in (
            "2D triangular truss (8-3-5)",
            "Static axial forces: base 666.666667 N, "
            "diagonals -833.333333 N / -833.333333 N",
            "2D static equilibrium residual:",
            "3D symmetric tripod",
            "Static apex displacement: -4.436643e-07 m "
            "(exact -4.436643e-07 m",
            "First modal frequency: 201.637162 Hz "
            "(consistent-mass analytic 201.637162 Hz",
            "First buckling load factor: 6.260990e+03 N "
            "(analytic 6.260990e+03 N",
            "Free-vibration energy drift (100 Newmark steps):",
            "FRF static limit apex displacement: -4.436643e-08 m "
            "(static solver -4.436643e-08 m, abs error 0.000e+00 m)",
        ):
            with self.subTest(line=line):
                self.assertIn(line, stdout)

    def test_quadratic_continuum(self):
        stdout = self.run_example("quadratic_continuum.py")
        for line in (
            "T6 quadratic thermal patch (25 nodes, 8 elements): max error",
            "Q8 quadratic thermal patch (21 nodes, 4 elements): max error",
            "Q8 cantilever bending tip deflection: 1.273030e-07 m "
            "(Timoshenko 1.278476e-07 m",
            "Q8 bar first axial frequency: 1293.052741 Hz "
            "(analytic 1293.048538 Hz",
            "T6 Euler buckling load: 5.449298e+04 N "
            "(analytic 5.397440e+04 N",
            "T6 thermal wall: max temperature error",
            "reactions -96.000000 W (exact -96.000000 W)",
            "Q8 thermal wall: max temperature error",
            "T4 -> T10 promotion (8 -> 27 nodes, 6 elements): "
            "uniaxial patch displacement error",
        ):
            with self.subTest(line=line):
                self.assertIn(line, stdout)

    def test_complete_pipeline(self):
        stdout = self.run_example("complete_pipeline.py")
        for line in (
            "STEEL_S355, rectangle 0.05 x 0.1 m, L = 2.0 m, P = 1000.0 N",
            "Frame2d tip deflection: 3.047619e-03 m "
            "(Euler-Bernoulli 3.047619e-03 m, rel error",
            "Q8 coarse mesh (4 Q4 cells, 23 Q8 nodes): tip 2.964044e-03 m, "
            "rel error vs Timoshenko",
            "Q8 refined mesh (16 Q4 cells, 69 Q8 nodes): tip 3.032365e-03 m, "
            "rel error vs Timoshenko",
            "Q8 convergence: error reduced by",
            "all checks passed",
        ):
            with self.subTest(line=line):
                self.assertIn(line, stdout)

    def test_stress_and_harmonic(self):
        stdout = self.run_example("stress_and_harmonic.py")
        for line in (
            "Q4 uniaxial tension patch",
            "Q4 tip elongation: 4.761905e-06 m "
            "(exact 4.761905e-06 m",
            "Q4 element principal stress sigma_1: 1.000000e+06 Pa, "
            "von Mises 1.000000e+06 Pa (exact 1.000000e+06 Pa)",
            "T6 nodal stress average (25 nodes): max component deviation "
            "from [sigma, 0, 0]",
            "2D harmonic bar",
            "Bar modal frequency: 1294.377385 Hz "
            "(analytic 1293.048538 Hz)",
            "Harmonic static tip displacement: 4.761905e-10 m "
            "(bar theory 4.761905e-10 m",
            "Harmonic resonance amplification:",
            "3D H8 thermal wall",
            "H8 max temperature error:",
            "midpoint 312.500000 K (exact 312.500000 K)",
            "H8 reaction power: -250.000000 W (exact -250.000000 W)",
        ):
            with self.subTest(line=line):
                self.assertIn(line, stdout)


if __name__ == "__main__":
    unittest.main()
