"""Exercise the examples' VTU exports in isolated interpreters without Blood."""

import inspect
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from types import SimpleNamespace as Row
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET


SOURCE = Path(__file__).resolve().parents[1]


class History(list):
    initial_step = property(lambda self: self[0])
    final_step = property(lambda self: self[-1])


def probe(stem, output, mode):
    if not __debug__:
        raise RuntimeError("assertions required")
    script = SOURCE / "examples" / (stem + ".py")
    helper = script.with_name("contact_bar.py")
    loaded = []

    def guard(event, args):
        if event in ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn",
                     "socket.connect"):
            raise AssertionError(event)
        if event == "exec" and args[0].co_filename == str(helper):
            assert str(script.parent) not in sys.path
            loaded.append(helper)

    sys.addaudithook(guard)
    assert sys.flags.isolated and sys.flags.dont_write_bytecode
    assert Path.cwd() not in map(Path, sys.path)
    sys.path.insert(0, str(SOURCE))
    import catory

    nodes = [Row(x_m=x, displacement_m=u)
             for x, u in [(0., 0.), (.8, .0002), (1.9, .000705)]]
    finite = Row(
        number=1, displacement_m=.000705, force_n=10., reaction_left_n=-10.,
        stored_energy_j=.125, trapezoid_work_j=.125, nodes=nodes,
        elements=[Row(stretch=1.001, nominal_stress_pa=2e6, energy_j=.05),
                  Row(stretch=1.002, nominal_stress_pa=3e6, energy_j=.075)])
    held = Row(nodes=nodes[:2] + [Row(displacement_m=.00047)], stored_energy_j=.125)
    release = History([Row(nodes=held.nodes, kinetic_energy_j=0., elastic_energy_j=.125)])
    closed = Row(
        nodes=nodes, stops=[Row(node=2, contact_force_n=5.)], contact_forces_n=[5.],
        elements=[Row(strain=.003, stress_pa=4e6, force_n=15., stored_energy_j=.1),
                  Row(strain=.004, stress_pa=5e6, force_n=16., stored_energy_j=.2)])
    unloaded = Row(stop_statuses=("open",), stored_energy_j=0.)

    with patch.object(catory.FiniteStrainBar, "history", return_value=History([finite])), \
            patch.object(catory.PlasticChain, "history", return_value=History([Row(force_n=10.)])), \
            patch.object(catory.DynamicBar, "history_from_preload", return_value=release), \
            patch.object(catory.ContactBar, "history_from_preload",
                         return_value=[held, closed, unloaded]):
        sys.argv = [str(script), output]
        if mode == "api":
            compare = runpy.run_path(str(script))["compare"]
            assert str(inspect.signature(compare)) == "(preload_m=0.00047, output=None)"
            result = compare(output=Path(output))
            assert result == (10., 5., .125, 0.), result
        else:
            runpy.run_path(str(script), run_name="__main__")
    assert loaded == [helper], loaded


class IsolatedExamplesTest(unittest.TestCase):
    def export(self, stem, mode="cli"):
        with tempfile.TemporaryDirectory() as directory:
            cwd = Path(directory)
            (cwd / "contact_bar.py").write_text('raise RuntimeError("shadow")\n',
                                                encoding="utf-8")
            output = cwd / (stem + ".vtu")
            result = subprocess.run(
                [sys.executable, "-IB", "-W", "error", str(Path(__file__).resolve()),
                 "--probe", stem, str(output), mode],
                cwd=cwd, capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stderr)
            root = ET.parse(output).getroot()

        self.assertEqual(root.tag, "VTKFile")
        self.assertEqual(root.get("type"), "UnstructuredGrid")
        piece = root.find("./UnstructuredGrid/Piece")
        self.assertIsNotNone(piece)
        self.assertEqual(piece.get("NumberOfPoints"), "3")
        self.assertEqual(piece.get("NumberOfCells"), "2")
        self.assert_arrays(piece, "Points", {None: [0, 0, 0, .8, 0, 0, 1.9, 0, 0]})
        self.assert_arrays(piece, "Cells", {
            "connectivity": [0, 1, 1, 2], "offsets": [2, 4], "types": [3, 3]})
        points = {"displacement_m": [0, 0, 0, .0002, 0, 0, .000705, 0, 0]}
        if stem == "finite_strain":
            cells = {"stretch": [1.001, 1.002], "nominal_stress_Pa": [2e6, 3e6],
                     "stored_energy_J": [.05, .075]}
        else:
            points["contact_force_N"] = [0, 0, 5]
            cells = {"strain": [.003, .004], "stress_Pa": [4e6, 5e6],
                     "force_N": [15, 16], "stored_energy_J": [.1, .2]}
        self.assert_arrays(piece, "PointData", points)
        self.assert_arrays(piece, "CellData", cells)
        return result.stdout

    def assert_arrays(self, piece, section, expected):
        arrays = piece.findall(section + "/DataArray")
        self.assertCountEqual([array.get("Name") for array in arrays], expected)
        for array in arrays:
            name = array.get("Name")
            components = "3" if name in (None, "displacement_m") else "1"
            self.assertEqual(array.get("NumberOfComponents", "1"), components)
            self.assertEqual(array.get("format"), "ascii")
            self.assertEqual(list(map(float, array.text.split())), expected[name], name)

    def test_finite_strain(self):
        stdout = self.export("finite_strain")
        self.assertIn("Single element: finite-strain hyperelastic bar", stdout)
        self.assertIn("force 10.000000 N, stored 0.125000 J, no plastic state", stdout)

    def test_preload_branches(self):
        self.assertEqual(self.export("preload_branches"),
                         "Preload 10.000000 N, initial energy 0.125000000 J\n"
                         "Static branch at twice the preload, stop force 5.000000 N\n"
                         "Free vibration without a stop, maximum energy difference 0.000e+00 J\n")

    def test_compare(self):
        self.assertEqual(self.export("preload_branches", "api"), "")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--probe"]:
        probe(*sys.argv[2:])
    else:
        unittest.main()
