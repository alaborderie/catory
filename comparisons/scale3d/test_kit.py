"""The kit on small meshes, with a stand-in for Cast3M that writes the exact solution
in the file layout Cast3M uses. It tests the kit, not Cast3M.

    make -C solid solid
    python3 -m unittest discover -s comparisons/scale3d -v
"""

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cast3m
import kit
from cast3m import tension

ROOT = Path(__file__).resolve().parents[2]
BINARY = Path(os.environ.get("SOLID_BINARY", ROOT / "solid" / "build" / "solid"))

STAND_IN = '''#!{python}
import os, sys
S, E, NU = {sigma!r}, {young!r}, {poisson!r}
lines = open("mesh.inp").read().split("\\n")
nn, ne = map(int, lines[0].split()[:2])
xyz = [[float(v) for v in l.split()[1:]] for l in lines[1:1 + nn]]
cells = [[int(v) - 1 for v in l.split()[3:]] for l in lines[1 + nn:1 + nn + ne]]
data = [l.split() for l in lines[6 + nn + ne:6 + 2 * nn + ne]]
n = round(nn ** (1 / 3)) - 1
load = [float(d[4]) for d in data]
u = [[S / E * x, -NU * S / E * y, -NU * S / E * z] for x, y, z in xyz]
rea = [[-load[i + n] if d[1] == "1" else 0.0, 0.0, 0.0] for i, d in enumerate(data)]
sg = [[S, 0, 0, 0, 0, 0] for _ in cells]

def array(out, name, names, rows):
    label = f' Name="{{name}}"' if name else ""
    components = "".join(f' ComponentName{{i}}="{{c}}"' for i, c in enumerate(names) if c)
    out.write(f'<DataArray type="Float64"{{label}} NumberOfComponents="{{len(names)}}"{{components}} format="ascii">\\n')
    for row in rows:
        out.write(" ".join(f"{{v:.15E}}" for v in row) + "\\n")
    out.write("</DataArray>\\n")

FAULT = os.environ.get("STAND_IN_FAULT", "")
if FAULT == "displacement":
    u[nn // 2][0] *= 1.01
if FAULT == "connectivity":
    cells[0] = [cells[0][1], cells[0][0], *cells[0][2:]]
if FAULT == "load":
    load = [2 * v for v in load]
if FAULT == "nan":
    u[0][1] = float("nan")
with open("res.vtu", "w") as out:
    out.write("<VTKFile>\\n<Points>\\n")
    array(out, None, [None] * 3, xyz)
    out.write('</Points>\\n<DataArray type="Int32" Name="connectivity" format="ascii">\\n')
    for c in cells:
        out.write(" ".join(map(str, c)) + "\\n")
    out.write("</DataArray>\\n")
    array(out, "SOL", ["UX", "UY", "UZ"], u)
    array(out, "REA", ["FX", "FY", "FZ"], rea)
    array(out, "F", ["FX"], [[v] for v in load])
    array(out, "SG", ["SMXX", "SMYY", "SMZZ", "SMXY", "SMXZ", "SMYZ"], sg)
    array(out, "VM", ["SCAL"], [[S]] * ne)
    if FAULT != "truncated":
        out.write("</VTKFile>\\n")

print(" *** PPP CAST3M ***  1 CPU *** VERSION ANNUELLE 2026.0")
print(" *** GEMAT MT  2.1 *** ESOPE=   772 (Mo)")
print(f"@NBNO:{{nn}}")
print(f"@NBEL:{{ne - 1 if FAULT == 'mesh' else ne}}")
for t, name in enumerate({phases!r}):
    print(f"@PHASE:{{name}}:{{10 * t + 10}}")
if FAULT == "erreur":
    print(" *****  ERREUR 48 ***** dans l'operateur RESO\\n Matrice singuliere")
if FAULT != "end":
    print("@END")
    print(" **********     Arret du programme Cast3M. Niveau d'erreur: 0     **********")
if FAULT == "hang":
    sys.stdout.flush()
    import time
    time.sleep(60)
sys.exit(3 if FAULT == "status" else 0)
'''


def stand_in(folder):
    path = Path(folder) / "stand in castem"
    path.write_text(STAND_IN.format(python=sys.executable, sigma=tension.SIGMA, young=tension.YOUNG,
                                    poisson=tension.POISSON, phases=cast3m.PHASES))
    path.chmod(0o755)
    return path


@unittest.skipUnless(BINARY.is_file(), "build it first: make -C solid solid")
class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory(prefix="kit avec espaces ")
        cls.addClassCleanup(folder.cleanup)
        cls.path = Path(folder.name)
        cls.comparison = kit.Comparison(4, BINARY, stand_in(cls.path), ["iterative"], cls.path / "n4", 60)
        cls.catory = cls.comparison.one(("catory", 1))

    def fault(self, name, reason, kind=Exception, timeout=60):
        os.environ["STAND_IN_FAULT"] = name
        self.addCleanup(os.environ.pop, "STAND_IN_FAULT")
        self.comparison.checked.clear()
        self.addCleanup(setattr, self.comparison, "timeout", self.comparison.timeout)
        self.comparison.timeout = timeout
        with self.assertRaisesRegex(kind, reason):
            self.comparison.one(("cast3m", "iterative"))

    def test_accepts_the_exact_solution(self):
        sample = self.comparison.one(("cast3m", "iterative"))
        self.assertLess(sample["gap_to_catory"]["displacement"], 1e-6)
        self.assertLess(sample["checks"]["free_residual"], 1e-8)
        self.assertEqual(sample["version"], "2026.0")
        self.assertEqual(sample["esope_MB_reported"], 772)
        self.assertEqual(sample["phases_s"]["resolution"], 0.01)
        self.assertGreater(sample["peak_rss_bytes"], 1 << 20)

    def test_input_holds_the_model(self):
        lines = (self.path / "n4" / "iterative" / "mesh.inp").read_text().split("\n")
        model = (self.path / "n4" / "model.txt").read_text().split("\n")
        nodes = [l.split()[1:] for l in model if l.startswith("node ")]
        self.assertEqual([l.split() for l in lines[1:1 + len(nodes)]], nodes)
        elements = [l.split()[2:] for l in model if l.startswith("element ")]
        self.assertEqual([l.split()[3:] for l in lines[1 + len(nodes):][:len(elements)]], elements)
        self.assertTrue(all(len(l) <= 72 for s in cast3m.SOLVERS for l in cast3m.program(s).split("\n")))

    def test_rejects_a_wrong_displacement(self):
        self.fault("displacement", "above|differ", tension.Rejected)

    def test_rejects_another_connectivity(self):
        self.fault("connectivity", "not connected as in the model", cast3m.CastError)

    def test_rejects_other_loads(self):
        self.fault("load", "load at node", cast3m.CastError)

    def test_rejects_non_finite(self):
        self.fault("nan", "non-finite", cast3m.CastError)

    def test_rejects_a_truncated_file(self):
        self.fault("truncated", "truncated", cast3m.CastError)

    def test_rejects_another_mesh_size(self):
        self.fault("mesh", "another mesh", cast3m.CastError)

    def test_reports_the_cast3m_error(self):
        self.fault("erreur", "Matrice singuliere", cast3m.CastError)

    def test_rejects_a_missing_end(self):
        self.fault("end", "no normal end", cast3m.CastError)

    def test_rejects_a_failed_status(self):
        self.fault("status", "exit status 3", cast3m.CastError)

    def test_stops_a_hung_run(self):
        self.fault("hang", "timeout", kit.Failed, timeout=2)

    def test_catory_phases_and_threads(self):
        self.assertEqual(self.catory["tasks_used"], 1)
        self.assertEqual(set(self.catory["phases_s"]),
                         {"parse", "assembly", "supports", "solve", "post_and_write"})


class Reports(unittest.TestCase):
    def test_external_paths_with_spaces_are_removed(self):
        for path in ("/Volumes/Projet Client/confidentiel/case.dgibi",
                     "/media/secret", "relative/private file"):
            clean = kit.clean_report({"problems": ["error " + path], "results": {"reason": path}})
            self.assertEqual(clean["problems"], ["<local details removed>"])
            self.assertEqual(clean["results"]["reason"], "<local details removed>")

    def test_failed_second_round_discards_times(self):
        class Trial:
            configs = [("cast3m", "iterative")]
            info = {}
            calls = 0

            def one(self, config):
                self.calls += 1
                if self.calls > 1:
                    raise kit.Failed("bad residual")
                return dict(wall_s=1, cpu_s=1, peak_rss_bytes=1, phases_s={})

        report, snapshots = {}, []
        kit.measurements(Trial(), 3, report, lambda: snapshots.append(json.dumps(report)))
        self.assertEqual(len(snapshots), 2)
        self.assertNotIn("summary", snapshots[0])
        entry = report["measurement"]["results"]["cast3m-iterative"]
        self.assertEqual(entry, dict(status="failed", runs=[], reason="bad residual"))


class Command(unittest.TestCase):
    """The single command, from an unpacked copy whose path has spaces and no Git."""

    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.path = Path(folder.name)
        cls.copy = cls.path / "Mes archives" / "catory main"
        # What a source archive holds: no Git, no build output.
        shutil.copytree(ROOT, cls.copy, ignore=shutil.ignore_patterns(".git", ".blood", "build", "__pycache__"))
        cls.castem = stand_in(cls.copy.parent)
        cls.arch = {"aarch64": "arm64", "amd64": "x86_64"}.get(platform.machine(), platform.machine())

    def run_kit(self, *arguments, **env):
        return subprocess.run([sys.executable, "-I", "comparisons/scale3d/kit.py", "--cast3m", str(self.castem),
                               *arguments], cwd=self.copy, capture_output=True, text=True, timeout=900,
                              env={**os.environ, **env})

    def report(self, name):
        return json.loads((self.copy / name / "rapport.json").read_text())

    @unittest.skipUnless(BINARY.is_file(), "Blood build needed")
    def test_measures_and_cleans_the_report(self):
        done = self.run_kit("--confirm-native", self.arch, "--cells", "4", "--repeats", "2", "--out", "out 1")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        report = self.report("out 1")
        results = report["measurement"]["results"]
        self.assertEqual(set(results), {"catory-1-thread", "catory-8-thread", "cast3m-iterative"})
        self.assertTrue(all(len(r["runs"]) == 2 for r in results.values()))
        text = (self.copy / "out 1" / "rapport.json").read_text() + (self.copy / "out 1" / "rapport.md").read_text()
        for private in (str(self.path), str(Path.home()), platform.node()):
            self.assertNotIn(private, text)
        self.assertEqual(sorted(p.name for p in (self.copy / "out 1").iterdir()), ["rapport.json", "rapport.md"])

    @unittest.skipUnless(BINARY.is_file(), "Blood build needed")
    def test_relative_blood_and_work_directory(self):
        compiler = self.copy / "local tools" / "blood"
        compiler.parent.mkdir()
        compiler.symlink_to(Path(kit.portable.find_tools(platform.system(), os.environ)[0]["blood"]).absolute())
        done = self.run_kit("--validate", "--work", "local tools", "--out", "relative results",
                            BLOOD="local tools/blood")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertTrue(self.report("relative results")["versions"]["blood"])

    @unittest.skipUnless(BINARY.is_file(), "Blood build needed")
    def test_validation_keeps_no_time(self):
        done = self.run_kit("--validate", "--work", ".", "--out", "out2")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        text = (self.copy / "out2" / "rapport.json").read_text()
        for word in ("wall_s", "cpu_s", "phases_s", '"measurement"'):
            self.assertNotIn(word, text)

    @unittest.skipUnless(BINARY.is_file(), "Blood build needed")
    def test_a_failing_cast3m_stops_before_measuring(self):
        done = self.run_kit("--confirm-native", self.arch, "--cells", "4", "--out", "out3",
                            STAND_IN_FAULT="erreur")
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        report = self.report("out3")
        self.assertNotIn("measurement", report)
        self.assertEqual(report["status"], "échec")

    def test_refuses_before_building(self):
        other = "x86_64" if self.arch == "arm64" else "arm64"
        done = self.run_kit("--confirm-native", other, "--out", "out4")
        self.assertEqual(done.returncode, 3, done.stderr)
        self.assertIn("this machine is", done.stderr)
        self.assertFalse((self.copy / "out4").exists())

    def test_lists_every_missing_dependency(self):
        done = self.run_kit("--validate", "--out", "comparisons", BLOOD="/nonexistent/blood")
        self.assertEqual(done.returncode, 3, done.stderr)
        self.assertIn("blood compiler not found", done.stderr)
        self.assertIn("is not empty", done.stderr)

    def test_needs_a_mode(self):
        self.assertEqual(self.run_kit().returncode, 2)


if __name__ == "__main__":
    unittest.main()
