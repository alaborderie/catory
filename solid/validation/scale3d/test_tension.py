"""The traction case on a small mesh: the checker accepts the real solution and
rejects each way of faking it.

    make -C solid solid
    python3 -m unittest discover -s solid/validation/scale3d -v
"""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import bench
import tension

BINARY = Path(os.environ.get("SOLID_BINARY", Path(__file__).resolve().parents[2] / "build" / "solid"))
CELLS = 6


def solve(model, **env):
    return subprocess.run([str(BINARY), str(model)], capture_output=True, text=True, timeout=600,
                          env={**os.environ, **env})


class Traction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.path = Path(cls.folder.name)
        tension.generate(CELLS, cls.path / "model.txt")
        cls.model = (cls.path / "model.txt").read_text()
        done = solve(cls.path / "model.txt")
        assert done.returncode == 0, done.stderr
        cls.output = done.stdout

    def check(self, model=None, output=None):
        model_path, output_path = self.path / "m.txt", self.path / "o.txt"
        model_path.write_text(self.model if model is None else model)
        output_path.write_text(self.output if output is None else output)
        return tension.verify(model_path, output_path)

    def rejected(self, reason, **files):
        with self.assertRaisesRegex(tension.Rejected, reason):
            self.check(**files)

    def shifted(self, keyword, ident, column, delta):
        """The output with one printed value moved by `delta`."""
        lines = self.output.splitlines(keepends=True)
        at = next(i for i, line in enumerate(lines) if line.split()[:2] == [keyword, str(ident)])
        fields = lines[at].split()
        fields[column] = repr(float(fields[column]) + delta)
        lines[at] = " ".join(fields) + "\n"
        return "".join(lines)

    def test_accepts_the_solution(self):
        figures = self.check()
        m = CELLS + 1
        self.assertEqual(figures["free_dofs"], 3 * m ** 3 - 3 * m ** 2)
        self.assertEqual(figures["elements"], 6 * CELLS ** 3)
        self.assertAlmostEqual(figures["applied_force_x_N"], 1e8, delta=1e-3)
        self.assertAlmostEqual(figures["support_reaction_x_N"], -1e8, delta=1.0)

    def test_threads_give_the_same_output(self):
        split = solve(self.path / "model.txt", CATORY_THREADS="4", CATORY_PARALLEL_MIN="0")
        self.assertEqual(split.returncode, 0, split.stderr)
        self.assertEqual(split.stdout, self.output)

    def test_rejects_a_wrong_displacement(self):
        # Node 172 is interior: only the residual and the stresses can tell.
        self.rejected("free_residual", output=self.shifted("node", 172, 5, 1e-9))

    def test_rejects_a_wrong_reaction(self):
        self.rejected("reaction", output=self.shifted("node", 1, 8, 1e3))

    def test_rejects_a_wrong_stress(self):
        self.rejected("stress", output=self.shifted("element", 7, 2, 1e4))

    def test_rejects_a_moved_support(self):
        self.rejected("fixed degree of freedom moved", output=self.shifted("node", 1, 5, 1e-12))

    def test_rejects_a_truncated_output(self):
        self.rejected("missing", output="".join(self.output.splitlines(keepends=True)[:-1]))

    def test_rejects_extra_output(self):
        self.rejected("extra lines", output=self.output + "element 1 0 0 0 0 0 0 0\n")

    def test_rejects_an_imposed_displacement(self):
        self.rejected("non-zero displacement", model=self.model.replace("fix 1 x 0\n", "fix 1 x 1e-6\n"))

    def test_rejects_an_extra_support(self):
        self.rejected("symmetry planes", model=self.model + "fix 172 x 0\n")

    def test_rejects_a_zero_load(self):
        kept = [line for line in self.model.splitlines(keepends=True) if not line.startswith("force")]
        model = self.path / "idle.txt"
        model.write_text("".join(kept))
        done = solve(model)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.rejected("load is zero", model="".join(kept), output=done.stdout)

    def test_rejects_a_load_that_is_not_the_traction(self):
        lines = self.model.splitlines()
        fields = lines[-1].split()
        lines[-1] = " ".join(fields[:3] + [repr(2 * float(fields[3]))])
        model = self.path / "uneven.txt"
        model.write_text("\n".join(lines) + "\n")
        done = solve(model)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.rejected("displacement_max|stress_exact", model=model.read_text(), output=done.stdout)

    def replaced(self, start, column, text, source=None):
        """The file with one field of the first line starting with `start` replaced."""
        lines = (self.output if source is None else source).splitlines(keepends=True)
        at = next(i for i, line in enumerate(lines) if line.startswith(start))
        fields = lines[at].split()
        fields[column] = text
        lines[at] = " ".join(fields) + "\n"
        return "".join(lines)

    def test_rejects_a_von_mises_that_is_not_a_number_or_wrong(self):
        for text in ("nan", "inf", "0", "2e8"):
            with self.subTest(text):
                self.rejected("non-finite|stress", output=self.replaced("element 1 ", 8, text))

    def test_rejects_a_non_finite_value_anywhere_in_the_output(self):
        for start, column in (("# solver", 7), ("# equilibrium", 3), ("node 1 ", 2), ("node 1 ", 10),
                              ("element 1 ", 2)):
            with self.subTest(start=start, column=column):
                self.rejected("non-finite", output=self.replaced(start, column, "nan"))

    def test_rejects_a_solver_line_that_admits_failure(self):
        for column, text, reason in ((7, "1", "declared residual"), (7, "-1", "declared residual"),
                                     (5, "0", "no iteration"),
                                     (7, "0", "differs from the recomputed"), (2, "magic", "bad solver line")):
            with self.subTest(column=column, text=text):
                self.rejected(reason, output=self.replaced("# solver", column, text))

    def test_rejects_wrong_declared_counts_and_resultants(self):
        for start, column, text in (("# catory", 4, "1"), ("# catory", 6, "1"), ("# catory", 8, "1"),
                                    ("# dofs", 5, "1"), ("# equilibrium", 3, "1e6"),
                                    ("# equilibrium", 13, "1e6")):
            with self.subTest(start=start, column=column):
                self.rejected("counts|declared", output=self.replaced(start, column, text))

    def test_rejects_missing_repeated_or_stray_header_lines(self):
        lines = self.output.splitlines(keepends=True)
        for name, changed in (("no solver", lines[:2] + lines[3:]), ("two solvers", lines[:3] + lines[2:]),
                              ("stray comment", lines[:6] + ["# failed\n"] + lines[6:])):
            with self.subTest(name):
                self.rejected("bad", output="".join(changed))

    def test_rejects_wrong_element_ids_in_the_model(self):
        for text in ("2", "0", "x"):
            with self.subTest(text):
                self.rejected("element ids", model=self.replaced("element 1 ", 1, text, self.model))
        self.rejected("element ids", model=self.replaced("element 2 ", 1, "1", self.model))

    def test_rejects_a_model_the_solver_would_not_read(self):
        material = self.model.splitlines(keepends=True)[0]
        last = self.model.splitlines()[-1].split()
        cases = {
            "non-finite": self.model + f"force {last[1]} x nan\n",
            "does not exist": self.model + "force 0 x 0\n",
            "bad axis": self.model + "force 1 xy 0\n",
            "bad force line": self.model + "force 1 x 0 0\n",
            "material is given twice": material + self.model,
            "material of the case|not the one": self.replaced("material", 1, "1e9", self.model),
        }
        for reason, model in cases.items():
            with self.subTest(reason):
                self.rejected(reason, model=model)

    def test_solver_refuses_a_missing_support(self):
        kept = [line for line in self.model.splitlines(keepends=True)
                if not (line.startswith("fix") and line.split()[2] == "z")]
        model = self.path / "loose.txt"
        model.write_text("".join(kept))
        done = solve(model)
        self.assertEqual((done.returncode, done.stdout), (2, ""))
        self.assertIn("mechanism", done.stderr)


class Sources(unittest.TestCase):
    def test_without_git_the_state_is_unknown(self):
        with tempfile.TemporaryDirectory() as folder:
            state = bench.source_state(Path(folder))
        self.assertEqual((state["commit"], state["solver_sources_modified"]), (None, None))
        with self.assertRaisesRegex(ValueError, "cannot show"):
            bench.source_state(Path(folder), "HEAD")

    def test_a_checkout_reports_clean_then_modified(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            git = ["git", "-C", folder, "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
            (root / "fem").mkdir()
            (root / "fem/a.blood").write_text("a\n")
            for command in (["init", "-q"], ["add", "."], ["commit", "-qm", "a"]):
                subprocess.run(git + command, check=True)
            clean = bench.source_state(root, "HEAD")
            (root / "fem/a.blood").write_text("b\n")
            dirty = bench.source_state(root)
            with self.assertRaisesRegex(ValueError, "cannot show"):
                bench.source_state(root, "HEAD")
        self.assertIs(clean["solver_sources_modified"], False)
        self.assertEqual(clean["engine_matches_commit"], clean["commit"])
        self.assertIs(dirty["solver_sources_modified"], True)
        self.assertNotEqual(clean["engine_sources_sha256"], dirty["engine_sources_sha256"])


if __name__ == "__main__":
    unittest.main()
