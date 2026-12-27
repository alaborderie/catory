"""Tests of the portability bench. Run from the repository root:
python3 -m unittest discover -s portability -v
"""

import contextlib
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run  # noqa: E402


def exact_output(model, dim, node_values, element):
    """The output a perfect solver would print for a tension or conduction model."""
    lines, points = ["# solver test"], []
    for line in model.splitlines():
        fields = line.split()
        if fields[0] == "node":
            points.append([float(v) for v in fields[2:]])
    for i, point in enumerate(points, 1):
        lines.append(" ".join(map(repr, ["node", i, *point, *node_values(point)]))
                     .replace("'", ""))
    count = sum(line.startswith("element ") for line in model.splitlines())
    lines += [f"element {i} " + " ".join(map(repr, element)) for i in range(1, count + 1)]
    return "\n".join(lines) + "\n"


def tension_output(dim):
    model, check, _ = run.tension_case(dim, (2,) * dim)
    grid = (run.mesh.rectangle if dim == 2 else run.mesh.box)(
        *(2.0, 1.0, 1.0)[:dim], *(2,) * dim)
    area = 0.01 if dim == 2 else 1.0
    shares = run._nodal_shares(grid, "xmin", 100e6 * area)
    strains = [100e6 / 210e9] + [-0.3 * 100e6 / 210e9] * (dim - 1)

    def values(point):
        node = grid.points.index(tuple(point))
        u = [strains[a] * point[a] for a in range(dim)]
        reaction = [0.0] * dim
        reaction[0] = -shares.get(node, 0.0)
        return u + reaction

    stress = [100e6, 0, 0, 100e6] if dim == 2 else [100e6, 0, 0, 0, 0, 0, 100e6]
    return exact_output(model, dim, values, stress), check


class Verification(unittest.TestCase):
    def test_exact_tension_is_accepted(self):
        for dim in (2, 3):
            output, check = tension_output(dim)
            self.assertLess(check(output)["max_displacement_error"], 1e-12)

    def test_invalid_support_reactions(self):
        for dim in (2, 3):
            output, check = tension_output(dim)
            for axis in range(1, dim):
                lines = output.splitlines()
                fields = lines[1].split()
                fields[2 + 2 * dim + axis] = "1e99"
                lines[1] = " ".join(fields)
                with self.subTest(dim=dim, axis=axis), self.assertRaises(run.CheckFailed):
                    check("\n".join(lines))
            lines = output.splitlines()
            for index in (1, 2):
                fields = lines[index].split()
                fields[2 + 2 * dim] = str(float(fields[2 + 2 * dim]) + (-1)**index * 1e5)
                lines[index] = " ".join(fields)
            with self.assertRaises(run.CheckFailed):
                check("\n".join(lines))

    def test_wrong_outputs_are_refused(self):
        output, check = tension_output(2)
        lines = output.splitlines()
        node, element = lines[3].split(), lines[-1].split()

        def replaced(index, fields, column, value):
            copy = list(lines)
            copy[index] = " ".join([*fields[:column], value, *fields[column + 1:]])
            return "\n".join(copy)

        for name, wrong in {
            "empty": "",
            "comments only": "# solver cg\n",
            "truncated": "\n".join(lines[:-1]),
            "extra record": output + lines[-1],
            "moved node": replaced(3, node, 4, "1.0"),
            "nan": replaced(3, node, 4, "nan"),
            "wrong coordinate": replaced(3, node, 2, "0.5"),
            "wrong reaction": replaced(3, node, 6, "1e6"),
            "wrong stress": replaced(len(lines) - 1, element, 2, "0"),
            "unknown record": output + "warning: something\n",
        }.items():
            with self.subTest(name), self.assertRaises(run.CheckFailed):
                check(wrong)

    def test_conduction_refuses_a_uniform_temperature(self):
        model, check, _ = run.conduction_case((2, 2, 2))
        output = exact_output(model, 3, lambda point: [20.0, 0.0], [-1000.0, 0.0, 0.0])
        with self.assertRaisesRegex(run.CheckFailed, "temperature error"):
            check(output)

    def test_bar_refuses_zero_displacement(self):
        _, check, _ = run.bar_case(2)
        with self.assertRaises(run.CheckFailed):
            check("0 0 0 -1000\n1 1 0 0\n2 2 0 0\n")


class Environment(unittest.TestCase):
    def test_rss_units(self):
        self.assertEqual(run.bar_bench.rss_bytes(2048, "Linux"), 2048 * 1024)
        self.assertEqual(run.bar_bench.rss_bytes(2048, "Darwin"), 2048)

    def test_binary_headers(self):
        elf = b"\x7fELF\x02\x01" + bytes(12) + struct.pack("<H", 62) + bytes(40)
        macho = b"\xcf\xfa\xed\xfe" + struct.pack("<I", 0x0100000C) + bytes(24)
        fat = b"\xca\xfe\xba\xbe" + struct.pack(">I", 2) + b"".join(
            struct.pack(">IIIII", cpu, 0, 0, 0, 0) for cpu in (0x01000007, 0x0100000C))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "binary"
            for data, expected in ((elf, ["x86_64"]), (macho, ["arm64"]),
                                   (fat, ["x86_64", "arm64"]), (b"#!/bin/sh\n", ["unknown"])):
                path.write_bytes(data)
                self.assertEqual(run.binary_architectures(path), expected)

    def test_rosetta_is_reported_as_translated(self):
        answers = {"sysctl.proc_translated": "1", "hw.optional.arm64": "1"}
        host = run.host_architecture("Darwin", "x86_64", lambda *c: answers.get(c[-1]))
        self.assertEqual((host["hardware"], host["python_translated"]), ("arm64", True))
        self.assertEqual(run.execution_mode(["x86_64"], host), "translated")
        self.assertEqual(run.execution_mode(["arm64"], host), "native")

    def test_universal_binary_slice_is_unknown(self):
        host = {"hardware": "arm64", "python_translated": True}
        self.assertEqual(run.execution_mode(["x86_64", "arm64"], host), "unknown")

    def test_no_arbitrary_environment_values(self):
        self.assertEqual(run.solver_environment({"CATORY_TOKEN": "dummy",
                          "BLOOD_SECRET": "dummy", "BLOOD_THREADS": "private"}),
                         {"BLOOD_THREADS": "<set>"})

    def test_intel_mac_is_native(self):
        host = run.host_architecture("Darwin", "x86_64", lambda *c: None)
        self.assertEqual(run.execution_mode(["x86_64"], host), "native")

    def test_every_missing_dependency_is_listed(self):
        _, problems = run.find_tools("Linux", {}, which=lambda name: None)
        for word in ("blood", "make", "clang"):
            self.assertTrue(any(word in p for p in problems), word)

    def test_mac_without_command_line_tools_never_calls_clang(self):
        asked = []
        _, problems = run.find_tools("Darwin", {}, which=asked.append, run=lambda *c: None)
        self.assertIn("xcode-select --install", problems[0])
        self.assertNotIn("clang", asked)

    def test_other_systems_are_refused(self):
        self.assertIn("unsupported", run.find_tools("Windows", {})[1][0])

    def test_report_hides_paths_and_values(self):
        text = run.scrub(f"{run.ROOT}/x /home/someone/y /Users/someone/z")
        self.assertNotIn("someone", text)
        self.assertNotIn(str(run.ROOT), text)
        self.assertEqual(run.solver_environment(
            {"CATORY_THREADS": "8", "BLOOD_CC": "/opt/clang", "HOME": "/h"}),
            {"BLOOD_CC": "<set>", "CATORY_THREADS": "8"})


class Command(unittest.TestCase):
    def test_missing_compiler_exits_3_without_a_report(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "report.json"
            with mock.patch.dict(os.environ, {"BLOOD": "/nonexistent/blood"}), \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(run.main(["--out", str(out)]), 3)
            self.assertFalse(out.exists())

    def test_existing_report_is_not_reused(self):
        with tempfile.NamedTemporaryFile() as old, contextlib.redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit) as stop:
            run.arguments(["--out", old.name])
        self.assertEqual(stop.exception.code, 2)

    def test_status_zero_without_results_is_a_failure(self):
        """A solver that exits 0 and prints nothing gets no timing and exit 1."""
        with tempfile.TemporaryDirectory() as folder:
            fake = Path(folder) / "solver"
            fake.write_text("#!/bin/sh\nexit 0\n")
            fake.chmod(0o755)
            with self.assertRaises(run.CheckFailed):
                run.run_case("plane", fake, run.tension_case(2, (2, 2)), 1, 30,
                             Path(folder), 0)
            out = Path(folder) / "report.json"
            with mock.patch.object(run, "build"), \
                    mock.patch.dict(run.PROGRAMS["plane"], {"binary": str(fake)}), \
                    contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                tools, problems = run.find_tools(run.platform.system(), os.environ)
                if problems:
                    self.skipTest("; ".join(problems))
                self.assertEqual(run.main(["--only", "plane", "--out", str(out)]), 1)
            report = json.loads(out.read_text())
            self.assertEqual(report["status"], "failed")
            self.assertNotIn("wall_s", report["cases"]["plane"])


class MakefileSpaces(unittest.TestCase):
    @unittest.skipUnless(shutil.which("make"), "make not found")
    def test_compiler_and_home_paths_with_spaces(self):
        """The compiler path is quoted in every recipe, with BLOOD or HOME defaults."""
        with tempfile.TemporaryDirectory(prefix="catory make ") as folder:
            root = Path(folder) / "repo with spaces"
            for name in ("", "plane", "solid", "thermal", "fem"):
                directory = root / name
                directory.mkdir(parents=True)
                shutil.copy2(run.ROOT / name / "Makefile", directory / "Makefile")
                if name != "fem":
                    (directory / "src").mkdir()
            script = ("#!/bin/sh\nset -eu\n"
                      'printf "%s|%s\\n" "$0" "$*" >> "$FAKE_BLOOD_LOG"\n'
                      'if [ "$1" = build ]; then\n'
                      "  while [ $# -gt 0 ]; do\n"
                      '    if [ "$1" = -o ]; then\n'
                      '      mkdir -p "$(dirname "$2")"\n'
                      '      : > "$2"\n'
                      "      exit 0\n"
                      "    fi\n"
                      "    shift\n"
                      "  done\n"
                      "fi\n")
            compiler = Path(folder) / "compiler with spaces" / "blood"
            compiler.parent.mkdir()
            compiler.write_text(script)
            compiler.chmod(0o755)
            home = Path(folder) / "home with spaces"
            default = home / ".local" / "bin" / "blood"
            default.parent.mkdir(parents=True)
            default.write_text(script)
            default.chmod(0o755)
            targets = {"": ["bar", "check"], "plane": ["plane", "check"],
                       "solid": ["solid", "check"], "thermal": ["thermal", "check"],
                       "fem": ["check", "unit", "binaries"]}
            for mode in ("environment", "argument", "home"):
                log = Path(folder) / f"log-{mode}.txt"
                env = {**os.environ, "FAKE_BLOOD_LOG": str(log)}
                env.pop("BLOOD", None)
                if mode == "environment":
                    env["BLOOD"] = str(compiler)
                elif mode == "home":
                    env["HOME"] = str(home)
                for name, wanted in targets.items():
                    command = ["make", "-C", str(root / name), *wanted]
                    if mode == "argument":
                        command.append(f"BLOOD={compiler}")
                    with self.subTest(mode=mode, makefile=name or "root"):
                        done = subprocess.run(command, capture_output=True, text=True,
                                              env=env, timeout=60)
                        self.assertEqual(done.returncode, 0,
                                         (done.stdout + done.stderr)[-1000:])
                expected = str(default) if mode == "home" else str(compiler)
                self.assertIn(f"{expected}|build bar.main", log.read_text())
                for binary in ("build/bar", "plane/build/plane",
                               "solid/build/solid", "thermal/build/thermal"):
                    self.assertTrue((root / binary).is_file(), binary)


@unittest.skipIf(run.find_tools(run.platform.system(), os.environ)[1],
                 "compiler or build tools missing")
class EndToEnd(unittest.TestCase):
    def test_real_binaries(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "report.json"
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(run.main(["--repeat", "1", "--out", str(out)]), 0)
            report = json.loads(out.read_text())
            self.assertTrue(report["protocol"]["complete"])
            self.assertEqual({c["status"] for c in report["cases"].values()}, {"verified"})


if __name__ == "__main__":
    unittest.main()
