"""The Cast3M reader, verifier and published syntheses, on synthetic data.

    cd comparisons && /usr/bin/python3 -B -m unittest -v

Neither Cast3M nor cast3m_data/ is needed: outputs are synthesised from the oracle.
The stored real outputs are checked by `cast3m.py verify`.
"""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import cast3m
import oracle
import run


def setUpModule():
    run.build()


def write_archive(data):
    """A complete archive in the layout of `cast3m.py run`, holding oracle values."""
    for name, levels in cast3m.LEVELS.items():
        for level in levels:
            model = cast3m.build_model(name, level)
            u, reaction, secondary = oracle.solve(model)
            folder = data / name / str(level)
            folder.mkdir(parents=True)
            cast3m.write_csv(folder / "nodes.csv", ["v"] * u.shape[1], range(1, len(u) + 1), u)
            cast3m.write_csv(folder / "elements.csv", ["v"] * secondary.shape[1],
                             range(1, len(secondary) + 1), secondary)
            fixed = sorted(model.fixes)
            cast3m.write_csv(folder / "reactions.csv", ["component", "value"],
                             [n + 1 for n, _ in fixed], [(c, reaction[n, c]) for n, c in fixed])
            digest = hashlib.sha256(cast3m.gibiane(model).encode()).hexdigest()
            (folder / "run.json").write_text(json.dumps(
                {"cast3m_version": "2026.0", "exit_status": 0, "error_level": 0,
                 "gibiane_sha256": digest, "raw_log": "CONFIDENTIAL_TEST",
                 "platform": "CONFIDENTIAL_TEST", "launcher": "CONFIDENTIAL_TEST"}))


def command(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = cast3m.main(list(argv))
        except SystemExit as stop:
            code = stop.code
    return code, out.getvalue(), err.getvalue()


def fake_output(model):
    """What a Cast3M run prints, with oracle values."""
    u, reaction, secondary = oracle.solve(model)
    dim, thermal = model.dim, model.solver == "thermal"
    if thermal:
        secondary = -secondary / model.params["k"]  # Cast3M prints the gradient
    lines = [" $  * 'OPTI' 'ECHO' 0 ;", f"@NBNO:{len(model.nodes)}", f"@NBEL:{len(model.elements)}"]

    def emit(tag, i, v):
        lines.append(f"@{tag}:{i}:{float(v):23.16E}")

    for i, x in enumerate(model.nodes):
        for c in range(dim):
            emit(f"X{c}", i + 1, x[c])
        for c, v in enumerate(u[i]):
            emit(f"U{c}", i + 1, v)
    for n, c in sorted(model.fixes):
        emit(f"R{c}", n + 1, reaction[n, c] / cast3m.thickness_2d_thermal(model))
    for i, element in enumerate(model.elements):
        centroid = np.mean([model.nodes[n] for n in element], axis=0)
        for c in range(dim):
            emit(f"G{c}", i + 1, centroid[c])
        for c, v in enumerate(secondary[i]):
            emit(f"S{c}", i + 1, v)
    lines += ["@END", " **********     Arret du programme Cast3M. Niveau d'erreur: 0     **********"]
    return "\n".join(lines), (u, reaction, secondary)


class Reader(unittest.TestCase):
    def setUp(self):
        self.model = cast3m.build_model("patch_t3", 4)
        self.text, _ = fake_output(self.model)

    def refused(self, text, returncode=0):
        with self.assertRaises(cast3m.CastError):
            cast3m.parse_output(self.model, text, returncode)

    def test_good_output(self):
        for name in ("patch_t3", "annulus_thermal2d", "slab_thermal3d", "bending_solid"):
            with self.subTest(name):
                model = cast3m.build_model(name, cast3m.LEVELS[name][0])
                text, expected = fake_output(model)
                u, reaction, secondary = cast3m.parse_output(model, text, 0)
                self.assertLess(run.relative(u, expected[0]), 1e-14)
                fixed = tuple(np.array(sorted(model.fixes)).T)
                np.testing.assert_allclose(reaction[fixed], expected[1][fixed], rtol=1e-12)
                factor = -model.params["k"] if model.solver == "thermal" else 1.0
                self.assertLess(run.relative(secondary, factor * expected[2]), 1e-14)

    def test_abnormal_end(self):
        self.refused(self.text, 8)
        self.refused(self.text.replace("erreur: 0", "erreur: 2"))
        self.refused(self.text.replace("@END", ""))
        self.refused(self.text.split("Arret")[0])
        self.refused(self.text + "\n *****  ERREUR 37 ***** dans l'operateur ET")

    def test_damaged_values(self):
        lines = self.text.splitlines()
        i = next(k for k, line in enumerate(lines) if line.startswith("@U0:3:"))

        def edit(*new):
            return "\n".join(lines[:i] + list(new) + lines[i + 1:])

        self.refused(edit())
        self.refused(edit(lines[i], lines[i]))
        self.refused(edit("@U0:3: NaN"))
        self.refused(edit("@U0:3: Infinity"))
        self.refused(edit("@U0:3:"))
        self.refused(edit("@U0:999:" + lines[i].split(":")[2]))

    def test_other_mesh(self):
        for tag in ("@X0:3:", "@G1:5:"):
            line = next(line for line in self.text.splitlines() if line.startswith(tag))
            with self.subTest(tag):
                self.refused(self.text.replace(line, tag + " 0.123"))
        self.refused(self.text.replace("@NBEL:32", "@NBEL:31"))


class Input(unittest.TestCase):
    def test_imposed_value_follows_its_own_blocking(self):
        model = cast3m.build_model("patch_t3", 4)
        lines = cast3m.gibiane(model).splitlines()
        depi = [i for i, line in enumerate(lines) if "'DEPI'" in line]
        self.assertEqual(len(depi), sum(v != 0.0 for v in model.fixes.values()))
        for i in depi:
            self.assertIn("'BLOQ'", lines[i - 1])

    def test_merge_keeps_every_item_once(self):
        items = [([], f"E{k}") for k in range(3 * cast3m.BLOCK + 5)]
        out, names = [], {}
        cast3m.merge(out, "MA", items)
        for line in out:
            target, expression = line.rstrip(" ;").split(" = ")
            parts = expression.split(" 'ET' ")
            names[target] = sum((names.get(p, [p]) for p in parts), [])
        self.assertEqual(names["MA"], [name for _, name in items])

    def test_column_limit(self):
        for name, levels in cast3m.LEVELS.items():
            text = cast3m.gibiane(cast3m.build_model(name, levels[0]))
            self.assertLessEqual(max(map(len, text.splitlines())), 72)


class Stored(unittest.TestCase):
    def test_failed_archive(self):
        model = cast3m.build_model("bar_tension", 2)
        digest = hashlib.sha256(cast3m.gibiane(model).encode()).hexdigest()
        with tempfile.TemporaryDirectory() as tmp, patch.object(cast3m, "DATA", Path(tmp)):
            folder = Path(tmp, "bar_tension", "2")
            folder.mkdir(parents=True)
            for field in ("exit_status", "error_level"):
                for bad in (1, False, None, "0"):
                    with self.subTest(field=field, bad=bad):
                        meta = dict(exit_status=0, error_level=0, gibiane_sha256=digest)
                        meta[field] = bad
                        (folder / "run.json").write_text(json.dumps(meta))
                        with self.assertRaisesRegex(ValueError, field):
                            cast3m.compare_one("bar_tension", 2)

    def test_version_required_and_metadata_filtered(self):
        digest = hashlib.sha256(cast3m.gibiane(cast3m.build_model("bar_tension", 2)).encode()).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp, "bar_tension", "2")
            folder.mkdir(parents=True)
            meta = dict(exit_status=0, error_level=0, gibiane_sha256=digest)
            for version in (None, "", 2026, "2026.0 private", "private", "2026.0\n"):
                if version is not None:
                    meta["cast3m_version"] = version
                (folder / "run.json").write_text(json.dumps(meta))
                with self.subTest(version=version), self.assertRaisesRegex(ValueError, "cast3m_version"):
                    cast3m.compare_one("bar_tension", 2, Path(tmp))

    def test_fractional_component(self):
        model = cast3m.build_model("bar_tension", 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "reactions.csv")
            rows = [f"{n+1},{c}.0,0" for n, c in sorted(model.fixes)]
            valid = "id,component,value_N\n" + "\n".join(rows)
            path.write_text(valid)
            cast3m.read_reactions(path, model)
            for bad in ("0.9", "0.00000000000000000000000000000001", "1.00000000000000001"):
                with self.subTest(bad=bad):
                    key = bad[0] + ".0"
                    path.write_text(valid.replace(f",{key},", f",{bad},", 1))
                    with self.assertRaises(ValueError):
                        cast3m.read_reactions(path, model)


class Verify(unittest.TestCase):
    """`verify` and `compare` on a synthetic archive: complete, absent, partial and wrong."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.data = Path(directory.name, "data")
        self.results = Path(directory.name, "results.json")
        patcher = patch.object(cast3m, "RESULTS", self.results)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_absent_and_partial_data_are_failures(self):
        for action in ("verify", "compare"):
            with self.subTest(action, data="absent"):
                code, out, err = command(action, "--data", str(self.data))
                self.assertEqual((code, out), (2, ""))
                self.assertIn("nothing verified", err)
        write_archive(self.data)
        (self.data / "slab_thermal3d" / "8" / "reactions.csv").unlink()
        for action in ("verify", "compare"):
            with self.subTest(action, data="one file missing"):
                code, out, err = command(action, "--data", str(self.data))
                self.assertEqual((code, out), (2, ""))
                self.assertIn("slab_thermal3d/8/reactions.csv", err)
        self.assertFalse(self.results.exists())

    def test_a_partial_verification_cannot_be_asked_for(self):
        self.assertEqual(command("verify", "--only", "patch_t3/4")[0], 2)

    def test_complete_archive_then_one_wrong_value(self):
        write_archive(self.data)
        code, out, _ = command("verify", "--data", str(self.data))
        self.assertEqual((code, out.count("PASS")), (0, 14))
        self.assertFalse(self.results.exists())

        path = self.data / "patch_t3" / "4" / "nodes.csv"
        lines = path.read_text().splitlines()
        lines[-1] = lines[-1].split(",")[0] + ",1.0,1.0"
        path.write_text("\n".join(lines) + "\n")
        code, out, _ = command("compare", "--data", str(self.data))
        self.assertEqual((code, out.count("PASS")), (1, 13))
        self.assertNotIn("CONFIDENTIAL_TEST", self.results.read_text())
        written = json.loads(self.results.read_text())
        self.assertEqual(set(written["cases"]["patch_t3"]["levels"]["4"]["cast3m"]),
                         {"cast3m_version", "exit_status", "error_level", "gibiane_sha256"})
        self.assertTrue(written["cases"]["patch_t3"]["levels"]["4"]["failures"])
        # nothing about the machine or launcher of the Cast3M run is assumed
        self.assertFalse({"cast3m_invocation", "platform"} & set(written))
        self.assertNotIn("platform", written["cases"]["patch_t3"]["levels"]["4"]["cast3m"])

    def test_run_needs_an_explicit_launcher(self):
        with patch.dict("os.environ", clear=True):
            code, _, err = command("run", "--data", str(self.data))
        self.assertEqual(code, 2)
        self.assertIn("CAST3M", err)
        self.assertFalse(self.data.exists())


class PublishedSynthesis(unittest.TestCase):
    """The committed numbers cover every case and satisfy the stated criteria."""

    def setUp(self):
        self.cast = json.loads(cast3m.RESULTS.read_text())
        self.own = json.loads((run.HERE / "results.json").read_text())

    def test_cast3m(self):
        found = {name: sorted(map(int, case["levels"])) for name, case in self.cast["cases"].items()}
        self.assertEqual(found, cast3m.LEVELS)
        for name, case in self.cast["cases"].items():
            for level, row in case["levels"].items():
                with self.subTest(name, level=level):
                    model = cast3m.build_model(name, int(level))
                    self.assertEqual((row["nodes"], row["elements"]), (len(model.nodes), len(model.elements)))
                    self.assertEqual(row["cast3m"]["gibiane_sha256"],
                                     hashlib.sha256(cast3m.gibiane(model).encode()).hexdigest())
                    self.assertEqual(sorted(row["data_sha256"]), sorted(cast3m.OUTPUTS))
                    self.assertEqual(row["failures"], [])
                    self.assertEqual(cast3m.judge(name, row), [])

    def test_closed_forms_and_oracle(self):
        self.assertEqual(sorted(self.own["cases"]), sorted(run.CASES))
        for name, case in self.own["cases"].items():
            with self.subTest(name):
                self.assertEqual([r["level"] for r in case["levels"]], list(run.CASES[name].levels))
                self.assertEqual(case["failures"], [])
                self.assertEqual(run.judge(case), [])
                for label, key in (("primary", "primary_nodal_rms"), ("secondary", "secondary_centroid_rms")):
                    self.assertAlmostEqual(case["observed_order"][label], run.orders(case["levels"], key))

    def test_both_were_measured_on_the_same_sources(self):
        self.assertEqual(self.cast["catory_sources_sha256"], self.own["sources_sha256"])


if __name__ == "__main__":
    unittest.main()
