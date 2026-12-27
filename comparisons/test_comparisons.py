"""Faulty inputs and faulty results must be caught. Builds the binaries with Blood.

    cd comparisons && /usr/bin/python3 -B -m unittest -v
"""

import copy
import csv
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import oracle
import run
from cases import CASES


class Provenance(unittest.TestCase):
    def test_build_caches_do_not_change_source_digest(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(run, "ROOT", Path(tmp)):
            (run.ROOT / "workspace.blood").touch()
            digest = run.sources_sha256()
            for extra in ("fem/tests/__pycache__/test.pyc", "fem/.blood/info", "fem/x.pyc"):
                path = run.ROOT / extra
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            self.assertEqual(run.sources_sha256(), digest)
            (run.ROOT / "fem/solve.blood").touch()
            self.assertNotEqual(run.sources_sha256(), digest)


def setUpModule():
    run.build()


def coarse(name):
    case = CASES[name]
    return case, case.build(case.levels[0])


def exit_code(model, text=None):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp, "model.txt")
        path.write_text(text or model.to_text())
        done = subprocess.run([str(run.BUILD / model.solver), str(path)], capture_output=True, text=True)
    return done.returncode, done.stdout


class FaultyModel(unittest.TestCase):
    def rejected_by_both(self, model):
        with self.assertRaises(oracle.OracleRejected):
            oracle.solve(model)
        self.assertEqual(exit_code(model), (2, ""))

    def test_degenerate_element(self):
        for name in CASES:
            with self.subTest(name):
                _, model = coarse(name)
                e = model.elements[0]
                model.elements[0] = (e[0], e[0]) + e[2:]
                self.rejected_by_both(model)

    def test_missing_supports(self):
        for name in CASES:
            with self.subTest(name):
                _, model = coarse(name)
                model.fixes = {}
                self.rejected_by_both(model)

    def test_material_out_of_range(self):
        for name in CASES:
            with self.subTest(name):
                _, model = coarse(name)
                model.params["k" if model.solver == "thermal" else "nu"] = -1.0 if model.solver == "thermal" else 0.5
                self.rejected_by_both(model)


class FaultyResults(unittest.TestCase):
    """The oracle must disagree when it is given another problem than the binary."""

    def test_perturbed_problem_is_detected(self):
        def material(m):
            key = "k" if m.solver == "thermal" else "E"
            m.params[key] *= 1.001

        def excitation(m):
            if m.loads:
                key = max(m.loads, key=lambda k: abs(m.loads[k]))
                m.loads[key] *= 1.01
            elif m.sources:
                m.sources[0] *= 1.01
            else:
                key = next(iter(m.fixes))
                m.fixes[key] += 1.0

        for name in CASES:
            _, model = coarse(name)
            (u, reaction, secondary, _), _, _ = run.run_binary(model, 1)
            ours = (u, reaction, secondary)
            good = run.compare_fields(model, ours, oracle.solve(model))
            self.assertLessEqual(max(good.values()), run.FIELD_TOL)
            for change in (material, excitation):
                with self.subTest(case=name, change=change.__name__):
                    wrong = copy.deepcopy(model)
                    change(wrong)
                    gaps = run.compare_fields(model, ours, oracle.solve(wrong))
                    self.assertGreater(max(gaps.values()), run.FIELD_TOL)
            with self.subTest(case=name, change="one nodal value"):
                bad = u.copy()
                bad[-1] += 1e-4 * np.abs(u).max()
                self.assertGreater(run.relative(bad, oracle.solve(model)[0]), run.FIELD_TOL)
                self.assertGreater(oracle.free_residual(model, bad), run.RESIDUAL_TOL)

    def test_judge_rejects_each_criterion(self):
        data = json.loads((run.HERE / "results.json").read_text())
        good = data["cases"]["lame_plane"]
        self.assertEqual(run.judge(good), [])
        for edit in (
            lambda r: r["levels"][0]["against_oracle"].update(primary=1e-3),
            lambda r: r["levels"][0].update(residual_independent=float("nan")),
            lambda r: r["levels"][-1]["against_analytic"].update(primary_nodal_rms=1.0),
            lambda r: r["observed_order"].update(secondary=0.1),
        ):
            result = copy.deepcopy(good)
            edit(result)
            self.assertTrue(run.judge(result))

    def test_output_reader_rejects_incomplete_and_non_finite(self):
        _, model = coarse("annulus_thermal2d")
        code, text = exit_code(model)
        self.assertEqual(code, 0)
        run.parse(model, text)
        lines = text.splitlines()
        with self.assertRaises(ValueError):
            run.parse(model, "\n".join(lines[:-1]))
        fields = lines[-1].split()
        fields[2] = "nan"
        with self.assertRaises(ValueError):
            run.parse(model, "\n".join(lines[:-1] + [" ".join(fields)]))


class OutputReader(unittest.TestCase):
    """Damaged solver output is refused, for stresses, von Mises and ids."""

    def test_damaged_lines(self):
        for name in ("lame_plane", "bending_solid", "annulus_thermal2d"):
            _, model = coarse(name)
            code, text = exit_code(model)
            self.assertEqual(code, 0)
            run.parse(model, text)
            lines = text.splitlines()
            first = {kind: next(i for i, l in enumerate(lines) if l.startswith(kind + " ")) for kind in ("node", "element")}
            for kind, i in first.items():
                fields = lines[i].split()
                damaged = {
                    "duplicate id": lines + [lines[i]],
                    "fractional id": [fields[0], "1.5", *fields[2:]],
                    "zero id": [fields[0], "0", *fields[2:]],
                    "last field nan": [*fields[:-1], "nan"],
                    "last field inf": [*fields[:-1], "inf"],
                    "missing field": fields[:-1],
                    "extra field": [*fields, "0"],
                }
                for label, bad in damaged.items():
                    if label != "duplicate id":
                        bad = lines[:i] + [" ".join(bad)] + lines[i + 1:]
                    with self.subTest(case=name, line=kind, damage=label), self.assertRaises(ValueError):
                        run.parse(model, "\n".join(bad))


class ClosedForms(unittest.TestCase):
    """Each analytic field satisfies its balance law, checked by central differences."""

    def test_divergence(self):
        points = {
            "lame_plane": (0.09, 0.11),
            "bending_solid": (0.3, 0.1, -0.05),
            "annulus_thermal2d": (0.09, 0.11),
            "slab_thermal3d": (0.04, 0.02, 0.01),
        }
        component = {2: ((0, 2), (2, 1)), 3: ((0, 3, 5), (3, 1, 4), (5, 4, 2))}
        source = {"slab_thermal3d": 1e6}
        for name, x in points.items():
            case, model = coarse(name)
            h = 1e-6

            def d(i, axis):
                p, q = list(x), list(x)
                p[axis] += h
                q[axis] -= h
                return (case.secondary(p)[i] - case.secondary(q)[i]) / (2 * h)

            scale = max(map(abs, case.secondary(x))) / 0.1
            with self.subTest(name):
                if model.solver == "thermal":
                    div = sum(d(a, a) for a in range(model.dim))
                    self.assertLess(abs(div - source.get(name, 0.0)), 1e-5 * scale)
                else:
                    for row in component[model.dim]:
                        self.assertLess(abs(sum(d(i, a) for a, i in enumerate(row))), 1e-5 * scale)

    def test_secondary_follows_from_primary(self):
        for name, case in CASES.items():
            _, model = coarse(name)
            x = [sum(model.nodes[n][a] for n in model.elements[0]) / (model.dim + 1) for a in range(model.dim)]
            h = 1e-6
            grad = []
            for a in range(model.dim):
                p, q = list(x), list(x)
                p[a] += h
                q[a] -= h
                grad.append((np.array(case.primary(p)) - np.array(case.primary(q))) / (2 * h))
            grad = np.array(grad).T  # components x axes
            with self.subTest(name):
                if model.solver == "thermal":
                    computed = -model.params["k"] * grad[0]
                else:
                    strain = [grad[i, i] for i in range(model.dim)]
                    pairs = [(0, 1)] if model.dim == 2 else [(0, 1), (1, 2), (2, 0)]
                    strain += [grad[i, j] + grad[j, i] for i, j in pairs]
                    computed = oracle.hooke(model) @ np.array(strain)
                exact = np.array(case.secondary(x))
                self.assertLess(np.abs(computed - exact).max(), 1e-6 * np.abs(exact).max())


class External(unittest.TestCase):
    """The black-box reader, exercised with oracle output standing in for a third solver."""

    def write(self, directory, model, u, secondary):
        for filename, table in (("nodes.csv", u), ("elements.csv", secondary)):
            with open(directory / filename, "w", newline="") as stream:
                out = csv.writer(stream)
                out.writerow(["id"] + [f"c{i + 1}" for i in range(table.shape[1])])
                out.writerows([i + 1] + [repr(float(v)) for v in row] for i, row in enumerate(table))

    def test_reader(self):
        case, model = coarse("lame_plane")
        u, _, secondary = oracle.solve(model)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run.external(tmp)
            d = Path(tmp, case.name, str(case.levels[0]))
            d.mkdir(parents=True)
            self.write(d, model, u, secondary)
            found = run.external(tmp)[f"{case.name}/{case.levels[0]}"]
            self.assertLessEqual(max(found["catory_against_external"].values()), run.FIELD_TOL)
            self.write(d, model, u * 1.01, secondary)
            found = run.external(tmp)[f"{case.name}/{case.levels[0]}"]
            self.assertGreater(found["catory_against_external"]["primary"], run.FIELD_TOL)
            self.write(d, model, u[:-1], secondary)
            with self.assertRaises(ValueError):
                run.external(tmp)


if __name__ == "__main__":
    unittest.main()
