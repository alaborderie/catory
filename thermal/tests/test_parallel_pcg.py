"""Parallel thermal PCG scheduling, reproducibility and physical regressions."""

import importlib.util
import itertools
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


THERMAL = Path(__file__).resolve().parent.parent
BINARY = Path(os.environ.get("THERMAL_BINARY", THERMAL / "build" / "thermal"))
_spec = importlib.util.spec_from_file_location(
    "witness", THERMAL / "validation" / "transient_pcg" / "witness.py")
witness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(witness)


def run_thermal(text, *args, **env):
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("CATORY_", "BLOOD_"))}
    clean["BLOOD_THREADS"] = "4"
    clean.update(env)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.txt"
        path.write_text(text)
        result = subprocess.run([str(BINARY), *args, str(path)], env=clean,
                                capture_output=True, timeout=120)
    # Preserve line endings for byte-exact stdout comparisons.
    result.stdout = result.stdout.decode("utf-8")
    result.stderr = result.stderr.decode("utf-8")
    return result


def cube(n, steps=1):
    return witness.generate_cube_model(n, dt=0.005, steps=steps, modes=witness.MODES["multi"])


def parse(result, meta):
    return witness.parse_transient_output(result.stdout, len(meta["nodes"]),
                                          len(meta["elements"]), meta["steps"], meta["dt"])


class ParallelPCGTests(unittest.TestCase):
    def timed(self, text, tasks, *args, **env):
        result = run_thermal(text, *args, CATORY_TIMING="1", **env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(re.findall(r"^timing tasks=([0-9]+)\s", result.stderr, re.MULTILINE),
                         [str(tasks)], result.stderr)
        return result

    def refused(self, model, name, value, *args):
        result = run_thermal(model, *args, **{name: value})
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertIn(name, result.stderr)

    def test_transient_t4_mt_matches_seq_and_physical_checks(self):
        model, meta = cube(16, steps=4)
        self.assertEqual(len(meta["nodes"]), 4913)
        ref = self.timed(model, 1, CATORY_THREADS="1", CATORY_PARALLEL_MIN="0")
        parsed_ref = parse(ref, meta)
        witness.verify_transient_result(parsed_ref, meta)
        for threads in ("2", "4"):
            with self.subTest(threads=threads):
                mt = self.timed(model, 2, CATORY_THREADS=threads, CATORY_PARALLEL_MIN="0")
                self.assertTrue(mt.stdout == ref.stdout, "transient stdout changed")
                checks = witness.verify_transient_result(
                    parse(mt, meta), meta, reference_parsed=parsed_ref, mt_tol_k=1e-10)
                self.assertLessEqual(checks["max_abs_T_diff_K"], 1e-10)

    def test_steady_t4_mt_matches_seq(self):
        transient, meta = cube(16)
        mesh, separator, _ = transient.partition("\ntemperature ")
        self.assertTrue(separator)
        lines = [mesh]
        for index in meta["fixed"]:
            x, y, z = meta["nodes"][index]
            lines.append(f"temperature {index+1} {300 + 10*x + 20*y - 5*z!r}")
        model = "\n".join(lines) + "\n"
        ref = self.timed(model, 1, CATORY_THREADS="1", CATORY_PARALLEL_MIN="0")
        mt = self.timed(model, 2, CATORY_THREADS="2", CATORY_PARALLEL_MIN="0")
        self.assertTrue(mt.stdout == ref.stdout, "steady stdout changed")

    def test_small_case_threshold_and_blood_threads_cap(self):
        model, _ = cube(16)
        ref = self.timed(model, 1, CATORY_THREADS="4")
        for threshold, tasks in (("4817", 2), ("4818", 1)):
            with self.subTest(threshold=threshold):
                self.timed(model, tasks, CATORY_THREADS="4", CATORY_PARALLEL_MIN=threshold)
        capped = self.timed(model, 1, CATORY_THREADS="4", CATORY_PARALLEL_MIN="0",
                            BLOOD_THREADS="1")
        self.assertTrue(capped.stdout == ref.stdout, "runtime cap changed stdout")

    def test_default_one_thread_and_silent_stderr(self):
        model, _ = cube(4)
        result = run_thermal(model)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        self.timed(model, 1, CATORY_PARALLEL_MIN="0")

    def test_direct_stays_single_threaded_but_validates_env(self):
        model, _ = cube(4)
        self.timed(model, 1, "--direct", CATORY_THREADS="4", CATORY_PARALLEL_MIN="0")
        self.refused(model, "CATORY_THREADS", "0", "--direct")
        self.refused(model, "CATORY_PARALLEL_MIN", "-1", "--direct")

    def test_explicit_env_refusals(self):
        model, _ = cube(4)
        for name, values in (("CATORY_THREADS", ("0", "4097", "-1", "four", "")),
                             ("CATORY_PARALLEL_MIN", ("-1", "abc", ""))):
            for value in values:
                with self.subTest(name=name, value=value):
                    self.refused(model, name, value)
        # Plan validation happens before reading the model file.
        clean = {k: v for k, v in os.environ.items() if not k.startswith(("CATORY_", "BLOOD_"))}
        proc = subprocess.run([str(BINARY), "/nonexistent/thermal_model.txt"],
                              capture_output=True, text=True, timeout=30,
                              env={**clean, "CATORY_THREADS": "0"})
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(proc.stdout, "")
        self.assertIn("CATORY_THREADS", proc.stderr)

    def test_kuhn_n3_rational_witness_cg_and_direct(self):
        model, meta = witness.generate_cube_model(
            3, dt=0.005, steps=8, L=1.0, k=1.0, cv=1.0, t_ref=300.0,
            modes=((1, 1, 1, 100.0),))
        for args in ((), ("--direct",)):
            with self.subTest(args=args):
                result = run_thermal(model, *args, CATORY_THREADS="1")
                self.assertEqual(result.returncode, 0, result.stderr)
                parsed = parse(result, meta)
                self.assertEqual([step["solver"] for step in parsed["steps"]],
                                 ["ldlt" if args else "cg"] * 8)
                witness.verify_transient_result(parsed, meta)
                final = parsed["steps"][7]["temperature"]
                for i, j, k in itertools.product((1, 2), repeat=3):
                    expected = 314.2363687439543 if i == j == k else 312.8650530525189
                    self.assertAlmostEqual(final[i + 4*(j + 4*k)], expected,
                                           delta=1e-9, msg=str((i, j, k)))


if __name__ == "__main__":
    unittest.main()
