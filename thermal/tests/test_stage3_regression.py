"""Stage 3 transient post-processing and output regressions."""

import importlib.util
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parent.parent
BINARY = Path(os.environ.get("THERMAL_BINARY", ROOT / "build" / "thermal"))
VALIDATION = ROOT / "validation" / "transient_pcg"


def load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


witness = load_module(VALIDATION / "witness.py")

OUTER = ("parse_ns", "references_ns", "assembly_ns", "solve_ns", "write_ns")
TIMING = ("tasks", *OUTER, "pcg_ns", "post_ns", "total_ns")
POST = ("post_temp_ns", "post_flux_ns", "post_reaction_ns", "post_storage_ns",
        "post_energy_ns")
WRITE = ("write_header_ns", "write_node_fmt_ns", "write_elem_fmt_ns", "write_io_ns")


def parse_timing(stderr, threads, blocks):
    values = {}
    seen = set()
    schemas = {"timing": TIMING, "timing_detail": POST + WRITE}
    for line in stderr.splitlines():
        parts = line.split()
        if not parts or parts[0] not in schemas:
            continue
        label = parts[0]
        if label in seen:
            raise ValueError(f"duplicate {label}")
        seen.add(label)
        fields = {}
        for token in parts[1:]:
            key, _, value = token.partition("=")
            if key in fields or not value.isascii() or not value.isdecimal():
                raise ValueError(f"invalid {label} field {token}")
            fields[key] = int(value)
        if fields.keys() != set(schemas[label]):
            raise ValueError(f"wrong fields for {label}")
        values.update(fields)
    if seen != schemas.keys():
        raise ValueError("missing timing or timing_detail")
    if values["tasks"] != min(threads, blocks):
        raise ValueError("wrong tasks")
    if sum(values[k] for k in OUTER) != values["total_ns"]:
        raise ValueError("inconsistent total_ns")
    if values["pcg_ns"] + values["post_ns"] > values["solve_ns"]:
        raise ValueError("inconsistent solve_ns")
    if sum(values[k] for k in POST) != values["post_ns"]:
        raise ValueError("inconsistent post_ns")
    if sum(values[k] for k in WRITE) > values["write_ns"]:
        raise ValueError("inconsistent write_ns")
    return values


def run_thermal(text, *args, **env):
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("CATORY_", "BLOOD_"))}
    clean["BLOOD_THREADS"] = "4"
    clean.update(env)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.txt"
        path.write_text(text, encoding="utf-8")
        return subprocess.run([str(BINARY), *args, str(path)], env=clean,
                              capture_output=True, timeout=120)


def robin_grid():
    nx = ny = 64

    def node(i, j):
        return 1 + i + (nx + 1) * j

    lines = ["dimension 2", "conductivity 2", "thickness 0.1"]
    initial = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            x, y = i / nx, j / ny
            lines.append(f"node {node(i, j)} {x} {y}")
            initial.append(f"initial_temperature {node(i, j)} {300 + 20 * x * (1 - y)}")
    for j in range(ny):
        for i in range(nx):
            a, b = node(i, j), node(i + 1, j)
            c, d = node(i, j + 1), node(i + 1, j + 1)
            e = 1 + 2 * (j * nx + i)
            lines.extend((f"element {e} {a} {b} {c}", f"element {e + 1} {b} {d} {c}"))
    lines.extend(f"temperature {node(0, j)} 300" for j in range(ny + 1))
    lines.extend(f"convection {node(nx, j)} {node(nx, j + 1)} 10 320" for j in range(ny))
    lines.extend(("capacity 100", "transient 0.1 2"))
    lines.extend(initial)
    return "\n".join(lines) + "\n"


def parse_cube(output, meta):
    return witness.parse_transient_output(output.decode(), len(meta["nodes"]),
                                          len(meta["elements"]), meta["steps"], meta["dt"])


class Stage3Regression(unittest.TestCase):
    def successful_run(self, text, **env):
        result = run_thermal(text, **env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(result.stdout)
        return result

    def compare_threads(self, text, **env):
        serial, parallel = [
            self.successful_run(text, CATORY_THREADS=threads, CATORY_PARALLEL_MIN="0", **env)
            for threads in ("1", "4")
        ]
        self.assertEqual(serial.stdout, parallel.stdout)
        return parallel

    def test_timing_detail_invariants_and_silence(self):
        text, _ = witness.generate_cube_model(16, steps=2)
        self.assertEqual(self.successful_run(text).stderr, b"")
        summary = self.successful_run(text, CATORY_TIMING="1").stderr
        self.assertRegex(summary, rb"(?m)^timing ")
        self.assertNotIn(b"timing_detail ", summary)
        for threads in (1, 4):
            with self.subTest(threads=threads):
                result = self.successful_run(
                    text, CATORY_THREADS=str(threads), CATORY_PARALLEL_MIN="0",
                    CATORY_TIMING="1", CATORY_TIMING_DETAIL="1")
                parse_timing(result.stderr.decode(), threads, blocks=2)

    def test_3d_t4_parallel_post_and_write_byte_identical_and_ordered(self):
        text, meta = witness.generate_cube_model(16, dt=0.005, steps=4,
                                                 modes=witness.MODES["multi"])
        self.assertEqual((len(meta["nodes"]), len(meta["elements"])), (4913, 24576))
        result = self.compare_threads(text)
        # Both histories are identical. The parser checks consecutive IDs at every step.
        witness.verify_transient_result(parse_cube(result.stdout, meta), meta)

    def test_2d_t3_robin_parallel_post_and_write_byte_identical(self):
        result = self.compare_threads(robin_grid(), CATORY_TIMING="1")
        self.assertRegex(result.stderr, rb"(?m)^timing [^\n]*\btasks=2(?:\s|$)")

    def test_extreme_offset_and_overflow_refusal_under_parallel(self):
        text, meta = witness.generate_cube_model(16, steps=2, t_ref=1e9)
        result = self.compare_threads(text)
        for step in parse_cube(result.stdout, meta)["steps"]:
            self.assertTrue(all(math.isfinite(v) for flux in step["flux"] for v in flux))
            self.assertTrue(all(map(math.isfinite, step["energy"].values())))

        text, meta = witness.generate_cube_model(16, steps=2, t_ref=0.0)
        header, marker, _ = text.partition("initial_temperature ")
        self.assertTrue(marker)
        initial = "".join(
            f"initial_temperature {i + 1} {'0' if i in meta['fixed'] else '1e308'}\n"
            for i in range(len(meta["nodes"]))
        )
        for threads in ("1", "4"):
            with self.subTest(threads=threads):
                result = run_thermal(header + initial, CATORY_THREADS=threads,
                                     CATORY_PARALLEL_MIN="0")
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertEqual(result.stdout, b"")
                self.assertTrue(result.stderr.strip())


if __name__ == "__main__":
    unittest.main()
