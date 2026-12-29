#!/usr/bin/env python3
"""Reproducible checks for the Vulkan compute FP64 T3 operator.

Validation compares the Vulkan output against the unchanged Blood CSR
reference on small meshes with general vectors, boundary/support vectors and
corner supports.  Only small light cases run here; the ny=128 campaign is
bench_gpu.py under the shared exclusive lock.

    flock /tmp/catory-heavy.lock make -C perf/phase5/gpu all
    python3 -m unittest discover -s perf/phase5/gpu -v
"""

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parent.parent.parent
sys.path.insert(0, str(HERE))
import bench_gpu  # noqa: E402
import vulkan_fp64  # noqa: E402

sys.path.insert(0, str(REPOSITORY / "plane" / "validation"))
import bending  # noqa: E402

REFERENCE = HERE / "build" / "reference"
SHADER = HERE / "build" / "operator.spv"
SCRIPT = HERE / "vulkan_fp64.py"
THRESHOLD = 1e-12


def current_solver_campaign():
    bench = bench_gpu.bench
    digest = bench.bending.sources_sha256()
    for name, entry in bench.SOLVER_VERSIONS.items():
        if entry["sources_sha256"] == digest:
            return name, entry
    raise AssertionError(f"current solver sources match no campaign: {digest}")


def copy_gpu_snapshot(destination):
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    for rel in (
        "workspace.blood",
        "plane/validation/bending.py",
        "perf/phase5/bench.py",
        "perf/phase5/gpu/bench_gpu.py",
        "perf/phase5/gpu/src/main.blood",
        "perf/phase5/gpu/shader/operator.comp",
        "perf/phase5/gpu/vulkan_fp64.py",
        "perf/phase5/operator/src/main.blood",
    ):
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPOSITORY / rel, target)
    for pattern in ("fem/*.blood", "plane/src/*.blood"):
        for source in REPOSITORY.glob(pattern):
            if source.is_file():
                target = dest / source.relative_to(REPOSITORY)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
    binary = dest / "perf" / "phase5" / "gpu" / "build" / "reference"
    shader = dest / "perf" / "phase5" / "gpu" / "build" / "operator.spv"
    script = dest / "perf" / "phase5" / "gpu" / "vulkan_fp64.py"
    for source, target in ((REFERENCE, binary), (SHADER, shader)):
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    return dest, binary, shader, script


def snapshot_gpu_provenance(snapshot, binary, shader, script):
    code = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(snapshot / 'perf' / 'phase5' / 'gpu')!r})\n"
        "import bench_gpu\n"
        f"env, prov = bench_gpu.build_provenance("
        f"bench_gpu.Path({str(binary)!r}), "
        f"bench_gpu.Path({str(shader)!r}), "
        f"bench_gpu.Path({str(script)!r}))\n"
        "try:\n"
        "    bench_gpu.bench.validate_solver_provenance(prov)\n"
        "    valid, error = True, None\n"
        "except bench_gpu.bench.HarnessError as exc:\n"
        "    valid, error = False, str(exc)\n"
        "print(json.dumps({'provenance': prov, 'valid': valid, "
        "'error': error}, sort_keys=True))\n"
    )
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(snapshot),
        "BLOOD": "/bin/false",
    }
    done = subprocess.run(
        [sys.executable, "-I", "-c", code], cwd=snapshot,
        capture_output=True, text=True, env=env, timeout=60,
    )
    if done.returncode != 0:
        raise AssertionError(done.stderr)
    return json.loads(done.stdout)


def gap(reference, candidate):
    scale = max(max((abs(v) for v in reference), default=0.0), 1e-300)
    norm_sq = sum(v * v for v in reference)
    diff_sq = sum((u - v) * (u - v) for u, v in zip(reference, candidate))
    return (
        math.sqrt(diff_sq / norm_sq) if norm_sq > 0 else 0.0,
        max(abs(u - v) for u, v in zip(reference, candidate)) / scale,
    )


def run_reference(ny, apps, vector, folder, label):
    path = folder / f"{label}.vec"
    with open(path, "w") as stream:
        for value in vector:
            stream.write(f"{value!r}\n")
    done = subprocess.run(
        [str(REFERENCE), "reference", str(ny), str(apps), str(path)],
        capture_output=True, text=True, timeout=60,
    )
    if done.returncode != 0:
        raise AssertionError(f"reference failed: {done.stderr.strip()}")
    values = [float(line) for line in done.stdout.splitlines() if line.strip()]
    return values, path


def run_gpu(ny, apps, vector_path, folder, label):
    out = folder / f"{label}.gpu.out"
    done = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "--shader", str(SHADER),
         "--ny", str(ny), "--apps", str(apps), "--input", str(vector_path),
         "--output", str(out)],
        capture_output=True, text=True, timeout=60,
    )
    if done.returncode != 0:
        raise AssertionError(f"GPU failed ({done.returncode}): {done.stderr.strip()}")
    lines = [line for line in done.stderr.splitlines() if line.strip()]
    if len(lines) != 1 or not lines[0].startswith("timing "):
        raise AssertionError("unexpected GPU stderr")
    timing = json.loads(lines[0][len("timing "):])
    values = [float(line) for line in out.read_text().splitlines() if line.strip()]
    return values, timing, out


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for path, hint in (
            (REFERENCE, "flock /tmp/catory-heavy.lock make -C perf/phase5/gpu all"),
            (SHADER, "flock /tmp/catory-heavy.lock make -C perf/phase5/gpu all"),
        ):
            if not path.is_file():
                raise AssertionError(f"missing {path}; build with: {hint}")
        if not os.access(REFERENCE, os.X_OK):
            raise AssertionError("reference binary is not executable")


class ValidationVsBloodReference(Base):
    def test_general_supports_edges_and_errors(self):
        cases = []
        for ny in (2, 4, 8, 16):
            mesh = bending.Mesh(ny)
            dofs = 2 * len(mesh.nodes)
            fixed = {(2 * node + axis) for node, axis in bending.supports(mesh)}
            general = bench_gpu.generate_vector(dofs, seed=0xB4B4 + ny)
            edges = [0.0] * dofs
            stride = mesh.nx + 1
            for node in range(len(mesh.nodes)):
                i = node % stride
                j = node // stride
                if i == 0 or i == mesh.nx or j == 0 or j == mesh.ny:
                    edges[2 * node] = math.sin(0.31 * (node + 1)) + 0.75
                    edges[2 * node + 1] = math.cos(0.19 * (node + 2)) - 0.5
            for dof in sorted(fixed):
                edges[dof] = 2.5 + dof * 0.125
            support_unit = [0.0] * dofs
            support_unit[sorted(fixed)[1]] = 1.0
            corner_edge = [0.0] * dofs
            corner_edge[0] = 1.75
            corner_edge[2 * len(mesh.nodes) - 1] = -2.25
            for label, vector in (
                ("general", general),
                ("edges_supports", edges),
                ("support_unit", support_unit),
                ("corner_edge", corner_edge),
            ):
                cases.append((ny, label, vector, fixed, dofs))

        worst_rel = 0.0
        worst_max = 0.0
        lines = []
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            for index, (ny, label, vector, fixed, dofs) in enumerate(cases):
                ref, vector_path = run_reference(
                    ny, 1, vector, folder, f"{index}-ref")
                gpu, timing, out = run_gpu(
                    ny, 1, vector_path, folder, f"{index}-gpu")
                with self.subTest(ny=ny, vector=label):
                    self.assertEqual(len(ref), dofs)
                    self.assertEqual(len(gpu), dofs)
                    for name, values in (("reference", ref), ("gpu", gpu)):
                        self.assertEqual(
                            max(abs(values[d]) for d in fixed), 0.0,
                            f"{name} fixed row is not zero")
                    rel, max_rel = gap(ref, gpu)
                    self.assertLessEqual(rel, THRESHOLD, f"rel_l2={rel:.3e}")
                    self.assertLessEqual(max_rel, THRESHOLD, f"max/scale={max_rel:.3e}")
                    worst_rel = max(worst_rel, rel)
                    worst_max = max(worst_max, max_rel)
                    self.assertEqual(timing["result_values_read"], dofs)
                    self.assertEqual(timing["output_raw_sha256"],
                                     bench_gpu.canonical_sha256(gpu))
                    self.assertEqual(timing["checksum"],
                                     timing["apps"] * (gpu[0] + gpu[-1]))
                    lines.append(
                        f"ny={ny} vector={label} rel_l2={rel:.3e} "
                        f"max/scale={max_rel:.3e}")
        print(
            f"\nGPU vs Blood CSR reference: {len(cases)} cases, "
            f"worst rel_l2 {worst_rel:.3e}, worst max/scale {worst_max:.3e}")
        for line in lines:
            print(line)


class DeterminismAndProvenance(Base):
    def test_repeated_applications_same_output_and_checksum(self):
        ny = 4
        dofs = bending.counts(ny)["dofs"]
        vector = bench_gpu.generate_vector(dofs, seed=99)
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            path = folder / "v.vec"
            with open(path, "w") as stream:
                for value in vector:
                    stream.write(f"{value!r}\n")
            one, timing_one, out_one = run_gpu(ny, 1, path, folder, "one")
            three, timing_three, out_three = run_gpu(ny, 3, path, folder, "three")
            again, timing_again, out_again = run_gpu(ny, 3, path, folder, "again")
            self.assertEqual(one, three)
            self.assertEqual(three, again)
            self.assertEqual(out_one.read_bytes(), out_three.read_bytes())
            self.assertEqual(out_three.read_bytes(), out_again.read_bytes())
            self.assertEqual(timing_three["output_raw_sha256"],
                             timing_again["output_raw_sha256"])
            self.assertEqual(
                timing_three["checksum"], 3.0 * (three[0] + three[-1]))

    def test_reference_source_and_binary_provenance(self):
        self.assertEqual(
            bench_gpu.file_sha256(HERE / "src" / "main.blood"),
            bench_gpu.REFERENCE_SOURCE_SHA256)
        self.assertEqual(
            bench_gpu.file_sha256(HERE.parent / "operator" / "src" / "main.blood"),
            bench_gpu.REFERENCE_SOURCE_SHA256)
        self.assertEqual(
            bench_gpu.file_sha256(REFERENCE),
            bench_gpu.REFERENCE_BINARY_SHA256)


class ProvenanceBiVersion(Base):
    def test_all_campaigns_accepted_and_campaign_mismatch_refused(self):
        bench = bench_gpu.bench
        names = sorted(bench.SOLVER_VERSIONS)
        self.assertEqual(
            names,
            ["70f71081", "93e6d91d", "a49697d", "ba421d34", "d1ddcd1", "e3d01d94",
             "e4a4f23"],
        )
        commits = {
            bench.SOLVER_VERSIONS[name]["commit"] for name in names
        }
        sources = {
            bench.SOLVER_VERSIONS[name]["sources_sha256"] for name in names
        }
        binaries = {
            bench.SOLVER_VERSIONS[name]["binary_sha256"] for name in names
        }
        self.assertEqual(len(commits), 7)
        self.assertEqual(len(sources), 7)
        self.assertEqual(len(binaries), 7)
        campaign, entry = current_solver_campaign()
        env, prov = bench_gpu.build_provenance(REFERENCE, SHADER, SCRIPT)
        self.assertEqual(prov["campaign"], campaign)
        self.assertEqual(prov["campaign_commit"], entry["commit"])
        self.assertEqual(prov["pinned_base_commit"], entry["commit"])
        self.assertEqual(prov["solver_sources_sha256"], entry["sources_sha256"])
        self.assertTrue(prov["solver_sources_hash_matches_campaign"])
        self.assertTrue(prov["solver_sources_verified"])
        self.assertEqual(prov["phase5_bench_sha256"],
                         bench.file_sha256(HERE.parent / "bench.py"))
        bench.validate_solver_provenance(prov)
        for name, item in sorted(bench.SOLVER_VERSIONS.items()):
            for requested in (name, None):
                with self.subTest(campaign=name, requested=requested), \
                        tempfile.TemporaryDirectory() as folder:
                    inspected = bench.inspect_solver_provenance(
                        item["sources_sha256"], repository=folder,
                        campaign=requested,
                    )
                    self.assertEqual(inspected["campaign"], name)
                    self.assertEqual(inspected["campaign_commit"], item["commit"])
                    self.assertEqual(
                        inspected["campaign_solver_sources_sha256"],
                        item["sources_sha256"],
                    )
                    self.assertEqual(
                        inspected["solver_sources_verification"],
                        "hash_only_no_git",
                    )
                    self.assertTrue(inspected["solver_sources_verified"])
                    self.assertTrue(
                        inspected["solver_sources_hash_matches_campaign"])
                    bench.validate_solver_provenance(inspected)
        for name in names:
            for other in (candidate for candidate in names if candidate != name):
                with self.subTest(campaign=name, other=other), \
                        tempfile.TemporaryDirectory() as folder:
                    mismatch = bench.inspect_solver_provenance(
                        bench.SOLVER_VERSIONS[other]["sources_sha256"],
                        repository=folder, campaign=name,
                    )
                    self.assertFalse(mismatch["solver_sources_verified"])
                    self.assertEqual(mismatch["solver_sources_verification"],
                                     "divergence_sources_hash")
                    with self.assertRaisesRegex(bench.HarnessError, "diverge"):
                        bench.validate_solver_provenance(mismatch)

    def test_gpu_provenance_without_git_and_mutated_sources_refused(self):
        campaign, entry = current_solver_campaign()
        with tempfile.TemporaryDirectory() as folder:
            snapshot, binary, shader, script = copy_gpu_snapshot(folder)
            clean = snapshot_gpu_provenance(snapshot, binary, shader, script)
            self.assertTrue(clean["valid"], clean["error"])
            prov = clean["provenance"]
            self.assertFalse(prov["git_available"])
            self.assertEqual(prov["campaign"], campaign)
            self.assertEqual(prov["campaign_commit"], entry["commit"])
            self.assertEqual(prov["pinned_base_commit"], entry["commit"])
            self.assertEqual(prov["solver_sources_sha256"], entry["sources_sha256"])
            self.assertEqual(prov["solver_sources_verification"],
                             "hash_only_no_git")
            self.assertTrue(prov["solver_sources_verified"])
            source = snapshot / "workspace.blood"
            source.write_text(source.read_text() + "# mutation\n")
            mutated = snapshot_gpu_provenance(snapshot, binary, shader, script)
            self.assertFalse(mutated["valid"])
            bad = mutated["provenance"]
            self.assertIsNone(bad["campaign"])
            self.assertFalse(bad["solver_sources_hash_matches_campaign"])
            self.assertFalse(bad["solver_sources_verified"])
            self.assertEqual(bad["solver_sources_verification"],
                             "divergence_sources_hash")
            self.assertIn("diverge", mutated["error"])


class Refusals(Base):
    def test_gpu_absent_or_wrong_device_is_refused(self):
        llvmpipe = {
            "name": "llvmpipe (LLVM 22.1.2, 256 bits)",
            "vendor_id": 0x10005, "device_id": 0,
            "shader_float64": True,
        }
        with self.assertRaises(vulkan_fp64.GPUUnavailable) as ctx:
            vulkan_fp64.choose_device([llvmpipe])
        self.assertIn("was not found", str(ctx.exception))
        self.assertIn("refusing llvmpipe", str(ctx.exception))
        wrong = {
            "name": "AMD Radeon RX 580 (RADV POLARIS10)",
            "vendor_id": 0x1002, "device_id": 0x67DF,
            "shader_float64": True,
        }
        with self.assertRaises(vulkan_fp64.GPUUnavailable):
            vulkan_fp64.choose_device([llvmpipe, wrong])
        no_fp64 = {
            "name": "AMD Radeon RX 6900 XT (RADV NAVI21)",
            "vendor_id": 0x1002, "device_id": 0x73BF,
            "shader_float64": False,
        }
        with self.assertRaises(vulkan_fp64.VulkanError):
            vulkan_fp64.choose_device([no_fp64])
        good = {
            "name": "AMD Radeon RX 6900 XT (RADV NAVI21)",
            "vendor_id": 0x1002, "device_id": 0x73BF,
            "shader_float64": True,
        }
        self.assertEqual(vulkan_fp64.choose_device([llvmpipe, good]), good)

    def test_gpu_case_and_vector_refusals(self):
        good_vector = "[0.0]\n"
        bad_invocations = [
            ["--ny", "3", "--apps", "1"],
            ["--ny", "0", "--apps", "1"],
            ["--ny", "130", "--apps", "1"],
            ["--ny", "4", "--apps", "0"],
            ["--ny", "4", "--apps", "1000001"],
        ]
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            vector = folder / "v.vec"
            vector.write_text(good_vector)
            out = folder / "out.vec"
            for args in bad_invocations:
                done = subprocess.run(
                    [sys.executable, "-I", str(SCRIPT), *args,
                     "--input", str(vector), "--output", str(out)],
                    capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(done.returncode, 2, args)
                self.assertEqual(done.stdout, "")
                self.assertNotIn("Traceback", done.stderr)
                self.assertLess(len(done.stderr), 1000)
            # Wrong vector length and non-finite value for a valid ny=2 case.
            for label, text in (("short", "1.0\n"), ("nan", "nan\n" * 30)):
                bad = folder / f"{label}.vec"
                bad.write_text(text)
                done = subprocess.run(
                    [sys.executable, "-I", str(SCRIPT), "--ny", "2",
                     "--apps", "1", "--input", str(bad),
                     "--output", str(out)],
                    capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(done.returncode, 2)
                self.assertEqual(done.stdout, "")
                self.assertNotIn("Traceback", done.stderr)


if __name__ == "__main__":
    unittest.main()
