#!/usr/bin/env python3
"""Reproducible checks of the isolated CSR reference and matrix-free prototype.

    flock /tmp/catory-heavy.lock make -C perf/phase5/operator operator
    python3 -m unittest discover -s perf/phase5/operator -v

The independent T3 reference below assembles B^T D B in physical coordinates
with a plain Python dictionary; it shares no code or formula implementation with
the Blood operators.  Small meshes only; no heavy campaign is started here.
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
from unittest import mock

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parent.parent.parent
sys.path.insert(0, str(HERE))
import bench_operator  # noqa: E402

sys.path.insert(0, str(REPOSITORY / "perf" / "phase5"))
import campaign_fixture  # noqa: E402

sys.path.insert(0, str(REPOSITORY / "plane" / "validation"))
import bending  # noqa: E402

BINARY = HERE / "build" / "operator"
THRESHOLD = 1e-12


def independent_t3_y(mesh, x):
    """Independent plane-stress T3 assembly in physical coordinates, y=P K x."""
    E, nu, t = bending.YOUNG, bending.POISSON, bending.THICKNESS
    c = E / (1.0 - nu * nu)
    shear = E / (2.0 * (1.0 + nu))
    dofs = 2 * len(mesh.nodes)
    rows = [dict() for _ in range(dofs)]
    for tri in mesh.elements:
        (x1, y1), (x2, y2), (x3, y3) = (mesh.nodes[k] for k in tri)
        det = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
        area = abs(det) / 2.0
        grads = (
            ((y2 - y3) / det, (x3 - x2) / det),
            ((y3 - y1) / det, (x1 - x3) / det),
            ((y1 - y2) / det, (x2 - x1) / det),
        )
        # B (3x6) mapping local [ux0,uy0,ux1,uy1,ux2,uy2] to [exx,eyy,gxy].
        B = [[0.0] * 6 for _ in range(3)]
        for i, (gx, gy) in enumerate(grads):
            B[0][2 * i] = gx
            B[1][2 * i + 1] = gy
            B[2][2 * i] = gy
            B[2][2 * i + 1] = gx
        # C * B, then B^T * (C B), scaled by thickness * area.
        CB = [[0.0] * 6 for _ in range(3)]
        for col in range(6):
            exx, eyy, gxy = B[0][col], B[1][col], B[2][col]
            CB[0][col] = c * (exx + nu * eyy)
            CB[1][col] = c * (eyy + nu * exx)
            CB[2][col] = shear * gxy
        local_dofs = [d for node in tri for d in (2 * node, 2 * node + 1)]
        for p in range(6):
            row = local_dofs[p]
            for q in range(6):
                value = t * area * (
                    B[0][p] * CB[0][q]
                    + B[1][p] * CB[1][q]
                    + B[2][p] * CB[2][q]
                )
                col = local_dofs[q]
                rows[row][col] = rows[row].get(col, 0.0) + value
    fixed = {2 * node + axis for node, axis in bending.supports(mesh)}
    out = [0.0] * dofs
    for row in range(dofs):
        if row in fixed:
            continue
        total = 0.0
        for col, value in rows[row].items():
            total += value * x[col]
        out[row] = total
    return out, fixed


def run_operator(mode, ny, apps, vector, folder, name):
    vector_path = folder / f"{name}.vec"
    with open(vector_path, "w") as stream:
        for value in vector:
            stream.write(f"{value!r}\n")
    done = subprocess.run(
        [str(BINARY), mode, str(ny), str(apps), str(vector_path)],
        capture_output=True, text=True, timeout=30,
    )
    return done, vector_path


def parse_stdout(done):
    if done.returncode != 0:
        raise AssertionError(f"operator failed ({done.returncode}): {done.stderr.strip()}")
    values = []
    for line in done.stdout.splitlines():
        if line.strip():
            value = float(line)
            if not math.isfinite(value):
                raise AssertionError("non-finite operator output")
            values.append(value)
    return values


def gap(a, b):
    scale = max(max(abs(v) for v in a), 1e-300)
    norm_sq = sum(v * v for v in a)
    diff_sq = sum((u - v) * (u - v) for u, v in zip(a, b))
    return (
        math.sqrt(diff_sq / norm_sq) if norm_sq > 0 else 0.0,
        max(abs(u - v) for u, v in zip(a, b)) / scale,
    )


class OperatorBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not BINARY.is_file() or not os.access(BINARY, os.X_OK):
            raise AssertionError(
                f"missing operator binary {BINARY}; build it with "
                "flock /tmp/catory-heavy.lock make -C perf/phase5/operator operator"
            )


class IndependentComparison(OperatorBase):
    def test_several_small_meshes_vectors_edges_and_supports(self):
        cases = []
        for ny in (2, 4, 8, 16):
            mesh = bending.Mesh(ny)
            dofs = 2 * len(mesh.nodes)
            fixed = {(2 * node + axis) for node, axis in bending.supports(mesh)}
            general = bench_operator.generate_vector(dofs, seed=0xA5A5 + ny)
            edges = [0.0] * dofs
            stride = mesh.nx + 1
            for node in range(len(mesh.nodes)):
                i = node % stride
                j = node // stride
                boundary = i == 0 or i == mesh.nx or j == 0 or j == mesh.ny
                if boundary:
                    edges[2 * node] = math.sin(0.37 * (node + 1)) + 0.5
                    edges[2 * node + 1] = math.cos(0.23 * (node + 2)) - 0.25
            for dof in sorted(fixed):
                edges[dof] = 3.25 + dof * 0.125
            support_unit = [0.0] * dofs
            support_unit[sorted(fixed)[0]] = 1.0
            corner_edge = [0.0] * dofs
            corner_edge[0] = 2.0
            corner_edge[2 * len(mesh.nodes) - 1] = -1.5
            for label, vector in (
                ("general", general),
                ("edges_supports", edges),
                ("support_unit", support_unit),
                ("corner_edge", corner_edge),
            ):
                cases.append((ny, label, mesh, vector, fixed))

        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            worst_rel = 0.0
            worst_max = 0.0
            report_lines = []
            for index, (ny, label, mesh, vector, fixed) in enumerate(cases):
                expected, independent_fixed = independent_t3_y(mesh, vector)
                self.assertEqual(independent_fixed, fixed)
                with self.subTest(ny=ny, vector=label):
                    ref_done, _ = run_operator(
                        "reference", ny, 1, vector, folder, f"{index}-ref"
                    )
                    proto_done, _ = run_operator(
                        "prototype", ny, 1, vector, folder, f"{index}-proto"
                    )
                    ref = parse_stdout(ref_done)
                    proto = parse_stdout(proto_done)
                    self.assertEqual(len(ref), len(vector))
                    self.assertEqual(len(proto), len(vector))
                    for name, values in (("reference", ref), ("prototype", proto)):
                        fixed_max = max(abs(values[d]) for d in fixed)
                        self.assertEqual(fixed_max, 0.0, f"{name} fixed row not zero")
                        rel, max_rel = gap(expected, values)
                        self.assertLessEqual(rel, THRESHOLD, f"{name} rel {rel:.3e}")
                        self.assertLessEqual(max_rel, THRESHOLD, f"{name} max {max_rel:.3e}")
                        worst_rel = max(worst_rel, rel)
                        worst_max = max(worst_max, max_rel)
                    rel, max_rel = gap(ref, proto)
                    self.assertLessEqual(rel, THRESHOLD)
                    self.assertLessEqual(max_rel, THRESHOLD)
                    # Timing line records the requested one application.
                    self.assertIn("apps=1 ", ref_done.stderr)
                    self.assertIn("apps=1 ", proto_done.stderr)
                    ref_rel, ref_max = gap(expected, ref)
                    proto_rel, proto_max = gap(expected, proto)
                    report_lines.append(
                        f"ny={ny} vector={label} "
                        f"ref_rel_l2={ref_rel:.3e} ref_max/scale={ref_max:.3e} "
                        f"proto_rel_l2={proto_rel:.3e} proto_max/scale={proto_max:.3e} "
                        f"ref_vs_proto_rel_l2={rel:.3e} max/scale={max_rel:.3e}"
                    )
            # Keep observed errors visible in test output.
            print(
                f"\nindependent T3 comparison: {len(cases)} cases, "
                f"worst relative L2 {worst_rel:.3e}, worst max/scale {worst_max:.3e}"
            )
            for line in report_lines:
                print(line)


class DeterminismAndCounts(OperatorBase):
    def test_three_applications_same_output_and_checksum(self):
        ny = 4
        mesh = bending.Mesh(ny)
        dofs = 2 * len(mesh.nodes)
        vector = bench_operator.generate_vector(dofs, seed=77)
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            for mode in ("reference", "prototype"):
                one, path = run_operator(mode, ny, 1, vector, folder, f"{mode}-1")
                repeated, _ = run_operator(mode, ny, 3, vector, folder, f"{mode}-3")
                again, _ = run_operator(mode, ny, 3, vector, folder, f"{mode}-3b")
                self.assertEqual(one.returncode, 0)
                self.assertEqual(repeated.returncode, 0)
                self.assertEqual(again.returncode, 0)
                # Same output bytes whatever the number of repeated applications.
                self.assertEqual(one.stdout, repeated.stdout)
                self.assertEqual(repeated.stdout, again.stdout)
                fields = {}
                for token in repeated.stderr.split():
                    if "=" in token:
                        key, value = token.split("=", 1)
                        fields[key] = value
                self.assertEqual(fields["mode"], mode)
                self.assertEqual(fields["apps"], "3")
                expected = 3.0 * (float(one.stdout.splitlines()[0])
                                   + float(one.stdout.splitlines()[-1]))
                self.assertAlmostEqual(
                    float(fields["checksum"]), expected,
                    delta=1e-12 * max(abs(expected), 1.0),
                )

    def test_input_and_case_rejections_are_clean(self):
        ny = 2
        dofs = 2 * len(bending.Mesh(ny).nodes)
        vector = bench_operator.generate_vector(dofs, seed=3)
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            good_done, good_path = run_operator(
                "prototype", ny, 1, vector, folder, "good"
            )
            self.assertEqual(good_done.returncode, 0)
            bad_cases = [
                (["bogus", "2", "1", str(good_path)]),
                (["prototype", "3", "1", str(good_path)]),
                (["prototype", "0", "1", str(good_path)]),
                (["prototype", "2", "0", str(good_path)]),
                (["prototype", "2", "1", str(folder / "missing.txt")]),
            ]
            short = folder / "short.vec"
            short.write_text("1.0\n2.0\n")
            bad_cases.append(["prototype", "2", "1", str(short)])
            nan = folder / "nan.vec"
            nan.write_text("1.0\nnan\n" + "0.0\n" * (dofs - 2))
            bad_cases.append(["prototype", "2", "1", str(nan)])
            for argv in bad_cases:
                with self.subTest(argv=argv):
                    done = subprocess.run(
                        [str(BINARY), *argv], capture_output=True, text=True, timeout=30
                    )
                    self.assertEqual(done.returncode, 2)
                    self.assertEqual(done.stdout, "")
                    self.assertTrue(done.stderr.strip())

    def test_oversized_arguments_are_refused_without_trap(self):
        ny = 2
        dofs = 2 * len(bending.Mesh(ny).nodes)
        vector = bench_operator.generate_vector(dofs, seed=11)
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            vector_path = folder / "vector.vec"
            vector_path.write_text("".join(f"{value!r}\n" for value in vector))
            oversized = folder / "oversized.vec"
            oversized.write_text(" " * 3000 + "\n" + "0.0\n" * dofs)
            for mode in ("reference", "prototype"):
                for bad_ny in ("2147483648", "4294967296", "130"):
                    with self.subTest(mode=mode, ny=bad_ny):
                        done = subprocess.run(
                            [str(BINARY), mode, bad_ny, "1", str(vector_path)],
                            capture_output=True, text=True, timeout=30,
                        )
                        self.assertEqual(done.returncode, 2)
                        self.assertEqual(done.stdout, "")
                        self.assertTrue(done.stderr.strip())
                        self.assertNotIn("blood trap", done.stderr)
                        self.assertNotIn("backtrace", done.stderr)
                for bad_apps in ("1000001", "18446744073709551615"):
                    with self.subTest(mode=mode, apps=bad_apps):
                        done = subprocess.run(
                            [str(BINARY), mode, str(ny), bad_apps, str(vector_path)],
                            capture_output=True, text=True, timeout=30,
                        )
                        self.assertEqual(done.returncode, 2)
                        self.assertEqual(done.stdout, "")
                        self.assertTrue(done.stderr.strip())
                        self.assertNotIn("blood trap", done.stderr)
                        self.assertNotIn("backtrace", done.stderr)
                with self.subTest(mode=mode, vector="oversized"):
                    done = subprocess.run(
                        [str(BINARY), mode, str(ny), "1", str(oversized)],
                        capture_output=True, text=True, timeout=30,
                    )
                    self.assertEqual(done.returncode, 2)
                    self.assertEqual(done.stdout, "")
                    self.assertTrue(done.stderr.strip())
                    self.assertNotIn("blood trap", done.stderr)
                    self.assertNotIn("backtrace", done.stderr)

    def test_non_finite_output_and_checksum_are_refused(self):
        ny = 2
        mesh = bending.Mesh(ny)
        dofs = 2 * len(mesh.nodes)
        overflow_vector = [1e308] * dofs
        scaled = [value * 1e297 for value in bench_operator.generate_vector(dofs, seed=77)]
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            for mode in ("reference", "prototype"):
                with self.subTest(mode=mode, case="non-finite output"):
                    done, _ = run_operator(
                        mode, ny, 1, overflow_vector, folder, f"{mode}-overflow"
                    )
                    self.assertEqual(done.returncode, 2)
                    self.assertEqual(done.stdout, "")
                    self.assertTrue(done.stderr.strip())
                    self.assertNotIn("blood trap", done.stderr)
                    self.assertNotIn("backtrace", done.stderr)
                with self.subTest(mode=mode, case="non-finite checksum"):
                    done, _ = run_operator(
                        mode, ny, 1000, scaled, folder, f"{mode}-checksum"
                    )
                    self.assertEqual(done.returncode, 2)
                    self.assertEqual(done.stdout, "")
                    self.assertTrue(done.stderr.strip())
                    self.assertNotIn("blood trap", done.stderr)
                    self.assertNotIn("backtrace", done.stderr)

    def test_harness_caps_and_projection(self):
        with self.assertRaises(bench_operator.OperatorError):
            bench_operator.check_case_allowed(256)
        with self.assertRaises(bench_operator.OperatorError):
            bench_operator.check_case_allowed(3)
        counts = bench_operator.check_case_allowed(128)
        self.assertEqual(counts["dofs"], 66306)
        projection = bench_operator.project_memory(128)
        self.assertEqual(projection["measured_mesh"]["nnz"], 922116)
        target = projection["projected_target"]
        self.assertGreaterEqual(target["dofs"], bench_operator.TARGET_DOFS)
        self.assertTrue(target["exceeds_current_parser_node_cap"])
        self.assertLess(
            target["prototype_operator_arrays_bytes"],
            target["csr_array_bytes"] / 10,
        )
        # A malformed timing line is refused.
        with self.assertRaises(bench_operator.OperatorError):
            bench_operator.parse_timing("timing nonsense\n", "reference", 2, 1, counts)


def copy_operator_snapshot(destination, *, use_real_binary=False):
    """Minimal operator+solver source snapshot without any .git directory."""
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    for rel in (
        "workspace.blood",
        "plane/validation/bending.py",
        "perf/phase5/bench.py",
        "perf/phase5/operator/bench_operator.py",
    ):
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPOSITORY / rel, target)
    for pattern in (
        "fem/*.blood",
        "plane/src/*.blood",
        "perf/phase5/operator/src/*",
    ):
        for source in REPOSITORY.glob(pattern):
            if source.is_file():
                target = dest / source.relative_to(REPOSITORY)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
    binary = dest / "perf" / "phase5" / "operator" / "build" / "operator"
    binary.parent.mkdir(parents=True, exist_ok=True)
    if use_real_binary:
        if not BINARY.is_file():
            raise AssertionError(f"operator binary is missing: {BINARY}")
        shutil.copy2(BINARY, binary)
    else:
        binary.write_bytes(b"fake operator binary")
        binary.chmod(0o755)
    return dest, binary


def current_solver_campaign():
    """Listed campaign of the current sources, else the test-only fixture."""
    return campaign_fixture.current_campaign(
        REPOSITORY / "plane" / "build" / "plane"
    )


def snapshot_provenance(snapshot, binary, campaign):
    code = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(snapshot / 'perf' / 'phase5' / 'operator')!r})\n"
        "import bench_operator\n"
        "bench = bench_operator.bench\n"
        + campaign_fixture.patch_line(campaign) +
        f"env, prov = bench_operator.build_provenance("
        f"bench_operator.Path({str(binary)!r}))\n"
        "print(json.dumps(prov, sort_keys=True))\n"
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


def clean_operator_env(snapshot):
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("CATORY_", "BLOOD_"))}
    env["BLOOD"] = "/bin/false"
    env["HOME"] = str(snapshot)
    return env


class OperatorProvenanceWithoutPrivateHistory(unittest.TestCase):
    def test_copy_without_git_accepts_matching_sources(self):
        campaign, entry = current_solver_campaign()
        with tempfile.TemporaryDirectory() as folder:
            snapshot, binary = copy_operator_snapshot(folder)
            prov = snapshot_provenance(snapshot, binary, (campaign, entry))
            self.assertFalse(prov["git_available"])
            self.assertFalse(prov["pinned_base_commit_available"])
            self.assertEqual(prov["campaign"], campaign)
            self.assertEqual(prov["campaign_commit"], entry["commit"])
            self.assertTrue(prov["solver_sources_hash_matches_pinned"])
            self.assertTrue(prov["solver_sources_hash_matches_campaign"])
            self.assertEqual(prov["solver_sources_verification"],
                             "hash_only_no_git")
            self.assertTrue(prov["solver_sources_verified"])
            self.assertIsNone(prov["solver_sources_match_pinned_base"])
            self.assertIsNone(prov["measured_head_commit"])
            self.assertEqual(prov["pinned_base_commit"], entry["commit"])
            bench_operator.bench.validate_solver_provenance(prov)

    def test_git_snapshot_without_private_object_accepts_hash_only(self):
        campaign, entry = current_solver_campaign()
        with tempfile.TemporaryDirectory() as folder:
            snapshot, binary = copy_operator_snapshot(folder)
            subprocess.run(["git", "init", "-q", str(snapshot)], check=True)
            subprocess.run(["git", "-C", str(snapshot), "config",
                            "user.email",
                            "test-snapshot@users.noreply.github.com"], check=True)
            subprocess.run(["git", "-C", str(snapshot), "config",
                            "user.name", "Test Snapshot"], check=True)
            subprocess.run(["git", "-C", str(snapshot), "add", "."], check=True)
            subprocess.run(["git", "-C", str(snapshot), "commit", "-q", "-m",
                            "public snapshot without private history"], check=True)
            missing = subprocess.run([
                "git", "-C", str(snapshot), "cat-file", "-e",
                f"{entry['commit']}^{{commit}}",
            ], capture_output=True)
            self.assertNotEqual(missing.returncode, 0)
            prov = snapshot_provenance(snapshot, binary, (campaign, entry))
            self.assertTrue(prov["git_available"])
            self.assertFalse(prov["pinned_base_commit_available"])
            self.assertEqual(prov["campaign"], campaign)
            self.assertEqual(prov["solver_sources_verification"],
                             "hash_only_commit_unavailable")
            self.assertTrue(prov["solver_sources_verified"])
            self.assertIsNone(prov["solver_sources_match_pinned_base"])
            self.assertIsNotNone(prov["measured_head_commit"])
            bench_operator.bench.validate_solver_provenance(prov)

    def test_unpatched_harness_refuses_unlisted_current_sources(self):
        with tempfile.TemporaryDirectory() as folder:
            snapshot, binary = copy_operator_snapshot(folder)
            campaign_fixture.make_unlisted(snapshot)
            out = Path(folder) / "report.json"
            done = subprocess.run(
                [sys.executable, "-I",
                 str(snapshot / "perf" / "phase5" / "operator" /
                     "bench_operator.py"),
                 "--ny", "2", "--apps", "1", "--repeat", "1",
                 "--binary", str(binary), "--out", str(out)],
                cwd=snapshot, capture_output=True, text=True,
                env=clean_operator_env(snapshot), timeout=120,
            )
            self.assertEqual(done.returncode, 2, done.stderr)
            self.assertIn("diverge", done.stderr)
            self.assertFalse(out.exists())

    def test_mutated_sources_are_refused_before_launch(self):
        campaign, entry = current_solver_campaign()
        with tempfile.TemporaryDirectory() as folder:
            snapshot, binary = copy_operator_snapshot(
                folder, use_real_binary=True
            )
            source = snapshot / "workspace.blood"
            source.write_text(source.read_text() + "# mutation\n")
            prov = snapshot_provenance(snapshot, binary, (campaign, entry))
            self.assertFalse(prov["solver_sources_hash_matches_pinned"])
            self.assertFalse(prov["solver_sources_verified"])
            self.assertEqual(prov["solver_sources_verification"],
                             "divergence_sources_hash")
            with self.assertRaisesRegex(bench_operator.bench.HarnessError,
                                        "diverge"):
                bench_operator.bench.validate_solver_provenance(prov)
            out = Path(folder) / "report.json"
            done = subprocess.run(
                campaign_fixture.wrapped_command(
                    snapshot / "perf" / "phase5" / "operator" /
                    "bench_operator.py",
                    (campaign, entry),
                    ["--ny", "2", "--apps", "1", "--repeat", "1",
                     "--binary", str(binary), "--out", str(out)],
                ),
                cwd=snapshot, capture_output=True, text=True,
                env=clean_operator_env(snapshot), timeout=120,
            )
            self.assertEqual(done.returncode, 2, done.stderr)
            self.assertIn("diverge", done.stderr)
            self.assertFalse(out.exists())


class OperatorCampaignIdentity(unittest.TestCase):
    def test_all_campaigns_accepted_by_exact_hash_without_git(self):
        bench = bench_operator.bench
        entries = bench.SOLVER_VERSIONS
        self.assertEqual(
            sorted(entries),
            ["70f71081", "93e6d91d", "a49697d", "ba421d34", "d1ddcd1", "e3d01d94",
             "e4a4f23"],
        )
        for field in ("commit", "sources_sha256", "binary_sha256"):
            self.assertEqual(
                len({entry[field] for entry in entries.values()}), 7
            )
        a49697d = entries["a49697d"]
        self.assertEqual(
            a49697d["commit"],
            "a49697deb637258165f5a8c2554601e8947e67a3",
        )
        self.assertEqual(
            a49697d["sources_sha256"],
            "c4380be4a5dc42bba34312e5e03b50e3b4e65d96869681d05cb44966a7962777",
        )
        self.assertEqual(
            a49697d["binary_sha256"],
            "505ba9a60bdb5f93c0364e49aeea02daaa0716454e07e3d4bd43d19d5ce54d38",
        )
        for name, entry in sorted(entries.items()):
            for requested in (name, None):
                with self.subTest(campaign=name, requested=requested), \
                        tempfile.TemporaryDirectory() as folder:
                    prov = bench.inspect_solver_provenance(
                        entry["sources_sha256"], repository=folder,
                        campaign=requested,
                    )
                    self.assertEqual(prov["campaign"], name)
                    self.assertEqual(prov["campaign_commit"], entry["commit"])
                    self.assertEqual(prov["solver_sources_verification"],
                                     "hash_only_no_git")
                    self.assertTrue(prov["solver_sources_verified"])
                    self.assertTrue(prov["solver_sources_hash_matches_campaign"])
                    bench.validate_solver_provenance(prov)
        for name in sorted(entries):
            for other in (candidate for candidate in sorted(entries)
                          if candidate != name):
                with self.subTest(campaign=name, other=other), \
                        tempfile.TemporaryDirectory() as folder:
                    mismatch = bench.inspect_solver_provenance(
                        entries[other]["sources_sha256"], repository=folder,
                        campaign=name,
                    )
                    self.assertFalse(mismatch["solver_sources_verified"])
                    self.assertEqual(mismatch["solver_sources_verification"],
                                     "divergence_sources_hash")
                    with self.assertRaisesRegex(bench.HarnessError, "diverge"):
                        bench.validate_solver_provenance(mismatch)


class HistoricalReportIntegrity(unittest.TestCase):
    REPORT = HERE / "results" / "ny128.json"

    def test_archived_json_integrity_is_independent_of_current_sources(self):
        with mock.patch.object(
            bench_operator.bench, "inspect_solver_provenance",
            side_effect=AssertionError("current sources must not be consulted"),
        ):
            report = bench_operator.verify_archived_report(self.REPORT)
        provenance = report["provenance"]
        self.assertEqual(provenance["operator_harness_sha256"],
                         bench_operator.HISTORICAL_HARNESS_SHA256)
        self.assertEqual(provenance["pinned_solver_commit"],
                         bench_operator.bench.PINNED_BASE_COMMIT)
        self.assertTrue(report["passed"])
        # The historical JSON predates the shared provenance fields.
        self.assertNotIn("solver_sources_verification", provenance)
        self.assertNotIn("solver_sources_verified", provenance)

    def test_tampered_archived_json_is_refused(self):
        raw = self.REPORT.read_bytes()
        with tempfile.TemporaryDirectory() as folder:
            tampered = Path(folder) / self.REPORT.name
            tampered.write_bytes(raw.replace(b'"passed": true',
                                             b'"passed": false', 1))
            with self.assertRaisesRegex(bench_operator.OperatorError, "digest"):
                bench_operator.verify_archived_report(tampered)


class RealOperatorIntegration(OperatorBase):
    def test_measure_case_without_git_small_bounded(self):
        with tempfile.TemporaryDirectory() as folder:
            snapshot, binary = copy_operator_snapshot(
                folder, use_real_binary=True
            )
            campaign, entry = current_solver_campaign()
            out = Path(folder) / "report.json"
            done = subprocess.run(
                campaign_fixture.wrapped_command(
                    snapshot / "perf" / "phase5" / "operator" /
                    "bench_operator.py",
                    (campaign, entry),
                    ["--ny", "2", "--apps", "1", "--repeat", "1",
                     "--binary", str(binary), "--out", str(out)],
                ),
                cwd=snapshot, capture_output=True, text=True,
                env=clean_operator_env(snapshot), timeout=180,
            )
            self.assertEqual(done.returncode, 0, done.stderr)
            report = json.loads(out.read_text())
            self.assertTrue(report["passed"], report["failures"])
            provenance = report["provenance"]
            self.assertFalse(provenance["git_available"])
            self.assertEqual(provenance["campaign"], campaign)
            self.assertEqual(provenance["pinned_base_commit"], entry["commit"])
            self.assertEqual(provenance["solver_sources_verification"],
                             "hash_only_no_git")
            self.assertTrue(provenance["solver_sources_verified"])
            self.assertIsNone(provenance["solver_sources_match_pinned_base"])
            self.assertIsNone(provenance["measured_head_commit"])
            self.assertNotIn(str(snapshot), json.dumps(report))


if __name__ == "__main__":
    unittest.main(verbosity=2)
