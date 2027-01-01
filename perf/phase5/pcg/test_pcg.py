#!/usr/bin/env python3
"""Reproducible checks for the isolated matrix-free Blood PCG prototype.

    flock /tmp/catory-heavy.lock make -C perf/phase5/pcg pcg
    python3 -m unittest discover -s perf/phase5/pcg -v

Small meshes only.  Plane is run on one thread as the independent solver
reference; plane/validation/bending.py supplies the physical oracle.
"""

import hashlib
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
PHASE5 = HERE.parent
REPOSITORY = PHASE5.parent.parent
sys.path.insert(0, str(HERE))
import bench_pcg  # noqa: E402

sys.path.insert(0, str(PHASE5))
import bench  # noqa: E402
import campaign_fixture  # noqa: E402

sys.path.insert(0, str(REPOSITORY / "plane" / "validation"))
import bending  # noqa: E402

PCG = HERE / "build" / "pcg"
PLANE = REPOSITORY / "plane" / "build" / "plane"
THRESHOLD = 1e-10
FAILURE_CASES_MAX_ITER = 1


def run_pcg(mode, ny, max_iterations):
    """Run one p5pcg process; the caller already holds the shared lock."""
    command = [str(PCG), mode, str(ny), str(max_iterations)]
    env = bench_pcg.clean_environment({})
    bench.preflight_memory(ny)
    return subprocess.run(command, capture_output=True, text=True, timeout=120, env=env)


def run_plane(ny, folder):
    mesh = bending.Mesh(ny)
    model = folder / f"model-{ny}.txt"
    with open(model, "w") as stream:
        bending.write_model(mesh, stream)
    env = bench_pcg.clean_environment({"CATORY_PARALLEL_MIN": "50000"})
    bench.preflight_memory(ny)
    done = subprocess.run(
        [str(PLANE), str(model)], capture_output=True, text=True, timeout=120, env=env
    )
    if done.returncode != 0:
        raise AssertionError(f"plane failed ({done.returncode}): {done.stderr[:300]}")
    u, reaction, stress, solver = bending.read_output(done.stdout.splitlines())
    return u, reaction, stress, solver, mesh


def parse_pcg_success(done, ny):
    if done.returncode != 0:
        raise AssertionError(f"pcg failed ({done.returncode}): {done.stderr[:300]}")
    counts = bending.counts(ny)
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "out.txt"
        path.write_text(done.stdout)
        u, reaction, header = bench_pcg.parse_pcg_output(path, counts)
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "out.txt"
        path.write_text(done.stdout)
        timing = bench_pcg.parse_pcg_timing(
            done.stderr, header["mode"], ny, counts, header["iterations"]
        )
    return u, reaction, header, timing


def independent_t3_residual(mesh, u, reaction):
    """Independent physical-coordinate T3 K u - f and relative free residual."""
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
        B = [[0.0] * 6 for _ in range(3)]
        for i, (gx, gy) in enumerate(grads):
            B[0][2 * i] = gx
            B[1][2 * i + 1] = gy
            B[2][2 * i] = gy
            B[2][2 * i + 1] = gx
        CB = [[0.0] * 6 for _ in range(3)]
        for col in range(6):
            exx, eyy, gxy = B[0][col], B[1][col], B[2][col]
            CB[0][col] = c * (exx + nu * eyy)
            CB[1][col] = c * (eyy + nu * exx)
            CB[2][col] = shear * gxy
        local = [d for node in tri for d in (2 * node, 2 * node + 1)]
        for p in range(6):
            row = local[p]
            for q in range(6):
                value = t * area * (
                    B[0][p] * CB[0][q] + B[1][p] * CB[1][q] + B[2][p] * CB[2][q]
                )
                col = local[q]
                rows[row][col] = rows[row].get(col, 0.0) + value
    fixed = {(2 * node + axis) for node, axis in bending.supports(mesh)}
    force = [0.0] * dofs
    for (node, axis), value in bending.loads(mesh).items():
        force[2 * node + axis] = value
    internal = [sum(value * u[col] for col, value in rows[row].items()) for row in range(dofs)]
    free = [d for d in range(dofs) if d not in fixed]
    residual_norm = math.hypot(*(internal[d] - force[d] for d in free))
    rhs_norm = math.hypot(*(force[d] for d in free))
    fixed_rmax = max(abs(reaction[2 * n + a] - (internal[2 * n + a] - force[2 * n + a]))
                     for n, a in bending.supports(mesh))
    return residual_norm / rhs_norm, fixed_rmax


def nodal_gap(a, b):
    scale = max((abs(v) for v in a), default=0.0) or 1.0
    diff_sq = sum((x - y) ** 2 for x, y in zip(a, b))
    norm_sq = sum(x * x for x in a)
    return math.sqrt(diff_sq / norm_sq), max(abs(x - y) for x, y in zip(a, b)) / scale


class PrototypeBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for binary, build in ((PCG, "flock /tmp/catory-heavy.lock make -C perf/phase5/pcg pcg"),):
            if not binary.is_file() or not os.access(binary, os.X_OK):
                raise AssertionError(f"missing {binary}; build with {build}")
        if not PLANE.is_file() or not os.access(PLANE, os.X_OK):
            raise AssertionError("missing plane/build/plane")


class OracleAndPlaneComparison(PrototypeBase):
    def test_small_meshes_both_modes_match_plane_physical_oracle(self):
        worst = {"pcg_resid_gap": 0.0, "u_gap": 0.0, "r_gap": 0.0,
                 "witness_stencil": 0.0, "fixed_reaction_gap": 0.0}
        with tempfile.TemporaryDirectory() as temporary, bench.heavy_lock():
            folder = Path(temporary)
            for ny in (2, 4, 8, 16):
                plane_u, plane_r, _, solver, mesh = run_plane(ny, folder)
                fixed = {(2 * node + axis) for node, axis in bending.supports(mesh)}
                for mode in ("witness", "stencil"):
                    with self.subTest(ny=ny, mode=mode):
                        done = run_pcg(mode, ny, 1000000)
                        u, reaction, header, timing = parse_pcg_success(done, ny)
                        self.assertEqual(header["iterations"], timing["iterations"])
                        self.assertGreaterEqual(header["iterations"], 1)
                        self.assertLessEqual(header["true_relative_residual"], THRESHOLD)
                        self.assertEqual(timing["mode"], mode)
                        # Directions and solution remain exactly zero at supports.
                        for dof in fixed:
                            self.assertEqual(u[dof], 0.0)
                        # Independent physical T3 residual and support reaction.
                        indep_rel, fixed_rmax = independent_t3_residual(mesh, u, reaction)
                        self.assertLessEqual(indep_rel, THRESHOLD)
                        self.assertLessEqual(fixed_rmax, 1e-4)
                        self.assertLessEqual(
                            abs(indep_rel - header["true_relative_residual"]), 1e-12
                        )
                        worst["pcg_resid_gap"] = max(
                            worst["pcg_resid_gap"],
                            abs(indep_rel - header["true_relative_residual"]),
                        )
                        worst["fixed_reaction_gap"] = max(worst["fixed_reaction_gap"], fixed_rmax)
                        # Physical oracle from bending.py, stress recovered from u.
                        stress = bench_pcg.stress_from_u(mesh, u)
                        evaluation = bending.evaluate(mesh, u, reaction, stress)
                        self.assertEqual(evaluation["prescribed_u_error_max_m"], 0.0)
                        for key in (
                            "true_relative_residual",
                            "reaction_max_over_half_edge_force",
                            "reported_reaction_gap_over_half_edge_force",
                            "sum_fx_over_half_edge_force",
                            "sum_fy_over_half_edge_force",
                            "sum_mz_over_moment",
                            "stress_vs_displacement_max_over_sigma_max",
                        ):
                            self.assertLessEqual(evaluation[key], THRESHOLD, key)
                        self.assertLessEqual(
                            evaluation["strain_energy_over_exact"], 1.0 + THRESHOLD
                        )
                        # Compare nodal displacement and reactions to plane 1 thread.
                        # Under pure bending the three supports are natural zero
                        # reactions, so printed reactions are roundoff: normalise
                        # reaction differences by the half-edge traction scale.
                        u_rel, u_max = nodal_gap(plane_u, u)
                        traction = bending.THICKNESS * bending.SIGMA_MAX * bending.HEIGHT / 4
                        r_max_gap = max(abs(a - b) for a, b in zip(plane_r, reaction)) / traction
                        r_rms_gap = math.sqrt(
                            sum((a - b) ** 2 for a, b in zip(plane_r, reaction)) / len(plane_r)
                        ) / traction
                        self.assertLessEqual(u_rel, 1e-7)
                        self.assertLessEqual(u_max, 1e-7)
                        self.assertLessEqual(r_max_gap, 1e-10)
                        self.assertLessEqual(r_rms_gap, 1e-10)
                        worst["u_gap"] = max(worst["u_gap"], u_rel)
                        worst["r_gap"] = max(worst["r_gap"], r_max_gap)
                        print(
                            f"ny={ny:2d} mode={mode:7s} it={header['iterations']:4d} "
                            f"true_rel={header['true_relative_residual']:.3e} "
                            f"indep_rel={indep_rel:.3e} u_gap={u_rel:.3e} "
                            f"r_gap={r_max_gap:.3e}"
                        )
                # witness and stencil should agree tightly on the same mesh.
                w = parse_pcg_success(run_pcg("witness", ny, 1000000), ny)[0]
                s = parse_pcg_success(run_pcg("stencil", ny, 1000000), ny)[0]
                ws_rel, ws_max = nodal_gap(w, s)
                self.assertLessEqual(ws_rel, 1e-10)
                self.assertLessEqual(ws_max, 1e-10)
                worst["witness_stencil"] = max(worst["witness_stencil"], ws_rel)
        print(f"worst: {worst}")

    def test_reported_true_residual_is_recomputed_not_recursive(self):
        # Max_iterations=1 makes recursive residual tiny-ish after one step for
        # small ny, yet true residual is far above accept and must be refused.
        with bench.heavy_lock():
            for mode in ("witness", "stencil"):
                with self.subTest(mode=mode):
                    done = run_pcg(mode, 8, FAILURE_CASES_MAX_ITER)
                    self.assertEqual(done.returncode, 1)
                    self.assertEqual(done.stdout, "")
                    self.assertIn("did not converge", done.stderr)
                    self.assertNotIn("blood trap", done.stderr)
                    self.assertNotIn("backtrace", done.stderr)

    def test_iterations_exhausted_on_ny16_350_is_refused(self):
        # At 350 iterations ny=16 has a true residual near 1.03e-9: above the
        # 1e-10 acceptance even though it would pass the old 1e-8 threshold.
        with bench.heavy_lock():
            for mode in ("witness", "stencil"):
                with self.subTest(mode=mode):
                    done = run_pcg(mode, 16, 350)
                    self.assertEqual(done.returncode, 1)
                    self.assertEqual(done.stdout, "")
                    self.assertIn("did not converge after 350 iterations", done.stderr)
                    self.assertIn("true relative residual", done.stderr)
                    self.assertNotIn("blood trap", done.stderr)
                    self.assertNotIn("backtrace", done.stderr)


class DeterminismAndRejections(PrototypeBase):
    def test_deterministic_repeated_output_sha(self):
        with bench.heavy_lock():
            for mode in ("witness", "stencil"):
                with self.subTest(mode=mode):
                    one = run_pcg(mode, 4, 1000000)
                    two = run_pcg(mode, 4, 1000000)
                    self.assertEqual(one.returncode, 0)
                    self.assertEqual(two.returncode, 0)
                    self.assertEqual(one.stdout, two.stdout)
                    # Timing fields vary; the diagnostic result must not.
                    strip_timing = lambda text: [
                        token for token in text.split()
                        if token.split("=", 1)[0] not in
                        ("setup_ns", "assembly_ns", "solve_ns", "residual_ns", "write_ns", "total_ns")
                    ]
                    self.assertEqual(strip_timing(one.stderr), strip_timing(two.stderr))
                    sha = hashlib.sha256(one.stdout.encode()).hexdigest()
                    # Golden regression for the deterministic ny=4 output.
                    golden = {
                        "witness": "a907d88f18341834ebb04efdc77376d55e20fbb5ab8193ae357af17cd58b9a82",
                        "stencil": "b8724e3d6835f8e881ef910f94d4a993641da65f73568545f42103b8c14767d3",
                    }[mode]
                    self.assertEqual(sha, golden)

    def test_invalid_arguments_are_refused_cleanly(self):
        bad = [
            [],
            ["bogus", "2", "10"],
            ["witness", "3", "10"],
            ["witness", "0", "10"],
            ["witness", "130", "10"],
            ["witness", "2147483648", "10"],
            ["witness", "4294967296", "10"],
            ["witness", "18446744073709551615", "10"],
            ["stencil", "2", "0"],
            ["stencil", "2", "1000001"],
            ["stencil", "2", "18446744073709551615"],
            ["stencil", "2", "-1"],
            ["stencil", "2", "abc"],
        ]
        for argv in bad:
            with self.subTest(argv=argv):
                done = subprocess.run(
                    [str(PCG), *argv], capture_output=True, text=True, timeout=30,
                    env=bench_pcg.clean_environment({}),
                )
                self.assertEqual(done.returncode, 2)
                self.assertEqual(done.stdout, "")
                self.assertTrue(done.stderr.strip())
                self.assertNotIn("blood trap", done.stderr)
                self.assertNotIn("backtrace", done.stderr)


class HarnessChecks(unittest.TestCase):
    def test_caps_projection_and_parser_rejections(self):
        with self.assertRaises(bench_pcg.PcgError):
            bench_pcg.check_case_allowed(256)
        with self.assertRaises(bench_pcg.PcgError):
            bench_pcg.check_case_allowed(3)
        counts = bench_pcg.check_case_allowed(128)
        self.assertEqual(counts["dofs"], 66306)
        projection = bench_pcg.project_memory(128)
        target = projection["projected_target"]
        self.assertGreaterEqual(target["dofs"], bench_pcg.TARGET_DOFS)
        self.assertEqual(target["prototype_vector_bytes"], 5 * 8 * target["dofs"])
        self.assertTrue(target["exceeds_current_parser_node_cap"])
        self.assertGreater(target["current_strict_preflight_required_bytes"], 40_000_000_000)
        with self.assertRaises(bench_pcg.PcgError):
            bench_pcg.parse_pcg_timing("timing nonsense\n", "stencil", 2, counts, 1)
        with self.assertRaises(bench_pcg.PcgError):
            bench_pcg.check_case_allowed(True)
        # Source-tree helper agrees with bending.py on the current worktree.
        self.assertEqual(
            bench_pcg.sources_sha256_from_dir(REPOSITORY),
            bending.sources_sha256(),
        )
        self.assertEqual(
            bench_pcg.KNOWN_PLANE_SOURCES[bench_pcg.PHASE3_SOLVER_COMMIT],
            bench_pcg.PHASE3_SOLVER_SOURCES_SHA256,
        )
        self.assertEqual(
            bench_pcg.expected_plane_binary_sha256(bench_pcg.PHASE3_SOLVER_COMMIT),
            bench_pcg.PHASE3_PLANE_BINARY_SHA256,
        )
        self.assertEqual(
            bench_pcg.expected_plane_binary_sha256(bench_pcg.PINNED_SOLVER_COMMIT),
            bench_pcg.PINNED_PLANE_BINARY_SHA256,
        )
        self.assertEqual(
            bench_pcg.KNOWN_PLANE_SOURCES[bench_pcg.J2_SOLVER_COMMIT],
            bench_pcg.J2_SOLVER_SOURCES_SHA256,
        )
        self.assertEqual(
            bench_pcg.expected_plane_binary_sha256(bench_pcg.J2_SOLVER_COMMIT),
            bench_pcg.J2_PLANE_BINARY_SHA256,
        )
        self.assertEqual(
            bench_pcg.KNOWN_PLANE_SOURCES[bench_pcg.AT2_SOLVER_COMMIT],
            bench_pcg.AT2_SOLVER_SOURCES_SHA256,
        )
        self.assertEqual(
            bench_pcg.expected_plane_binary_sha256(bench_pcg.AT2_SOLVER_COMMIT),
            bench_pcg.AT2_PLANE_BINARY_SHA256,
        )
        # Old campaign JSONs stay byte-identical and traceable.
        for name in bench_pcg.ARCHIVED_REPORTS:
            report = bench_pcg.verify_archived_report(HERE / "results" / name)
            self.assertEqual(report["schema"], "catory-phase5-pcg-v1")
        with tempfile.TemporaryDirectory() as temporary:
            altered = Path(temporary) / "ny128.json"
            altered.write_bytes((HERE / "results" / "ny128.json").read_bytes() + b"\n")
            with self.assertRaises(bench_pcg.PcgError):
                bench_pcg.verify_archived_report(altered)
        # Alignment thresholds: a true residual above 1e-10 is refused.
        counts2 = bench_pcg.check_case_allowed(2)
        with self.assertRaises(bench_pcg.PcgError):
            bench_pcg.parse_pcg_timing(
                "timing mode=stencil ny=2 nodes=15 elements=16 dofs=30 free=27 "
                "iterations=1 reported_relative_residual=5e-11 "
                "true_relative_residual=1.04e-10 setup_ns=0 assembly_ns=0 "
                "solve_ns=0 residual_ns=0 write_ns=0 total_ns=0\n",
                "stencil", 2, counts2, 1,
            )

    def test_exact_plane_binary_sha_matches_all_campaigns_and_refuses_mutations(self):
        self.assertEqual(
            sorted(bench_pcg.SOLVER_VERSIONS),
            ["70f71081", "93e6d91d", "a49697d", "ba421d34", "d1ddcd1", "e3d01d94",
             "e4a4f23"],
        )
        for field in ("commit", "sources_sha256", "binary_sha256"):
            self.assertEqual(
                len({entry[field] for entry in bench_pcg.SOLVER_VERSIONS.values()}),
                7,
            )
        for name, entry in bench_pcg.SOLVER_VERSIONS.items():
            with self.subTest(campaign=name):
                sha = entry["binary_sha256"]
                matches, expected = bench_pcg.plane_binary_matches(
                    sha, entry["commit"]
                )
                self.assertTrue(matches)
                self.assertEqual(expected, sha)
                # A one-hex mutation and the old prefix alone are refused.
                mutated = sha[:-1] + ("0" if sha[-1] != "0" else "1")
                self.assertFalse(
                    bench_pcg.plane_binary_matches(mutated, entry["commit"])[0]
                )
                self.assertFalse(
                    bench_pcg.plane_binary_matches(sha[:8], entry["commit"])[0]
                )
        # Version inversion: each known binary hash is refused for every other commit.
        entries = list(bench_pcg.SOLVER_VERSIONS.values())
        for first in entries:
            for second in entries:
                if first["commit"] == second["commit"]:
                    continue
                with self.subTest(first=first["commit"], second=second["commit"]):
                    self.assertFalse(
                        bench_pcg.plane_binary_matches(
                            first["binary_sha256"], second["commit"]
                        )[0]
                    )
        with self.assertRaises(bench_pcg.PcgError):
            bench_pcg.campaign_for_commit("0" * 40)

    def allow_current_sources(self):
        """Add the current sources to the allow-list for one test."""
        name, entry = campaign_fixture.current_campaign(PLANE)
        commit = entry["commit"]
        for patcher in (
            mock.patch.dict(bench_pcg.SOLVER_VERSIONS, {name: entry}),
            mock.patch.dict(bench_pcg.KNOWN_PLANE_SOURCES,
                            {commit: entry["sources_sha256"]}),
            mock.patch.dict(bench_pcg.KNOWN_PLANE_BINARIES,
                            {commit: entry["binary_sha256"]}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        return name, commit

    @staticmethod
    def copy_sources(destination):
        destination.mkdir()
        shutil.copy2(REPOSITORY / "workspace.blood",
                     destination / "workspace.blood")
        ignore = shutil.ignore_patterns(".blood", "__pycache__")
        shutil.copytree(REPOSITORY / "fem", destination / "fem", ignore=ignore)
        (destination / "plane").mkdir()
        shutil.copytree(
            REPOSITORY / "plane" / "src", destination / "plane" / "src",
            ignore=ignore,
        )
        return destination

    def test_unpatched_harness_refuses_unlisted_current_sources(self):
        with tempfile.TemporaryDirectory() as temporary:
            sources = self.copy_sources(Path(temporary) / "sources")
            campaign_fixture.make_unlisted(sources)
            for name, entry in sorted(bench_pcg.SOLVER_VERSIONS.items()):
                with self.subTest(campaign=name), \
                        self.assertRaisesRegex(bench_pcg.PcgError, "diverge"):
                    bench_pcg.provenance(
                        PLANE, PCG, plane_commit=entry["commit"],
                        plane_source_dir=sources,
                    )
            with self.assertRaisesRegex(bench_pcg.PcgError, "diverge"):
                bench_pcg.measure_case(
                    ny=2, repeats=1, pcg_binary=PCG, plane_binary=PLANE,
                    plane_source_dir=sources,
                )

    def test_provenance_refuses_mutated_binary_and_sources(self):
        campaign, commit = self.allow_current_sources()
        _, prov = bench_pcg.provenance(
            PLANE, PCG, plane_commit=commit, plane_source_dir=REPOSITORY,
        )
        self.assertTrue(prov["plane_binary_sha256_exact_matches"])
        self.assertTrue(prov["solver_sources_hash_matches_pinned"])
        self.assertTrue(prov["solver_sources_verified"])
        self.assertEqual(prov["campaign"], campaign)
        # Mutated binary copy must be refused before any solve.
        with tempfile.TemporaryDirectory() as temporary:
            mutated_binary = Path(temporary) / "plane"
            mutated_binary.write_bytes(PLANE.read_bytes() + b"x")
            mutated_binary.chmod(0o755)
            with bench.heavy_lock():
                with self.assertRaises(bench_pcg.PcgError):
                    bench_pcg.measure_case(
                        ny=2, repeats=1, pcg_binary=PCG,
                        plane_binary=mutated_binary, plane_commit=commit,
                        plane_source_dir=REPOSITORY,
                    )
            # Mutated source tree is refused by the shared campaign verifier.
            sources = self.copy_sources(Path(temporary) / "sources")
            with open(sources / "plane" / "src" / "main.blood", "ab") as stream:
                stream.write(b"\n// mutation\n")
            with self.assertRaises(bench_pcg.PcgError):
                bench_pcg.provenance(
                    PLANE, PCG, plane_commit=commit, plane_source_dir=sources,
                )

    def test_campaign_reports_record_explicit_identity(self):
        expected_reports = {
            "e3d01d94": HERE / "results" / "ny128-e3d01d94.json",
            "93e6d91d": HERE / "results" / "ny128-93e6d91d.json",
        }
        for campaign, report_path in sorted(expected_reports.items()):
            with self.subTest(campaign=campaign):
                report = json.loads(report_path.read_text())
                entry = bench_pcg.SOLVER_VERSIONS[campaign]
                prov = report["provenance"]
                self.assertEqual(report["schema"], "catory-phase5-pcg-v2")
                self.assertTrue(report["passed"])
                self.assertEqual(report["failures"], [])
                self.assertEqual(prov["campaign"], campaign)
                self.assertEqual(prov["pinned_solver_commit"], entry["commit"])
                self.assertEqual(
                    prov["solver_sources_sha256"], entry["sources_sha256"]
                )
                self.assertEqual(
                    prov["plane_binary_sha256"], entry["binary_sha256"]
                )
                self.assertTrue(prov["solver_sources_verified"])
                self.assertTrue(prov["plane_binary_sha256_exact_matches"])
                self.assertEqual(report["case"]["rounds"], 3)
                self.assertEqual(
                    report["case"]["round_orders"],
                    [["plane", "prototype"], ["prototype", "plane"],
                     ["plane", "prototype"]],
                )
                self.assertTrue(report["passed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
