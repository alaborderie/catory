"""Light mesh-generation proof and mutation tests for the spatial protocol."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
REPO_PYTHON = HERE.parents[2]
for path in (str(HERE), str(STUDY), str(REPO_PYTHON)):
    if path not in sys.path:
        sys.path.insert(0, path)

import catory  # noqa: E402
from mesh_writer import write_mesh  # noqa: E402
import mesh_refinement as study  # noqa: E402


def _load_mesh(h):
    dims = {k: v for k, v in study.GEOMETRY.items() if k != "thickness"}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "beam.msh"
        write_mesh(path, h=h, platen_width=study.WIDTH_M, **dims)
        mesh, _ = catory.read_gmsh(path)
    return [list(p) for p in mesh.points], [list(c) for c in mesh.cells]


def synthetic_case(points, cells, *, level):
    h = study.LEVELS[level]
    driven = study._platen_nodes(points)
    base = {
        "specimen": study.SPECIMEN, "method": "direct", "spectral": True,
        "h_m": h, "requested_width_m": study.WIDTH_M,
        "bilateral_loading": False, "driven_nodes": len(driven),
        "driven_span_m": 2.0 * max(abs(points[i][0]) for i in driven),
        "platen_nodes": driven, "at2": [study.GC, study.ELL, study.ETA],
        "geometry_m": dict(study.GEOMETRY),
        "points": points, "cells": cells,
    }
    rows = []
    work = previous_travel = previous_force = 0.0
    for k, fraction in enumerate(study.FRACTIONS, start=1):
        travel = study.TRAVEL_M * fraction
        if k < 18:
            force = 100.0 + 5.0 * k
        elif k == 18:
            force = 220.0
        elif k == 19:
            force = 120.0
        else:
            force = 100.0
        damage = 0.01 * k
        field = [damage] * len(points)
        fracture = study.fracture_energy(base, field)
        elastic = 0.5 * force * travel
        work += (travel - previous_travel) * (force + previous_force) / 2.0
        rows.append({
            "travel_m": travel, "force_N": force, "cmod_m": 1.1 * travel,
            "left_N": 0.5 * force, "right_N": 0.5 * force,
            "elastic_J": elastic, "fracture_J": fracture,
            "work_trapezoid_J": work, "work_gap_J": work - elastic - fracture,
            "force_imbalance_N": 0.0, "mechanical_residual": 1e-12,
            "damage_residual": 1e-11, "tensile_pad_N": 0.0,
            "max_damage": damage, "crown_damage": 0.5 * damage,
            "pad_gap_m": [0.0] * len(driven), "damage": field,
        })
        previous_travel, previous_force = travel, force
    base["history"] = rows
    return base


def _scale_damage(case, factor):
    for row in case["history"]:
        row["damage"] = [min(1.0, factor * value) for value in row["damage"]]
        row["fracture_J"] = study.fracture_energy(case, row["damage"])
        row["work_gap_J"] = (row["work_trapezoid_J"] - row["elastic_J"]
                             - row["fracture_J"])
    return case


def _swap_first_two_points(case):
    points = copy.deepcopy(case["points"])
    cells = copy.deepcopy(case["cells"])
    points[0], points[1] = points[1], points[0]
    mapping = {0: 1, 1: 0}
    cells = [[mapping.get(i, i) for i in cell] for cell in cells]
    case["points"], case["cells"] = points, cells
    return case


class MeshGenerationProofTest(unittest.TestCase):
    def test_all_levels_generate_and_are_comparable(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest = study.mesh_manifest(folder)
        levels = manifest["levels"]
        self.assertEqual(set(levels), set(study.LEVELS))
        self.assertEqual(manifest["shared_protocol"]["steps"], 20)
        self.assertEqual(len(manifest["shared_protocol"]["fractions"]), 20)
        driven_counts = set()
        for name, h in study.LEVELS.items():
            meta = levels[name]
            self.assertEqual(meta["h_m"], h)
            self.assertLessEqual(meta["max_edge_m"], h + 1e-12)
            self.assertEqual(meta["driven_span_m"], study.WIDTH_M)
            self.assertEqual(meta["points_sha256"],
                             study.EXPECTED_MESHES[name]["points_sha256"])
            self.assertEqual(meta["cells_sha256"],
                             study.EXPECTED_MESHES[name]["cells_sha256"])
            self.assertEqual(meta["nodes"], study.EXPECTED_MESHES[name]["nodes"])
            self.assertEqual(meta["triangles"],
                             study.EXPECTED_MESHES[name]["triangles"])
            driven_counts.add(meta["driven_nodes"])
        # The aligned platen keeps a 20 mm span while the candidate count
        # changes with the mesh: a documented discretization difference.
        self.assertEqual(driven_counts, {5, 7})

    def test_meshes_are_not_nested(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest = study.mesh_manifest(folder, ["baseline", "h-0.020"])
            root = Path(folder)
            coarse = root / manifest["levels"]["h-0.020"]["file"]
            fine = root / manifest["levels"]["baseline"]["file"]
            self.assertNotEqual(coarse.read_bytes(), fine.read_bytes())
            self.assertNotEqual(manifest["levels"]["h-0.020"]["nodes"],
                                manifest["levels"]["baseline"]["nodes"])


class ValidationAndSummaryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_points, cls.base_cells = _load_mesh(study.LEVELS["baseline"])
        cls.coarse_points, cls.coarse_cells = _load_mesh(study.LEVELS["h-0.020"])
        cls.baseline = synthetic_case(
            cls.base_points, cls.base_cells, level="baseline")
        cls.coarse = synthetic_case(
            cls.coarse_points, cls.coarse_cells, level="h-0.020")

    def test_accepts_valid_levels_and_builds_spatial_report(self):
        report = study.build_report({
            "baseline": self.baseline, "h-0.020": self.coarse})
        self.assertEqual(report["refinement_axis"], "spatial_mesh_h")
        self.assertEqual(report["protocol"]["steps"], 20)
        self.assertEqual(report["protocol"]["fractions"], list(study.FRACTIONS))
        self.assertEqual(report["protocol"]["reference_commit"],
                         study.REFERENCE_COMMIT)
        self.assertEqual(
            report["protocol"]["historical_binary_sha256"],
            study.HISTORICAL_BINARY_SHA256)
        self.assertEqual(report["cases"]["baseline"]["n_steps"], 20)
        self.assertEqual(report["cases"]["baseline"]["peak"]["sample"], 18)
        self.assertEqual(report["cases"]["baseline"]["peak"]["force_N"], 220.0)
        self.assertEqual(report["cases"]["h-0.020"]["driven_nodes"], 5)
        self.assertEqual(report["cases"]["baseline"]["driven_nodes"], 7)
        comparison = report["comparisons_vs_baseline"]["h-0.020"]
        self.assertEqual(comparison["peak"]["force_difference_N"], 0.0)
        self.assertEqual(comparison["final"]["max_damage_difference"], 0.0)
        self.assertIn("0.9", comparison["common_fractions"])
        self.assertIn("not compared node by node",
                      " ".join(report["limitations"]))

    def test_requires_baseline(self):
        with self.assertRaisesRegex(ValueError, "baseline"):
            study.build_report({"h-0.020": self.coarse})

    def test_rejects_each_protocol_mutation(self):
        mutations = [
            ("specimen", "specimen"),
            ("method", "direct solver"),
            ("spectral", "spectral"),
            ("bilateral_loading", "unilateral"),
            ("requested_width_m", "platen width"),
            ("h_m", "h does not match"),
            ("driven_nodes", "driven node count"),
            ("driven_span_m", "driven span"),
            ("platen_nodes", "platen nodes"),
            ("geometry_m", "geometry"),
            ("at2", "AT2"),
        ]
        for field, message in mutations:
            with self.subTest(field=field):
                case = copy.deepcopy(self.baseline)
                if field == "specimen":
                    case["specimen"] = "Ep134"
                elif field == "method":
                    case["method"] = "pcg"
                elif field == "spectral":
                    case["spectral"] = False
                elif field == "bilateral_loading":
                    case["bilateral_loading"] = True
                elif field == "requested_width_m":
                    case["requested_width_m"] = 0.03
                elif field == "h_m":
                    case["h_m"] = 0.02
                elif field == "driven_nodes":
                    case["driven_nodes"] += 1
                elif field == "driven_span_m":
                    case["driven_span_m"] = 0.03
                elif field == "platen_nodes":
                    case["platen_nodes"] = case["platen_nodes"][:-1]
                elif field == "geometry_m":
                    case["geometry_m"]["thickness"] *= 1.1
                elif field == "at2":
                    case["at2"][0] *= 1.01
                with self.assertRaisesRegex(ValueError, message):
                    study.validate_case(case, name="case", level="baseline")

    def test_rejects_mesh_grid_and_history_mutations(self):
        # Mesh point reordering preserves geometry but changes the mesh hash.
        case = _swap_first_two_points(copy.deepcopy(self.baseline))
        with self.assertRaisesRegex(ValueError, "mesh points changed"):
            study.validate_case(case, name="case", level="baseline")
        # Reverse cell order: geometry checks pass, hash fails.
        case = copy.deepcopy(self.baseline)
        case["cells"] = list(reversed(case["cells"]))
        with self.assertRaisesRegex(ValueError, "mesh cells changed"):
            study.validate_case(case, name="case", level="baseline")
        # Temporal grid mutation.
        case = copy.deepcopy(self.baseline)
        case["history"][4]["travel_m"] *= 1.001
        with self.assertRaisesRegex(ValueError, "fraction grid"):
            study.validate_case(case, name="case", level="baseline")
        # Drop a step: spatial study must keep the frozen 20 steps.
        case = copy.deepcopy(self.baseline)
        case["history"].pop()
        with self.assertRaisesRegex(ValueError, "20 rows"):
            study.validate_case(case, name="case", level="baseline")
        # Change final travel and scale every row so the travel grid is
        # re-interpreted as the same dimensionless fractions.
        case = copy.deepcopy(self.baseline)
        for row in case["history"]:
            row["travel_m"] *= 1.01
        with self.assertRaisesRegex(ValueError, "final travel"):
            study.validate_case(case, name="case", level="baseline")

        # Energy, residual, damage and contact mutations.
        for mutator, message in (
            (lambda c: c["history"][3].__setitem__(
                "mechanical_residual", 1e-9), "residual criterion"),
            (lambda c: c["history"][3].__setitem__(
                "work_trapezoid_J", c["history"][3]["work_trapezoid_J"] + 1e-6),
             "trapezoidal work"),
            (lambda c: c["history"][3].__setitem__(
                "work_gap_J", c["history"][3]["work_gap_J"] + 1e-6),
             "signed work gap"),
            (lambda c: c["history"][3].__setitem__("tensile_pad_N", -1e-12),
             "tensile pad"),
            (lambda c: c["history"][3].__setitem__("tensile_pad_N", 5.0),
             "tensile pad"),
            (lambda c: c["history"][3].__setitem__("force_imbalance_N", 5.0),
             "force imbalance"),
            (lambda c: c["history"][3].__setitem__(
                "left_N", c["history"][3]["left_N"] + 5.0), "force balance"),
            (lambda c: [
                row.update(fracture_J=row["fracture_J"] * 1.5,
                           work_gap_J=row["work_trapezoid_J"]
                           - row["elastic_J"] - row["fracture_J"] * 1.5)
                for row in c["history"]], "fracture energy"),
            (lambda c: [
                row.update(elastic_J=row["elastic_J"] * 2.0,
                           work_gap_J=row["work_trapezoid_J"]
                           - 2.0 * row["elastic_J"] - row["fracture_J"])
                for row in c["history"][5:]], "elastic energy"),
            (lambda c: c["history"][5].__setitem__(
                "damage", [0.0] * len(c["points"])), "irreversible"),
            (lambda c: c["history"][2]["damage"].pop(), "wrong length"),
            (lambda c: c["history"][2]["damage"].__setitem__(0, 1.1), "outside"),
            (lambda c: c["history"][2].pop("force_N"), "missing force_N"),
        ):
            with self.subTest(message=message):
                case = copy.deepcopy(self.baseline)
                mutator(case)
                with self.assertRaisesRegex(ValueError, message):
                    study.validate_case(case, name="case", level="baseline")

    def test_absolute_energy_gap_and_negative_mutation(self):
        # The synthetic case is coherent but its negative agregate gap is
        # large: the absolute maximum must catch it without rejecting it.
        case = _scale_damage(copy.deepcopy(self.coarse), 1.5)
        summary = study.summarize(
            study.validate_case(case, name="case", level="h-0.020"))
        gaps = [row["work_gap_J"]
                / (row["elastic_J"] + row["fracture_J"])
                for row in case["history"]]
        self.assertTrue(max(gaps) < 0.0)
        self.assertAlmostEqual(
            summary["energy"]["max_gap_rel_stored"], max(map(abs, gaps)))
        self.assertLess(summary["energy"]["max_gap_rel_stored_signed"], 0.0)
        wheel = summary["acceptance"]
        self.assertFalse(wheel["global_gap_within_5pct"])
        self.assertAlmostEqual(
            wheel["max_gap_rel_stored_over_path"], max(map(abs, gaps)))
        study.validate_case(case, name="case", level="h-0.020")

    def test_committed_results_report_absolute_gaps(self):
        report = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
        h20 = report["cases"]["h-0.020"]["energy"]
        baseline = report["cases"]["baseline"]["energy"]
        self.assertAlmostEqual(round(h20["max_gap_rel_stored"] * 100, 3),
                               0.056)
        self.assertLess(h20["max_gap_rel_stored_signed"], 0.0)
        self.assertAlmostEqual(round(baseline["max_gap_rel_stored"] * 100, 3),
                               4.942)
        prepeak = report["cases"]["baseline"]["acceptance"]
        self.assertAlmostEqual(
            round(prepeak["max_gap_rel_stored_before_or_at_peak"] * 100, 3),
            0.046)
        self.assertFalse(
            report["cases"]["h-0.020"]["acceptance"]["peak_at_boundary"] is False)
        self.assertEqual(study.RECOMMENDED_TIMEOUT_S["baseline"], 1500.0)

    def test_run_command_is_frozen_and_locked(self):
        command = study._run_command(
            Path("/tmp/archive.zip"), Path("/tmp/plane"),
            Path("/tmp/out.json"), Path("/tmp/cmp.json"),
            h=0.02, timeout=1500.0)
        locked = study._locked_command(command)
        self.assertEqual(locked[:2], ["flock", "/tmp/catory-heavy.lock"])
        self.assertIn("bending_path.py", " ".join(command))
        self.assertIn("--unilateral", command)
        self.assertIn("--align-pad", command)
        self.assertIn("--specimen", command)
        self.assertIn("--steps", command)
        self.assertIn("--h", command)
        self.assertEqual(command[command.index("--h") + 1], "0.02")
        self.assertEqual(command[command.index("--steps") + 1], "20")
        self.assertEqual(command[command.index("--gc") + 1], repr(study.GC))
        self.assertEqual(
            command[command.index("--travel") + 1], repr(study.TRAVEL_M))

    def test_unknown_level_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown level"):
            study.validate_case(
                copy.deepcopy(self.baseline), name="case", level="fine")


if __name__ == "__main__":
    unittest.main()
