"""Tests stdlib du décodeur GLB, de l'export et de la concordance réelle."""

import fcntl
import hashlib
import json
import math
import shutil
import struct
import sys
import tempfile
import time
import unittest
from itertools import permutations
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ui.glb import glb  # noqa: E402
from ui.glb import run as glb_run  # noqa: E402


TET_POINTS = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
              (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
TET_CELL = [(0, 1, 2, 3)]


def small_box_mesh():
    """Petit maillage T4 construit sans catory (2 x 1 x 1 briques)."""
    xs = [0.0, 0.5, 1.0]
    ys = [0.0, 0.1]
    zs = [0.0, 0.1]
    points = [(x, y, z) for z in zs for y in ys for x in xs]
    cells = []
    steps = (1, 3, 6)
    for k in range(1):
        for j in range(1):
            for i in range(2):
                first = i + j * 3 + k * 6
                for p, q, r in permutations(range(3)):
                    b = first + steps[p]
                    c = b + steps[q]
                    d = c + steps[r]
                    odd = (q - p) % 3 != 1
                    cells.append((first, c, b, d) if odd else (first, b, c, d))
    return points, cells


class SurfaceAndGlbTests(unittest.TestCase):
    def test_tet_surface_outward_volume_and_reversed_cell(self):
        for cell in ((0, 1, 2, 3), (0, 3, 2, 1)):
            used, triangles, volume = glb.surface_mesh(TET_POINTS, [cell])
            self.assertEqual(used, [0, 1, 2, 3])
            self.assertEqual(len(triangles), 4)
            self.assertAlmostEqual(volume, 1.0 / 6.0, places=15)
            surface = glb.surface_mesh(TET_POINTS, [cell])
            self.assertEqual(surface[1], triangles)
        # Orientation extérieure : normale sortante face au centre.
        _used, triangles, _vol = glb.surface_mesh(TET_POINTS, TET_CELL)
        center = (0.25, 0.25, 0.25)
        for i, j, k in triangles:
            p0, p1, p2 = (TET_POINTS[index] for index in (i, j, k))
            normal = ((p1[1] - p0[1]) * (p2[2] - p0[2])
                      - (p1[2] - p0[2]) * (p2[1] - p0[1]),
                      (p1[2] - p0[2]) * (p2[0] - p0[0])
                      - (p1[0] - p0[0]) * (p2[2] - p0[2]),
                      (p1[0] - p0[0]) * (p2[1] - p0[1])
                      - (p1[1] - p0[1]) * (p2[0] - p0[0]))
            centroid = tuple((p0[a] + p1[a] + p2[a]) / 3.0 for a in range(3))
            outward = tuple(centroid[a] - center[a] for a in range(3))
            self.assertGreater(sum(normal[a] * outward[a] for a in range(3)), 0.0)
        self.assertGreater(glb.signed_volume(TET_POINTS, triangles), 0.0)

    def test_box_surface_counts_and_volume(self):
        points, cells = small_box_mesh()
        used, triangles, volume = glb.surface_mesh(points, cells)
        self.assertEqual(len(used), len(points))
        self.assertEqual(len(triangles), 20)
        self.assertAlmostEqual(volume, 1.0 * 0.1 * 0.1, places=15)
        surface_points = [glb.to_gltf(points[node]) for node in used]
        self.assertAlmostEqual(
            glb.signed_volume(surface_points, triangles), volume, places=12)

    def test_surface_rejects_invalid_mesh(self):
        with self.assertRaises(glb.GlbError):
            glb.surface_mesh([], [])
        with self.assertRaises(glb.GlbError):
            glb.surface_mesh([(0.0, 0.0, 0.0)] * 4, [(0, 1, 2, 3)])
        with self.assertRaises(glb.GlbError):
            glb.surface_mesh(TET_POINTS, [(0, 1, 2, 4)])
        bad = list(TET_POINTS)
        bad[0] = (math.nan, 0.0, 0.0)
        with self.assertRaises(glb.GlbError):
            glb.surface_mesh(bad, TET_CELL)
        # Face partagée par trois tétraèdres : maillage non conforme.
        points = TET_POINTS + [(0.0, 0.0, -1.0)]
        with self.assertRaises(glb.GlbError):
            glb.surface_mesh(points, [TET_CELL[0], (0, 2, 1, 4), (0, 1, 2, 4)])

    def test_axes_rotation_is_proper_and_invertible(self):
        point = (0.25, -0.3, 0.7)
        converted = glb.to_gltf(point)
        self.assertEqual(converted, (0.25, 0.7, 0.3))
        self.assertEqual(glb.from_gltf(converted), point)

    def test_static_glb_roundtrip_structure_and_bounds(self):
        used, triangles, _volume = glb.surface_mesh(TET_POINTS, TET_CELL)
        positions = [glb.to_gltf(TET_POINTS[node]) for node in used]
        metadata = {"units": "m", "amplification": 100.0}
        payload = glb.encode_static_glb(
            "tet", positions, triangles, metadata,
            extras={"catory_nodes": used})
        header = struct.unpack_from("<4sII", payload, 0)
        self.assertEqual(header[0], b"glTF")
        self.assertEqual(header[1], 2)
        self.assertEqual(header[2], len(payload))
        self.assertEqual(len(payload) % 4, 0)
        decoded = glb.decode_static_glb(payload)
        self.assertEqual(decoded["positions"], [tuple(
            struct.unpack("<3f", struct.pack("<3f", *p))[0:3]) for p in positions])
        self.assertEqual(decoded["triangles"], triangles)
        document = decoded["document"]
        self.assertEqual(document["accessors"][0]["componentType"], 5126)
        self.assertEqual(document["accessors"][1]["componentType"], 5125)
        self.assertEqual(document["asset"]["extras"], metadata)
        self.assertEqual(document["nodes"][0]["extras"]["catory_nodes"], used)
        self.assertAlmostEqual(decoded["signed_volume_m3"], 1.0 / 6.0, places=6)

    def test_morph_glb_roundtrip_and_step_timeline(self):
        used, triangles, _volume = glb.surface_mesh(TET_POINTS, TET_CELL)
        base = [glb.to_gltf(TET_POINTS[node]) for node in used]
        targets = [
            [(value[0] * 0.1, value[1] * 0.0, value[2] * 0.0) for value in base],
            [(value[0] * 0.2, value[1] * 0.0, value[2] * 0.0) for value in base],
        ]
        payload = glb.encode_morph_glb(
            "tet-morph", base, targets, triangles, {"units": "m"},
            [0.0, 1.0, 2.0],
            [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
        decoded = glb.decode_morph_glb(payload)
        self.assertEqual(len(decoded["targets"]), 2)
        self.assertEqual(decoded["timeline"], [
            {"time_s": 0.0, "weights": (1.0, 0.0)},
            {"time_s": 1.0, "weights": (0.0, 1.0)},
            {"time_s": 2.0, "weights": (0.0, 1.0)},
        ])
        with self.assertRaises(glb.GlbError):
            glb.encode_morph_glb(
                "bad", base, targets, triangles, {}, [0.0],
                [[1.0, 0.0]])
        self.assertEqual(decoded["document"]["animations"][0]["samplers"][0]
                         ["interpolation"], "STEP")
        self.assertEqual(decoded["document"]["nodes"][0]["weights"], [1.0, 0.0])
        self.assertGreater(decoded["signed_volume_m3"], 0.0)

    def test_encoder_rejects_non_finite_and_decoder_rejects_corruption(self):
        used, triangles, _volume = glb.surface_mesh(TET_POINTS, TET_CELL)
        positions = [glb.to_gltf(TET_POINTS[node]) for node in used]
        with self.assertRaises(glb.GlbError):
            glb.encode_static_glb(
                "bad", [(math.nan, 0.0, 0.0)] + positions[1:], triangles, {})
        with self.assertRaises(glb.GlbError):
            glb.encode_static_glb(
                "bad", positions, [(0, 1, 9)], {})
        good = glb.encode_static_glb("ok", positions, triangles, {})
        with self.assertRaises(glb.GlbError):
            glb.decode_glb(good[:-4])
        with self.assertRaises(glb.GlbError):
            glb.decode_glb(b"nope" + good[4:])
        tampered = good.replace(b'"componentType":5125',
                                 b'"componentType":5123')
        self.assertNotEqual(tampered, good)
        with self.assertRaises(glb.GlbError):
            glb.decode_static_glb(tampered)
        # JSON valide mais indice hors bornes : reconstruit un GLB minimal.
        doc = json.loads(good[20:20 + struct.unpack_from("<I", good, 12)[0]].decode())
        doc["accessors"][1]["count"] = 3
        bin_offset = 20 + struct.unpack_from("<I", good, 12)[0] + 8
        bin_payload = good[bin_offset:]
        for view in doc["bufferViews"]:
            if view.get("target") == 34963:
                payload = struct.pack("<3I", 0, 1, 99)
                start = view["byteOffset"]
                bin_payload = (bin_payload[:start] + payload
                               + bin_payload[start + len(payload):])
        bad = glb._finish_glb(doc, bin_payload)
        with self.assertRaises(glb.GlbError):
            glb.decode_static_glb(bad)


class ExportSyntheticTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(prefix="catory-glb-test-"))
        self.addCleanup(shutil.rmtree, self.temp, ignore_errors=True)

    def test_build_exports_static_morph_and_proof(self):
        points, cells = small_box_mesh()
        count = len(points)
        states = []
        for index, amplitude in enumerate((0.0, 0.005, 0.01)):
            displacement = [[amplitude * point[0], 0.0, 0.0]
                            for point in points]
            states.append({
                "id": f"state-{index}",
                "label": f"État {index}",
                "traction_pa": 1e6 * (index + 1),
                "applied_force_n": 1e4,
                "displacement": displacement,
                "max_displacement_m": max(row[0] for row in displacement),
                "iterations": 10,
                "residual": 1e-12,
                "reaction_sum_x_n": -1e4,
            })
        output = self.temp / "out"
        proof = glb_run.build_exports(
            points, cells, states, output, amplification=10.0)
        self.assertEqual(proof["amplification"]["factor"], 10.0)
        self.assertEqual(len(proof["states"]), 3)
        self.assertTrue((output / "proof.json").exists())
        for report in proof["states"]:
            path = output / report["file"]
            payload = path.read_bytes()
            self.assertEqual(len(payload), report["bytes"])
            self.assertEqual(
                hashlib.sha256(payload).hexdigest(), report["sha256"])
            decoded = glb.decode_static_glb(payload)
            self.assertEqual(
                decoded["document"]["asset"]["extras"]["amplification"], 10.0)
            self.assertLess(report["glb_float32_max_abs_error_m"], 1e-6)
        animation = output / proof["animation"]["file"]
        decoded = glb.decode_morph_glb(animation.read_bytes())
        self.assertEqual(len(decoded["targets"]), 3)
        self.assertEqual(len(decoded["timeline"]), 4)
        self.assertEqual(
            [step["weights"] for step in decoded["timeline"]],
            [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
             (0.0, 0.0, 1.0), (0.0, 0.0, 1.0)])
        self.assertEqual(decoded["timeline"][3], {
            "time_s": 3.0, "weights": (0.0, 0.0, 1.0)})
        self.assertEqual(proof["animation"]["hold_interval_s"], [2.0, 3.0])
        self.assertEqual(
            decoded["document"]["asset"]["extras"]["hold_last_state_s"],
            [2.0, 3.0])
        # Base = référence Catory transformée en glTF Y-up.
        self.assertEqual(
            decoded["positions"][0],
            tuple(struct.unpack("<3f", struct.pack("<3f", *glb.to_gltf(points[0])))))
        saved = json.loads((output / "proof.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["format"], "catory-glb-proof-1")

    def test_build_exports_rejects_bad_inputs_without_partial_proof(self):
        points, cells = small_box_mesh()
        displacement = [[0.0, 0.0, 0.0] for _ in points]
        state = {"id": "state-0", "displacement": displacement}
        output = self.temp / "bad"
        cases = [
            (points, cells, [state], 0.0),
            (points, cells, [state], math.nan),
            (points, cells, [], 100.0),
            (points, cells, [{"id": "x", "displacement": displacement[:-1]}], 100.0),
            (points, cells, [{"id": "bad id", "displacement": displacement}], 100.0),
        ]
        for case_points, case_cells, states, amplification in cases:
            with self.assertRaises(glb_run.ExportError):
                glb_run.build_exports(
                    case_points, case_cells, states, output,
                    amplification=amplification)
            self.assertFalse(output.exists())

    def test_invalid_late_state_publishes_nothing_and_preserves_existing(self):
        points, cells = small_box_mesh()
        good = {"id": "state-0",
                "displacement": [[0.001 * point[0], 0.0, 0.0]
                                 for point in points]}
        bad = {"id": "state-1",
               "displacement": [[math.nan, 0.0, 0.0] for _ in points]}
        fresh = self.temp / "fresh"
        with self.assertRaises(glb_run.ExportError):
            glb_run.build_exports(
                points, cells, [good, bad], fresh, amplification=10.0)
        self.assertFalse(fresh.exists())

        existing = self.temp / "existing"
        existing.mkdir()
        sentinel = existing / "solid-tension-state-0.glb"
        sentinel.write_bytes(b"ANCIEN")
        old_proof = existing / "proof.json"
        old_proof.write_bytes(b"ANCIEN PROOF")
        with self.assertRaises(glb_run.ExportError):
            glb_run.build_exports(
                points, cells, [good, bad], existing, amplification=10.0)
        self.assertEqual(sentinel.read_bytes(), b"ANCIEN")
        self.assertEqual(old_proof.read_bytes(), b"ANCIEN PROOF")
        self.assertEqual(sorted(path.name for path in existing.iterdir()),
                         ["proof.json", "solid-tension-state-0.glb"])

    def test_cli_output_option_and_positional_alias(self):
        destination = self.temp / "cli-out"
        with mock.patch.object(
                glb_run, "export_solid_tension",
                return_value=({}, [])) as fake:
            code = glb_run.main(
                ["--output", str(destination), "--amplification", "10"])
        self.assertEqual(code, 0)
        self.assertEqual(fake.call_args.args[0], str(destination))
        self.assertEqual(fake.call_args.kwargs["amplification"], 10.0)
        with mock.patch.object(
                glb_run, "export_solid_tension",
                return_value=({}, [])) as fake:
            code = glb_run.main([str(destination)])
        self.assertEqual(code, 0)
        self.assertEqual(fake.call_args.args[0], str(destination))
        with self.assertRaises(SystemExit) as caught:
            with mock.patch("sys.stderr"):
                glb_run.main(["--output", str(destination), str(destination)])
        self.assertEqual(caught.exception.code, 2)

    def test_heavy_lock_busy_refusal_and_release(self):
        lock_path = self.temp / "heavy.lock"
        lock_path.touch()
        holder = open(lock_path, "a+", encoding="utf-8")
        try:
            fcntl.flock(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            started = time.monotonic()
            with self.assertRaises(glb_run.ExportBusy):
                with glb_run.heavy_lock(lock_path=lock_path, timeout=0.15):
                    self.fail("verrou occupé accepté")
            self.assertLess(time.monotonic() - started, 1.0)
            self.assertTrue(lock_path.exists())
        finally:
            fcntl.flock(holder.fileno(), fcntl.LOCK_UN)
            holder.close()
        with glb_run.heavy_lock(lock_path=lock_path, timeout=0.5) as waited:
            self.assertGreaterEqual(waited, 0.0)
        self.assertTrue(lock_path.exists())


class RealSolveTests(unittest.TestCase):
    """Concordance avec les vrais calculs Blood solid via l'API catory."""

    @classmethod
    def setUpClass(cls):
        cls.temp = Path(tempfile.mkdtemp(prefix="catory-glb-real-"))
        cls.addClassCleanup(shutil.rmtree, cls.temp, ignore_errors=True)
        cls.output = cls.temp / "out"
        cls.proof, cls.states = glb_run.export_solid_tension(
            cls.output, amplification=100.0, timeout=3600.0)

    def test_real_proof_sources_and_solver_concordance_before_conversion(self):
        proof = self.proof
        self.assertEqual(proof["source"]["file"],
                         "python/examples/solid_tension.py")
        self.assertEqual(proof["amplification"]["factor"], 100.0)
        self.assertEqual(proof["mesh"]["surface_triangles"], 176)
        self.assertEqual(proof["mesh"]["surface_vertices"], 90)
        self.assertAlmostEqual(
            proof["mesh"]["reference_volume_m3"], 1.0 * 0.1 * 0.1, places=12)
        self.assertEqual(len(self.states), 3)
        for state, report in zip(self.states, proof["states"]):
            elongation = max(abs(vector[0]) for vector in state["displacement"])
            exact = state["exact_max_elongation_m"]
            self.assertAlmostEqual(elongation, exact, places=12)
            self.assertLess(
                report["solver_abs_error_vs_exact_max_elongation_m"], 1e-12)
            self.assertAlmostEqual(
                state["reaction_sum_x_n"], -state["applied_force_n"], delta=1e-4)
            # Contraction latérale exacte uy(y=0.1) = -nu sigma y / E.
            max_y = max(points[1] for points in glb_run.make_mesh().points)
            for node, point in enumerate(glb_run.make_mesh().points):
                if point[0] == 1.0 and point[1] == max_y:
                    expected_uy = -glb_run.POISSON * state["traction_pa"] * max_y / glb_run.YOUNG_PA
                    self.assertAlmostEqual(
                        state["displacement"][node][1], expected_uy, places=12)
                    break

    def test_static_and_morph_glb_concordance_after_float32_conversion(self):
        proof = self.proof
        points, cells = (lambda mesh: (
            [tuple(p) for p in mesh.points],
            [tuple(c) for c in mesh.cells]))(glb_run.make_mesh())
        used, triangles, _volume = glb.surface_mesh(points, cells)
        reference = [glb.to_gltf(points[node]) for node in used]
        for state, report in zip(self.states, proof["states"]):
            data = (self.output / report["file"]).read_bytes()
            self.assertEqual(
                hashlib.sha256(data).hexdigest(), report["sha256"])
            decoded = glb.decode_static_glb(data)
            expected = []
            for local, node in enumerate(used):
                delta = glb.to_gltf(state["displacement"][node])
                expected.append(tuple(
                    reference[local][axis] + 100.0 * delta[axis]
                    for axis in range(3)))
            max_abs = max(
                abs(got[axis] - want[axis])
                for got, want in zip(decoded["positions"], expected)
                for axis in range(3))
            self.assertLess(max_abs, 1e-6)
            self.assertGreater(decoded["signed_volume_m3"], 0.0)
            self.assertEqual(decoded["document"]["accessors"][0]
                             ["componentType"], 5126)
            self.assertEqual(decoded["document"]["accessors"][1]
                             ["componentType"], 5125)
        animation = glb.decode_morph_glb(
            (self.output / proof["animation"]["file"]).read_bytes())
        self.assertEqual(animation["document"]["animations"][0]["samplers"][0]
                         ["interpolation"], "STEP")
        self.assertFalse(proof["animation"]["physical_interpolation_claimed"])
        # Base non déformée en mètres, cibles amplifiées.
        for got, want in zip(animation["positions"], reference):
            for axis in range(3):
                self.assertAlmostEqual(got[axis], want[axis], places=6)
        self.assertGreater(animation["signed_volume_m3"], 0.0)
        self.assertAlmostEqual(
            animation["signed_volume_m3"], 0.01, places=6)
        self.assertEqual(len(animation["timeline"]), 4)
        expected_times = [0.0, 1.0, 2.0, 3.0]
        expected_weights = [
            (1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0), (0.0, 0.0, 1.0),
        ]
        for index, step in enumerate(animation["timeline"]):
            self.assertEqual(step["time_s"], expected_times[index])
            self.assertEqual(step["weights"], expected_weights[index])
        self.assertEqual(proof["animation"]["hold_interval_s"], [2.0, 3.0])
        self.assertEqual(
            animation["document"]["asset"]["extras"]["hold_last_state_s"],
            [2.0, 3.0])
        # L'état 100 MPa reste affiché sur tout l'intervalle STEP [2, 3] s.
        saved = json.loads(
            (self.output / "proof.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["mesh"]["reference_volume_m3"],
                         proof["mesh"]["reference_volume_m3"])
        self.assertIn("rss_self_kib", saved["memory"])
        self.assertIn("total_seconds", saved["timing"])


if __name__ == "__main__":
    unittest.main()
