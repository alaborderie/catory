"""HTTP and real-computation tests for the local Catory adapter."""

import http.client
import json
import math
import shutil
import sys
import tempfile
import threading
import time
import unittest
from html.parser import HTMLParser
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ui import examples, server, solver  # noqa: E402

import catory  # noqa: E402  (path prepared by ui.examples)


class ServerFixture:
    """Run a CatoryServer on an ephemeral loopback port with static assets."""

    def __init__(self, static_dir, solver_fn=None):
        self.httpd = server.create_server(
            "127.0.0.1", 0, static_dir=static_dir, solver_fn=solver_fn,
            quiet=True)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(
            target=self.httpd.serve_forever, kwargs={"poll_interval": 0.01},
            daemon=True)
        self.thread.start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            response = conn.getresponse()
            data = response.read()
            return response.status, dict(response.getheaders()), data
        finally:
            conn.close()

    def raw_request(self, method, path, headers):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            conn.putrequest(method, path, skip_host=True,
                            skip_accept_encoding=True)
            for key, value in headers:
                conn.putheader(key, value)
            conn.endheaders()
            response = conn.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            conn.close()


class BaseHTTPTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = Path(tempfile.mkdtemp(prefix="catory-ui-test-"))
        static = cls.temp / "static"
        assets = static / "assets"
        assets.mkdir(parents=True)
        (static / "index.html").write_text(
            "<!doctype html><title>Catory</title><div id=app></div>\n",
            encoding="utf-8")
        (assets / "app.js").write_text("console.log('catory');\n", encoding="utf-8")
        (assets / "style.css").write_text("body{margin:0}\n", encoding="utf-8")
        (cls.temp / "secret.txt").write_text("DO_NOT_SERVE\n", encoding="utf-8")
        try:
            (assets / "leak.txt").symlink_to(cls.temp / "secret.txt")
        except OSError:
            pass
        cls.static = static
        cls.lock_dir = Path(tempfile.mkdtemp(prefix="catory-ui-lock-"))
        cls.lock_patch = mock.patch.object(
            solver, "HEAVY_LOCK", cls.lock_dir / "heavy.lock")
        cls.lock_patch.start()
        cls.fixture = ServerFixture(static)

    @classmethod
    def tearDownClass(cls):
        cls.fixture.close()
        cls.lock_patch.stop()
        shutil.rmtree(cls.temp, ignore_errors=True)
        shutil.rmtree(cls.lock_dir, ignore_errors=True)

    def get(self, path, headers=None):
        status, response_headers, data = self.fixture.request(
            "GET", path, headers=headers)
        return status, response_headers, data

    def post_json(self, payload, headers=None):
        body = json.dumps(payload).encode("utf-8")
        base = {"Content-Type": "application/json"}
        base.update(headers or {})
        return self.fixture.request("POST", "/api/solve", body=body, headers=base)


def decode_json(testcase, data):
    try:
        return json.loads(data.decode("utf-8"))
    except Exception as error:  # noqa: BLE001
        testcase.fail(f"invalid JSON response: {error!r}: {data[:200]!r}")


class ExamplesTests(BaseHTTPTest):
    def test_examples_contract(self):
        status, headers, data = self.get("/api/examples")
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("Content-Type"),
                         "application/json; charset=utf-8")
        payload = decode_json(self, data)
        self.assertEqual(set(payload), {"examples"})
        entries = payload["examples"]
        self.assertIsInstance(entries, list)
        self.assertEqual([entry["id"] for entry in entries],
                         [examples.ELASTIC_ID, examples.DAMAGE_ID])
        seen = set()
        for entry in entries:
            self.assertEqual(set(entry), {
                "id", "title", "description", "load_um", "min_um", "max_um",
                "nodes", "cells"})
            self.assertIsInstance(entry["id"], str)
            self.assertNotIn(entry["id"], seen)
            seen.add(entry["id"])
            self.assertTrue(entry["title"])
            self.assertTrue(entry["description"])
            for key in ("load_um", "min_um", "max_um"):
                self.assertIsInstance(entry[key], (int, float))
                self.assertNotIsInstance(entry[key], bool)
                self.assertTrue(math.isfinite(entry[key]))
                self.assertGreater(entry[key], 0.0)
            self.assertLessEqual(entry["min_um"], entry["load_um"])
            self.assertLessEqual(entry["load_um"], entry["max_um"])
            nodes = entry["nodes"]
            cells = entry["cells"]
            self.assertGreater(len(nodes), 2)
            self.assertGreater(len(cells), 0)
            for node in nodes:
                self.assertEqual(len(node), 2)
                for coordinate in node:
                    self.assertIsInstance(coordinate, (int, float))
                    self.assertTrue(math.isfinite(coordinate))
                    self.assertGreaterEqual(coordinate, 0.0)
                    self.assertLessEqual(coordinate, 1000.0)
            self.assertEqual(min(point[0] for point in nodes), 0.0)
            self.assertEqual(max(point[0] for point in nodes), 1000.0)
            for cell in cells:
                self.assertGreaterEqual(len(cell), 3)
                for index in cell:
                    self.assertIsInstance(index, int)
                    self.assertNotIsInstance(index, bool)
                    self.assertGreaterEqual(index, 0)
                    self.assertLess(index, len(nodes))

    def test_examples_reject_query(self):
        status, _headers, data = self.get("/api/examples?x=1")
        self.assertEqual(status, 400)
        self.assertIn("error", decode_json(self, data))

    def test_example_descriptions_state_actual_conditions(self):
        entries = examples.public_examples()["examples"]
        for entry in entries:
            description = entry["description"]
            self.assertIn("contraintes planes", description.lower())
            self.assertIn("σzz = 0", description)
            self.assertIn("bord droit (xmax)", description)
            self.assertIn("bord gauche (xmin) : ux = 0", description)
            self.assertIn("nœud 0", description)
            self.assertIn("uy = 0", description)


class RealSolveTests(BaseHTTPTest):
    def test_elastic_real_units_and_analytic_force(self):
        status, headers, data = self.post_json(
            {"id": examples.ELASTIC_ID, "load_um": 120.0})
        self.assertEqual(status, 200, data)
        self.assertEqual(headers.get("Content-Type"),
                         "application/json; charset=utf-8")
        payload = decode_json(self, data)
        self.assertEqual(set(payload), {"frames"})
        frames = payload["frames"]
        self.assertEqual(len(frames), 4)
        entries = examples.public_examples()["examples"]
        elastic = entries[0]
        node_count = len(elastic["nodes"])
        right_nodes = {index for index, (x, _y) in enumerate(elastic["nodes"])
                       if x == 1000.0}
        levels = [30.0, 60.0, 90.0, 120.0]
        for frame, level in zip(frames, levels):
            self.assertEqual(set(frame), {
                "displacement_um", "force_n", "u_um", "damage"})
            self.assertAlmostEqual(frame["displacement_um"], level, places=9)
            self.assertIsNone(frame["damage"])
            self.assertEqual(len(frame["u_um"]), node_count)
            for ux, uy in frame["u_um"]:
                self.assertTrue(math.isfinite(ux) and math.isfinite(uy))
            for index in right_nodes:
                self.assertAlmostEqual(frame["u_um"][index][0], level, places=6)
            for index, (x, _y) in enumerate(elastic["nodes"]):
                if x == 0.0:
                    self.assertAlmostEqual(frame["u_um"][index][0], 0.0, places=9)
            # E A / L = 210 GPa * 0.2 m * 0.01 m / 1 m = 420 MN/m.
            expected_force = 420e6 * level * 1e-6
            self.assertGreater(frame["force_n"], 0.0)
            self.assertAlmostEqual(
                frame["force_n"], expected_force,
                delta=abs(expected_force) * 1e-9)

    def test_damage_real_progressive_and_softening(self):
        status, _headers, data = self.post_json(
            {"id": examples.DAMAGE_ID, "load_um": 300.0})
        self.assertEqual(status, 200, data)
        frames = decode_json(self, data)["frames"]
        self.assertEqual(len(frames), 4)
        entries = examples.public_examples()["examples"]
        damage_entry = entries[1]
        node_count = len(damage_entry["nodes"])
        right_nodes = {index for index, (x, _y) in enumerate(damage_entry["nodes"])
                       if x == 1000.0}
        max_damages = []
        forces = []
        for frame, level in zip(frames, [75.0, 150.0, 225.0, 300.0]):
            self.assertEqual(set(frame), {
                "displacement_um", "force_n", "u_um", "damage"})
            self.assertAlmostEqual(frame["displacement_um"], level, places=9)
            self.assertIsInstance(frame["damage"], list)
            self.assertEqual(len(frame["damage"]), node_count)
            self.assertEqual(len(frame["u_um"]), node_count)
            for value in frame["damage"]:
                self.assertTrue(math.isfinite(value))
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)
            for ux, uy in frame["u_um"]:
                self.assertTrue(math.isfinite(ux) and math.isfinite(uy))
            for index in right_nodes:
                self.assertAlmostEqual(frame["u_um"][index][0], level, places=6)
            for index, (x, _y) in enumerate(damage_entry["nodes"]):
                if x == 0.0:
                    self.assertAlmostEqual(frame["u_um"][index][0], 0.0, places=9)
            self.assertAlmostEqual(frame["u_um"][0][1], 0.0, places=9)
            self.assertGreater(frame["force_n"], 0.0)
            self.assertTrue(math.isfinite(frame["force_n"]))
            max_damages.append(max(frame["damage"]))
            forces.append(frame["force_n"])
        # Real evolving damage over every step, then softening.
        self.assertTrue(all(b > a for a, b in zip(max_damages, max_damages[1:])),
                        max_damages)
        self.assertGreater(max_damages[0], 0.01)
        self.assertGreater(max_damages[-1], 0.2)
        self.assertLess(forces[-1], max(forces))
        # Damage history is irreversible node by node.
        for previous, current in zip(frames, frames[1:]):
            for old, new in zip(previous["damage"], current["damage"]):
                self.assertGreaterEqual(new, old)

    def test_damage_matches_direct_catory_solve(self):
        status, _headers, data = self.post_json(
            {"id": examples.DAMAGE_ID, "load_um": 240.0})
        self.assertEqual(status, 200, data)
        frames = decode_json(self, data)["frames"]
        mesh = examples.mesh_for(examples.DAMAGE_ID)
        model = catory.PlaneModel(
            mesh, examples.DAMAGE_YOUNG, examples.DAMAGE_POISSON,
            examples.DAMAGE_THICKNESS, at2=examples.DAMAGE_LAW,
            fractions=examples.STEPS)
        model.fix("xmin", ux=0.0)
        model.fix(0, uy=0.0)
        model.fix("xmax", ux=240e-6)
        direct = model.solve()
        driven = set(mesh.nodes("xmax"))
        for fraction, record, frame in zip(
                examples.STEPS, direct.fraction_history, frames):
            nodes = sorted(record.nodes, key=lambda node: node.node)
            expected_force = abs(sum(nodes[i].rx_N for i in driven))
            expected_damage = [node.damage for node in nodes]
            expected_u = [[node.ux_m * 1e6, node.uy_m * 1e6] for node in nodes]
            self.assertAlmostEqual(
                frame["force_n"], expected_force, delta=abs(expected_force) * 1e-12)
            for got, want in zip(frame["damage"], expected_damage):
                self.assertAlmostEqual(got, want, places=12)
            for got_pair, want_pair in zip(frame["u_um"], expected_u):
                self.assertAlmostEqual(got_pair[0], want_pair[0], places=9)
                self.assertAlmostEqual(got_pair[1], want_pair[1], places=9)
            self.assertAlmostEqual(
                frame["displacement_um"], 240.0 * fraction, places=9)

    def test_damage_lower_bound_load(self):
        status, _headers, data = self.post_json(
            {"id": examples.DAMAGE_ID, "load_um": 20.0})
        self.assertEqual(status, 200, data)
        frames = decode_json(self, data)["frames"]
        self.assertEqual(len(frames), 4)
        self.assertAlmostEqual(frames[-1]["displacement_um"], 20.0, places=9)

    def test_origins_and_hosts(self):
        port = self.fixture.port
        # Valid explicit same origin and localhost Host.
        status, _h, _d = self.get(
            "/api/examples", headers={"Origin": f"http://127.0.0.1:{port}"})
        self.assertEqual(status, 200)
        status, _h, _d = self.get(
            "/api/examples", headers={"Host": f"localhost:{port}"})
        self.assertEqual(status, 200)
        for headers in (
            {"Host": "evil.example"},
            {"Host": f"127.0.0.1:{port + 1}"},
            {"Origin": "http://evil.example"},
            {"Origin": "null"},
            {"Origin": f"http://127.0.0.1:{port + 1}"},
            {"Origin": "https://127.0.0.1:" + str(port)},
        ):
            status, _h, data = self.get("/api/examples", headers=headers)
            self.assertEqual(status, 403, (headers, data))
            self.assertIn("error", decode_json(self, data))
        status, _h, data = self.fixture.raw_request(
            "GET", "/api/examples",
            [("Host", "evil.example"), ("Host", f"127.0.0.1:{port}")])
        self.assertEqual(status, 403, data)


class ErrorTests(BaseHTTPTest):
    def assert_error(self, status, data, expected_status, fragment=None):
        self.assertEqual(status, expected_status, data)
        payload = decode_json(self, data)
        self.assertEqual(set(payload), {"error"})
        self.assertIsInstance(payload["error"], str)
        self.assertTrue(payload["error"])
        if fragment:
            self.assertIn(fragment, payload["error"].lower())

    def test_invalid_json_and_shapes(self):
        cases = [
            (b"{", 400),
            (b"[]", 400),
            (b"null", 400),
            (b'"text"', 400),
            (b"", 400),
            (b'{"id":"elastic-strip","load_um":100} extra', 400),
            (b'{"id":"elastic-strip","load_um":NaN}', 400),
            (b'{"id":"elastic-strip","load_um":Infinity}', 400),
            (b'{"id":"elastic-strip","load_um":1e999}', 400),
            (b'{"id":"elastic-strip","id":"elastic-strip","load_um":100}', 400),
            (b'{"id":"elastic-strip"}', 400),
            (b'{"id":"elastic-strip","load_um":100,"extra":1}', 400),
            (b'{"id":1,"load_um":100}', 400),
            (b'{"id":"unknown","load_um":100}', 400),
            (b'{"id":"elastic-strip","load_um":"100"}', 400),
            (b'{"id":"elastic-strip","load_um":true}', 400),
            (b'{"id":"elastic-strip","load_um":null}', 400),
            (b'{"id":"elastic-strip","load_um":-1}', 400),
            (b'{"id":"elastic-strip","load_um":9}', 400),
            (b'{"id":"elastic-strip","load_um":501}', 400),
            (b'{"id":"at2-strip","load_um":301}', 400),
            (b'{"id":"at2-strip","load_um":19.9}', 400),
        ]
        for body, expected in cases:
            status, _headers, data = self.fixture.request(
                "POST", "/api/solve", body=body,
                headers={"Content-Type": "application/json"})
            self.assert_error(status, data, expected)

    def test_content_type_and_methods(self):
        status, _h, data = self.fixture.request(
            "POST", "/api/solve", body=b'{"id":"elastic-strip","load_um":100}',
            headers={"Content-Type": "text/plain"})
        self.assert_error(status, data, 415)
        status, _h, data = self.fixture.request(
            "POST", "/api/solve", body=b'{"id":"elastic-strip","load_um":100}',
            headers={"Content-Type": "application/json; charset=utf-8"})
        self.assertEqual(status, 200, data)
        status, _h, data = self.get("/api/solve")
        self.assert_error(status, data, 405)
        status, _h, data = self.get("/api/unknown")
        self.assert_error(status, data, 404)
        status, _h, data = self.fixture.request(
            "POST", "/api/unknown", body=b"{}",
            headers={"Content-Type": "application/json"})
        self.assert_error(status, data, 404)
        status, _h, data = self.fixture.request("DELETE", "/api/solve")
        self.assert_error(status, data, 405)

    def test_oversized_body_rejected(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.fixture.port, timeout=15)
        try:
            conn.putrequest("POST", "/api/solve")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", str(server.MAX_BODY_BYTES + 1))
            conn.endheaders()
            response = conn.getresponse()
            data = response.read()
            self.assert_error(response.status, data, 413)
        finally:
            conn.close()

    def test_invalid_content_length_is_400_json(self):
        port = self.fixture.port
        for value in ("²", "1²", "-1", "+1", "1.0", "1 2"):
            status, headers, data = self.fixture.raw_request(
                "POST", "/api/solve",
                [("Host", f"127.0.0.1:{port}"),
                 ("Content-Type", "application/json"),
                 ("Content-Length", value)])
            self.assert_error(status, data, 400)
            self.assertEqual(headers.get("Content-Type"),
                             "application/json; charset=utf-8")

    def test_unknown_methods_return_json_errors(self):
        port = self.fixture.port
        status, headers, data = self.fixture.request(
            "PROPFIND", "/api/solve",
            headers={"Host": f"127.0.0.1:{port}"})
        self.assert_error(status, data, 405)
        self.assertEqual(headers.get("Content-Type"),
                         "application/json; charset=utf-8")
        status, headers, data = self.fixture.request(
            "BREW", "/api/solve",
            headers={"Host": f"127.0.0.1:{port}"})
        self.assert_error(status, data, 501)
        self.assertEqual(headers.get("Content-Type"),
                         "application/json; charset=utf-8")

    def test_invalid_static_paths(self):
        for path in (
            "/../secret.txt",
            "/assets/../../secret.txt",
            "/%2e%2e/secret.txt",
            "/assets/%2e%2e/%2e%2e/secret.txt",
            "/assets/..%2f..%2fsecret.txt",
            "/assets/%5c..%5csecret.txt",
            "/assets/leak.txt",
            "/.env",
            "/assets/",
            "/assets/no-such.js",
            "/assets/app.js%00.png",
        ):
            status, _headers, data = self.get(path)
            self.assertIn(status, (400, 404), (path, status, data))
            self.assertNotIn(b"DO_NOT_SERVE", data)
            self.assertNotIn(b"secret", data.lower())

    def test_static_serving_and_methods(self):
        status, headers, data = self.get("/")
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("Content-Type"),
                         "text/html; charset=utf-8")
        self.assertIn(b"<div id=app>", data)
        status, headers, data = self.get("/assets/app.js")
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("Content-Type"),
                         "text/javascript; charset=utf-8")
        status, _headers, data = self.get("/assets/style.css")
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("X-Content-Type-Options"), "nosniff")
        status, _headers, data = self.fixture.request("POST", "/", body=b"",
                                                      headers={"Content-Length": "0"})
        self.assert_error(status, data, 405)
        status, _headers, data = self.fixture.request("HEAD", "/")
        self.assertEqual(status, 200)
        self.assertEqual(data, b"")


class _AssetParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.assets = []

    def handle_starttag(self, tag, attrs):
        values = {key.lower(): value for key, value in attrs}
        if tag == "link" and values.get("href"):
            rels = (values.get("rel") or "").lower().split()
            if "stylesheet" in rels:
                self.assets.append(("css", values["href"]))
        elif tag == "script" and values.get("src"):
            self.assets.append(("js", values["src"]))


class RealStaticAssetTests(unittest.TestCase):
    def test_real_index_referenced_assets_are_served(self):
        static = REPO_ROOT / "ui" / "static"
        fixture = ServerFixture(static)
        try:
            status, headers, index = fixture.request("GET", "/")
            self.assertEqual(status, 200)
            self.assertEqual(headers.get("Content-Type"),
                             "text/html; charset=utf-8")
            parser = _AssetParser()
            parser.feed(index.decode("utf-8"))
            kinds = {kind for kind, _ref in parser.assets}
            self.assertEqual(kinds, {"css", "js"})
            references = [ref for _kind, ref in parser.assets]
            self.assertIn("assets/style.css", references)
            self.assertIn("assets/app.js", references)
            for kind, reference in parser.assets:
                self.assertFalse(reference.startswith(("http:", "https:", "//")))
                self.assertTrue(reference.startswith("assets/"), reference)
                self.assertNotIn("..", reference)
                on_disk = static / reference
                self.assertTrue(on_disk.is_file(), reference)
                status, headers, data = fixture.request("GET", "/" + reference)
                self.assertEqual(status, 200, (reference, data[:200]))
                expected_type = ("text/css; charset=utf-8" if kind == "css"
                                 else "text/javascript; charset=utf-8")
                self.assertEqual(headers.get("Content-Type"), expected_type)
                self.assertEqual(data, on_disk.read_bytes())
                self.assertTrue(data)
                if kind == "css":
                    self.assertIn(b":root", data)
                    self.assertIn(b"#mesh", data)
                else:
                    self.assertIn(b"api/examples", data)
                    self.assertIn(b"api/solve", data)
        finally:
            fixture.close()


class FailureTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(prefix="catory-ui-fail-"))
        static = self.temp / "static"
        (static / "assets").mkdir(parents=True)
        (static / "index.html").write_text("<p>ok</p>", encoding="utf-8")
        self.static = static
        self.lock_patch = mock.patch.object(
            solver, "HEAVY_LOCK", self.temp / "heavy.lock")
        self.lock_patch.start()

    def tearDown(self):
        self.lock_patch.stop()
        shutil.rmtree(self.temp, ignore_errors=True)

    def test_default_heavy_lock_path(self):
        self.assertEqual(solver.DEFAULT_HEAVY_LOCK, "/tmp/catory-heavy.lock")
        self.assertEqual(str(solver.Path(solver.DEFAULT_HEAVY_LOCK)),
                         "/tmp/catory-heavy.lock")

    def _with_fake(self, fake, callback):
        fixture = ServerFixture(self.static, solver_fn=fake)
        try:
            callback(fixture)
        finally:
            fixture.close()

    def test_non_convergence_returns_error_without_partial_result(self):
        calls = []

        def fake(example_id, load_um):
            calls.append((example_id, load_um))
            raise solver.SolverNonConvergent("non convergence au pas 3")

        def check(fixture):
            body = json.dumps({"id": "at2-strip", "load_um": 250}).encode()
            status, headers, data = fixture.request(
                "POST", "/api/solve", body=body,
                headers={"Content-Type": "application/json"})
            self.assertEqual(status, 422)
            payload = json.loads(data)
            self.assertEqual(set(payload), {"error"})
            self.assertIn("non convergence", payload["error"])
            self.assertEqual(calls, [("at2-strip", 250.0)])

        self._with_fake(fake, check)

    def test_unavailable_and_invalid_output_mapping(self):
        for error, expected in (
            (solver.SolverUnavailable("binaire absent"), 503),
            (solver.InvalidOutput("sortie invalide"), 500),
            (RuntimeError("boom"), 500),
            (solver.SolveRejected("refusé"), 400),
        ):
            def fake(_example_id, _load_um, error=error):
                raise error

            def check(fixture, expected=expected):
                body = json.dumps({"id": "elastic-strip", "load_um": 100}).encode()
                status, _headers, data = fixture.request(
                    "POST", "/api/solve", body=body,
                    headers={"Content-Type": "application/json"})
                self.assertEqual(status, expected)
                payload = json.loads(data)
                self.assertEqual(set(payload), {"error"})
                self.assertNotIn("frames", payload)

            self._with_fake(fake, check)

    def test_oversized_result_error(self):
        def fake(_example_id, _load_um):
            return {"frames": [{"blob": "a" * (server.MAX_RESPONSE_BYTES + 100)}]}

        def check(fixture):
            body = json.dumps({"id": "elastic-strip", "load_um": 100}).encode()
            status, _headers, data = fixture.request(
                "POST", "/api/solve", body=body,
                headers={"Content-Type": "application/json"})
            self.assertEqual(status, 500)
            self.assertEqual(set(json.loads(data)), {"error"})

        self._with_fake(fake, check)

    def test_solver_maps_real_solver_failure_without_partial(self):
        def boom(*_args, **_kwargs):
            raise catory.SolveFailed("plane solver failed to solve: test", 1, "test")

        with mock.patch.object(examples, "solve_example", boom):
            with self.assertRaises(solver.SolverNonConvergent) as caught:
                solver.solve("elastic-strip", 100.0)
        self.assertIn("non convergence", str(caught.exception))

    def test_solver_missing_binary_maps_unavailable(self):
        def boom(*_args, **_kwargs):
            raise catory.BinaryNotFoundError("absent")

        with mock.patch.object(examples, "solve_example", boom):
            with self.assertRaises(solver.SolverUnavailable):
                solver.solve("elastic-strip", 100.0)

    def test_lock_open_error_is_503_json_not_422(self):
        blocked = self.temp / "lock-is-a-directory"
        blocked.mkdir()
        with mock.patch.object(solver, "HEAVY_LOCK", blocked):
            with mock.patch.object(
                    examples, "solve_example",
                    side_effect=AssertionError("aucun calcul sans verrou")):
                with self.assertRaises(solver.SolverUnavailable):
                    solver.solve("elastic-strip", 100.0)
        fixture = ServerFixture(self.static)
        try:
            with mock.patch.object(solver, "HEAVY_LOCK", blocked):
                with mock.patch.object(
                        examples, "solve_example",
                        side_effect=AssertionError(
                            "aucun calcul sans verrou")):
                    body = json.dumps(
                        {"id": "elastic-strip", "load_um": 100}).encode()
                    status, headers, data = fixture.request(
                        "POST", "/api/solve", body=body,
                        headers={"Content-Type": "application/json"})
            self.assertEqual(status, 503, data)
            self.assertEqual(headers.get("Content-Type"),
                             "application/json; charset=utf-8")
            payload = json.loads(data)
            self.assertEqual(set(payload), {"error"})
            self.assertIn("verrou", payload["error"].lower())
            self.assertNotIn("frames", payload)
        finally:
            fixture.close()

    def test_heavy_lock_busy_returns_503_without_compute_then_recovers(self):
        lock_path = self.temp / "heavy.lock"
        holder = open(lock_path, "a+", encoding="utf-8")
        fixture = ServerFixture(self.static)
        try:
            solver.fcntl.flock(holder.fileno(), solver.fcntl.LOCK_EX)
            calls = []

            def forbidden(*args, **kwargs):
                calls.append(args)
                raise AssertionError("aucun calcul ne doit démarrer si occupé")

            body = json.dumps({"id": "elastic-strip", "load_um": 100}).encode()
            with mock.patch.object(examples, "solve_example", forbidden):
                started = time.monotonic()
                status, _headers, data = fixture.request(
                    "POST", "/api/solve", body=body,
                    headers={"Content-Type": "application/json"})
                elapsed = time.monotonic() - started
            self.assertEqual(status, 503, data)
            payload = json.loads(data)
            self.assertEqual(set(payload), {"error"})
            self.assertIsInstance(payload["error"], str)
            self.assertIn("occup", payload["error"].lower())
            self.assertNotIn("frames", payload)
            self.assertEqual(calls, [])
            self.assertLess(elapsed, 2.0)
            # Still busy: no deferred or queued computation is started.
            with mock.patch.object(examples, "solve_example", forbidden):
                status, _headers, data = fixture.request(
                    "POST", "/api/solve", body=body,
                    headers={"Content-Type": "application/json"})
            self.assertEqual(status, 503, data)
            self.assertEqual(calls, [])
            # The holder still owns the lock; releasing it allows a new solve.
            solver.fcntl.flock(holder.fileno(), solver.fcntl.LOCK_UN)
            status, _headers, data = fixture.request(
                "POST", "/api/solve", body=body,
                headers={"Content-Type": "application/json"})
            self.assertEqual(status, 200, data)
            frames = json.loads(data)["frames"]
            self.assertEqual(len(frames), 4)
            self.assertAlmostEqual(frames[-1]["displacement_um"], 100.0)
        finally:
            fixture.close()
            try:
                solver.fcntl.flock(holder.fileno(), solver.fcntl.LOCK_UN)
            except OSError:
                pass
            holder.close()

    def test_real_solver_failure_returns_422_without_partial_result(self):
        def boom(*_args, **_kwargs):
            raise catory.SolveFailed(
                "plane solver failed to solve: test", 1, "test")

        fixture = ServerFixture(self.static)
        try:
            with mock.patch.object(examples, "solve_example", boom):
                body = json.dumps({"id": "at2-strip", "load_um": 250}).encode()
                status, _headers, data = fixture.request(
                    "POST", "/api/solve", body=body,
                    headers={"Content-Type": "application/json"})
            self.assertEqual(status, 422, data)
            payload = json.loads(data)
            self.assertEqual(set(payload), {"error"})
            self.assertIn("non convergence", payload["error"])
            self.assertNotIn("frames", payload)
        finally:
            fixture.close()

    def test_request_validation_unit(self):
        self.assertEqual(
            solver.validate_request({"id": "elastic-strip", "load_um": 100}),
            ("elastic-strip", 100.0))
        for payload in (
            None, [], "x", {}, {"id": "x", "load_um": 1},
            {"id": "elastic-strip"},
            {"id": "elastic-strip", "load_um": 100, "x": 1},
            {"id": "elastic-strip", "load_um": False},
            {"id": "elastic-strip", "load_um": float("nan")},
            {"id": "elastic-strip", "load_um": 100.0001e999},
            {"id": "elastic-strip", "load_um": 0},
            {"id": 42, "load_um": 100},
        ):
            with self.assertRaises(solver.SolveRejected):
                solver.validate_request(payload)

    def test_heavy_lock_acquired_and_released(self):
        events = []
        real_flock = solver.fcntl.flock

        def recording_flock(fd, operation):
            events.append(operation)
            return real_flock(fd, operation)

        with mock.patch.object(solver.fcntl, "flock", recording_flock):
            result = solver.solve("elastic-strip", 50.0)
        self.assertEqual(len(result["frames"]), 4)
        self.assertEqual(
            events,
            [solver.fcntl.LOCK_EX | solver.fcntl.LOCK_NB, solver.fcntl.LOCK_UN])

    def test_heavy_lock_released_after_failure(self):
        events = []
        real_flock = solver.fcntl.flock

        def recording_flock(fd, operation):
            events.append(operation)
            return real_flock(fd, operation)

        def boom(*_args, **_kwargs):
            raise catory.SolveFailed("fail", 1, "fail")

        with mock.patch.object(solver.fcntl, "flock", recording_flock):
            with mock.patch.object(examples, "solve_example", boom):
                with self.assertRaises(solver.SolverNonConvergent):
                    solver.solve("elastic-strip", 50.0)
        self.assertEqual(
            events,
            [solver.fcntl.LOCK_EX | solver.fcntl.LOCK_NB, solver.fcntl.LOCK_UN])

    def test_validate_result_rejects_bad_shapes(self):
        good = examples.solve_example("elastic-strip", 30.0)
        solver.validate_result("elastic-strip", good)
        node_count = len(examples.public_examples()["examples"][0]["nodes"])
        bad_frames = [
            None,
            [],
            [dict(good["frames"][0], damage=[0.0] * node_count)],
            [dict(good["frames"][0], u_um=[[0.0, 0.0]])],
            [dict(good["frames"][0], force_n=float("nan"))],
            [dict(good["frames"][0], force_n=-1.0)],
            [dict(good["frames"][0], extra=1)],
            [{"displacement_um": 1.0, "force_n": 1.0, "u_um": [[0.0, 0.0]] * node_count,
              "damage": [None] * node_count}],
        ]
        for frames in bad_frames:
            with self.assertRaises(solver.InvalidOutput):
                solver.validate_result("elastic-strip", {"frames": frames})
        damage = examples.solve_example("at2-strip", 20.0)
        damage_node_count = len(examples.public_examples()["examples"][1]["nodes"])
        for value in (None, [2.0] * damage_node_count,
                      [-0.1] * damage_node_count):
            bad = json.loads(json.dumps(damage))
            bad["frames"][0]["damage"] = value
            with self.assertRaises(solver.InvalidOutput):
                solver.validate_result("at2-strip", bad)

    def test_static_missing_index_is_json_error(self):
        fixture = ServerFixture(self.temp / "empty-static")
        try:
            status, _headers, data = fixture.request("GET", "/")
            self.assertEqual(status, 404)
            self.assertEqual(set(json.loads(data)), {"error"})
        finally:
            fixture.close()

    def test_create_server_refuses_non_loopback(self):
        for host in ("0.0.0.0", "192.168.1.10", "example.com", "::1", "::"):
            with self.assertRaises(ValueError):
                server.create_server(host, 0, static_dir=self.static)


if __name__ == "__main__":
    unittest.main()
