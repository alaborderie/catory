#!/usr/bin/env python3
"""Local Catory HTTP adapter on the Python standard library only.

Listens on loopback by default (`127.0.0.1`), serves `ui/static/index.html`
and safe files under `ui/static/assets/`, and exposes the two JSON endpoints:

    GET  /api/examples
    POST /api/solve   {"id": "...", "load_um": 100.0}

All numbers come from real Python Catory solves through the Blood `plane`
binary. Requests are validated, Host/Origin must be loopback and every
response, including errors, is JSON with an `error` string on failure.
"""

import argparse
import ipaddress
import json
import math
import re
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ui import examples, solver  # noqa: E402

HOST = "127.0.0.1"
DEFAULT_PORT = 8000
MAX_BODY_BYTES = 4096
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
MAX_STATIC_BYTES = 2 * 1024 * 1024
MAX_ERROR_CHARS = 1000

_HOST_RE = re.compile(r"^(127\.0\.0\.1|localhost)(?::(\d{1,5}))?$", re.IGNORECASE)
_ORIGIN_RE = re.compile(r"^http://(127\.0\.0\.1|localhost)(?::(\d{1,5}))?$", re.IGNORECASE)

_MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".ico": "image/x-icon",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".ttf": "font/ttf",
    ".map": "application/json; charset=utf-8",
}


def _truncate(text):
    text = str(text)
    if len(text) > MAX_ERROR_CHARS:
        return text[:MAX_ERROR_CHARS] + "…"
    return text


def _reject_constant(value):
    raise ValueError(f"constante non finie interdite : {value}")


def _no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"clé JSON dupliquée : {key}")
        result[key] = value
    return result


class CatoryServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    address_family = 2  # AF_INET: loopback IPv4 only

    def __init__(self, address, static_dir=None, solver_fn=None, quiet=False):
        super().__init__(address, Handler)
        self.static_dir = Path(static_dir) if static_dir else (
            Path(__file__).resolve().parent / "static")
        self.solver_fn = solver_fn or solver.solve
        self.quiet = bool(quiet)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "CatoryLocal/1"
    sys_version = ""

    # -- helpers -----------------------------------------------------------
    def log_message(self, format, *args):  # noqa: A002
        if not self.server.quiet:
            super().log_message(format, *args)

    def _send_bytes(self, status, body, content_type, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _fail(self, status, message, extra=None, close=False):
        body = json.dumps(
            {"error": _truncate(message)},
            ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode("utf-8")
        if close:
            extra = dict(extra or {})
            extra["Connection"] = "close"
            self.close_connection = True
        self._send_bytes(status, body, "application/json; charset=utf-8", extra)

    def _local_request_ok(self):
        """Reject non-loopback clients, Host and cross-origin requests."""
        try:
            client = ipaddress.ip_address(self.client_address[0])
        except ValueError:
            client = None
        if client is None or not client.is_loopback:
            self._fail(403, "client non local refusé", close=True)
            return False
        hosts = self.headers.get_all("Host") or []
        if len(hosts) != 1:
            self._fail(403, "en-tête Host absent ou multiple", close=True)
            return False
        host = hosts[0].strip()
        match = _HOST_RE.match(host)
        if match is None:
            self._fail(403, "hôte non local refusé", close=True)
            return False
        port = self.server.server_address[1]
        if match.group(2) is not None and int(match.group(2)) != port:
            self._fail(403, "port Host incohérent", close=True)
            return False
        origins = self.headers.get_all("Origin") or []
        if len(origins) > 1:
            self._fail(403, "en-tête Origin multiple", close=True)
            return False
        for origin in origins:
            origin = origin.strip()
            omatch = _ORIGIN_RE.match(origin)
            if omatch is None:
                self._fail(403, "origine non locale refusée", close=True)
                return False
            if omatch.group(2) is not None:
                if int(omatch.group(2)) != port:
                    self._fail(403, "origine d'un autre port refusée", close=True)
                    return False
            elif port != 80:
                self._fail(403, "origine sans port refusée", close=True)
                return False
        return True

    def _request_path(self):
        try:
            split = urllib.parse.urlsplit(self.path)
        except ValueError:
            return None, None
        if not split.path.startswith("/") or split.fragment:
            return None, None
        return split.path, split.query

    # -- static files ------------------------------------------------------
    def _serve_static(self, path):
        if "%" in path:
            try:
                decoded = urllib.parse.unquote(path, errors="strict")
            except (UnicodeDecodeError, ValueError):
                self._fail(400, "chemin invalide")
                return
        else:
            decoded = path
        if "\\" in decoded or "\x00" in decoded or any(
                ord(ch) < 0x20 or ord(ch) == 0x7F for ch in decoded):
            self._fail(400, "chemin invalide")
            return
        if decoded == "/":
            relative = Path("index.html")
        else:
            parts = decoded.split("/")[1:]
            if not parts or any(part in ("", ".", "..") or part.startswith(".")
                                for part in parts):
                self._fail(400, "chemin invalide")
                return
            if parts == ["index.html"]:
                relative = Path("index.html")
            elif len(parts) >= 2 and parts[0] == "assets":
                relative = Path("assets", *parts[1:])
            else:
                self._fail(404, "ressource introuvable")
                return
        if relative.suffix.lower() not in _MIME:
            self._fail(404, "type de ressource refusé")
            return
        root = self.server.static_dir.resolve()
        candidate = (root / relative).resolve()
        allowed_root = (root if relative.parts == ("index.html",)
                        else (root / "assets").resolve())
        try:
            candidate.relative_to(root)
            candidate.relative_to(allowed_root)
        except ValueError:
            self._fail(404, "ressource introuvable")
            return
        if not candidate.is_file():
            self._fail(404, "ressource introuvable")
            return
        try:
            size = candidate.stat().st_size
            if size > MAX_STATIC_BYTES:
                self._fail(413, "ressource trop volumineuse")
                return
            data = candidate.read_bytes()
        except OSError:
            self._fail(404, "ressource introuvable")
            return
        if len(data) > MAX_STATIC_BYTES:
            self._fail(413, "ressource trop volumineuse")
            return
        self._send_bytes(
            200, data, _MIME[candidate.suffix.lower()],
            {"Cache-Control": "no-cache"})

    # -- HTTP methods ------------------------------------------------------
    def do_GET(self):
        if not self._local_request_ok():
            return
        path, query = self._request_path()
        if path is None:
            self._fail(400, "chemin invalide")
            return
        if path == "/api/examples":
            if query:
                self._fail(400, "paramètres de requête interdits")
                return
            try:
                payload = examples.public_examples()
                body = json.dumps(
                    payload, ensure_ascii=False, allow_nan=False,
                    separators=(",", ":")).encode("utf-8")
            except Exception:
                self._fail(500, "exemples indisponibles")
                return
            if len(body) > MAX_RESPONSE_BYTES:
                self._fail(500, "réponse trop volumineuse")
                return
            self._send_bytes(200, body, "application/json; charset=utf-8")
            return
        if path == "/api/solve":
            self._fail(405, "méthode non autorisée")
            return
        if path.startswith("/api/"):
            self._fail(404, "route API inconnue")
            return
        self._serve_static(path)

    def do_HEAD(self):
        if not self._local_request_ok():
            return
        path, _query = self._request_path()
        if path is None:
            self._fail(400, "chemin invalide")
            return
        if path.startswith("/api/"):
            self._fail(405, "méthode non autorisée")
            return
        self._serve_static(path)

    def _read_body(self):
        if self.headers.get("Transfer-Encoding"):
            self._fail(400, "Transfer-Encoding interdit", close=True)
            return None
        lengths = self.headers.get_all("Content-Length") or []
        if len(lengths) != 1:
            self._fail(400, "Content-Length invalide", close=True)
            return None
        raw_length = lengths[0].strip()
        if (not raw_length or not raw_length.isascii()
                or not raw_length.isdigit()):
            self._fail(400, "Content-Length invalide", close=True)
            return None
        try:
            length = int(raw_length)
        except ValueError:
            self._fail(400, "Content-Length invalide", close=True)
            return None
        if length < 0 or length > MAX_BODY_BYTES:
            self._fail(413, "corps JSON trop volumineux", close=True)
            return None
        data = self.rfile.read(length)
        if len(data) != length:
            self._fail(400, "corps incomplet", close=True)
            return None
        return data

    def do_POST(self):
        if not self._local_request_ok():
            return
        path, _query = self._request_path()
        if path is None:
            self._fail(400, "chemin invalide")
            return
        if path != "/api/solve":
            if path.startswith("/api/"):
                self._fail(404, "route API inconnue", close=True)
            else:
                self._fail(405, "méthode non autorisée", close=True)
            return
        content_types = self.headers.get_all("Content-Type") or []
        if len(content_types) != 1:
            self._fail(415, "Content-Type application/json requis", close=True)
            return
        media = content_types[0].split(";", 1)[0].strip().lower()
        if media != "application/json":
            self._fail(415, "Content-Type application/json requis", close=True)
            return
        data = self._read_body()
        if data is None:
            return
        try:
            text = data.decode("utf-8", errors="strict")
            payload = json.loads(
                text, parse_constant=_reject_constant,
                object_pairs_hook=_no_duplicates)
        except (UnicodeDecodeError, ValueError, RecursionError):
            self._fail(400, "JSON invalide")
            return
        try:
            example_id, load_um = solver.validate_request(payload)
        except solver.SolveRejected as error:
            self._fail(400, str(error))
            return
        try:
            result = self.server.solver_fn(example_id, load_um)
        except solver.SolveRejected as error:
            self._fail(400, str(error))
            return
        except solver.SolverBusy as error:
            self._fail(503, str(error))
            return
        except solver.SolverUnavailable as error:
            self._fail(503, str(error))
            return
        except solver.SolverNonConvergent as error:
            self._fail(422, str(error))
            return
        except solver.InvalidOutput as error:
            self._fail(500, "résultat invalide : " + str(error))
            return
        except Exception:
            self._fail(500, "erreur interne du solveur")
            return
        try:
            body = json.dumps(
                result, ensure_ascii=False, allow_nan=False,
                separators=(",", ":")).encode("utf-8")
        except (TypeError, ValueError):
            self._fail(500, "résultat non sérialisable")
            return
        if len(body) > MAX_RESPONSE_BYTES:
            self._fail(500, "réponse trop volumineuse")
            return
        self._send_bytes(200, body, "application/json; charset=utf-8")

    def _unsupported(self):
        if not self._local_request_ok():
            return
        self._fail(405, "méthode non autorisée", close=True)

    def send_error(self, code, message=None, explain=None):
        """Keep the JSON error contract for protocol and unknown-method errors."""
        try:
            text = message or self.responses.get(int(code), ("",))[0]
            self._fail(int(code), text or "erreur HTTP", close=True)
        except Exception:
            self.close_connection = True

    do_PUT = _unsupported
    do_DELETE = _unsupported
    do_PATCH = _unsupported
    do_OPTIONS = _unsupported
    do_TRACE = _unsupported
    do_CONNECT = _unsupported
    do_PROPFIND = _unsupported


def _check_loopback_host(host):
    if host.lower() == "localhost":
        return "127.0.0.1"
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        raise ValueError("l'hôte d'écoute doit être une adresse locale") from None
    if not address.is_loopback:
        raise ValueError("l'hôte d'écoute doit être une adresse locale")
    return str(address)


def create_server(host=HOST, port=DEFAULT_PORT, static_dir=None,
                  solver_fn=None, quiet=False):
    """Create a loopback-only server; port 0 picks an ephemeral port."""
    if not isinstance(port, int) or isinstance(port, bool) or not (0 <= port <= 65535):
        raise ValueError("port invalide")
    bind_host = _check_loopback_host(host)
    # Only IPv4 loopback is bound; reject an IPv6 address explicitly.
    if ":" in bind_host:
        raise ValueError("seule la boucle locale IPv4 est prise en charge")
    return CatoryServer(
        (bind_host, port), static_dir=static_dir, solver_fn=solver_fn,
        quiet=quiet)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Adaptateur HTTP local Catory (boucle locale uniquement).")
    parser.add_argument("--host", default=HOST,
                        help="adresse d'écoute locale (défaut 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT,
                        help=f"port d'écoute (défaut {DEFAULT_PORT})")
    parser.add_argument("--static", default=None,
                        help="répertoire statique (défaut ui/static)")
    args = parser.parse_args(argv)
    try:
        server = create_server(args.host, args.port, static_dir=args.static)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    host, port = server.server_address[:2]
    print(f"Catory local : http://{host}:{port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
