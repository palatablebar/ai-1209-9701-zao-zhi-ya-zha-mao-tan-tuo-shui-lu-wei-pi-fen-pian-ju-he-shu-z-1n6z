"""Standard-library ThreadingHTTPServer API and testable router for felt dewatering alignment."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from felt_dewater_align.coordinator import PressCoordinator
from felt_dewater_align.nip_batch_loader.contracts import BatchWindowError
from felt_dewater_align.press_ckpt_ledger.contracts import LedgerValidationError, VersionConflictError

ROUTE_TABLE = [
    {"method": "GET", "path": "/healthz", "description": "Service liveness and active rule revision"},
    {"method": "GET", "path": "/routes", "description": "Registered HTTP API routes"},
    {"method": "GET", "path": "/api/v1/press/state", "description": "Active rule snapshot, weights, and felt alert"},
    {"method": "GET", "path": "/api/v1/press/scope", "description": "Latest nip sharing-scope cohorts and stable alert state"},
    {"method": "POST", "path": "/api/v1/press/batches", "description": "Ingest, align, arbitrate, and commit batch"},
    {"method": "POST", "path": "/api/v1/press/policies/rollback", "description": "Optimistic-lock rule rollback"},
    {"method": "GET", "path": "/api/v1/press/audit", "description": "Batch ledger and audit events"},
]


class PressRouter:
    """Pure in-process HTTP router decoupled from socket transport for deterministic unit testing."""

    def __init__(self, coordinator: PressCoordinator) -> None:
        self._coordinator = coordinator

    def dispatch(self, method: str, raw_path: str, body_bytes: bytes = b"") -> tuple[int, dict[str, object]]:
        parsed = urlparse(raw_path)
        path = parsed.path
        query = parse_qs(parsed.query)
        upper_method = method.upper()

        if upper_method == "GET" and path == "/healthz":
            state = self._coordinator.get_state()
            return 200, {
                "status": "ok",
                "service": "felt_dewater_align",
                "rule_version": state["rule_version"],
                "revision": state["revision"],
            }

        if upper_method == "GET" and path == "/routes":
            return 200, {"routes": ROUTE_TABLE}

        if upper_method == "GET" and path == "/api/v1/press/state":
            return 200, self._coordinator.get_state()

        if upper_method == "GET" and path == "/api/v1/press/scope":
            return 200, self._coordinator.get_scope_state()

        if upper_method == "GET" and path == "/api/v1/press/audit":
            limit = int(query.get("limit", ["50"])[0])
            return 200, self._coordinator.get_audit(limit=limit)

        if upper_method == "POST" and path == "/api/v1/press/batches":
            try:
                payload = json.loads(body_bytes.decode("utf-8") or "{}")
                return 200, self._coordinator.process_batch(payload)
            except VersionConflictError as exc:
                return 409, {"error": "version_conflict", "detail": str(exc)}
            except (LedgerValidationError, BatchWindowError, ValueError, KeyError, json.JSONDecodeError) as exc:
                return 400, {"error": "invalid_request", "detail": str(exc)}

        if upper_method == "POST" and path == "/api/v1/press/policies/rollback":
            try:
                payload = json.loads(body_bytes.decode("utf-8") or "{}")
                return 200, self._coordinator.rollback_policy(payload)
            except VersionConflictError as exc:
                return 409, {"error": "version_conflict", "detail": str(exc)}
            except (LedgerValidationError, ValueError, KeyError, json.JSONDecodeError) as exc:
                return 400, {"error": "invalid_request", "detail": str(exc)}

        return 404, {"error": "not_found", "method": upper_method, "path": path}


def make_http_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    coordinator: PressCoordinator | None = None,
) -> tuple[ThreadingHTTPServer, PressCoordinator]:
    """Create a ThreadingHTTPServer bound to the given host and port."""
    coord = coordinator or PressCoordinator()
    router = PressRouter(coord)

    class _PressHandler(BaseHTTPRequestHandler):
        def _handle(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else b""
            status, payload = router.dispatch(method, self.path, body)
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer((host, port), _PressHandler)
    return server, coord
