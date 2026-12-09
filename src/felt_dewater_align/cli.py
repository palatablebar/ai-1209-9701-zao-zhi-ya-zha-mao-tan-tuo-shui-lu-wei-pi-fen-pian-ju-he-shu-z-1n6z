"""Command-line entry point for demo, bench, fault-replay, and HTTP server."""

import argparse
import json
import sys
from typing import Sequence

from felt_dewater_align.coordinator import PressCoordinator
from felt_dewater_align.http_api import make_http_server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="felt_dewater_align.cli",
        description="Paper press-section felt dewatering alignment CLI",
    )
    parser.add_argument("--db-path", default=None, help="Optional SQLite ledger path (defaults to in-memory)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run end-to-end dewatering batch alignment and rollback demo")

    bench_p = sub.add_parser("bench", help="Run linear throughput and tracemalloc memory benchmark")
    bench_p.add_argument("--items", type=int, default=1500, help="Number of synthetic readings")
    bench_p.add_argument("--batch-size", type=int, default=50, help="Micro-batch slice size")

    sub.add_parser("fault-replay", help="Run 5-way parity, mask, offset, window, and rollback replay")
    sub.add_parser("fuzz", help="Alias for fault-replay")

    sub.add_parser(
        "scope-replay",
        help="Verify over-limit scope equivalence, sparse alert anti-flicker, conflict/invalid hold, and sharing adjudication",
    )

    serve_p = sub.add_parser("serve", help="Start standard-library ThreadingHTTPServer")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "serve":
        coord = PressCoordinator(db_path=args.db_path)
        server, _ = make_http_server(host=args.host, port=args.port, coordinator=coord)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            coord.close()
        return 0

    coord = PressCoordinator(db_path=args.db_path or ":memory:")
    try:
        if args.command == "demo":
            result = coord.run_demo()
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if args.command == "bench":
            result = coord.run_bench(items=args.items, batch_size=args.batch_size)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result.get("linear_scaling_ok") else 1
        if args.command in {"fault-replay", "fuzz"}:
            result = coord.run_fault_replay()
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result.get("all_passed") else 1
        if args.command == "scope-replay":
            result = coord.run_scope_replay()
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result.get("all_passed") else 1
    finally:
        coord.close()
    return 1


if __name__ == "__main__":
    sys.exit(main())
