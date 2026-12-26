#!/usr/bin/env python3
"""Launch the local-only Stage 1 shock simulator web app on 127.0.0.1.

Usage:
    PYTHONPATH=src .venv/bin/python scripts/run_shock_app.py --port 8765
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from risklens.shock_server import create_server  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="RiskLens 段階1 ショック試算画面（ローカル専用・127.0.0.1）を起動します。"
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="バインド先ホスト（ループバック専用、既定: 127.0.0.1）",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="待受ポート番号（既定: 8765）",
    )
    args = parser.parse_args()

    server = create_server(host=args.host, port=args.port)
    bound_host, bound_port = server.server_address[:2]
    print(
        f"RiskLens Stage 1 shock simulator listening on http://{bound_host}:{bound_port}/ "
        "(local only; Ctrl+C to stop)",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
