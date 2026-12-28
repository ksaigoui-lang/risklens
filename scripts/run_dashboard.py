#!/usr/bin/env python3
"""Launch the unified RiskLens local-only dashboard on 127.0.0.1.

Usage:
    PYTHONPATH=src .venv/bin/python scripts/run_dashboard.py --port 8765
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from risklens.dashboard_server import create_dashboard_server  # noqa: E402
from risklens.local_loader import load_local_portfolio_bundle  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="RiskLens 統合ダッシュボード（ローカル専用・127.0.0.1）を起動します。"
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
    parser.add_argument(
        "--holdings-file",
        default=None,
        help="ローカル保有ファイル（CSV/JSON、repo外または local_data/ 等の .gitignore 対象のみ）",
    )
    parser.add_argument(
        "--prices-file",
        default=None,
        help="ローカル価格履歴ファイル（CSV/JSON、--holdings-file と併用）",
    )
    args = parser.parse_args()

    if args.prices_file and not args.holdings_file:
        parser.error("--prices-file を指定する場合は --holdings-file も指定してください。")

    local_bundle = None
    if args.holdings_file:
        local_bundle = load_local_portfolio_bundle(
            args.holdings_file,
            args.prices_file,
        )

    server = create_dashboard_server(
        host=args.host,
        port=args.port,
        local_bundle=local_bundle,
    )
    bound_host, bound_port = server.server_address[:2]
    mode_str = "local file mode" if local_bundle is not None else "synthetic demo mode"
    print(
        f"RiskLens unified dashboard listening on http://{bound_host}:{bound_port}/ "
        f"({mode_str}, loopback only; Ctrl+C to stop)",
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
