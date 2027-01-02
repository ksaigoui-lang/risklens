"""Run with PYTHONPATH=src python -m risklens.chart_server."""
import json
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from risklens import generate_demo_price_history
from risklens.chart_data import chart_json
from risklens.prices import FX, YahooSource
from risklens.ticker_resolver import AmbiguousTickerError, resolve_ticker

WEB = Path(__file__).with_name("web")


class Demo:
    def close(self, ticker, start, end):
        prices, fx = generate_demo_price_history()
        return fx if ticker == FX else prices["DEMO-US-A"]


def period():
    # Exclude the current New York session even after Tokyo has closed.
    end = datetime.now(timezone(timedelta(hours=-5))).date()
    return (end - timedelta(days=730)).isoformat(), end.isoformat()


class Charts(BaseHTTPRequestHandler):
    source = YahooSource()

    def log_message(self, *args):
        pass  # Avoid logging queries.

    def route(self, path, query):
        if path == "/":
            return "text/html", (WEB / "charts.html").read_text(encoding="utf8")
        if path == "/plot.js":
            return "text/javascript", (WEB / "plot.js").read_text(encoding="utf8")
        if path == "/history":
            raw_ticker = query.get("ticker", [""])[0]
            resolved = resolve_ticker(raw_ticker)
            if resolved.symbol == "DEMO":
                return "application/json", chart_json(Demo(), resolved.symbol, "2024-01-01", "2027-01-01")
            return "application/json", chart_json(self.source, resolved.symbol, *period())
        raise ValueError("対象ページがありません")

    def do_GET(self):
        if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
            self.send_error(403)
            return
        url = urlsplit(self.path)
        extra_headers = {}
        try:
            query = parse_qs(url.query)
            if url.path == "/history":
                resolved = resolve_ticker(query.get("ticker", [""])[0])
                extra_headers["X-Resolved-Ticker"] = resolved.symbol
            mime, body = self.route(url.path, query)
            status = 200
        except AmbiguousTickerError as exc:
            mime, status = "application/json", 400
            body = json.dumps(
                {
                    "error": str(exc),
                    "error_code": exc.error_code,
                    "query": exc.query,
                    "candidates": [c.to_dict() for c in exc.candidates],
                },
                ensure_ascii=False,
            )
        except Exception as exc:
            mime, body, status = "application/json", json.dumps({"error": str(exc)}, ensure_ascii=False), 400
        payload = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        for k, v in extra_headers.items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def serve(handler):
    with HTTPServer(("127.0.0.1", 8765), handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    serve(Charts)
