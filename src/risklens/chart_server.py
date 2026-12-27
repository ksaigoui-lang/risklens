"""Run with PYTHONPATH=src python -m risklens.chart_server."""
import json
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from risklens import generate_demo_price_history
from risklens.chart_data import chart_json
from risklens.prices import FX, YahooSource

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
            ticker = query.get("ticker", [""])[0]
            if ticker == "DEMO":
                return "application/json", chart_json(Demo(), ticker, "2024-01-01", "2027-01-01")
            return "application/json", chart_json(self.source, ticker, *period())
        raise ValueError("対象ページがありません")

    def do_GET(self):
        if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
            self.send_error(403)
            return
        url = urlsplit(self.path)
        try:
            mime, body = self.route(url.path, parse_qs(url.query))
            status = 200
        except Exception as exc:
            mime, body, status = "application/json", json.dumps({"error": str(exc)}), 400
        payload = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def serve(handler):
    with HTTPServer(("127.0.0.1", 8765), handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    serve(Charts)
