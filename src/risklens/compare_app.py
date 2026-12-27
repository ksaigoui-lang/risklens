"""Standalone loopback comparison on a separate port from the charts."""
from http.server import HTTPServer

from risklens.chart_server import Charts, WEB, period
from risklens.comparison_data import comparison_json, demo_levels, market_json
from risklens.daily_charts import DailyCharts


class Comparison(Charts):
    source = DailyCharts.source
    extensions = ()
    panels = ()

    def route(self, path, query):
        if path == "/":
            html = (WEB / "compare.html").read_text(encoding="utf8")
            panels = "".join((WEB / name).read_text(encoding="utf8") for name in self.panels)
            return "text/html", html.replace("<!--panels-->", panels)
        if path != "/compare":
            raise ValueError("ページが見つかりません")
        if query.get("mode") == ["demo"]:
            return "application/json", comparison_json(demo_levels(), self.extensions)
        tickers = query.get("symbols", [""])[0].split(",")
        return "application/json", market_json(self.source, tickers, *period(), self.extensions)


def serve_comparison(handler):
    with HTTPServer(("127.0.0.1", 8776), handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    serve_comparison(Comparison)
