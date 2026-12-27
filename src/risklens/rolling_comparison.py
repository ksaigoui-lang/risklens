"""Complete comparison screen. Run python -m risklens.rolling_comparison."""
from itertools import combinations

import numpy as np

from risklens.diversification import Diversified, serve_comparison


def rolling_pairs(assets):
    pairs = []
    for a, b in combinations(assets, 2):
        x, y = assets[a].rolling(60), assets[b].rolling(60)
        corr = x.corr(assets[b]).where((x.std() > 0) & (y.std() > 0)).clip(-1, 1)
        pairs.append({"label": f"{a} × {b}", "values": [
            float(v) if np.isfinite(v) else None for v in corr.iloc[59:]
        ]})
    return {"pairs": pairs}


class RollingComparison(Diversified):
    extensions = Diversified.extensions + (rolling_pairs,)
    panels = Diversified.panels + ("rolling_pairs.html",)


if __name__ == "__main__":
    serve_comparison(RollingComparison)
