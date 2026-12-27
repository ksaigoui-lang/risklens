"""Equal-weight prefix portfolios, preserving the submitted order."""
import numpy as np

from risklens.compare_app import Comparison, serve_comparison


def diversification(assets):
    curve = [float(assets.iloc[:, :n].mean(axis=1).std(ddof=1) * np.sqrt(252))
             for n in range(1, assets.shape[1]+1)]
    # Require at least two additional sizes before calling a plateau.
    plateau = next((i+1 for i in range(len(curve)-2)
                    if curve[i] - min(curve[i+1:]) < .005), None)
    return {"curve": curve, "plateau": plateau}


class Diversified(Comparison):
    extensions = (diversification,)
    panels = ("diversification.html",)


if __name__ == "__main__":
    serve_comparison(Diversified)
