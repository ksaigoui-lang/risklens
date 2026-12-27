"""Print weights and one-way reallocation versus the 250-session baseline."""
import numpy as np

from risklens.allocation import allocations
from risklens.optimization_app import sample


def sensitivity():
    windows = {n: sample(n)[0] for n in (125, 250, 500)}
    baseline = allocations(windows[250].returns_df)
    for days, panel in windows.items():
        for key, w in allocations(panel.returns_df).items():
            turnover = np.abs(w - baseline[key]).sum() / 2
            yield days, key, w, turnover


if __name__ == "__main__":
    for days, key, weights, turnover in sensitivity():
        values = " | ".join(f"{100*x:.2f}" for x in [*weights, turnover])
        print(f"| {days} | {key} | {values} |")
