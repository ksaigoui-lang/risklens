import json

import numpy as np
import pandas as pd
import pytest

from risklens.frontier import frontier_json

DATA = pd.DataFrame({"a": [1, 1, -1, -1], "b": [1, -1, 1, -1]}) / 100


def test_targets():
    data = json.loads(frontier_json(DATA + [0, .001], [.7, .3], 5))
    assert data["current"]["return"] == pytest.approx(.0756)
    assert data["equal"]["return"] == pytest.approx(.126)
    for i, p in enumerate(data["frontier"]):
        b = .5 + i/8
        assert p["weights"] == pytest.approx([1-b, b], abs=1e-7)
        assert p["volatility"] == pytest.approx(np.sqrt(.0336*((1-b)**2+b**2)))


def test_tie():
    assert len(json.loads(frontier_json(DATA, [.5, .5]))["frontier"]) == 1


@pytest.mark.parametrize("current", [[1.1, -.1], [.4, .4], [1]])
def test_current(current):
    with pytest.raises(ValueError):
        frontier_json(DATA, current)
