import pandas as pd

from risklens.optimization_app import sample


def test_common_history():
    full = sample(500)[0].returns_df
    assert len(full) == 500
    for n in (125, 250):
        pd.testing.assert_frame_equal(full.tail(n), sample(n)[0].returns_df)
