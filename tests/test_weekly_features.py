import numpy as np
import pandas as pd

from trading import features


def test_weekly_clues_use_only_the_last_5_days():
    n = 30
    c = pd.Series(np.arange(100, 100 + n, dtype=float))
    g = pd.DataFrame({"adj_open": c, "adj_high": c + 1, "adj_low": c - 1, "adj_close": c,
                      "adj_volume": [1000.0] * 25 + [2000.0] * 5, "deliv_pct": [50.0] * 25 + [70.0] * 5, "turnover": c * 1e6})
    out = features._per_symbol(g)
    last = out.iloc[-1]
    assert np.isclose(last["ret_5"], 129 / 124 - 1)
    assert np.isclose(last["ret_w2"], 124 / 119 - 1)
    assert np.isclose(last["ret_w4"], 114 / 109 - 1)
    assert np.isclose((1 + last["ret_5"]) * (1 + last["ret_w2"]) * (1 + last["ret_w3"]) * (1 + last["ret_w4"]), 129 / 109)
    assert np.isclose(last["dist_ma5"], 129 / np.mean([125, 126, 127, 128, 129]) - 1)
    assert np.isclose(last["vol_ratio_5"], 2000 / np.mean([1000.0] * 15 + [2000.0] * 5))
    assert np.isclose(last["deliv_pct_5"], 70.0)
    assert set(features.WEEKLY_FEATURES) <= set(features.FEATURE_SETS["base+weekly"])
    assert not set(features.WEEKLY_FEATURES) & set(features.FEATURE_SETS["base"])
