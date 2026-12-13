import pandas as pd

from trading import features, validate


def _day(**over):
    row = dict(date=pd.Timestamp("2026-12-11").date(), symbol="ABC", isin="X", series="EQ", open=100.0, high=110.0,
               low=95.0, close=105.0, prev_close=100.0, volume=1000.0, turnover=1e5, trades=10.0)
    row.update(over)
    return pd.DataFrame([row])


def test_bad_rows_are_quarantined():
    good, bad = validate.check_prices(_day(close=120.0))
    assert good.empty and "high-low" in bad[0][1]
    good, bad = validate.check_prices(_day())
    assert len(good) == 1 and not bad


def test_big_move_needs_a_corporate_action():
    last = pd.Series({"ABC": 50.0})
    _, bad = validate.check_prices(_day(prev_close=50.0), last)          # +110% and NSE shows no action
    assert bad and "corporate action" in bad[0][1]
    good, bad = validate.check_prices(_day(prev_close=100.0), last)      # NSE adjusted prev close: a 1:2 split
    assert len(good) == 1 and not bad


def test_split_is_back_adjusted():
    df = pd.DataFrame({
        "date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-05"]), "symbol": "ABC",
        "open": [200, 202, 101], "high": [205, 206, 103], "low": [195, 199, 99],
        "close": [200.0, 204.0, 103.0], "prev_close": [198.0, 200.0, 102.0], "volume": [10.0, 10.0, 20.0],
    })
    a = features.adjust(df)
    assert list(a["adj_close"].round(2)) == [100.0, 102.0, 103.0]
    assert list(a["adj_volume"]) == [20.0, 20.0, 20.0]
