from datetime import date

import pandas as pd

from trading import features, store


def test_etfs_and_liquid_funds_are_not_stocks(tmp_path, monkeypatch):
    monkeypatch.setenv("TRADING_DATA_DIR", str(tmp_path))
    con = store.connect()
    rows = pd.DataFrame([
        {"date": date(2026, 12, 11), "symbol": "TCS", "isin": "INE467B01029", "series": "EQ"},
        {"date": date(2026, 12, 11), "symbol": "HDFCLIQUID", "isin": "INF179KC1981", "series": "EQ"},
        {"date": date(2026, 12, 11), "symbol": "NIFTYBEES", "isin": "INF204KB14I2", "series": "EQ"},
        {"date": date(2026, 12, 11), "symbol": "SOMEBOND", "isin": "INE001A08123", "series": "N1"},
    ]).assign(open=1.0, high=1.0, low=1.0, close=1.0, prev_close=1.0, volume=1.0, turnover=1.0, trades=1.0, file_id="f")
    con.register("r", rows)
    con.execute("INSERT INTO prices SELECT date, symbol, isin, series, open, high, low, close, prev_close, volume, turnover, trades, file_id FROM r")
    assert features.load_prices(con)["symbol"].tolist() == ["TCS"]
