"""Steps 7, 12: adjusted prices and explainable features, one row per stock per day.

Every feature is a plain number from NSE files, so each can be quoted as evidence.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .sources.nse import BENCHMARK

ACTION_TOLERANCE = 0.005  # NSE's previous close differs from our last close -> split/bonus/rights

# name -> (label shown to people, unit) ; unit "pct" values are fractions shown as %
FEATURES: dict[str, tuple[str, str]] = {
    "ret_21": ("1-month price change", "pct"),
    "ret_63": ("3-month price change", "pct"),
    "ret_126": ("6-month price change", "pct"),
    "mom_12_1": ("12-month change excluding the last month", "pct"),
    "rel_63": ("3-month change minus the Nifty 50's", "pct"),
    "rank_ret_126": ("6-month change, rank among all stocks (1 = best)", "rank"),
    "vol_20": ("1-month volatility, yearly terms", "pct"),
    "vol_60": ("3-month volatility, yearly terms", "pct"),
    "dist_ma50": ("distance from the 50-day average", "pct"),
    "dist_ma200": ("distance from the 200-day average", "pct"),
    "high52_prox": ("distance from the 52-week high", "pct"),
    "atr14_pct": ("average daily range, 14 days", "pct"),
    "vol_ratio_20": ("volume vs its 20-day average", "x"),
    "deliv_pct": ("delivery share of volume today", "pct100"),
    "deliv_pct_20": ("delivery share of volume, 20-day average", "pct100"),
    "turnover_cr_20": ("average daily traded value", "cr"),
    "idx_ret_63": ("Nifty 50 3-month change", "pct"),
    "idx_dist_ma200": ("Nifty 50 distance from its 200-day average", "pct"),
    "breadth_200": ("share of stocks above their 200-day average", "pct"),
    # weekly clues (5 trading days); used only where `trading compare-features` shows they help
    "ret_5": ("week 1 (last 5 trading days) price change", "pct"),
    "ret_w2": ("week 2 (6-10 trading days ago) price change", "pct"),
    "ret_w3": ("week 3 (11-15 trading days ago) price change", "pct"),
    "ret_w4": ("week 4 (16-20 trading days ago) price change", "pct"),
    "vol_5": ("1-week volatility, yearly terms", "pct"),
    "dist_ma5": ("distance from the 5-day average", "pct"),
    "vol_ratio_5": ("1-week average volume vs its 20-day average", "x"),
    "deliv_pct_5": ("delivery share of volume, 1-week average", "pct100"),
}
WEEKLY_FEATURES = ["ret_5", "ret_w2", "ret_w3", "ret_w4", "vol_5", "dist_ma5", "vol_ratio_5", "deliv_pct_5"]
BASE_FEATURES = [f for f in FEATURES if f not in ("turnover_cr_20", "rank_ret_126", *WEEKLY_FEATURES)] + ["rank_ret_126"]
MODEL_FEATURES = BASE_FEATURES  # kept for older code; each saved model records its own list
FEATURE_SETS = {"base": BASE_FEATURES, "base+weekly": BASE_FEATURES + WEEKLY_FEATURES}


def fmt(name: str, value: float) -> str:
    label, unit = FEATURES[name]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return f"{label}: not available"
    if unit == "pct":
        return f"{label} {value * 100:+.1f}%"
    if unit == "pct100":
        return f"{label} {value:.0f}%"
    if unit == "x":
        return f"{label} {value:.1f}×"
    if unit == "cr":
        return f"{label} ₹{value:,.1f} crore"
    return f"{label} {value:.0f}"


def load_prices(con, start=None) -> pd.DataFrame:
    """Company shares only. ETFs, liquid funds, gold and index funds also trade in series EQ,
    but their ISIN starts with INF (fund units) instead of INE (company shares), so they are left out."""
    q = """SELECT p.date, p.symbol, p.open, p.high, p.low, p.close, p.prev_close, p.volume, p.turnover,
                  d.deliv_pct, p.file_id
           FROM prices p LEFT JOIN delivery d ON d.date = p.date AND d.symbol = p.symbol AND d.series = p.series
           WHERE p.series = 'EQ' AND p.isin LIKE 'INE%'""" + (" AND p.date >= ?" if start else "") + " ORDER BY p.symbol, p.date"
    df = con.execute(q, [start] if start else []).fetchdf()
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_index(con, name: str = BENCHMARK) -> pd.Series:
    df = con.execute("SELECT date, close FROM index_prices WHERE index_name = ? ORDER BY date", [name]).fetchdf()
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")["close"]


def adjust(df: pd.DataFrame) -> pd.DataFrame:
    """Back-adjust for splits/bonuses using NSE's own adjusted previous close."""
    df = df.sort_values(["symbol", "date"]).copy()
    last = df.groupby("symbol")["close"].shift(1)
    ratio = df["prev_close"] / last
    f = ratio.where((ratio - 1).abs() > ACTION_TOLERANCE, 1.0).fillna(1.0)
    df["action_factor"] = f
    rev = f.iloc[::-1].groupby(df["symbol"].iloc[::-1]).cumprod().iloc[::-1]
    mult = rev.groupby(df["symbol"]).shift(-1).fillna(1.0)
    for c in ("open", "high", "low", "close"):
        df[f"adj_{c}"] = df[c] * mult
    df["adj_volume"] = df["volume"] / mult
    return df


def _per_symbol(g: pd.DataFrame) -> pd.DataFrame:
    c = g["adj_close"]
    r = c.pct_change()
    out = pd.DataFrame(index=g.index)
    for n in (21, 63, 126):
        out[f"ret_{n}"] = c / c.shift(n) - 1
    out["mom_12_1"] = c.shift(21) / c.shift(252) - 1
    out["vol_20"] = r.rolling(20).std() * np.sqrt(252)
    out["vol_60"] = r.rolling(60).std() * np.sqrt(252)
    out["dist_ma50"] = c / c.rolling(50).mean() - 1
    out["dist_ma200"] = c / c.rolling(200, min_periods=150).mean() - 1
    out["high52_prox"] = c / c.rolling(252, min_periods=150).max() - 1
    tr = pd.concat([g["adj_high"] - g["adj_low"], (g["adj_high"] - c.shift()).abs(), (g["adj_low"] - c.shift()).abs()], axis=1).max(axis=1)
    out["atr14_pct"] = tr.rolling(14).mean() / c
    out["vol_ratio_20"] = g["adj_volume"] / g["adj_volume"].rolling(20).mean()
    out["deliv_pct"] = g["deliv_pct"]
    out["deliv_pct_20"] = g["deliv_pct"].rolling(20, min_periods=10).mean()
    out["ret_5"] = c / c.shift(5) - 1
    for k in (2, 3, 4):  # each earlier week on its own: close at its end / close at its start
        out[f"ret_w{k}"] = c.shift(5 * (k - 1)) / c.shift(5 * k) - 1
    out["vol_5"] = r.rolling(5).std() * np.sqrt(252)
    out["dist_ma5"] = c / c.rolling(5).mean() - 1
    out["vol_ratio_5"] = g["adj_volume"].rolling(5).mean() / g["adj_volume"].rolling(20).mean()
    out["deliv_pct_5"] = g["deliv_pct"].rolling(5, min_periods=3).mean()
    out["turnover_cr_20"] = g["turnover"].rolling(20, min_periods=10).mean() / 1e7
    return out


def build(con, start=None) -> pd.DataFrame:
    """All features for all EQ stocks. Rows keep date, symbol, adj_close, close and the source file id."""
    px = adjust(load_prices(con, start))
    feats = px.groupby("symbol", group_keys=False)[["adj_open", "adj_high", "adj_low", "adj_close", "adj_volume", "deliv_pct", "turnover"]].apply(_per_symbol)
    df = pd.concat([px[["date", "symbol", "close", "adj_close", "file_id"]], feats], axis=1)
    idx = load_index(con)
    if len(idx):
        ind = pd.DataFrame({"idx_close": idx})
        ind["idx_ret_63"] = idx / idx.shift(63) - 1
        ind["idx_dist_ma200"] = idx / idx.rolling(200, min_periods=150).mean() - 1
        df = df.merge(ind, left_on="date", right_index=True, how="left")
    else:
        df["idx_close"] = np.nan
        df["idx_ret_63"] = np.nan
        df["idx_dist_ma200"] = np.nan
    df["rel_63"] = df["ret_63"] - df["idx_ret_63"]
    df["breadth_200"] = df.groupby("date")["dist_ma200"].transform(lambda s: (s > 0).mean())
    df["rank_ret_126"] = df.groupby("date")["ret_126"].rank(ascending=False, method="min")
    float_cols = [c for c in df.columns if df[c].dtype == "float64"]
    df[float_cols] = df[float_cols].astype("float32")
    return df.reset_index(drop=True)


def add_labels(df: pd.DataFrame, horizon_days: int) -> pd.DataFrame:
    """Forward return over `horizon_days` trading rows, and the Nifty 50's over the same dates."""
    df = df.sort_values(["symbol", "date"]).copy()
    g = df.groupby("symbol")
    df["fwd_ret"] = g["adj_close"].shift(-horizon_days) / df["adj_close"] - 1
    df["fwd_date"] = g["date"].shift(-horizon_days)
    idx = df.drop_duplicates("date").set_index("date")["idx_close"].sort_index()
    df["fwd_idx_ret"] = df["fwd_date"].map(idx) / df["idx_close"] - 1
    df["excess"] = df["fwd_ret"] - df["fwd_idx_ret"]
    return df
