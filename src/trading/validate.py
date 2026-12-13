"""Step 6: checks every file must pass before its rows are used. Bad rows go to quarantine."""

from __future__ import annotations

import pandas as pd

MAX_MOVE_PCT = 40.0  # a bigger one-day move is quarantined unless NSE's previous close shows a corporate action


def check_prices(df: pd.DataFrame, last_close: pd.Series | None = None) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    """Returns (good rows, [(symbol, reason)])."""
    bad: list[tuple[str, str]] = []
    if df.empty:
        return df, [("*", "file has no rows")]
    if df["date"].nunique() != 1:
        return df.iloc[0:0], [("*", "file mixes several dates")]
    reasons = pd.Series("", index=df.index)
    reasons[df["close"].isna() | (df["close"] <= 0)] = "missing or non-positive close"
    reasons[(reasons == "") & ((df["high"] < df["low"]) | (df["close"] > df["high"] * 1.0001) | (df["close"] < df["low"] * 0.9999))] = "close outside high-low"
    reasons[(reasons == "") & (df["volume"] < 0)] = "negative volume"
    reasons[(reasons == "") & df.duplicated(["symbol", "series"], keep=False)] = "duplicate symbol"
    if last_close is not None and len(last_close):
        prev = df["symbol"].map(last_close)
        move = (df["close"] / prev - 1).abs() * 100
        # NSE changes prev_close when a split/bonus happens; that explains a big move
        explained = (df["prev_close"] / prev - 1).abs() > 0.005
        reasons[(reasons == "") & (move > MAX_MOVE_PCT) & ~explained & prev.notna()] = f"moved over {MAX_MOVE_PCT:.0f}% with no corporate action"
    for i in reasons[reasons != ""].index:
        bad.append((str(df.at[i, "symbol"]), reasons[i]))
    return df[reasons == ""], bad


def check_navs(df: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    bad_mask = (df["nav"] <= 0) | df.duplicated(["scheme_code", "date"], keep="first")
    bad = [(str(r.scheme_code), "non-positive or duplicate NAV") for r in df[bad_mask].itertuples()]
    return df[~bad_mask], bad
