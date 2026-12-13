"""Mutual fund metrics from AMFI NAVs, judged against funds in the same category.

No price prediction here: probabilities and ranges are how this fund's own past
1-year windows turned out, compared with its category's median.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

YEAR = 252


def load_navs(con, min_years: float = 3.0) -> pd.DataFrame:
    df = con.execute("""SELECT date, scheme_code, scheme_name, category, nav, file_id FROM navs
                        ORDER BY scheme_code, date""").fetchdf()
    df["date"] = pd.to_datetime(df["date"])
    span = df.groupby("scheme_code")["date"].agg(["min", "max"])
    keep = span[(span["max"] - span["min"]).dt.days >= min_years * 365].index
    return df[df["scheme_code"].isin(keep)]


def is_equity_growth_direct(name: str, category: str) -> bool:
    n = name.lower()
    return ("equity" in category.lower() or "index" in category.lower() or "elss" in category.lower()) \
        and "direct" in n and "growth" in n and "idcw" not in n and "dividend" not in n


def metrics(con, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    df = load_navs(con)
    if df.empty:
        return pd.DataFrame()
    df = df[[is_equity_growth_direct(a, b) for a, b in zip(df["scheme_name"], df["category"])]]
    if as_of is not None:
        df = df[df["date"] <= as_of]
    rows = []
    for code, g in df.groupby("scheme_code"):
        s = g.set_index("date")["nav"].sort_index()
        if len(s) < 3 * YEAR:
            continue
        r1 = s / s.shift(YEAR) - 1
        daily = s.pct_change().dropna()
        last3 = s.iloc[-3 * YEAR:]
        cagr3 = (last3.iloc[-1] / last3.iloc[0]) ** (1 / 3) - 1
        vol = daily.iloc[-3 * YEAR:].std() * np.sqrt(YEAR)
        dd = (last3 / last3.cummax() - 1).min()
        rows.append({
            "scheme_code": int(code), "scheme_name": g["scheme_name"].iloc[-1], "category": g["category"].iloc[-1],
            "as_of": s.index[-1], "nav": float(s.iloc[-1]), "file_id": g["file_id"].iloc[-1],
            "cagr_3y": cagr3, "vol_3y": vol, "sharpe_3y": cagr3 / vol if vol > 0 else np.nan, "max_dd_3y": dd,
            "r1_p10": r1.quantile(0.1), "r1_p50": r1.quantile(0.5), "r1_p90": r1.quantile(0.9),
            "windows": int(r1.notna().sum()), "r1_series": r1,
        })
    m = pd.DataFrame(rows)
    if m.empty:
        return m
    # chance of beating the category median in a rolling 1-year window
    beat = []
    for cat, grp in m.groupby("category"):
        panel = pd.concat({r.scheme_code: r.r1_series for r in grp.itertuples()}, axis=1)
        med = panel.median(axis=1)
        for code in grp["scheme_code"]:
            s = panel[code].dropna()
            beat.append((code, float((s > med.loc[s.index]).mean()) if len(s) else np.nan, len(grp)))
    b = pd.DataFrame(beat, columns=["scheme_code", "p_beat_category", "category_size"])
    m = m.drop(columns="r1_series").merge(b, on="scheme_code")
    m["category_rank"] = m.groupby("category")["sharpe_3y"].rank(ascending=False, method="min")
    return m
