"""Step 23: grade every past suggestion once its window has passed. Nothing is ever edited after the fact."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import features, model
from .settings import load_settings


def grade(con) -> pd.DataFrame:
    rows = con.execute("SELECT as_of, horizon, kind, symbol, payload FROM suggestions WHERE kind = 'stock'").fetchdf()
    if rows.empty:
        return pd.DataFrame()
    px = features.adjust(features.load_prices(con, rows["as_of"].min()))
    idx = features.load_index(con)
    closes = px.pivot_table(index="date", columns="symbol", values="adj_close")
    dates = closes.index
    wins = model.windows(load_settings())
    out = []
    for r in rows.itertuples():
        p = json.loads(r.payload)
        if not p.get("passes_filters") or p["action"] not in ("Buy", "Sell"):
            continue
        if r.horizon not in wins:
            continue
        w = wins[r.horizon]
        start = pd.Timestamp(r.as_of)
        if start not in dates or r.symbol not in closes:
            continue
        i = dates.get_loc(start)
        if i + w.days >= len(dates):
            out.append({"horizon": r.horizon, "symbol": r.symbol, "as_of": start, "action": p["action"], "graded": False})
            continue
        end = dates[i + w.days]
        gross = closes.at[end, r.symbol] / closes.at[start, r.symbol] - 1
        ig = idx.get(end, np.nan) / idx.get(start, np.nan) - 1
        net = float(model.net_pct(np.array([gross]), w)[0])
        right = net > 0 if p["action"] == "Buy" else net <= 0   # profit after costs and tax, as promised
        out.append({"horizon": r.horizon, "symbol": r.symbol, "as_of": start, "action": p["action"], "graded": True,
                    "net_pct": net, "index_pct": ig * 100, "right": bool(right), "predicted_p50": p["p50"]})
    return pd.DataFrame(out)


def scorecard(con) -> dict:
    g = grade(con)
    res = {}
    for name in model.windows(load_settings()):
        sub = g[g["horizon"] == name] if len(g) else g
        done = sub[sub["graded"]] if len(sub) else sub
        buys = done[done["action"] == "Buy"] if len(done) else done
        res[name] = {
            "calls": int(len(sub)), "graded": int(len(done)),
            "right_rate": float(done["right"].mean()) if len(done) else None,
            "avg_buy_return_pct": float(buys["net_pct"].mean()) if len(buys) else None,
            "avg_loss_when_wrong_pct": float(done[~done["right"]]["net_pct"].mean()) if len(done) and (~done["right"]).any() else None,
        }
    return res
