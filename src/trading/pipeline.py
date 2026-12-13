"""The commands you run: backfill once, train monthly, daily every evening."""

from __future__ import annotations

import json
import logging
from datetime import date

from . import explain, features, ingest, journal, model, paths, recommend, store
from .settings import Settings, load_settings
from .sources.fetch import Fetcher

log = logging.getLogger(__name__)


def write_health(con, days: int = 15) -> None:
    """Save the data health table for the dashboard, which never opens the database itself."""
    df = ingest.health_report(con, days)
    df["date"] = df["date"].astype(str)
    (paths.reports_dir() / "health.json").write_text(df.to_json(orient="records"))


def backfill(start: date, end: date, fetcher: Fetcher | None = None, navs: bool = True) -> dict:
    fetcher = fetcher or Fetcher()
    con = store.connect()
    try:
        info = ingest.ingest_stock_info(con, fetcher)
        days = ingest.backfill(con, start, end, fetcher)
        nav_rows = ingest.ingest_navs_history(con, start, end, fetcher) if navs else 0
        write_health(con)
        return {"stock_list": info, "days_tried": len(days),
                "days_loaded": sum(1 for d in days if d.get("prices")),
                "errors": [d for d in days if d.get("error")][:10], "nav_rows": nav_rows}
    finally:
        con.close()


def train(s: Settings | None = None) -> dict:
    s = s or load_settings()
    con = store.connect()
    try:
        feats = features.build(con)
    finally:
        con.close()
    out = {}
    for name, w in model.WINDOWS.items():
        h = getattr(s.horizons, name)
        try:
            meta = model.train_window(feats, w, h.top_n, s.suggestion_filters.min_probability)
            bt = meta["backtest"]
            out[name] = {"version": meta["version"], "hit_rate": bt.get("hit_rate"), "avg_return_pct": bt.get("avg_return_pct"),
                         "index_avg_pct": bt.get("index_avg_pct"), "years_beating_index": f"{bt.get('years_beating_index')}/{bt.get('years')}",
                         "range_coverage": meta["range_coverage"]}
        except RuntimeError as e:
            out[name] = {"error": str(e)}
    return out


def suggest(s: Settings | None = None, as_of: date | None = None) -> dict:
    s = s or load_settings()
    con = store.connect()
    try:
        doc = recommend.run(con, s, as_of)
        doc = explain.explain_all(doc)
        doc["scorecard"] = journal.scorecard(con)
        doc["backtests"] = {n: json.loads(p.read_text()).get("backtest") for n in model.WINDOWS
                            if (p := paths.reports_dir() / f"backtest_{n}.json").exists()}
        (paths.reports_dir() / "latest_suggestions.json").write_text(json.dumps(doc, default=float))
        return doc
    finally:
        con.close()


def daily(d: date | None = None, fetcher: Fetcher | None = None, s: Settings | None = None) -> dict:
    """Evening job: fetch today's files, then score and explain. No new data -> no new suggestions."""
    s = s or load_settings()
    fetcher = fetcher or Fetcher()
    d = d or date.today()
    con = store.connect()
    try:
        res = ingest.ingest_day(con, d, fetcher)
        if s.markets.mutual_funds:
            try:
                res["navs"] = ingest.ingest_navs_latest(con, fetcher)
            except Exception as e:
                res["navs"] = f"failed: {e}"
        write_health(con)
    finally:
        con.close()
    if res.get("holiday"):
        return {"ingest": res, "note": "no NSE file for this date (holiday or not yet published); suggestions unchanged"}
    doc = suggest(s)
    return {"ingest": res, "as_of": doc["as_of"], "suggestions": sum(1 for x in doc["suggestions"] if x["passes_filters"])}


def health(days: int = 30):
    con = store.connect()
    try:
        return ingest.health_report(con, days)
    finally:
        con.close()
