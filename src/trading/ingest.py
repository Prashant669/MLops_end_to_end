"""Steps 5-11: fetch each official file, keep it raw, validate it, load it. Safe to re-run."""

from __future__ import annotations

import logging
from datetime import date, timedelta

import pandas as pd

from . import store, validate
from .sources import amfi, nse
from .sources.fetch import Fetcher

log = logging.getLogger(__name__)


def _last_closes(con, d: date) -> pd.Series:
    df = con.execute("""
        SELECT symbol, close FROM prices WHERE series = 'EQ' AND date = (
          SELECT max(date) FROM prices WHERE date < ?)""", [d]).fetchdf()
    return df.set_index("symbol")["close"] if len(df) else pd.Series(dtype=float)


def ingest_day(con, d: date, fetcher: Fetcher) -> dict:
    """Load one trading day. Returns counts; {'holiday': True} when NSE published nothing."""
    out: dict = {"date": d.isoformat()}
    url = nse.bhavcopy_url(d)
    raw = fetcher.get(url)
    if raw is None:
        out["holiday"] = True
        return out
    fid, _ = store.save_raw(con, "nse_bhavcopy", d, url, raw)
    df = nse.parse_bhavcopy(raw)
    good, bad = validate.check_prices(df, _last_closes(con, d))
    good = good.assign(file_id=fid)
    store.replace_rows(con, "prices", good, "date = ?", [d])
    store.quarantine(con, [(d, "nse_bhavcopy", s, r, fid) for s, r in bad])
    store.mark(con, fid, len(good), "loaded" if len(good) else "rejected")
    out.update(prices=len(good), quarantined=len(bad))

    for source, url_fn, parser, table, key in (
        ("nse_delivery", nse.delivery_url, nse.parse_delivery, "delivery", "date = ?"),
        ("nse_index", nse.index_url, nse.parse_index_close, "index_prices", "date = ?"),
    ):
        u = url_fn(d)
        r = fetcher.get(u)
        if r is None:
            out[table] = "missing"
            continue
        fid2, _ = store.save_raw(con, source, d, u, r)
        try:
            part = parser(r)
        except Exception as e:  # a file we cannot read is recorded, never guessed
            store.mark(con, fid2, 0, f"unreadable: {e}")
            out[table] = "unreadable"
            continue
        part = part[part["date"] == d].assign(file_id=fid2)
        store.replace_rows(con, table, part, key, [d])
        store.mark(con, fid2, len(part), "loaded")
        out[table] = len(part)
    return out


def ingest_stock_info(con, fetcher: Fetcher) -> int:
    url = nse.nifty500_list_url()
    raw = fetcher.get(url)
    if raw is None:
        return 0
    fid, _ = store.save_raw(con, "nse_lists", None, url, raw)
    df = nse.parse_nifty500_list(raw).assign(file_id=fid)
    con.execute("DELETE FROM stock_info")
    store.replace_rows(con, "stock_info", df, "1=1", [])
    store.mark(con, fid, len(df), "loaded")
    return len(df)


def ingest_navs_latest(con, fetcher: Fetcher) -> int:
    raw = fetcher.get(amfi.LATEST_URL)
    if raw is None:
        return 0
    df = amfi.parse_nav_text(raw)
    d = max(df["date"]) if len(df) else None
    fid, _ = store.save_raw(con, "amfi_nav", d, amfi.LATEST_URL, raw)
    return _load_navs(con, df, fid)


def ingest_navs_history(con, start: date, end: date, fetcher: Fetcher) -> int:
    total = 0
    s = start
    while s <= end:
        e = min(s + timedelta(days=amfi.MAX_HISTORY_DAYS - 1), end)
        url = amfi.history_url(s, e)
        raw = fetcher.get(url)
        if raw is not None:
            fid, _ = store.save_raw(con, "amfi_nav_history", e, url, raw)
            total += _load_navs(con, amfi.parse_nav_text(raw), fid)
        s = e + timedelta(days=1)
    return total


def _load_navs(con, df: pd.DataFrame, fid: str) -> int:
    good, bad = validate.check_navs(df)
    if len(good):
        dates = sorted(set(good["date"]))
        con.execute("DELETE FROM navs WHERE date BETWEEN ? AND ? AND scheme_code IN (SELECT UNNEST(?))",
                    [dates[0], dates[-1], sorted(set(int(x) for x in good["scheme_code"]))])
        store.replace_rows(con, "navs", good.assign(file_id=fid), "1=0", [])
    store.quarantine(con, [(None, "amfi_nav", k, r, fid) for k, r in bad])
    store.mark(con, fid, len(good), "loaded")
    return len(good)


def backfill(con, start: date, end: date, fetcher: Fetcher, skip_loaded: bool = True) -> list[dict]:
    done = set()
    if skip_loaded:
        done = {r[0] for r in con.execute("SELECT DISTINCT date FROM prices").fetchall()}
    results = []
    d = start
    while d <= end:
        if d.weekday() < 5 and d not in done:
            try:
                res = ingest_day(con, d, fetcher)
            except Exception as e:  # keep going; the gap shows in the data-health report
                res = {"date": d.isoformat(), "error": str(e)}
            results.append(res)
            if not res.get("holiday"):
                log.info("%s", res)
        d += timedelta(days=1)
    return results


def health_report(con, days: int = 30) -> pd.DataFrame:
    """Step 11: one row per recent trading day with counts and problems."""
    return con.execute(f"""
        WITH d AS (SELECT DISTINCT date FROM prices ORDER BY date DESC LIMIT {int(days)})
        SELECT d.date,
          (SELECT count(*) FROM prices p WHERE p.date = d.date AND series = 'EQ') AS stocks,
          (SELECT count(*) FROM delivery x WHERE x.date = d.date) AS delivery_rows,
          (SELECT count(*) FROM index_prices i WHERE i.date = d.date) AS index_rows,
          (SELECT count(*) FROM quarantine q WHERE q.date = d.date) AS quarantined
        FROM d ORDER BY d.date DESC""").fetchdf()
