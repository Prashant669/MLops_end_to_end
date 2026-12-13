"""Step 5-6, 8: raw files kept untouched with a manifest, clean tables in DuckDB."""

from __future__ import annotations

import hashlib
import re
import time
from datetime import date, datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

from . import paths

SCHEMA = """
CREATE TABLE IF NOT EXISTS manifest (
  file_id VARCHAR PRIMARY KEY, source VARCHAR, trade_date DATE, url VARCHAR, path VARCHAR,
  sha256 VARCHAR, bytes BIGINT, rows INTEGER, fetched_at TIMESTAMP, status VARCHAR);
CREATE TABLE IF NOT EXISTS prices (
  date DATE, symbol VARCHAR, isin VARCHAR, series VARCHAR, open DOUBLE, high DOUBLE, low DOUBLE,
  close DOUBLE, prev_close DOUBLE, volume DOUBLE, turnover DOUBLE, trades DOUBLE, file_id VARCHAR);
CREATE TABLE IF NOT EXISTS delivery (
  date DATE, symbol VARCHAR, series VARCHAR, deliv_qty DOUBLE, deliv_pct DOUBLE, file_id VARCHAR);
CREATE TABLE IF NOT EXISTS index_prices (date DATE, index_name VARCHAR, close DOUBLE, file_id VARCHAR);
CREATE TABLE IF NOT EXISTS navs (
  date DATE, scheme_code INTEGER, scheme_name VARCHAR, category VARCHAR, isin VARCHAR, nav DOUBLE, file_id VARCHAR);
CREATE TABLE IF NOT EXISTS stock_info (symbol VARCHAR, name VARCHAR, industry VARCHAR, isin VARCHAR, file_id VARCHAR);
CREATE TABLE IF NOT EXISTS quarantine (date DATE, source VARCHAR, key VARCHAR, reason VARCHAR, file_id VARCHAR);
CREATE TABLE IF NOT EXISTS suggestions (
  run_date DATE, as_of DATE, horizon VARCHAR, kind VARCHAR, symbol VARCHAR, payload JSON);
"""


class DatabaseBusy(RuntimeError):
    """Another program holds the database lock."""


def connect(read_only: bool = False, wait_s: float = 20) -> duckdb.DuckDBPyConnection:
    """Open the database. Only one program can write at a time, so wait briefly for a lock, then explain."""
    deadline = time.monotonic() + wait_s
    while True:
        try:
            con = duckdb.connect(str(paths.db_path()), read_only=read_only)
            break
        except duckdb.IOException as e:
            if "lock" not in str(e).lower():
                raise
            if time.monotonic() >= deadline:
                m = re.search(r"PID (\d+)", str(e))
                pid = m.group(1) if m else "?"
                raise DatabaseBusy(
                    f"The database {paths.db_path()} is in use by another program (process {pid}).\n"
                    f"Usually that is another trading command still running, for example a backfill in another "
                    f"Terminal window, or an old dashboard. Let it finish, or stop it:\n"
                    f"  ps -p {pid} -o command     # see what it is\n"
                    f"  kill {pid}                 # stop it, then run your command again") from None
            time.sleep(1)
    if not read_only:
        con.execute(SCHEMA)
    return con


def save_raw(con, source: str, trade_date: date | None, url: str, content: bytes) -> tuple[str, Path]:
    """Write the downloaded bytes untouched and record them. Returns (file_id, path)."""
    sha = hashlib.sha256(content).hexdigest()
    name = Path(url.split("?")[0]).name or "file"
    if "frmdt=" in url:
        name = "navhistory_" + url.split("?")[1].replace("=", "_").replace("&", "_") + ".txt"
    folder = paths.raw_dir() / source / (trade_date.isoformat() if trade_date else "undated")
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / name
    p.write_bytes(content)
    file_id = f"{source}:{trade_date or 'undated'}:{sha[:12]}"
    con.execute("DELETE FROM manifest WHERE file_id = ?", [file_id])
    con.execute("INSERT INTO manifest VALUES (?,?,?,?,?,?,?,?,?,?)",
                [file_id, source, trade_date, url, str(p.relative_to(paths.data_dir())), sha, len(content), None,
                 datetime.now(timezone.utc).replace(tzinfo=None), "fetched"])
    return file_id, p


def mark(con, file_id: str, rows: int, status: str) -> None:
    con.execute("UPDATE manifest SET rows = ?, status = ? WHERE file_id = ?", [rows, status, file_id])


def replace_rows(con, table: str, df: pd.DataFrame, where: str, params: list) -> None:
    """Idempotent load: drop this source's rows for the key, then insert. Raw files allow exact replay."""
    con.execute(f"DELETE FROM {table} WHERE {where}", params)
    if len(df):
        con.register("_df", df)
        cols = ", ".join(df.columns)
        con.execute(f"INSERT INTO {table} ({cols}) SELECT {cols} FROM _df")
        con.unregister("_df")


def quarantine(con, rows: list[tuple]) -> None:
    if rows:
        con.executemany("INSERT INTO quarantine VALUES (?,?,?,?,?)", rows)


def manifest_row(con, file_id: str) -> dict | None:
    r = con.execute("SELECT * FROM manifest WHERE file_id = ?", [file_id]).fetchdf()
    return None if r.empty else r.iloc[0].to_dict()
