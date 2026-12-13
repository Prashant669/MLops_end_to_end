"""AMFI mutual fund NAVs: the latest file (NAVAll.txt) and the history report (90 days per request)."""

from __future__ import annotations

from datetime import date

import pandas as pd

LATEST_URL = "https://portal.amfiindia.com/spages/NAVAll.txt"
MAX_HISTORY_DAYS = 90


def history_url(start: date, end: date) -> str:
    return ("https://portal.amfiindia.com/DownloadNAVHistoryReport_Po.aspx"
            f"?frmdt={start:%d-%b-%Y}&todt={end:%d-%b-%Y}")


NAV_COLUMNS = ["date", "scheme_code", "scheme_name", "category", "isin", "nav"]


def parse_nav_text(raw: bytes) -> pd.DataFrame:
    """Both AMFI layouts -> NAV_COLUMNS. Category comes from the 'Open Ended Schemes(...)' header lines."""
    text = raw.decode("utf-8", errors="replace")
    header: list[str] | None = None
    category = ""
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("Scheme Code"):
            header = [h.strip() for h in line.split(";")]
            continue
        if header is None:
            continue
        parts = [p.strip() for p in line.split(";")]
        if len(parts) < len(header) - 2:
            if "Schemes(" in line or "Scheme(" in line:
                category = line[line.find("(") + 1: line.rfind(")")] if "(" in line else line
            continue  # fund house name or category line
        rec = dict(zip(header, parts))
        isin = rec.get("ISIN Div Payout/ ISIN Growth") or rec.get("ISIN Div Payout/ISIN Growth") or ""
        rows.append((rec.get("Date", ""), rec.get("Scheme Code", ""), rec.get("Scheme Name", ""), category, isin,
                     rec.get("Net Asset Value", "")))
    df = pd.DataFrame(rows, columns=NAV_COLUMNS)
    df["nav"] = pd.to_numeric(df["nav"], errors="coerce")
    df["date"] = pd.to_datetime(df["date"], format="%d-%b-%Y", errors="coerce").dt.date
    df["scheme_code"] = pd.to_numeric(df["scheme_code"], errors="coerce")
    return df.dropna(subset=["nav", "date", "scheme_code"]).astype({"scheme_code": int}).reset_index(drop=True)
