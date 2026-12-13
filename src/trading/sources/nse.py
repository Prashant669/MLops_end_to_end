"""NSE files: daily bhavcopy (two formats), delivery data, index closes, stock lists.

All are public files on nsearchives.nseindia.com, published after market close.
"""

from __future__ import annotations

import io
import zipfile
from datetime import date

import pandas as pd

BASE = "https://nsearchives.nseindia.com"
UDIFF_START = date(2024, 7, 8)  # NSE switched the bhavcopy to the UDiFF format on this day
MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
BENCHMARK = "Nifty 50"


def bhavcopy_url(d: date) -> str:
    if d >= UDIFF_START:
        return f"{BASE}/content/cm/BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
    mon = MONTHS[d.month - 1]
    return f"{BASE}/content/historical/EQUITIES/{d.year}/{mon}/cm{d.day:02d}{mon}{d.year}bhav.csv.zip"


def delivery_url(d: date) -> str:
    return f"{BASE}/products/content/sec_bhavdata_full_{d:%d%m%Y}.csv"


def index_url(d: date) -> str:
    return f"{BASE}/content/indices/ind_close_all_{d:%d%m%Y}.csv"


def nifty500_list_url() -> str:
    return f"{BASE}/content/indices/ind_nifty500list.csv"


def equity_list_url() -> str:
    return f"{BASE}/content/equities/EQUITY_L.csv"


def _read_csv(raw: bytes) -> pd.DataFrame:
    if raw[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
            raw = z.read(name)
    df = pd.read_csv(io.BytesIO(raw), dtype=str, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    return df.apply(lambda s: s.str.strip() if s.dtype == object else s)


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.strip().replace({"-": None, "": None}), errors="coerce")


PRICE_COLUMNS = ["date", "symbol", "isin", "series", "open", "high", "low", "close", "prev_close", "volume", "turnover", "trades"]


def parse_bhavcopy(raw: bytes) -> pd.DataFrame:
    """Either bhavcopy format -> one row per security: PRICE_COLUMNS."""
    df = _read_csv(raw)
    if "TckrSymb" in df.columns:  # UDiFF
        df = df[df.get("FinInstrmTp", "STK").isin(["STK"])] if "FinInstrmTp" in df.columns else df
        out = pd.DataFrame({
            "date": pd.to_datetime(df["TradDt"]).dt.date,
            "symbol": df["TckrSymb"], "isin": df["ISIN"], "series": df["SctySrs"],
            "open": _num(df["OpnPric"]), "high": _num(df["HghPric"]), "low": _num(df["LwPric"]),
            "close": _num(df["ClsPric"]), "prev_close": _num(df["PrvsClsgPric"]),
            "volume": _num(df["TtlTradgVol"]), "turnover": _num(df["TtlTrfVal"]),
            "trades": _num(df["TtlNbOfTxsExctd"]),
        })
    elif "SYMBOL" in df.columns and "TOTTRDQTY" in df.columns:  # legacy
        out = pd.DataFrame({
            "date": pd.to_datetime(df["TIMESTAMP"], format="%d-%b-%Y").dt.date,
            "symbol": df["SYMBOL"], "isin": df["ISIN"], "series": df["SERIES"],
            "open": _num(df["OPEN"]), "high": _num(df["HIGH"]), "low": _num(df["LOW"]),
            "close": _num(df["CLOSE"]), "prev_close": _num(df["PREVCLOSE"]),
            "volume": _num(df["TOTTRDQTY"]), "turnover": _num(df["TOTTRDVAL"]),
            "trades": _num(df["TOTALTRADES"]),
        })
    else:
        raise ValueError("not a recognised NSE bhavcopy file")
    return out[PRICE_COLUMNS].reset_index(drop=True)


def parse_delivery(raw: bytes) -> pd.DataFrame:
    df = _read_csv(raw)
    return pd.DataFrame({
        "date": pd.to_datetime(df["DATE1"], format="%d-%b-%Y").dt.date,
        "symbol": df["SYMBOL"], "series": df["SERIES"],
        "deliv_qty": _num(df["DELIV_QTY"]), "deliv_pct": _num(df["DELIV_PER"]),
    })


def parse_index_close(raw: bytes) -> pd.DataFrame:
    df = _read_csv(raw)
    return pd.DataFrame({
        "date": pd.to_datetime(df["Index Date"], format="%d-%m-%Y").dt.date,
        "index_name": df["Index Name"], "close": _num(df["Closing Index Value"]),
    }).dropna(subset=["close"])


def parse_nifty500_list(raw: bytes) -> pd.DataFrame:
    df = _read_csv(raw)
    return pd.DataFrame({"symbol": df["Symbol"], "name": df["Company Name"], "industry": df["Industry"], "isin": df["ISIN Code"]})


def parse_equity_list(raw: bytes) -> pd.DataFrame:
    df = _read_csv(raw)
    return pd.DataFrame({"symbol": df["SYMBOL"], "name": df["NAME OF COMPANY"], "isin": df["ISIN NUMBER"],
                         "listed": pd.to_datetime(df["DATE OF LISTING"], format="%d-%b-%Y", errors="coerce").dt.date})
