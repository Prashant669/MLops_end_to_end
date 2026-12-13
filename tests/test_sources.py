import io
import zipfile
from datetime import date

import pandas as pd

from trading.sources import amfi, nse


def _zip(text):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("x.csv", text)
    return b.getvalue()


UDIFF = ("TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,XpryDt,FininstrmActlXpryDt,StrkPric,OptnTp,FinInstrmNm,"
         "OpnPric,HghPric,LwPric,ClsPric,LastPric,PrvsClsgPric,UndrlygPric,SttlmPric,OpnIntrst,ChngInOpnIntrst,TtlTradgVol,TtlTrfVal,"
         "TtlNbOfTxsExctd,SsnId,NewBrdLotQty,Rmks,Rsvd1,Rsvd2,Rsvd3,Rsvd4\n"
         "2026-12-11,2026-12-11,CM,NSE,STK,2885,INE002A01018,ABC,EQ,,,,,ABC LTD,100,110,95,105,105,99,,105,,,1000,105000,50,F1,1,,,,,\n")
LEGACY = ("SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP,TOTALTRADES,ISIN,\n"
          "ABC,EQ,100,110,95,105,105,99,1000,105000,02-JAN-2023,50,INE002A01018,\n")


def test_urls_switch_format_on_udiff_date():
    assert "BhavCopy_NSE_CM_0_0_0_20241001" in nse.bhavcopy_url(date(2024, 10, 1))
    assert nse.bhavcopy_url(date(2023, 1, 2)).endswith("/2023/JAN/cm02JAN2023bhav.csv.zip")


def test_both_bhavcopy_formats_parse_the_same():
    a = nse.parse_bhavcopy(_zip(UDIFF)).iloc[0]
    b = nse.parse_bhavcopy(_zip(LEGACY)).iloc[0]
    for col in ("symbol", "series", "close", "prev_close", "volume", "turnover"):
        assert a[col] == b[col]
    assert a["date"] == date(2026, 12, 11) and b["date"] == date(2023, 1, 2)


def test_delivery_and_index_parse():
    d = nse.parse_delivery(b"SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE, AVG_PRICE, TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER\n"
                           b"ABC, EQ, 11-Dec-2026, 99, 100, 110, 95, 105, 105, 104, 1000, 1.05, 50, 620, 62.00\n")
    assert d.iloc[0]["deliv_pct"] == 62 and d.iloc[0]["series"] == "EQ"
    i = nse.parse_index_close(b"Index Name,Index Date,Open Index Value,High Index Value,Low Index Value,Closing Index Value,Points Change,Change(%),Volume,Turnover (Rs. Cr.),P/E,P/B,Div Yield\n"
                              b"Nifty 50,11-12-2026,-,-,-,25000.5,-,-,-,-,-,-,-\n")
    assert i.iloc[0]["close"] == 25000.5 and i.iloc[0]["date"] == date(2026, 12, 11)


def test_amfi_both_layouts_and_category():
    latest = (b"Scheme Code;ISIN Div Payout/ ISIN Growth;ISIN Div Reinvestment;Scheme Name;Net Asset Value;Date\n\n"
              b"Open Ended Schemes(Equity Scheme - Large Cap Fund)\n\nSome Mutual Fund\n\n"
              b"100001;INF1;-;Some Fund - Direct Plan - Growth;123.4567;11-Dec-2026\n")
    hist = (b"Scheme Code;Scheme Name;ISIN Div Payout/ISIN Growth;ISIN Div Reinvestment;Net Asset Value;Repurchase Price;Sale Price;Date\n\n"
            b"Open Ended Schemes(Equity Scheme - Large Cap Fund)\n\nSome Mutual Fund\n\n"
            b"100001;Some Fund - Direct Plan - Growth;INF1;;120.0;;;10-Dec-2026\n")
    a, h = amfi.parse_nav_text(latest), amfi.parse_nav_text(hist)
    assert a.iloc[0]["nav"] == 123.4567 and h.iloc[0]["nav"] == 120.0
    assert a.iloc[0]["category"] == h.iloc[0]["category"] == "Equity Scheme - Large Cap Fund"
    assert a.iloc[0]["scheme_name"] == h.iloc[0]["scheme_name"]


def test_history_requests_stay_within_90_days():
    url = amfi.history_url(date(2026, 1, 1), date(2026, 3, 31))
    assert "frmdt=01-Jan-2026" in url and "todt=31-Mar-2026" in url
