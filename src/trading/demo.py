"""Demo mode: made-up market data written in the exact NSE and AMFI file formats,
then run through the real pipeline (parse, validate, store, train, suggest).

Nothing here is real. The data folder gets a DEMO marker and the dashboard says so on every screen.
"""

from __future__ import annotations

import io
import zipfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import paths, pipeline
from .settings import load_settings
from .sources import amfi, nse
from .sources.fetch import MirrorFetcher

INDUSTRIES = ["Cement", "Pharma", "IT services", "Banks", "NBFC", "Retail", "Chemicals", "Power", "Auto", "FMCG"]
WORDS = ["Aarav", "Northline", "Kaveri", "Sunbeam", "Meridian", "Indus", "Godavari", "Coastal", "Vindhya", "Saptagiri",
         "Narmada", "Himalaya", "Deccan", "Ganga", "Konkan", "Malabar", "Satpura", "Aravalli", "Tapti", "Krishna"]
FUND_CATS = ["Equity Scheme - Large Cap Fund", "Equity Scheme - Flexi Cap Fund", "Other Scheme - Index Funds"]


def _zip(name: str, text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(name, text)
    return buf.getvalue()


def _trading_days(start: date, end: date, rng) -> list[date]:
    days = [d.date() for d in pd.bdate_range(start, end)]
    holidays = set(rng.choice(len(days), size=len(days) // 25, replace=False))
    return [d for i, d in enumerate(days) if i not in holidays]


def make_files(folder: Path, start: date, end: date, n_stocks: int = 80, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    days = _trading_days(start, end, rng)
    T = len(days)
    syms = [f"{WORDS[i % len(WORDS)].upper()}{'' if i < len(WORDS) else i // len(WORDS)}" for i in range(n_stocks)]
    names = [f"{WORDS[i % len(WORDS)]} {INDUSTRIES[i % len(INDUSTRIES)].split()[0]} Ltd" + ("" if i < len(WORDS) else f" {i // len(WORDS) + 1}") for i in range(n_stocks)]
    inds = [INDUSTRIES[i % len(INDUSTRIES)] for i in range(n_stocks)]
    isins = [f"INE{i:03d}D{rng.integers(10000, 99999)}" for i in range(n_stocks)]
    beta = rng.uniform(0.6, 1.4, n_stocks)
    mkt = rng.normal(0.0004, 0.010, T)
    alpha = np.zeros((T, n_stocks))
    for t in range(1, T):  # slowly drifting stock-specific trend: the pattern a model can find
        alpha[t] = 0.995 * alpha[t - 1] + rng.normal(0, 0.0001, n_stocks)
    noise = rng.normal(0, 0.016, (T, n_stocks))
    rets = beta * mkt[:, None] + alpha + noise
    close = 100 * rng.uniform(0.5, 20, n_stocks) * np.exp(np.cumsum(rets, axis=0))
    shares = rng.uniform(5e7, 5e8, n_stocks)
    split_stock, split_day = 3, T // 2
    close[split_day:, split_stock] /= 2  # a 1:2 split
    vol_base = rng.uniform(2e5, 5e6, n_stocks)
    mcap = close * shares
    w = mcap / mcap.sum(axis=1, keepdims=True)
    index = 10000 * np.exp(np.cumsum((w[:-1] * rets[1:]).sum(axis=1)))
    index = np.concatenate([[10000], index])

    for t, d in enumerate(days):
        c = close[t]
        prev = close[t - 1] if t else c
        prev_reported = prev.copy()
        if t == split_day:
            prev_reported[split_stock] = prev[split_stock] / 2
        o = prev_reported * (1 + rng.normal(0, 0.004, n_stocks))
        hi = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.006, n_stocks)))
        lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.006, n_stocks)))
        vol = (vol_base * np.exp(rng.normal(0, 0.4, n_stocks)) * (1 + 50 * np.abs(alpha[t]))).round()
        if t == split_day:
            vol_base[split_stock] *= 2
        tv = vol * c
        trades = (vol / rng.uniform(80, 200, n_stocks)).round()
        deliv = np.clip(45 + 4000 * alpha[t] + rng.normal(0, 8, n_stocks), 5, 95)
        if d >= nse.UDIFF_START:
            df = pd.DataFrame({"TradDt": d.isoformat(), "BizDt": d.isoformat(), "Sgmt": "CM", "Src": "NSE", "FinInstrmTp": "STK",
                               "FinInstrmId": range(1, n_stocks + 1), "ISIN": isins, "TckrSymb": syms, "SctySrs": "EQ",
                               "XpryDt": "", "FininstrmActlXpryDt": "", "StrkPric": "", "OptnTp": "", "FinInstrmNm": names,
                               "OpnPric": o.round(2), "HghPric": hi.round(2), "LwPric": lo.round(2), "ClsPric": c.round(2),
                               "LastPric": c.round(2), "PrvsClsgPric": prev_reported.round(2), "UndrlygPric": "", "SttlmPric": c.round(2),
                               "OpnIntrst": "", "ChngInOpnIntrst": "", "TtlTradgVol": vol.astype(int), "TtlTrfVal": tv.round(2),
                               "TtlNbOfTxsExctd": trades.astype(int), "SsnId": "F1", "NewBrdLotQty": 1, "Rmks": "",
                               "Rsvd1": "", "Rsvd2": "", "Rsvd3": "", "Rsvd4": ""})
            name = Path(nse.bhavcopy_url(d)).name
        else:
            df = pd.DataFrame({"SYMBOL": syms, "SERIES": "EQ", "OPEN": o.round(2), "HIGH": hi.round(2), "LOW": lo.round(2),
                               "CLOSE": c.round(2), "LAST": c.round(2), "PREVCLOSE": prev_reported.round(2),
                               "TOTTRDQTY": vol.astype(int), "TOTTRDVAL": tv.round(2), "TIMESTAMP": d.strftime("%d-%b-%Y").upper(),
                               "TOTALTRADES": trades.astype(int), "ISIN": isins})
            name = Path(nse.bhavcopy_url(d)).name
        (folder / name).write_bytes(_zip(name[:-4], df.to_csv(index=False)))
        dl = pd.DataFrame({"SYMBOL": syms, " SERIES": " EQ", " DATE1": " " + d.strftime("%d-%b-%Y"), " PREV_CLOSE": prev_reported.round(2),
                           " OPEN_PRICE": o.round(2), " HIGH_PRICE": hi.round(2), " LOW_PRICE": lo.round(2), " LAST_PRICE": c.round(2),
                           " CLOSE_PRICE": c.round(2), " AVG_PRICE": c.round(2), " TTL_TRD_QNTY": vol.astype(int),
                           " TURNOVER_LACS": (tv / 1e5).round(2), " NO_OF_TRADES": trades.astype(int),
                           " DELIV_QTY": (vol * deliv / 100).astype(int), " DELIV_PER": deliv.round(2)})
        (folder / Path(nse.delivery_url(d)).name).write_text(dl.to_csv(index=False))
        ix = pd.DataFrame({"Index Name": [nse.BENCHMARK, "Nifty Next 50"], "Index Date": d.strftime("%d-%m-%Y"),
                           "Open Index Value": "-", "High Index Value": "-", "Low Index Value": "-",
                           "Closing Index Value": [round(index[t], 2), round(index[t] * 3.1, 2)], "Points Change": "-",
                           "Change(%)": "-", "Volume": "-", "Turnover (Rs. Cr.)": "-", "P/E": "-", "P/B": "-", "Div Yield": "-"})
        (folder / Path(nse.index_url(d)).name).write_text(ix.to_csv(index=False))

    lst = pd.DataFrame({"Company Name": names, "Industry": inds, "Symbol": syms, "Series": "EQ", "ISIN Code": isins})
    (folder / Path(nse.nifty500_list_url()).name).write_text(lst.to_csv(index=False))
    _make_navs(folder, days, start, end, rng)
    return {"days": T, "stocks": n_stocks}


def _make_navs(folder: Path, days: list[date], start: date, end: date, rng) -> None:
    schemes = []
    code = 150001
    for cat in FUND_CATS:
        for j in range(4):
            drift = rng.uniform(0.07, 0.16) / 252
            vol = rng.uniform(0.11, 0.18) / np.sqrt(252)
            nav = 10 * rng.uniform(1, 8) * np.exp(np.cumsum(rng.normal(drift - vol ** 2 / 2, vol, len(days))))
            schemes.append((code, f"Example {WORDS[(code + j) % len(WORDS)]} {cat.split(' - ')[-1]} - Direct Plan - Growth", cat, nav))
            code += 1
    by_day = {d: i for i, d in enumerate(days)}
    s = start
    while s <= end:
        e = min(s + timedelta(days=amfi.MAX_HISTORY_DAYS - 1), end)
        lines = ["Scheme Code;Scheme Name;ISIN Div Payout/ISIN Growth;ISIN Div Reinvestment;Net Asset Value;Repurchase Price;Sale Price;Date", ""]
        for cat in FUND_CATS:
            lines += [f"Open Ended Schemes({cat})", "", "Example Mutual Fund", ""]
            for code_, name, c, nav in schemes:
                if c != cat:
                    continue
                for d in days:
                    if s <= d <= e:
                        lines.append(f"{code_};{name};INF000X{code_};;{nav[by_day[d]]:.4f};;;{d:%d-%b-%Y}")
        url = amfi.history_url(s, e)
        name = "navhistory_" + url.split("?")[1].replace("=", "_").replace("&", "_") + ".txt"
        (folder / name).write_text("\n".join(lines))
        s = e + timedelta(days=1)


def build(years: int = 8, end: date | None = None, n_stocks: int = 80) -> dict:
    """Make demo files, then run backfill -> train -> suggest exactly as on real data."""
    root = paths.data_dir()
    (root / "DEMO").write_text("Made-up data. Not a real market.\n")
    end = end or date.today() - timedelta(days=1)
    start = date(end.year - years, 1, 1)
    mirror = root / "mirror"
    made = make_files(mirror, start, end, n_stocks=n_stocks)
    fetcher = MirrorFetcher(mirror)
    bf = pipeline.backfill(start, end, fetcher)
    tr = pipeline.train(load_settings())
    doc = pipeline.suggest(load_settings())
    return {"made": made, "backfill": bf, "train": tr, "as_of": doc["as_of"],
            "shown": sum(1 for x in doc["suggestions"] if x["passes_filters"])}
