"""Steps 19-20: score every stock and fund, apply your filters, and attach an evidence packet to each call.

Every number in a suggestion comes from a stored file or a saved model; each fact
names the file (with its SHA-256) it was computed from.
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

from . import features, funds, model, paths, store
from .settings import Settings

log = logging.getLogger(__name__)

DELIVERY_FEATURES = {"deliv_pct", "deliv_pct_20", "deliv_pct_5"}
INDEX_FEATURES = {"idx_ret_63", "idx_dist_ma200"}
MARKET_WIDE = INDEX_FEATURES | {"breadth_200"}  # same for every stock, so never given as a reason for one


def _file_ref(con, file_id: str | None) -> dict:
    m = store.manifest_row(con, file_id) if file_id else None
    if not m:
        return {"file": None, "sha256": None, "url": None}
    return {"file": m["path"], "sha256": m["sha256"], "url": m["url"], "fetched_at": str(m["fetched_at"])}


def _day_file(con, source: str, d: date) -> str | None:
    r = con.execute("SELECT file_id FROM manifest WHERE source = ? AND trade_date = ? AND status = 'loaded' ORDER BY fetched_at DESC LIMIT 1", [source, d]).fetchone()
    return r[0] if r else None


def _source_for(con, feat: str, d: date, hist_from: date) -> tuple[str, dict]:
    if feat in DELIVERY_FEATURES:
        fid = _day_file(con, "nse_delivery", d)
        return f"NSE delivery file {d:%d %b %Y}", _file_ref(con, fid)
    if feat in INDEX_FEATURES:
        fid = _day_file(con, "nse_index", d)
        return f"NSE index closes {d:%d %b %Y} (history from {hist_from:%b %Y})", _file_ref(con, fid)
    fid = _day_file(con, "nse_bhavcopy", d)
    return f"NSE bhavcopy {d:%d %b %Y} (price history from {hist_from:%b %Y})", _file_ref(con, fid)


def _evidence_item(eid: str, text: str, source: str, ref: dict, as_of: date) -> dict:
    return {"id": eid, "fact": text, "source": source, "as_of": as_of.isoformat(), **ref}


def _stock_suggestions(con, s: Settings, feats: pd.DataFrame, info: pd.DataFrame) -> tuple[list[dict], dict]:
    """Returns (suggestions, {horizon: status message}) for every horizon in your settings."""
    as_of = feats["date"].max()
    today = feats[feats["date"] == as_of].dropna(subset=["ret_126", "vol_60"]).copy()
    hist_from = feats["date"].min().date()
    f = s.suggestion_filters
    out, status = [], {}
    for name, w in model.windows(s).items():
        bundle = model.load(name)
        if bundle is None:
            rp = model.report_path(name)
            msg = json.loads(rp.read_text()).get("message") if rp.exists() else None
            status[name] = msg or "no model yet: run `trading train`"
            log.warning("%s: %s", name, status[name])
            continue
        meta = bundle["meta"]
        h = s.horizons.get(name)
        sc = model.score(bundle, today, w)
        bt = meta["backtest"]
        status[name] = "ok"
        model_fact = (f"Model {meta['version']}: checked on {meta['checked_from']} to {meta['checked_to']}, which it never trained on; "
                      f"{bt.get('calls', 0):,} past top picks, {bt.get('hit_rate', 0) * 100:.0f}% made a profit after costs and tax, "
                      f"{bt.get('beat_index_rate', 0) * 100:.0f}% beat the Nifty 50; "
                      f"{meta['range_coverage'] * 10:.0f} in 10 outcomes fell inside the predicted range")
        for i, row in today.iterrows():
            r = sc.loc[i]
            p = float(r["p"])
            sym = row["symbol"]
            d = row["date"].date()
            if p >= f.min_probability:
                action, prob = "Buy", p
            elif 1 - p >= f.min_probability:
                action, prob = "Sell", 1 - p
            else:
                action, prob = "Hold", max(p, 1 - p)
            contrib = pd.Series(r["contrib"], index=model.features_of(bundle["model"]))
            sign = -1 if action == "Sell" else 1
            ranked = (contrib * sign).sort_values(ascending=False)
            own = [c for c in ranked.index if c not in MARKET_WIDE and pd.notna(row[c])]
            pros = [c for c in own if ranked[c] > 0][:3]
            cons = [c for c in own[::-1] if ranked[c] < 0][:1]
            evidence, why = [], []
            for k, feat in enumerate(pros + cons, start=1):
                src, ref = _source_for(con, feat, d, hist_from)
                txt = features.fmt(feat, float(row[feat]))
                evidence.append(_evidence_item(f"E{k}", txt, src, ref, d))
                if feat in pros:
                    why.append({"text": txt[0].upper() + txt[1:], "ref": f"E{k}"})
            risk = None
            if cons:
                risk = {"text": evidence[-1]["fact"][0].upper() + evidence[-1]["fact"][1:] + " counts against this call", "ref": evidence[-1]["id"]}
            m_id = f"E{len(evidence) + 1}"
            evidence.append(_evidence_item(m_id, model_fact, f"Saved model {meta['version']}, report backtest_{name}.json", {"file": f"reports/backtest_{name}.json", "sha256": None, "url": None}, d))
            close = float(row["close"])
            atr = float(row["atr14_pct"]) if pd.notna(row["atr14_pct"]) else 0.02
            p10, p50, p90 = float(r["p10"]), float(r["p50"]), float(r["p90"])
            liq = float(row["turnover_cr_20"]) if pd.notna(row["turnover_cr_20"]) else 0.0
            fails = []
            if action == "Hold":
                fails.append("chance of profit and of loss are both below your minimum")
            if action == "Buy" and p50 < h.min_expected_return_pct:
                fails.append(f"middle estimate {p50:+.1f}% is below your {h.min_expected_return_pct:g}%")
            if liq < f.min_avg_daily_value_cr:
                fails.append(f"traded value ₹{liq:.1f} crore/day is below your ₹{f.min_avg_daily_value_cr:g} crore")
            inf = info.get(sym, {})
            out.append({
                "id": f"{d}-{name}-{sym}", "kind": "stock", "horizon": name, "symbol": sym,
                "name": inf.get("name") or sym, "meta": f"NSE · {inf.get('industry') or 'Equity'}",
                "action": action, "prob": round(prob, 4), "p_profit": round(p, 4),
                "prob_label": "chance of a loss" if action == "Sell" else "chance of profit",
                "p10": round(p10, 2), "p50": round(p50, 2), "p90": round(p90, 2), "per_year": False,
                "vs_nifty_pct": round(float(r["pred_excess"]), 2), "nifty_typical_pct": round(float(r["idx_mean"]), 2),
                "window_text": w.label, "close": close,
                "entry_zone": [round(close * 0.99, 2), round(close * 1.01, 2)] if action == "Buy" else None,
                "exit_below": round(close * (1 - f.stop_loss_atr_multiple * atr), 2) if action == "Buy" else None,
                "liquidity_cr": round(liq, 2), "why": why, "risk": risk, "evidence": evidence,
                "model": {"version": meta["version"], "hit_rate": bt.get("hit_rate"), "calls": bt.get("calls"),
                          "coverage": meta["range_coverage"], "backtest_from": bt.get("first"), "backtest_to": bt.get("last")},
                "passes_filters": not fails and action != "Hold", "filtered_out_because": fails, "as_of": d.isoformat(),
            })
    return out, status


def _fund_suggestions(con, s: Settings) -> list[dict]:
    m = funds.metrics(con)
    out = []
    if m.empty:
        return out
    names = s.horizons.names()
    fund_h = "1y" if "1y" in names else names[-1]
    h = s.horizons.get(fund_h)
    for r in m.itertuples():
        d = r.as_of.date()
        ref = _file_ref(con, r.file_id)
        src = f"AMFI NAV history to {d:%d %b %Y}"
        ev = [
            _evidence_item("E1", f"3-year return {r.cagr_3y * 100:+.1f}% a year, volatility {r.vol_3y * 100:.1f}%", src, ref, d),
            _evidence_item("E2", f"Rank {int(r.category_rank)} of {int(r.category_size)} in {r.category} by return per unit of risk", src, ref, d),
            _evidence_item("E3", f"Worst fall in 3 years {r.max_dd_3y * 100:.1f}%", src, ref, d),
            _evidence_item("E4", f"Beat its category median in {r.p_beat_category * 100:.0f}% of {r.windows:,} past 1-year windows", src, ref, d),
        ]
        p = float(r.p_beat_category)
        p50 = float(r.r1_p50) * 100
        fails = []
        if p < s.suggestion_filters.min_probability:
            fails.append("beat its category less often than your minimum")
        if p50 < h.min_expected_return_pct:
            fails.append(f"middle 1-year return {p50:+.1f}% is below your {h.min_expected_return_pct:g}%")
        out.append({
            "id": f"{d}-fund-{r.scheme_code}", "kind": "fund", "horizon": fund_h, "symbol": str(r.scheme_code),
            "name": r.scheme_name, "meta": f"Mutual fund · {r.category}", "action": "Buy" if not fails else "Hold",
            "prob": round(p, 4), "prob_label": "past 1-year windows that beat its category",
            "p10": round(float(r.r1_p10) * 100, 2), "p50": round(p50, 2), "p90": round(float(r.r1_p90) * 100, 2),
            "per_year": True, "window_text": "a year, from its own past 1-year returns", "close": float(r.nav),
            "entry_zone": None, "exit_below": None, "liquidity_cr": None,
            "why": [{"text": ev[1]["fact"], "ref": "E2"}, {"text": ev[0]["fact"], "ref": "E1"}, {"text": ev[3]["fact"], "ref": "E4"}],
            "risk": {"text": ev[2]["fact"], "ref": "E3"}, "evidence": ev,
            "model": {"version": "fund-history-v1", "hit_rate": None, "calls": int(r.windows), "coverage": 0.8,
                      "backtest_from": None, "backtest_to": None},
            "passes_filters": not fails, "filtered_out_because": fails, "as_of": d.isoformat(),
        })
    return out


def run(con, s: Settings, as_of: date | None = None) -> dict:
    """Score everything for the latest day (or as_of), save to the database and a JSON file."""
    end = as_of or con.execute("SELECT max(date) FROM prices").fetchone()[0]
    if end is None:
        raise RuntimeError("no prices loaded yet; run `trading backfill` first")
    start = end - timedelta(days=420)
    feats = features.build(con, start)
    feats = feats[feats["date"] <= pd.Timestamp(end)]
    info = {r.symbol: {"name": r.name, "industry": r.industry} for r in con.execute("SELECT * FROM stock_info").fetchdf().itertuples()}
    sugg, status = [], {}
    if s.markets.india_stocks:
        stocks, status = _stock_suggestions(con, s, feats, info)
        sugg += stocks
    if s.markets.mutual_funds:
        sugg += _fund_suggestions(con, s)
    as_of_d = feats["date"].max().date()
    con.execute("DELETE FROM suggestions WHERE as_of = ?", [as_of_d])
    if sugg:
        rows = pd.DataFrame([{"run_date": datetime.now(timezone.utc).date(), "as_of": as_of_d, "horizon": x["horizon"],
                              "kind": x["kind"], "symbol": x["symbol"], "payload": json.dumps(x, default=float)} for x in sugg])
        store.replace_rows(con, "suggestions", rows, "1=0", [])
    doc = {"as_of": as_of_d.isoformat(), "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "stocks_scored": int(feats[feats["date"] == feats["date"].max()]["symbol"].nunique()),
           "skipped_bad_data": int(con.execute("SELECT count(*) FROM quarantine WHERE date = ?", [as_of_d]).fetchone()[0]),
           "demo": paths.is_demo(), "horizon_status": status,
           "horizons": {n: s.horizons.get(n).label for n in s.horizons.names()}, "suggestions": sugg}
    (paths.reports_dir() / "latest_suggestions.json").write_text(json.dumps(doc, default=float))
    return doc
