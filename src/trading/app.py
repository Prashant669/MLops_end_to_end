"""Step 22: the daily suggestions screen. Run with `trading dashboard`."""

from __future__ import annotations

import html
import os
import json

import streamlit as st

from trading import paths

# Real data folder (data/) unless TRADING_DATA_DIR says otherwise.
os.environ.setdefault("TRADING_DATA_DIR", str(paths.dashboard_dir()))
from trading.settings import load_settings

st.set_page_config(page_title="Daily suggestions", layout="wide")
E = html.escape

CSS = """
<style>
.block-container{max-width:1200px;padding-top:1.2rem}
.demo{background:#fff4d6;color:#5c4400;border:1px solid #f0dc9c;border-radius:8px;padding:8px 12px;font-size:14px;margin-bottom:8px}
.hdr{font-size:14px;color:#666}
.nm{font-size:18px;font-weight:600;line-height:1.25}
.meta{font-size:13px;color:#666}
.tag{font-size:13px;font-weight:700;padding:3px 10px;border-radius:6px;color:#fff;float:right}
.mid{font-size:38px;font-weight:700;line-height:1.05}
.bar{position:relative;height:30px;margin:6px 0 2px}
.trk{position:absolute;left:0;right:0;top:13px;height:4px;background:#e3e8ec;border-radius:2px}
.cap{display:flex;justify-content:space-between;font-size:13px;color:#555}
.stats{display:flex;gap:18px;flex-wrap:wrap;border-top:1px solid #eef1f3;border-bottom:1px solid #eef1f3;padding:8px 0;margin:8px 0}
.stats b{display:block;font-size:18px}
.stats span{font-size:12.5px;color:#666}
.why{font-size:14px;line-height:1.45;margin:3px 0}
.ref{font-size:11.5px;font-weight:600;color:#2e6f8e;background:#e3ecf0;border-radius:4px;padding:1px 5px}
.fail{font-size:13px;color:#8a5a00}
.kpi b{font-size:24px;display:block}
.kpi{display:inline-block;margin-right:28px;font-size:14px;color:#555}
</style>"""
st.markdown(CSS, unsafe_allow_html=True)

doc_path = paths.reports_dir() / "latest_suggestions.json"
if not doc_path.exists():
    st.title("Today's suggestions")
    st.info("No suggestions yet. Run `trading backfill`, then `trading train`, then `trading daily`.\n\n"
            "Real data comes from NSE's daily bhavcopy files and AMFI's NAV files. Example: "
            "`trading backfill --start 2019-01-01`, then `trading train`, then `trading daily`, "
            "then refresh this page.")
    st.stop()
doc = json.loads(doc_path.read_text())
s = load_settings()
names = {n: s.horizons.get(n).label for n in s.horizons.names()}
first = next(iter(names))

if doc.get("demo"):
    st.markdown('<div class="demo">Demo: every stock, fund and number on this screen is made up, to show how the app works. Nothing here is a real recommendation.</div>', unsafe_allow_html=True)
st.markdown(f'<div class="hdr">Data as of NSE close {E(doc["as_of"])} · generated {E(doc["generated_at"][:16].replace("T", " "))} UTC · '
            f'{doc["stocks_scored"]:,} stocks scored · {doc["skipped_bad_data"]} rows skipped for bad data</div>', unsafe_allow_html=True)
st.title("Today's stock suggestions")

c1, c2, c3 = st.columns([2.2, 1.4, 1.2])
with c1:
    query = st.text_input("Search any stock or fund", placeholder="Name or NSE symbol", key="q").strip()
with c2:
    sort = st.segmented_control("Sort by", ["Highest probability", "Highest return"],
                                default="Highest probability" if s.default_sort.value == "probability" else "Highest return", key="sort")
with c3:
    top = st.segmented_control("Show top", [5, 10, 20, 50], default=s.horizons.get(first).top_n if s.horizons.get(first).top_n in (5, 10, 20, 50) else 5, key="top")
w1, w2 = st.columns([3, 1.4])
with w1:
    window = st.segmented_control("Holding period", list(names), format_func=lambda k: names[k], default=first, key="win")
with w2:
    show = st.segmented_control("Show", ["Buy ideas", "Sell / avoid", "Both"], default="Buy ideas", key="show")
show = show or "Buy ideas"
window = window or first
status = (doc.get("horizon_status") or {}).get(window, "ok")
sort = sort or "Highest probability"
top = top or 5

all_s = doc["suggestions"]
key = (lambda x: (x["prob"], x["p50"])) if sort == "Highest probability" else (lambda x: (x["p50"], x["prob"]))
if query:
    q = query.lower()
    items = sorted([x for x in all_s if q in x["name"].lower() or q in x["symbol"].lower()], key=key, reverse=True)
    st.caption(f'{len(items)} result{"s" if len(items) != 1 else ""} for "{query}" across all holding periods, including ones that did not make today\'s list')
else:
    want = {"Buy ideas": {"Buy"}, "Sell / avoid": {"Sell"}, "Both": {"Buy", "Sell"}}[show]
    pool = [x for x in all_s if x["horizon"] == window and x["passes_filters"] and x["action"] in want]
    items = sorted(pool, key=key, reverse=True)[: int(top)]
    st.caption(f"Showing top {len(items)} of {len(pool)} suggestions that pass your filters, sorted by "
               f"{'chance of profit' if sort == 'Highest probability' else 'middle expected return'}.")
    if status != "ok":
        st.warning(f"No suggestions for {names[window]}: {status}")
    elif not pool:
        st.info("Nothing passes your filters in this window today. That is a valid answer: no suggestion beats a weak one. "
                "Search a stock to see its full score card anyway.")


def pct(v: float) -> str:
    return f"{'+' if v > 0 else '−' if v < 0 else ''}{abs(v):.1f}%"


def card(x: dict, rank: int | None) -> None:
    sell = x["action"] == "Sell"
    color = "#c2362b" if sell else ("#0f7b4b" if x["action"] == "Buy" else "#666")
    lo, hi = min(x["p10"], 0) - 2, max(x["p90"], 0) + 2
    P = lambda v: (v - lo) / (hi - lo) * 100  # noqa: E731
    per = " a year" if x.get("per_year") else ""
    rank_txt = f"#{rank} · " if rank else ""
    whole = f"{names.get(x['horizon'], x['horizon'])} · " if query else ""
    h = [f'<span class="tag" style="background:{color}">{E(x["action"])}</span>',
         f'<div class="nm">{E(x["name"])}</div><div class="meta">{rank_txt}{E(whole)}{E(x["meta"])}</div>',
         f'<div style="margin-top:10px"><span class="mid" style="color:{color}">{pct(x["p50"])}</span> '
         f'<span style="font-size:14px;color:#444">expected return{per}, {E(x["window_text"])}</span></div>',
         f'<div class="bar"><div class="trk"></div>'
         f'<div style="position:absolute;top:7px;height:16px;border-radius:8px;background:rgba(46,111,142,.28);left:{P(x["p10"]):.1f}%;width:{P(x["p90"]) - P(x["p10"]):.1f}%"></div>'
         f'<div style="position:absolute;top:0;height:30px;width:2px;background:#888;left:{P(0):.1f}%"></div>'
         f'<div style="position:absolute;top:3px;height:24px;width:4px;border-radius:2px;background:{color};left:calc({P(x["p50"]):.1f}% - 2px)"></div></div>',
         f'<div class="cap"><span>Bad case {pct(x["p10"])}</span><span>Good case {pct(x["p90"])}</span></div>',
         (f'<div class="meta">vs Nifty 50: {pct(x["vs_nifty_pct"])} expected (the Nifty typically moves {pct(x["nifty_typical_pct"])} {E(x["window_text"])})</div>'
          if x.get("vs_nifty_pct") is not None else ""),
         f'<div class="meta">{x["model"]["coverage"] * 10:.0f} in 10 past outcomes fell inside the shaded range · after costs and tax</div>',
         '<div class="stats">', f'<div><b>{x["prob"] * 100:.0f}%</b><span>{E(x["prob_label"])}</span></div>']
    if x.get("entry_zone"):
        h.append(f'<div><b>₹{x["entry_zone"][0]:,.0f}–{x["entry_zone"][1]:,.0f}</b><span>buy zone</span></div>')
    if x.get("exit_below"):
        h.append(f'<div><b style="color:#c2362b">₹{x["exit_below"]:,.0f}</b><span>exit if below</span></div>')
    h.append(f'<div><b>₹{x["close"]:,.2f}</b><span>{"NAV" if x["kind"] == "fund" else "last close"}</span></div></div>')
    h.append('<div style="font-size:14px;font-weight:600">Why</div>')
    for w in x.get("why", []):
        h.append(f'<div class="why">{E(w["text"])} <span class="ref">{E(w["ref"])}</span></div>')
    if x.get("risk"):
        h.append(f'<div class="why"><b>Risk:</b> {E(x["risk"]["text"])} <span class="ref">{E(x["risk"]["ref"])}</span></div>')
    if x.get("filtered_out_because"):
        h.append(f'<div class="fail">Not on today\'s list: {E("; ".join(x["filtered_out_because"]))}</div>')
    with st.container(border=True):
        st.markdown("".join(h), unsafe_allow_html=True)
        with st.expander("Explanation and sources"):
            by = "written by the LLM, every claim checked against the sources" if x.get("explanation_by") == "llm" else "built directly from the sources"
            st.markdown(f"{E(x.get('explanation', ''))}\n\n*{by}*")
            for e in x["evidence"]:
                link = f" · [{E(e['file'])}]" if e.get("file") else ""
                sha = f" · sha256 {e['sha256'][:12]}…" if e.get("sha256") else ""
                st.markdown(f"**{E(e['id'])}** {E(e['fact'])}  \n<span style='font-size:12.5px;color:#666'>{E(e['source'])}{E(link)}{E(sha)}</span>", unsafe_allow_html=True)


cols = st.columns(3)
for i, x in enumerate(items):
    with cols[i % 3]:
        card(x, None if query else i + 1)

st.divider()
st.subheader(f"How past top picks for {names[window]} turned out")
bt = (doc.get("backtests") or {}).get(window) or {}
live = (doc.get("scorecard") or {}).get(window) or {}
kp = []
if bt.get("periods"):
    kp += [(f'{bt["calls"]:,}', f'past top picks {bt["first"][:4]}–{bt["last"][:4]}'),
           (f'{bt["hit_rate"] * 100:.0f}%', "made a profit after costs and tax"),
           (f'{(bt.get("beat_index_rate") or 0) * 100:.0f}%', "beat the Nifty 50"),
           (pct(bt["avg_return_pct"]), "average return after costs and tax"),
           (pct(bt.get("avg_predicted_pct") or 0), "average the model had predicted"),
           (pct(bt["index_avg_pct"]), "Nifty 50 over the same windows"),
           (pct(bt.get("avg_loss_when_wrong_pct") or 0), "average result when wrong")]
kp.append((f'{live.get("graded", 0)} of {live.get("calls", 0)}', "live suggestions graded so far"))
if live.get("right_rate") is not None:
    kp.append((f'{live["right_rate"] * 100:.0f}%', "live calls that were right"))
st.markdown("".join(f'<div class="kpi"><b>{E(a)}</b>{E(b)}</div>' for a, b in kp), unsafe_allow_html=True)
st.caption("Backtest = walk-forward: each year was predicted by a model trained only on earlier years, and its "
           "chances were calibrated only on years before it. "
           "Live results count only suggestions made before their outcome was known.")

with st.expander("Data health"):
    # Read from a file the pipeline writes, so the dashboard never locks the database.
    hp = paths.reports_dir() / "health.json"
    if hp.exists():
        st.dataframe(json.loads(hp.read_text()), hide_index=True)
    else:
        st.write("No health report yet. It is written by `trading backfill` and `trading daily`.")
