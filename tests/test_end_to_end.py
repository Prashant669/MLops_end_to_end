"""Whole pipeline on made-up files in the real NSE/AMFI formats: parse -> store -> train -> suggest."""

import json
from datetime import date

import pytest


@pytest.mark.slow
def test_demo_pipeline(tmp_path, monkeypatch):
    monkeypatch.setenv("TRADING_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("TRADING_NO_LLM", "1")
    from trading import demo, explain, paths

    out = demo.build(years=5, end=date(2026, 6, 30), n_stocks=40)
    assert out["backfill"]["days_loaded"] > 1000 and not out["backfill"]["errors"]
    assert all("version" in v for v in out["train"].values()), out["train"]
    doc = json.loads((paths.reports_dir() / "latest_suggestions.json").read_text())
    assert doc["demo"] and doc["as_of"] <= "2026-06-30"
    stocks = [x for x in doc["suggestions"] if x["kind"] == "stock"]
    assert {x["horizon"] for x in stocks} == {"very_short", "short_term", "long_term"}
    for x in stocks[:30]:
        assert x["p10"] <= x["p50"] <= x["p90"]
        assert 0 <= x["prob"] <= 1
        ids = {e["id"] for e in x["evidence"]}
        assert all(w["ref"] in ids for w in x["why"])
        assert all(e.get("sha256") for e in x["evidence"][:-1]), "every data fact names its source file"
        assert explain.validate(x["explanation"], explain.packet(x)) == []
    assert any(x["kind"] == "fund" for x in doc["suggestions"])
