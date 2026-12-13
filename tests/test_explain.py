from trading import explain

S = {"action": "Buy", "name": "ABC Ltd", "window_text": "in 40 trading days", "prob": 0.61, "prob_label": "chance to beat Nifty 50",
     "p10": -6.0, "p50": 4.5, "p90": 13.0,
     "why": [{"text": "6-month price change +18.2%", "ref": "E1"}], "risk": {"text": "1-month volatility +31.0%", "ref": "E2"},
     "evidence": [{"id": "E1", "fact": "6-month price change +18.2%", "source": "NSE bhavcopy 11 Dec 2026"},
                  {"id": "E2", "fact": "1-month volatility +31.0%", "source": "NSE bhavcopy 11 Dec 2026"},
                  {"id": "E3", "fact": "Model swing: 3,120 past calls, 57% beat the Nifty 50", "source": "model"}]}


def test_template_always_passes_its_own_check():
    pk = explain.packet(S)
    assert explain.validate(explain.template(S), pk) == []


def test_validator_catches_made_up_numbers_and_missing_citations():
    pk = explain.packet(S)
    assert any("numbers not in the evidence" in p for p in explain.validate("Up 18.2% and targets 75% next month [E1].", pk))
    assert any("no citation" in p for p in explain.validate("It is going up.", pk))
    assert any("unknown citation" in p for p in explain.validate("Up 18.2% [E9].", pk))
    assert any("banned" in p for p in explain.validate("A guaranteed winner [E1].", pk))
    assert explain.validate("The 6-month change is +18.2% [E1]. Volatility of 31.0% is the main risk [E2].", pk) == []


def test_no_llm_means_template(monkeypatch):
    monkeypatch.setenv("TRADING_NO_LLM", "1")
    text, how = explain.explain(S)
    assert how == "template" and "[E1]" in text
