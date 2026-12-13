"""Step 21: plain-English reasons, written only from a suggestion's evidence packet.

The LLM never decides anything and never adds facts. A validator rejects any
sentence without a valid [E#] citation and any number that is not in the packet;
on failure the app falls back to a fixed template built from the packet.
"""

from __future__ import annotations

import json
import logging
import os
import re

log = logging.getLogger(__name__)

MODEL = os.environ.get("TRADING_LLM_MODEL", "claude-opus-5-5")
BANNED = ("guarantee", "guaranteed", "sure shot", "risk-free", "risk free", "can't lose", "cannot lose", "definitely")
NUM = re.compile(r"(?<![A-Za-z])[-+−]?\d[\d,]*(?:\.\d+)?")
REF = re.compile(r"\[(E\d+(?:\s*,\s*E\d+)*)\]")

SYSTEM = """You explain one stock or fund suggestion to its owner in plain English.
Use ONLY the facts in the evidence packet. Do not add any fact, number, name, event or opinion that is not in it.
Write 3 to 5 short sentences: why the suggestion was made, what counts against it, and that the numbers describe past patterns, not a promise.
End every sentence with the evidence ids it relies on in square brackets, for example [E1] or [E2, E4].
Copy numbers exactly as written in the packet. Never say guaranteed, sure, or risk-free."""


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "").replace("−", "-").lstrip("+") for n in NUM.findall(REF.sub("", text))}


def packet(s: dict) -> dict:
    return {
        "suggestion": {"action": s["action"], "name": s["name"], "window": s["window_text"],
                       "probability": f"{s['prob'] * 100:.0f}% {s['prob_label']}",
                       "expected_return": f"middle {s['p50']:+.1f}%, bad case {s['p10']:+.1f}%, good case {s['p90']:+.1f}%"},
        "evidence": [{"id": e["id"], "fact": e["fact"], "source": e["source"]} for e in s["evidence"]],
    }


def validate(text: str, pk: dict) -> list[str]:
    problems = []
    ids = {e["id"] for e in pk["evidence"]}
    allowed = _numbers(json.dumps(pk, ensure_ascii=False))
    sentences = [x.strip() for x in re.split(r"(?<=[.!?\]])\s+(?=[A-Z])", text.strip()) if x.strip()]
    if not sentences:
        return ["empty"]
    for sent in sentences:
        refs = REF.findall(sent)
        if not refs:
            problems.append(f"no citation: {sent[:60]}")
        for group in refs:
            for r in re.split(r"\s*,\s*", group):
                if r not in ids:
                    problems.append(f"unknown citation {r}")
    extra = {n for n in _numbers(text) - allowed if n not in {"1", "2", "3"}}
    if extra:
        problems.append(f"numbers not in the evidence: {sorted(extra)}")
    low = text.lower()
    problems += [f"banned phrase: {b}" for b in BANNED if b in low]
    return problems


def template(s: dict) -> str:
    parts = []
    for w in s.get("why", []):
        parts.append(f"{w['text']} [{w['ref']}].")
    if s.get("risk"):
        parts.append(f"Against it: {s['risk']['text'].lower()} [{s['risk']['ref']}].")
    last = s["evidence"][-1]
    parts.append(f"These figures describe past patterns, not a promise [{last['id']}].")
    return " ".join(parts)


def _call_llm(pk: dict, feedback: str | None) -> str:
    import anthropic  # optional dependency at runtime

    client = anthropic.Anthropic()
    user = "Evidence packet:\n" + json.dumps(pk, ensure_ascii=False, indent=1)
    if feedback:
        user += f"\n\nYour previous answer was rejected: {feedback}. Fix it."
    resp = client.messages.create(model=MODEL, max_tokens=1024, system=SYSTEM,
                                  output_config={"effort": "low"},
                                  messages=[{"role": "user", "content": user}])
    if resp.stop_reason == "refusal":
        raise RuntimeError("model declined")
    return "".join(b.text for b in resp.content if b.type == "text").strip()


def llm_available() -> bool:
    if os.environ.get("TRADING_NO_LLM"):
        return False
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def explain(s: dict, use_llm: bool | None = None) -> tuple[str, str]:
    """Returns (text, how): how is 'llm' when the LLM text passed validation, else 'template'."""
    pk = packet(s)
    if use_llm is None:
        use_llm = llm_available()
    if use_llm:
        feedback = None
        for _ in range(2):
            try:
                text = _call_llm(pk, feedback)
            except Exception as e:
                log.warning("LLM explanation failed: %s", e)
                break
            problems = validate(text, pk)
            if not problems:
                return text, "llm"
            feedback = "; ".join(problems[:5])
    return template(s), "template"


def explain_all(doc: dict, limit_per_window: int = 50) -> dict:
    """Explain the suggestions that will be shown (passing filters), most likely first."""
    use_llm = llm_available()
    shown: dict[str, int] = {}
    for s in sorted(doc["suggestions"], key=lambda x: -x["prob"]):
        key = s["horizon"]
        if s["passes_filters"] and shown.get(key, 0) < limit_per_window:
            s["explanation"], s["explanation_by"] = explain(s, use_llm)
            shown[key] = shown.get(key, 0) + 1
        else:
            s["explanation"], s["explanation_by"] = template(s), "template"
    return doc
