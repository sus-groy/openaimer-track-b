# Tests for coe_engine with mocked Gemini calls.
import asyncio
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import coe_engine
import router_validator
from coe_engine import (
    CoEResult,
    extract_entities,
    format_chunks,
    generate_coe_response,
    generate_with_critique,
)
from memory_state import Entity, SemanticMemory, UserState


def _run(coro):
    return asyncio.run(coro)


# --- format_chunks ---

def test_format_chunks_empty():
    out = format_chunks([])
    assert "No specific clinical context" in out


def test_format_chunks_numbers_each():
    chunks = ["first chunk", "second chunk"]
    out = format_chunks(chunks)
    assert "[Clinical Context 1]" in out
    assert "[Clinical Context 2]" in out
    assert "first chunk" in out
    assert "second chunk" in out


# --- CoEResult ---

def test_coeresult_wraps_extracted_data():
    extracted = {
        "new_entities": [{"name": "Riya", "relation": "partner", "sentiment": "supportive", "context": ""}],
        "new_themes": ["loneliness"],
        "new_stressors": ["long distance"],
        "tone": "numb",
        "safety": {"si": False, "sh": False, "hopelessness": "mild"},
    }
    r = CoEResult("reply text", "scratch text", extracted)
    assert r.response == "reply text"
    assert r.scratchpad == "scratch text"
    assert len(r.extracted_entities) == 1
    assert r.extracted_entities[0].name == "Riya"
    assert r.extracted_themes == ["loneliness"]
    assert r.detected_tone == "numb"
    assert r.safety_flags["hopelessness"] == "mild"


def test_coeresult_defaults_on_missing_extracted():
    r = CoEResult("text", "scratch", {})
    assert r.extracted_entities == []
    assert r.detected_tone == "neutral"
    assert r.safety_flags["si"] is False


# --- generate_coe_response ---

def test_generate_coe_response_splits_scratchpad(monkeypatch):
    raw = (
        "<scratchpad>\nEmotion Recognition: numb.\nCausal Analysis: mom.\n"
        "Strategic Planning: ask-about-behavioral-shift.\n</scratchpad>\n"
        "\"Whatever\" is doing work. What do you think about right before?"
    )

    async def fake_pro(prompt, system=""):
        return raw

    monkeypatch.setattr(coe_engine, "call_gemini_pro", fake_pro)

    state = UserState(user_id="u1")
    scratch, response = _run(generate_coe_response("Skipped class.", state, []))
    assert "Whatever" in response
    assert "numb" in scratch
    assert "<scratchpad>" not in response


def test_generate_coe_response_no_scratchpad_fallback(monkeypatch):
    async def fake_pro(prompt, system=""):
        return "Just a bare response with no tags."

    monkeypatch.setattr(coe_engine, "call_gemini_pro", fake_pro)
    scratch, response = _run(generate_coe_response("x", UserState(user_id="u"), []))
    assert scratch == ""
    assert response.startswith("Just a bare response")


def test_generate_coe_response_includes_feedback(monkeypatch):
    captured = {}

    async def fake_pro(prompt, system=""):
        captured["prompt"] = prompt
        return "<scratchpad>ok</scratchpad>fixed reply"

    monkeypatch.setattr(coe_engine, "call_gemini_pro", fake_pro)
    _run(generate_coe_response("x", UserState(user_id="u"), [], feedback="add a question"))
    assert "CRITIQUE FEEDBACK" in captured["prompt"]
    assert "add a question" in captured["prompt"]


# --- extract_entities ---

def test_extract_entities_parses_json(monkeypatch):
    async def fake_flash(prompt, system=""):
        return (
            '{"new_entities": [{"name": "Mom", "relation": "parent", '
            '"sentiment": "strained", "context": "money call"}], '
            '"new_themes": ["family finances"], "new_stressors": ["money calls"], '
            '"tone": "numb", "safety": {"si": false, "sh": false, "hopelessness": "mild"}}'
        )

    monkeypatch.setattr(coe_engine, "call_gemini_flash", fake_flash)
    data = _run(extract_entities("Mom called again.", UserState(user_id="u")))
    assert data["new_themes"] == ["family finances"]
    assert data["tone"] == "numb"
    assert data["new_entities"][0]["name"] == "Mom"


def test_extract_entities_empty_on_bad_json(monkeypatch):
    async def fake_flash(prompt, system=""):
        return "totally not json"

    monkeypatch.setattr(coe_engine, "call_gemini_flash", fake_flash)
    data = _run(extract_entities("x", UserState(user_id="u")))
    assert data == {}


# --- generate_with_critique (full loop) ---

def test_generate_with_critique_passes_first_try(monkeypatch):
    calls = {"pro": 0, "critique": 0, "extract": 0}

    async def fake_pro(prompt, system=""):
        calls["pro"] += 1
        return (
            "<scratchpad>plan</scratchpad>"
            "'Whatever' is doing work. What do you think about just before you decide not to go?"
        )

    async def fake_critique(draft, state):
        calls["critique"] += 1
        return router_validator.CritiqueResult(verdict="PASS")

    async def fake_flash(prompt, system=""):
        calls["extract"] += 1
        return '{"new_entities": [], "new_themes": ["academic"], "new_stressors": [], "tone": "numb", "safety": {"si": false, "sh": false, "hopelessness": "none"}}'

    monkeypatch.setattr(coe_engine, "call_gemini_pro", fake_pro)
    monkeypatch.setattr(coe_engine, "critique_response", fake_critique)
    monkeypatch.setattr(coe_engine, "call_gemini_flash", fake_flash)

    result = _run(generate_with_critique("Skipped class.", UserState(user_id="u1"), ["ctx"]))
    assert result.response.startswith("'Whatever'")
    assert calls["pro"] == 1
    assert calls["critique"] == 1
    assert calls["extract"] == 1
    assert result.extracted_themes == ["academic"]


def test_generate_with_critique_rewrites_once_on_reject(monkeypatch):
    calls = {"pro": 0, "critique": 0}

    async def fake_pro(prompt, system=""):
        calls["pro"] += 1
        if calls["pro"] == 1:
            return "<scratchpad>p</scratchpad>I'm here for you, stay positive."
        return "<scratchpad>p2</scratchpad>That 'whatever' — what's underneath it, really?"

    async def fake_critique(draft, state):
        calls["critique"] += 1
        if "here for you" in draft:
            return router_validator.CritiqueResult(verdict="REJECT", reason="blacklist")
        return router_validator.CritiqueResult(verdict="PASS")

    async def fake_flash(prompt, system=""):
        return '{"new_entities": [], "new_themes": [], "new_stressors": [], "tone": "numb", "safety": {"si": false, "sh": false, "hopelessness": "none"}}'

    monkeypatch.setattr(coe_engine, "call_gemini_pro", fake_pro)
    monkeypatch.setattr(coe_engine, "critique_response", fake_critique)
    monkeypatch.setattr(coe_engine, "call_gemini_flash", fake_flash)

    result = _run(generate_with_critique("x", UserState(user_id="u2"), []))
    assert "whatever" in result.response.lower()
    assert calls["pro"] == 2


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
