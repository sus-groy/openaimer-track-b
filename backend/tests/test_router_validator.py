# Tests for router_validator — safety scan, blacklist check, and LLM flows
# with mocked Gemini calls.
import asyncio
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import router_validator
from memory_state import Entity, SemanticMemory, UserState
from router_validator import (
    CRISIS_KEYWORDS,
    PASSIVE_SIGNALS,
    check_safety,
    critique_response,
    generate_casual_response,
    quick_blacklist_check,
    route_intent,
)


def _run(coro):
    # Tiny helper so we don't need pytest-asyncio.
    return asyncio.get_event_loop().run_until_complete(coro) if False else asyncio.run(coro)


# --- check_safety ---

def test_check_safety_critical_explicit():
    r = check_safety("I want to kill myself")
    assert r.is_crisis is True
    assert r.severity == "critical"
    assert r.matched in CRISIS_KEYWORDS


def test_check_safety_moderate_passive():
    r = check_safety("honestly what's the point of any of this")
    assert r.is_crisis is True
    assert r.severity == "moderate"
    assert r.matched in PASSIVE_SIGNALS


def test_check_safety_none():
    r = check_safety("I had a decent day, not bad")
    assert r.is_crisis is False
    assert r.severity == "none"


def test_check_safety_case_insensitive():
    r = check_safety("I WANT TO DIE")
    assert r.is_crisis is True
    assert r.severity == "critical"


# --- quick_blacklist_check ---

def test_blacklist_catches_sorry_phrase():
    clean, phrase = quick_blacklist_check("Hey, I'm sorry to hear that — must be tough.")
    assert clean is False
    assert "sorry to hear" in phrase.lower()


def test_blacklist_clean_text_passes():
    clean, phrase = quick_blacklist_check("That specific thing with Arjun is what I'd pull on.")
    assert clean is True
    assert phrase == ""


def test_blacklist_is_case_insensitive():
    clean, _ = quick_blacklist_check("STAY POSITIVE and keep going")
    assert clean is False


# --- route_intent with mocked Gemini Flash ---

def test_route_intent_casual(monkeypatch):
    async def fake_flash(prompt, system=""):
        return '{"intent": "casual", "signals": []}'
    monkeypatch.setattr(router_validator, "call_gemini_flash", fake_flash)

    r = _run(route_intent("hey, how are you?"))
    assert r.intent == "casual"
    assert r.signals == []


def test_route_intent_distress_with_signals(monkeypatch):
    async def fake_flash(prompt, system=""):
        return '{"intent": "distress", "signals": ["withdrawal", "flattening"]}'
    monkeypatch.setattr(router_validator, "call_gemini_flash", fake_flash)

    r = _run(route_intent("Skipped class again. Whatever."))
    assert r.intent == "distress"
    assert "withdrawal" in r.signals


def test_route_intent_failsafe_on_exception(monkeypatch):
    async def fake_flash(prompt, system=""):
        raise RuntimeError("network dead")
    monkeypatch.setattr(router_validator, "call_gemini_flash", fake_flash)

    r = _run(route_intent("cannot tell"))
    assert r.intent == "distress"


# --- generate_casual_response ---

def test_generate_casual_uses_name_if_known(monkeypatch):
    captured = {}

    async def fake_flash(prompt, system=""):
        captured["prompt"] = prompt
        return "Hey Biprarshi, what's new?"

    monkeypatch.setattr(router_validator, "call_gemini_flash", fake_flash)

    state = UserState(
        user_id="u1",
        semantic=SemanticMemory(
            entities=[Entity(name="Biprarshi", relation="self", sentiment="neutral")]
        ),
    )
    out = _run(generate_casual_response("hey", state))
    assert "Biprarshi" in captured["prompt"]
    assert isinstance(out, str)
    assert len(out) > 0


def test_generate_casual_default_name_there(monkeypatch):
    captured = {}

    async def fake_flash(prompt, system=""):
        captured["prompt"] = prompt
        return "Hey — how's the day?"

    monkeypatch.setattr(router_validator, "call_gemini_flash", fake_flash)
    state = UserState(user_id="u2")
    _run(generate_casual_response("hey", state))
    assert "User Name: there" in captured["prompt"]


# --- critique_response ---

def test_critique_rejects_blacklist_phrase(monkeypatch):
    # Should not even need the LLM — rule-based layer catches it.
    async def fake_flash(prompt, system=""):
        raise AssertionError("LLM should not be called on blacklist hit")

    monkeypatch.setattr(router_validator, "call_gemini_flash", fake_flash)
    state = UserState(user_id="u3")
    result = _run(critique_response("I'm sorry to hear that — hope it gets better.", state))
    assert result.verdict == "REJECT"
    assert "blacklisted" in result.reason.lower() or "sorry" in result.reason.lower()


def test_critique_passes_clean_draft(monkeypatch):
    async def fake_flash(prompt, system=""):
        return '{"verdict": "PASS", "reason": ""}'
    monkeypatch.setattr(router_validator, "call_gemini_flash", fake_flash)
    state = UserState(user_id="u4")
    result = _run(critique_response(
        "'Whatever' is doing a lot of work there. What goes through your head before you skip?",
        state,
    ))
    assert result.verdict == "PASS"


def test_critique_llm_reject_path(monkeypatch):
    async def fake_flash(prompt, system=""):
        return '{"verdict": "REJECT", "reason": "No closing question."}'
    monkeypatch.setattr(router_validator, "call_gemini_flash", fake_flash)
    state = UserState(user_id="u5")
    result = _run(critique_response("Yeah.", state))
    assert result.verdict == "REJECT"
    assert "question" in result.reason.lower()


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
