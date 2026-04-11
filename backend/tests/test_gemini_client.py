# Tests for gemini_client: parse_json_response, and the llama.cpp HTTP path.
# The real llama-server is not contacted — httpx is monkeypatched.
import asyncio
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import gemini_client


def _run(coro):
    return asyncio.run(coro)


def test_parse_clean_json():
    out = gemini_client.parse_json_response('{"verdict": "PASS", "reason": ""}')
    assert out == {"verdict": "PASS", "reason": ""}


def test_parse_json_with_whitespace():
    out = gemini_client.parse_json_response('   \n{"intent": "casual"}  \n')
    assert out == {"intent": "casual"}


def test_parse_json_in_markdown_fence():
    text = 'Here is the JSON:\n```json\n{"intent": "distress", "signals": ["hopelessness"]}\n```\n'
    out = gemini_client.parse_json_response(text)
    assert out == {"intent": "distress", "signals": ["hopelessness"]}


def test_parse_json_in_plain_fence():
    text = '```\n{"k": 1}\n```'
    out = gemini_client.parse_json_response(text)
    assert out == {"k": 1}


def test_parse_json_with_preamble_and_trailing():
    text = 'Sure, here you go: {"a": 1, "b": [1, 2]} — let me know!'
    out = gemini_client.parse_json_response(text)
    assert out == {"a": 1, "b": [1, 2]}


def test_parse_empty_string_returns_empty_dict():
    assert gemini_client.parse_json_response("") == {}


def test_parse_gibberish_returns_empty_dict():
    assert gemini_client.parse_json_response("not json at all") == {}


def test_parse_nested_json():
    text = '{"safety": {"si": false, "sh": false, "hopelessness": "mild"}}'
    out = gemini_client.parse_json_response(text)
    assert out["safety"]["hopelessness"] == "mild"


def test_exports_expected_symbols():
    # The consumer modules (coe_engine, router_validator) import these names.
    for name in ("call_gemini_flash", "call_gemini_pro", "parse_json_response"):
        assert hasattr(gemini_client, name), f"gemini_client missing {name}"


# --- llama.cpp HTTP path ---


class _FakeResponse:
    # Minimal stand-in for an httpx.Response.
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class _FakeAsyncClient:
    # Captures the last POST so tests can inspect URL and payload.
    last_url = None
    last_json = None
    last_timeout = None
    reply_payload = {
        "choices": [
            {"message": {"role": "assistant", "content": "local gemma reply"}}
        ]
    }

    def __init__(self, timeout=None):
        _FakeAsyncClient.last_timeout = timeout

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def post(self, url, json=None):
        _FakeAsyncClient.last_url = url
        _FakeAsyncClient.last_json = json
        return _FakeResponse(_FakeAsyncClient.reply_payload)


def _install_fake_httpx(monkeypatch):
    # Replace the lazy httpx handle with a stub module exposing AsyncClient.
    class _StubHttpx:
        AsyncClient = _FakeAsyncClient

    monkeypatch.setattr(gemini_client, "_httpx", _StubHttpx)
    return _StubHttpx


def test_call_gemini_flash_hits_llama_server(monkeypatch):
    _install_fake_httpx(monkeypatch)
    out = _run(gemini_client.call_gemini_flash("hello", system="be warm"))
    assert out == "local gemma reply"
    assert _FakeAsyncClient.last_url.endswith("/v1/chat/completions")
    body = _FakeAsyncClient.last_json
    assert body["temperature"] == 0.1
    assert body["max_tokens"] == 512
    assert body["stream"] is False
    assert body["messages"][0] == {"role": "system", "content": "be warm"}
    assert body["messages"][-1] == {"role": "user", "content": "hello"}


def test_call_gemini_pro_uses_warmer_settings(monkeypatch):
    _install_fake_httpx(monkeypatch)
    out = _run(gemini_client.call_gemini_pro("long reply please"))
    assert out == "local gemma reply"
    body = _FakeAsyncClient.last_json
    assert body["temperature"] == 0.85
    assert body["max_tokens"] == 1024
    # No system role when system="" is passed.
    assert all(m["role"] != "system" for m in body["messages"])


def test_call_handles_empty_choices(monkeypatch):
    _install_fake_httpx(monkeypatch)
    _FakeAsyncClient.reply_payload = {"choices": []}
    try:
        out = _run(gemini_client.call_gemini_flash("x"))
        assert out == ""
    finally:
        _FakeAsyncClient.reply_payload = {
            "choices": [
                {"message": {"role": "assistant", "content": "local gemma reply"}}
            ]
        }


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
