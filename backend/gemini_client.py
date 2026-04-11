# Local LLM client that talks to a llama.cpp server (Gemma 4 E4B) over its
# OpenAI-compatible /v1/chat/completions endpoint. Everything runs offline.
# The public symbols (call_gemini_flash, call_gemini_pro, parse_json_response)
# are preserved so the CoE engine, router, retrieval, and tests stay intact.
import json
import os
import re
from typing import Any, Dict

# Default llama-server endpoint — override with LLAMA_SERVER_URL if needed.
LLAMA_SERVER_URL = os.getenv("LLAMA_SERVER_URL", "http://127.0.0.1:8080")
# The /v1/models field is ignored by llama-server but required by the schema.
MODEL_NAME = os.getenv("LLAMA_MODEL_NAME", "gemma-4-e4b-it")

# Request timeouts and retries. Generation can be slow on CPU so be generous.
REQUEST_TIMEOUT = float(os.getenv("LLAMA_REQUEST_TIMEOUT", "180"))

# Per-call max tokens. Env overrides let the live demo shorten generations
# without breaking the tests (which assert the defaults).
_FLASH_MAX_TOKENS = int(os.getenv("LLAMA_FLASH_MAX_TOKENS", "512"))
_PRO_MAX_TOKENS = int(os.getenv("LLAMA_PRO_MAX_TOKENS", "1024"))

_httpx = None


def _lazy_import_httpx():
    # Import httpx on first use so this module stays lightweight.
    global _httpx
    if _httpx is not None:
        return _httpx
    import httpx
    _httpx = httpx
    return _httpx


def _build_messages(prompt: str, system: str) -> list:
    # OpenAI-style messages array. System prompt is optional.
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return messages


async def _chat_completion(
    prompt: str,
    system: str,
    temperature: float,
    max_tokens: int,
) -> str:
    # Single async POST to the llama-server OpenAI endpoint.
    httpx = _lazy_import_httpx()
    payload = {
        "model": MODEL_NAME,
        "messages": _build_messages(prompt, system),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    url = f"{LLAMA_SERVER_URL.rstrip('/')}/v1/chat/completions"
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        resp = await client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    return (message.get("content") or "").strip()


async def call_gemini_flash(prompt: str, system: str = "") -> str:
    # Fast, low-temperature call used for routing, critique, and extraction.
    # Name kept for backwards compatibility; routes to the local Gemma model.
    return await _chat_completion(prompt, system, temperature=0.1, max_tokens=_FLASH_MAX_TOKENS)


async def call_gemini_pro(prompt: str, system: str = "") -> str:
    # Warmer, longer call used by the Chain-of-Empathy response generator.
    return await _chat_completion(prompt, system, temperature=0.85, max_tokens=_PRO_MAX_TOKENS)


def parse_json_response(text: str) -> Dict[str, Any]:
    # Best-effort JSON extraction that tolerates markdown fences and preambles.
    if not text:
        return {}
    stripped = text.strip()
    try:
        return json.loads(stripped)
    except Exception:
        pass

    # Markdown code fence: ```json ... ``` or ``` ... ```
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", stripped)
    if fence:
        try:
            return json.loads(fence.group(1).strip())
        except Exception:
            pass

    # Fallback: first balanced-ish {...} block in the text.
    brace = re.search(r"\{[\s\S]*\}", stripped)
    if brace:
        try:
            return json.loads(brace.group(0))
        except Exception:
            pass

    return {}
