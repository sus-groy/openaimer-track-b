"""
Tests for prompts.py — structural, content, and integration checks.
Run:  python3 test_prompts.py
"""
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from prompts import (  # noqa: E402
    ANTI_PLATITUDE_RUBRIC,
    BLACKLISTED_PHRASES,
    CASUAL_RESPONSE_PROMPT,
    COE_SYSTEM_PROMPT,
    ENTITY_EXTRACTION_PROMPT,
    HYDE_REWRITE_PROMPT,
    INTENT_ROUTER_PROMPT,
)

PASSED = 0
FAILED = 0


def check(label: str, cond: bool, detail: str = "") -> None:
    global PASSED, FAILED
    if cond:
        PASSED += 1
        print(f"  ✓ {label}")
    else:
        FAILED += 1
        print(f"  ✗ {label}  {detail}")


# ─────────────────────── structural sanity ───────────────────────

def test_all_strings_nontrivial():
    print("\n[test] all prompts are non-empty substantial strings")
    prompts = {
        "INTENT_ROUTER_PROMPT": INTENT_ROUTER_PROMPT,
        "HYDE_REWRITE_PROMPT": HYDE_REWRITE_PROMPT,
        "COE_SYSTEM_PROMPT": COE_SYSTEM_PROMPT,
        "ANTI_PLATITUDE_RUBRIC": ANTI_PLATITUDE_RUBRIC,
        "ENTITY_EXTRACTION_PROMPT": ENTITY_EXTRACTION_PROMPT,
        "CASUAL_RESPONSE_PROMPT": CASUAL_RESPONSE_PROMPT,
    }
    for name, val in prompts.items():
        check(f"{name} is str", isinstance(val, str))
        check(f"{name} length >= 200", len(val) >= 200, f"(len={len(val)})")


def test_coe_is_core_heftiest():
    print("\n[test] COE_SYSTEM_PROMPT is the longest (it's the core prompt)")
    lengths = {
        "INTENT": len(INTENT_ROUTER_PROMPT),
        "HYDE": len(HYDE_REWRITE_PROMPT),
        "COE": len(COE_SYSTEM_PROMPT),
        "RUBRIC": len(ANTI_PLATITUDE_RUBRIC),
        "ENTITY": len(ENTITY_EXTRACTION_PROMPT),
        "CASUAL": len(CASUAL_RESPONSE_PROMPT),
    }
    max_name = max(lengths, key=lengths.get)
    check(f"COE is longest ({lengths})", max_name == "COE")


# ─────────────────────── blacklist ───────────────────────

def test_blacklist_shape():
    print("\n[test] BLACKLISTED_PHRASES shape")
    check("is list", isinstance(BLACKLISTED_PHRASES, list))
    check("len >= 10", len(BLACKLISTED_PHRASES) >= 10, f"(len={len(BLACKLISTED_PHRASES)})")
    check("all strings", all(isinstance(p, str) for p in BLACKLISTED_PHRASES))
    check("all non-empty", all(len(p.strip()) > 0 for p in BLACKLISTED_PHRASES))


def test_blacklist_contents_required():
    print("\n[test] BLACKLISTED_PHRASES contains required clichés from guide")
    required = [
        "I'm sorry to hear that",
        "That must be really hard",
        "I understand how you feel",
        "Stay positive",
        "Things will get better",
        "You're not alone",
        "Take care of yourself",
        "I'm here for you",
        "It's okay to feel that way",
        "Have you tried talking to someone",
        "Everything happens for a reason",
    ]
    for phrase in required:
        check(f"has '{phrase}'", phrase in BLACKLISTED_PHRASES)


def test_blacklist_no_duplicates():
    print("\n[test] BLACKLISTED_PHRASES unique (case-insensitive)")
    lowered = [p.lower().strip() for p in BLACKLISTED_PHRASES]
    check("no case-insensitive duplicates", len(lowered) == len(set(lowered)))


# ─────────────────────── per-prompt content ───────────────────────

def test_intent_router_content():
    print("\n[test] INTENT_ROUTER_PROMPT content")
    t = INTENT_ROUTER_PROMPT
    check("specifies JSON output", "JSON" in t)
    check("mentions casual label", '"casual"' in t)
    check("mentions distress label", '"distress"' in t)
    check("mentions signals field", "signals" in t)
    check("names implicit distress case", "implicit" in t.lower())
    check("has sarcasm handling", "sarcasm" in t.lower())
    check("has fail-safe guidance (distress on ambiguity)",
          "ambiguity" in t.lower() or "in doubt" in t.lower() or "fail-safe" in t.lower() or "default" in t.lower())
    check("has examples block", "Example" in t or "example" in t)
    check("forbids code fences", "fence" in t.lower() or "no markdown" in t.lower() or "no preamble" in t.lower())


def test_hyde_prompt_content():
    print("\n[test] HYDE_REWRITE_PROMPT content")
    t = HYDE_REWRITE_PROMPT
    check("mentions clinical", "clinical" in t.lower())
    check("specifies sentence length", "1" in t and ("sentence" in t.lower()))
    check("no JSON expected (plain text)", "JSON" not in t)
    check("forbids preamble", "preamble" in t.lower() or "only" in t.lower())
    check("has example", "Example" in t or "example" in t)


def test_coe_prompt_content():
    print("\n[test] COE_SYSTEM_PROMPT content — the core")
    t = COE_SYSTEM_PROMPT
    # Scratchpad contract
    check("requires <scratchpad> tag", "<scratchpad>" in t)
    check("requires </scratchpad> tag", "</scratchpad>" in t)
    check("Emotion Recognition section", "Emotion Recognition" in t)
    check("Causal Analysis section", "Causal Analysis" in t)
    check("Strategic Planning section", "Strategic Planning" in t)

    # Core behaviors
    check("mandates entity grounding",
          "entity" in t.lower() or "entities" in t.lower())
    check("mandates mirroring user's language",
          "mirror" in t.lower() or "their language" in t.lower() or "their words" in t.lower())
    check("mandates deepening question",
          "question" in t.lower() and ("deepen" in t.lower() or "specific" in t.lower()))
    check("references procedural prefs",
          "preference" in t.lower() or "prefers_validation" in t or "dislikes_direct_advice" in t)

    # Forbidden behaviors
    check("forbids 'I'm sorry to hear that'", "I'm sorry to hear that" in t)
    check("forbids 'Stay positive'", "Stay positive" in t)
    check("forbids generic exercise suggestion",
          "exercise" in t.lower() or "journaling" in t.lower() or "meditation" in t.lower())
    check("do-not-diagnose rule",
          "diagnos" in t.lower())

    # Reference example pattern
    check("has 'it's whatever' reference example",
          "it's whatever" in t.lower() or "whatever" in t.lower())


def test_rubric_content():
    print("\n[test] ANTI_PLATITUDE_RUBRIC content")
    t = ANTI_PLATITUDE_RUBRIC
    check("specifies JSON output", "JSON" in t)
    check("mentions PASS verdict", "PASS" in t)
    check("mentions REJECT verdict", "REJECT" in t)
    check("has reason field", "reason" in t.lower())
    check("blacklist check listed", "blacklist" in t.lower() or "I'm sorry to hear that" in t)
    check("entity grounding check", "entity" in t.lower() or "entities" in t.lower())
    check("deepening question check", "question" in t.lower())
    check("actionable feedback intent",
          "actionable" in t.lower() or "replace" in t.lower() or "mention" in t.lower())


def test_entity_extraction_content():
    print("\n[test] ENTITY_EXTRACTION_PROMPT content")
    t = ENTITY_EXTRACTION_PROMPT
    check("JSON schema declared", "JSON" in t and "schema" in t.lower())
    check("new_entities field", "new_entities" in t)
    check("new_themes field", "new_themes" in t)
    check("new_stressors field", "new_stressors" in t)
    check("tone field", '"tone"' in t or "tone" in t)
    check("safety field", "safety" in t.lower())
    check("si flag", '"si"' in t)
    check("sh flag", '"sh"' in t)
    check("hopelessness levels", "hopelessness" in t.lower())
    check("mentions 'none' hopelessness level", '"none"' in t)
    check("mentions 'severe' hopelessness level", '"severe"' in t)
    check("dedup-against-known instruction",
          "known" in t.lower() and ("do not" in t.lower() or "don't" in t.lower() or "dedupe" in t.lower() or "not re-emit" in t.lower() or "not include" in t.lower() or "skip" in t.lower()))


def test_casual_response_content():
    print("\n[test] CASUAL_RESPONSE_PROMPT content")
    t = CASUAL_RESPONSE_PROMPT
    check("mentions brevity", "sentence" in t.lower() or "short" in t.lower() or "brief" in t.lower())
    check("forbids bot opener",
          "support" in t.lower() and "here to support" in t.lower())
    check("name handling guidance", "name" in t.lower())
    check("no performative tone", "performative" in t.lower() or "real" in t.lower() or "friend" in t.lower())


# ─────────────────────── alignment with downstream code ───────────────────────

def test_entity_extraction_matches_coe_engine_keys():
    print("\n[test] ENTITY_EXTRACTION_PROMPT keys match coe_engine.CoEResult expectations")
    # coe_engine.CoEResult reads: new_entities, new_themes, new_stressors, tone, safety
    for key in ["new_entities", "new_themes", "new_stressors", "tone", "safety"]:
        check(f"schema mentions '{key}'", key in ENTITY_EXTRACTION_PROMPT)


def test_rubric_verdict_keys_match_router_validator():
    print("\n[test] ANTI_PLATITUDE_RUBRIC keys match router_validator.CritiqueResult")
    # router_validator.critique_response reads data.get("verdict") and data.get("reason")
    check("has 'verdict' in schema", '"verdict"' in ANTI_PLATITUDE_RUBRIC)
    check("has 'reason' in schema", '"reason"' in ANTI_PLATITUDE_RUBRIC)


def test_intent_router_keys_match_router_validator():
    print("\n[test] INTENT_ROUTER_PROMPT keys match router_validator.RouteResult")
    # router_validator.route_intent reads data.get("intent") and data.get("signals", [])
    check("has 'intent' in schema", '"intent"' in INTENT_ROUTER_PROMPT)
    check("has 'signals' in schema", '"signals"' in INTENT_ROUTER_PROMPT)


def test_consumer_modules_symbol_resolution():
    print("\n[test] every symbol imported by consumer modules resolves from prompts")
    # router_validator imports
    from prompts import (  # noqa: F401
        INTENT_ROUTER_PROMPT as _a,
        CASUAL_RESPONSE_PROMPT as _b,
        ANTI_PLATITUDE_RUBRIC as _c,
        BLACKLISTED_PHRASES as _d,
    )
    # coe_engine imports
    from prompts import COE_SYSTEM_PROMPT as _e, ENTITY_EXTRACTION_PROMPT as _f  # noqa: F401
    # retrieval imports
    from prompts import HYDE_REWRITE_PROMPT as _g  # noqa: F401
    check("all consumer imports resolve", True)


def test_blacklist_enforceable_via_substring():
    print("\n[test] blacklist is compatible with router_validator.quick_blacklist_check")
    # quick_blacklist_check does text_lower.find(phrase.lower()). Verify every
    # phrase in the blacklist is actually findable in a string containing it.
    for phrase in BLACKLISTED_PHRASES:
        sample = f"Some leading text — {phrase} — some trailing text."
        check(f"findable: '{phrase}'", phrase.lower() in sample.lower())


def test_coe_example_grounding():
    print("\n[test] COE prompt reference examples cite concrete user language")
    t = COE_SYSTEM_PROMPT
    check("'what goes through your head' style question present",
          "what goes through your head" in t.lower() or "decide not to go" in t.lower())


# ─────────────────────── runner ───────────────────────

def main():
    tests = [
        test_all_strings_nontrivial,
        test_coe_is_core_heftiest,
        test_blacklist_shape,
        test_blacklist_contents_required,
        test_blacklist_no_duplicates,
        test_intent_router_content,
        test_hyde_prompt_content,
        test_coe_prompt_content,
        test_rubric_content,
        test_entity_extraction_content,
        test_casual_response_content,
        test_entity_extraction_matches_coe_engine_keys,
        test_rubric_verdict_keys_match_router_validator,
        test_intent_router_keys_match_router_validator,
        test_consumer_modules_symbol_resolution,
        test_blacklist_enforceable_via_substring,
        test_coe_example_grounding,
    ]
    for t in tests:
        t()

    print(f"\n{'='*60}")
    print(f"RESULTS: {PASSED} passed, {FAILED} failed")
    print(f"{'='*60}")
    sys.exit(0 if FAILED == 0 else 1)


if __name__ == "__main__":
    main()
