"""
Extensive tests for memory_state.py.
Run from anywhere:  python3 test_memory_state.py
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

# Make the backend modules importable from this tests folder.
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from memory_state import (  # noqa: E402
    STATE_DIR,
    ChatTurn,
    Entity,
    ProceduralMemory,
    SafetyMemory,
    SemanticMemory,
    UserState,
    append_turn,
    flag_safety,
    get_episodic_context,
    get_semantic_context,
    load_state,
    now_iso,
    save_state,
    update_semantic,
)

TEST_USERS = []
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


def make_user(name: str) -> str:
    # Helper (not a pytest test) — registers a per-test user id.
    uid = f"__test_{name}"
    TEST_USERS.append(uid)
    return uid


def cleanup() -> None:
    for uid in TEST_USERS:
        p = STATE_DIR / f"{uid}.json"
        if p.exists():
            p.unlink()


# ───────────────────────── Tests ─────────────────────────

def test_now_iso():
    print("\n[test] now_iso")
    ts = now_iso()
    check("returns str", isinstance(ts, str))
    check("parses as ISO", "T" in ts and len(ts) >= 19)


def test_schema_defaults():
    print("\n[test] UserState defaults")
    s = UserState(user_id="u1")
    check("user_id set", s.user_id == "u1")
    check("episodic empty list", s.episodic == [])
    check("semantic default", isinstance(s.semantic, SemanticMemory))
    check("procedural default", isinstance(s.procedural, ProceduralMemory))
    check("safety default", isinstance(s.safety, SafetyMemory))
    check("tone neutral", s.tone == "neutral")
    check("session_count 0", s.session_count == 0)


def test_nested_schema_defaults():
    print("\n[test] nested defaults independence (no shared mutable default)")
    a = UserState(user_id="a")
    b = UserState(user_id="b")
    a.semantic.entities.append(Entity(name="X", relation="friend", sentiment="ok"))
    check("a has 1 entity", len(a.semantic.entities) == 1)
    check("b still empty (no shared default)", len(b.semantic.entities) == 0)


def test_load_state_fresh():
    print("\n[test] load_state — fresh")
    uid = make_user("fresh")
    # Remove pre-existing file if any.
    p = STATE_DIR / f"{uid}.json"
    if p.exists():
        p.unlink()
    s = load_state(uid)
    check("type UserState", isinstance(s, UserState))
    check("user_id matches", s.user_id == uid)
    check("created_at populated on fresh", len(s.created_at) > 0)
    check("episodic empty", s.episodic == [])


def test_save_and_reload_roundtrip():
    print("\n[test] save_state/load_state roundtrip")
    uid = make_user("roundtrip")
    s = load_state(uid)
    s = append_turn(s, "user", "I skipped class today. It's whatever.")
    s = append_turn(s, "assistant", "That 'whatever' is doing some work — what's underneath it?")
    s = update_semantic(
        s,
        [Entity(name="Arjun", relation="roommate", sentiment="avoidant", context="barely talking")],
        ["academic pressure"],
        ["exam discussions"],
    )
    s = flag_safety(s, "hopelessness", "what's the point", turn_index=3)
    save_state(s)

    # File exists and is valid JSON.
    path = STATE_DIR / f"{uid}.json"
    check("file exists", path.exists())
    with open(path) as f:
        raw = json.load(f)
    check("json parses", isinstance(raw, dict))
    check("file has last_updated", raw.get("last_updated", "") != "")

    # Reload.
    r = load_state(uid)
    check("reloaded type", isinstance(r, UserState))
    check("entity preserved", r.semantic.entities and r.semantic.entities[0].name == "Arjun")
    check("entity context preserved", r.semantic.entities[0].context == "barely talking")
    check("episodic length 2", len(r.episodic) == 2)
    check("episodic is ChatTurn", isinstance(r.episodic[0], ChatTurn))
    check("theme persisted", "academic pressure" in r.semantic.themes)
    check("stressor persisted", "exam discussions" in r.semantic.stressors)
    check("safety flagged msg persisted",
          r.safety.flagged_messages and r.safety.flagged_messages[0]["content"] == "what's the point")


def test_append_turn_cap():
    print("\n[test] append_turn cap at 5 turns (FIFO)")
    uid = make_user("cap")
    s = load_state(uid)
    for i in range(8):
        s = append_turn(s, "user" if i % 2 == 0 else "assistant", f"msg-{i}")
    check("capped at 5", len(s.episodic) == 5)
    check("oldest dropped", s.episodic[0].content == "msg-3")
    check("newest kept", s.episodic[-1].content == "msg-7")


def test_append_turn_timestamps_monotonic():
    print("\n[test] append_turn — timestamp populated")
    uid = make_user("ts")
    s = load_state(uid)
    s = append_turn(s, "user", "one")
    time.sleep(0.002)
    s = append_turn(s, "user", "two")
    check("turn has timestamp", s.episodic[0].timestamp != "")
    check("turn is ChatTurn instance", isinstance(s.episodic[0], ChatTurn))
    check("timestamps ordered", s.episodic[0].timestamp <= s.episodic[1].timestamp)


def test_update_semantic_dedup_entity():
    print("\n[test] update_semantic — entity dedup/update")
    uid = make_user("dedup_ent")
    s = load_state(uid)
    s = update_semantic(s, [Entity(name="Mom", relation="parent", sentiment="strained")], [], [])
    s = update_semantic(
        s,
        [Entity(name="mom", relation="parent", sentiment="warmer", context="recent call went better")],
        [],
        [],
    )
    check("single entity after dedup", len(s.semantic.entities) == 1)
    check("sentiment updated", s.semantic.entities[0].sentiment == "warmer")
    check("context updated", s.semantic.entities[0].context == "recent call went better")


def test_update_semantic_dedup_themes_stressors():
    print("\n[test] update_semantic — themes/stressors dedup")
    uid = make_user("dedup_theme")
    s = load_state(uid)
    s = update_semantic(s, [], ["exam pressure", "family finances"], ["phone calls"])
    s = update_semantic(s, [], ["Exam Pressure", "career doubt"], ["phone calls", "LinkedIn"])
    check("themes deduped case-insensitively", len(s.semantic.themes) == 3)
    check("new theme added", "career doubt" in s.semantic.themes)
    check("stressors deduped", len(s.semantic.stressors) == 2)
    check("new stressor added", "LinkedIn" in s.semantic.stressors)


def test_update_semantic_empty_inputs():
    print("\n[test] update_semantic — empty inputs no-op")
    uid = make_user("empty_upd")
    s = load_state(uid)
    s = update_semantic(s, [], [], [])
    check("no entities", s.semantic.entities == [])
    check("no themes", s.semantic.themes == [])


def test_flag_safety_types():
    print("\n[test] flag_safety — si/sh/hopelessness")
    uid = make_user("flags")
    s = load_state(uid)
    s = flag_safety(s, "si", "I want to disappear", 1)
    check("si flag set", s.safety.suicidal_ideation is True)
    check("escalation triggered on si", s.safety.escalation_triggered is True)

    s = flag_safety(s, "sh", "I scratched my arm", 2)
    check("sh flag set", s.safety.self_harm_mention is True)

    s = flag_safety(s, "hopelessness", "what's the point", 3)
    check("hopelessness escalated to mild", s.safety.hopelessness_level == "mild")
    s = flag_safety(s, "hopelessness", "nothing matters", 4)
    check("hopelessness escalated to moderate", s.safety.hopelessness_level == "moderate")
    s = flag_safety(s, "hopelessness", "nothing matters", 5)
    check("hopelessness escalated to severe", s.safety.hopelessness_level == "severe")
    s = flag_safety(s, "hopelessness", "nothing matters", 6)
    check("hopelessness caps at severe", s.safety.hopelessness_level == "severe")

    check("flagged_messages count == 6", len(s.safety.flagged_messages) == 6)
    check("first flagged has type si", s.safety.flagged_messages[0]["type"] == "si")
    check("turn index preserved", s.safety.flagged_messages[0]["turn"] == 1)


def test_get_episodic_context_empty():
    print("\n[test] get_episodic_context — empty")
    s = UserState(user_id="x")
    out = get_episodic_context(s)
    check("returns str", isinstance(out, str))
    check("indicates no turns", "no prior turns" in out.lower())


def test_get_episodic_context_formatted():
    print("\n[test] get_episodic_context — formatted")
    uid = make_user("ep_fmt")
    s = load_state(uid)
    s = append_turn(s, "user", "I skipped class today")
    s = append_turn(s, "assistant", "What thought went through your head right before?")
    out = get_episodic_context(s)
    check("contains User:", "User: I skipped class today" in out)
    check("contains Assistant:", "Assistant: What thought went through your head right before?" in out)


def test_get_episodic_context_only_last_5():
    print("\n[test] get_episodic_context — only shows last 5")
    uid = make_user("ep_last5")
    s = load_state(uid)
    # After the cap in append_turn, there will already only be 5 in state; still verify.
    for i in range(7):
        s = append_turn(s, "user", f"line-{i}")
    out = get_episodic_context(s)
    check("line-0 dropped", "line-0" not in out)
    check("line-1 dropped", "line-1" not in out)
    check("line-6 present", "line-6" in out)


def test_get_semantic_context():
    print("\n[test] get_semantic_context — formatting")
    s = UserState(
        user_id="sc",
        semantic=SemanticMemory(
            entities=[
                Entity(name="Arjun", relation="roommate", sentiment="avoidant", context="barely talking"),
                Entity(name="Mom", relation="parent", sentiment="strained"),
            ],
            themes=["academic pressure", "family finances"],
            stressors=["exam discussions"],
            triggers=["LinkedIn comparison"],
            coping_tried={"gym": "helped briefly", "journaling": "inconsistent"},
        ),
    )
    out = get_semantic_context(s)
    check("contains Arjun", "Arjun" in out)
    check("shows entity relation", "roommate" in out)
    check("shows entity context", "barely talking" in out)
    check("themes line", "academic pressure" in out)
    check("stressors line", "exam discussions" in out)
    check("triggers line", "LinkedIn comparison" in out)
    check("coping line", "gym (helped briefly)" in out)


def test_get_semantic_context_empty():
    print("\n[test] get_semantic_context — empty")
    s = UserState(user_id="empty")
    out = get_semantic_context(s)
    check("none yet for entities", "none yet" in out)
    check("none for themes", "Themes: (none)" in out)


def test_save_state_creates_dir(tmp_cleanup=False):
    print("\n[test] save_state creates directory")
    # If we delete the dir first, save_state must recreate it.
    uid = make_user("mkdir")
    # Prepare a state (avoid touching user_states dir contents other than ours).
    s = UserState(user_id=uid)
    # Ensure the dir exists normally since other tests may rely on it;
    # we only validate that save_state does not error and writes the file.
    save_state(s)
    path = STATE_DIR / f"{uid}.json"
    check("file created", path.exists())


def test_save_state_updates_last_updated():
    print("\n[test] save_state updates last_updated")
    uid = make_user("lu")
    s = UserState(user_id=uid)
    save_state(s)
    first = s.last_updated
    time.sleep(0.01)
    save_state(s)
    check("last_updated changed", s.last_updated != first)
    check("last_updated non-empty", s.last_updated != "")


def test_save_state_populates_created_at_when_blank():
    print("\n[test] save_state populates created_at if blank")
    uid = make_user("ca")
    s = UserState(user_id=uid, created_at="")
    save_state(s)
    check("created_at populated", s.created_at != "")


def test_full_scenario_from_guide():
    print("\n[test] full scenario from guide")
    uid = make_user("guide_scenario")
    s = load_state(uid)
    s = append_turn(s, "user", "I skipped class today. It's whatever.")
    s = append_turn(s, "assistant", "That sounds like...")
    s = update_semantic(
        s,
        [Entity(name="Arjun", relation="roommate", sentiment="avoidant")],
        ["academic pressure"],
        ["exam discussions"],
    )
    s = flag_safety(s, "hopelessness", "what's the point", turn_index=3)
    save_state(s)

    r = load_state(uid)
    check("entity name Arjun", r.semantic.entities[0].name == "Arjun")
    check("episodic len 2", len(r.episodic) == 2)
    check("flagged content matches", r.safety.flagged_messages[0]["content"] == "what's the point")


def test_json_file_well_formed_unicode():
    print("\n[test] save_state handles unicode content")
    uid = make_user("unicode")
    s = load_state(uid)
    s = append_turn(s, "user", "मुझे अच्छा नहीं लग रहा — it's like 😞")
    save_state(s)
    r = load_state(uid)
    check("unicode preserved",
          r.episodic[0].content == "मुझे अच्छा नहीं लग रहा — it's like 😞")


def test_other_modules_import():
    print("\n[test] dependent modules import the expected symbols")
    # coe_engine imports Entity, get_episodic_context, get_semantic_context, UserState
    # router_validator imports UserState, get_semantic_context
    from memory_state import UserState as U, Entity as E  # noqa: F401
    from memory_state import get_episodic_context as g1, get_semantic_context as g2  # noqa: F401
    from memory_state import append_turn as a, update_semantic as u, flag_safety as f  # noqa: F401
    from memory_state import load_state as ls, save_state as ss  # noqa: F401
    check("all expected symbols importable", True)


def test_corrupt_file_raises():
    print("\n[test] load_state on corrupt file raises (acceptable failure mode)")
    uid = make_user("corrupt")
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    path = STATE_DIR / f"{uid}.json"
    path.write_text("{not valid json")
    try:
        load_state(uid)
        check("corrupt file raised error", False, "expected exception, got none")
    except Exception:
        check("corrupt file raised error", True)
    # Clean up this fixture so it doesn't stick around.
    if path.exists():
        path.unlink()


def main():
    tests = [
        test_now_iso,
        test_schema_defaults,
        test_nested_schema_defaults,
        test_load_state_fresh,
        test_save_and_reload_roundtrip,
        test_append_turn_cap,
        test_append_turn_timestamps_monotonic,
        test_update_semantic_dedup_entity,
        test_update_semantic_dedup_themes_stressors,
        test_update_semantic_empty_inputs,
        test_flag_safety_types,
        test_get_episodic_context_empty,
        test_get_episodic_context_formatted,
        test_get_episodic_context_only_last_5,
        test_get_semantic_context,
        test_get_semantic_context_empty,
        test_save_state_creates_dir,
        test_save_state_updates_last_updated,
        test_save_state_populates_created_at_when_blank,
        test_full_scenario_from_guide,
        test_json_file_well_formed_unicode,
        test_other_modules_import,
        test_corrupt_file_raises,
    ]
    try:
        for t in tests:
            t()
    finally:
        cleanup()

    print(f"\n{'='*60}")
    print(f"RESULTS: {PASSED} passed, {FAILED} failed")
    print(f"{'='*60}")
    sys.exit(0 if FAILED == 0 else 1)


if __name__ == "__main__":
    main()
