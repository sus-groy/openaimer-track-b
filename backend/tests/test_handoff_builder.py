# Tests for handoff_builder — the clinical handoff exporter.
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from memory_state import (
    ChatTurn,
    Entity,
    SafetyMemory,
    SemanticMemory,
    UserState,
    now_iso,
)
from handoff_builder import (
    build_handoff_dict,
    build_handoff_markdown,
    synthesize_concerns,
)


def _populated_state() -> UserState:
    # A realistic mid-session state that mirrors the guide's example.
    return UserState(
        user_id="biprarshi_test",
        session_count=6,
        tone="numb",
        episodic=[
            ChatTurn(role="user", content="Mom called again about money.", timestamp=now_iso()),
            ChatTurn(role="assistant", content="What part is still sitting with you?", timestamp=now_iso()),
        ],
        semantic=SemanticMemory(
            entities=[
                Entity(name="Riya", relation="partner", sentiment="supportive",
                       context="the one person who doesn't expect anything"),
                Entity(name="Mother", relation="parent", sentiment="strained",
                       context="phone calls about family finances trigger anxiety"),
            ],
            themes=["academic perfectionism", "family financial stress"],
            triggers=["exam discussions", "family calls about money"],
            stressors=["phone calls about money"],
            coping_tried={
                "gym": "helped briefly, abandoned week 3",
                "journaling": "inconsistent",
            },
        ),
        safety=SafetyMemory(
            hopelessness_level="mild",
            flagged_messages=[
                {"turn": 12, "type": "hopelessness",
                 "content": "what's the point", "date": "2026-03-22"}
            ],
        ),
    )


def test_synthesize_concerns_includes_themes_and_stressors():
    state = _populated_state()
    text = synthesize_concerns(state)
    assert "academic perfectionism" in text
    assert "family financial stress" in text
    assert "phone calls about money" in text


def test_synthesize_concerns_quotes_recent_user_language():
    state = _populated_state()
    text = synthesize_concerns(state)
    assert "Mom called again about money" in text


def test_synthesize_concerns_empty_state():
    state = UserState(user_id="fresh")
    text = synthesize_concerns(state)
    assert isinstance(text, str)
    assert len(text) > 0


def test_build_handoff_dict_shape():
    state = _populated_state()
    data = build_handoff_dict(state)

    for key in (
        "generated_at",
        "patient_id",
        "session_count",
        "presenting_concerns",
        "relationships",
        "themes",
        "stressors",
        "coping_strategies",
        "triggers",
        "safety",
        "tone",
    ):
        assert key in data, f"missing key: {key}"

    assert data["patient_id"] == "biprarshi_test"
    assert data["session_count"] == 6
    assert len(data["relationships"]) == 2
    assert data["relationships"][0]["name"] == "Riya"
    assert data["safety"]["hopelessness_level"] == "mild"


def test_build_handoff_markdown_contains_required_sections():
    state = _populated_state()
    md = build_handoff_markdown(state)

    assert "# Pre-Therapy Handoff Brief" in md
    assert "CONFIDENTIAL" in md
    assert "## Patient" in md
    assert "## Presenting Concerns" in md
    assert "## Key Relationships" in md
    assert "## Coping Strategies Attempted" in md
    assert "## Triggers Identified" in md
    assert "## Safety Screening" in md


def test_build_handoff_markdown_mentions_entities_and_flags():
    state = _populated_state()
    md = build_handoff_markdown(state)

    assert "Riya" in md
    assert "Mother" in md
    assert "what's the point" in md
    assert "partner" in md
    assert "strained" in md


def test_build_handoff_markdown_coping_rendering():
    state = _populated_state()
    md = build_handoff_markdown(state)
    assert "gym" in md
    assert "journaling" in md
    assert "helped briefly" in md


def test_build_handoff_markdown_empty_state_does_not_crash():
    # The endpoint guards against this, but builders must still be robust.
    state = UserState(user_id="empty_user")
    md = build_handoff_markdown(state)
    assert "empty_user" in md
    assert "CONFIDENTIAL" in md


def test_build_handoff_markdown_severe_flag_recommends_followup():
    state = _populated_state()
    state.safety.suicidal_ideation = True
    md = build_handoff_markdown(state)
    assert "Recommendation" in md or "follow-up" in md.lower()


def test_build_handoff_dict_session_count_respected():
    state = _populated_state()
    state.session_count = 0
    data = build_handoff_dict(state)
    assert data["session_count"] == 0


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
