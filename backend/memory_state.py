import json
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel


# ── Episodic Memory: last N chat turns ──
class ChatTurn(BaseModel):
    role: str           # "user" or "assistant"
    content: str
    timestamp: str      # ISO format


# ── Semantic Memory: entities + themes ──
class Entity(BaseModel):
    name: str
    relation: str
    sentiment: str
    context: str = ""


class SemanticMemory(BaseModel):
    entities: list[Entity] = []
    themes: list[str] = []
    stressors: list[str] = []
    coping_tried: dict[str, str] = {}
    triggers: list[str] = []


# ── Procedural Memory: communication preferences ──
class ProceduralMemory(BaseModel):
    prefers_validation: bool = True
    prefers_gentle_tone: bool = True
    dislikes_direct_advice: bool = False
    custom_constraints: list[str] = []


# ── Safety Memory: persistent risk tracking ──
class SafetyMemory(BaseModel):
    suicidal_ideation: bool = False
    self_harm_mention: bool = False
    hopelessness_level: str = "none"   # "none" | "mild" | "moderate" | "severe"
    flagged_messages: list[dict] = []
    escalation_triggered: bool = False


# ── Top-level User State ──
class UserState(BaseModel):
    user_id: str
    created_at: str = ""
    last_updated: str = ""
    episodic: list[ChatTurn] = []
    semantic: SemanticMemory = SemanticMemory()
    procedural: ProceduralMemory = ProceduralMemory()
    safety: SafetyMemory = SafetyMemory()
    session_count: int = 0
    tone: str = "neutral"
    last_bot_intent: str = ""


# State files live at <backend>/db/user_states/{user_id}.json regardless of CWD.
STATE_DIR = Path(__file__).resolve().parent / "db" / "user_states"

MAX_EPISODIC_TURNS = 5


def now_iso() -> str:
    """Return current timestamp in ISO format."""
    return datetime.now().isoformat()


def _state_path(user_id: str) -> Path:
    return STATE_DIR / f"{user_id}.json"


def load_state(user_id: str) -> UserState:
    # Load user state from disk. If no file exists, return a fresh UserState..
    path = _state_path(user_id)
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return UserState(**data)
    return UserState(user_id=user_id, created_at=now_iso())


def save_state(state: UserState) -> None:
    # write state as .json overwrite saved files
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state.last_updated = now_iso()
    if not state.created_at:
        state.created_at = state.last_updated
    path = _state_path(state.user_id)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state.model_dump(), f, indent=2, ensure_ascii=False)


def append_turn(state: UserState, role: str, content: str) -> UserState:
    # add chat turn to memory
    state.episodic.append(ChatTurn(role=role, content=content, timestamp=now_iso()))
    if len(state.episodic) > MAX_EPISODIC_TURNS:
        # Keep only the most recent N
        state.episodic = state.episodic[-MAX_EPISODIC_TURNS:]
    return state


def update_semantic(
    state: UserState,
    entities: list[Entity],
    themes: list[str],
    stressors: list[str],
) -> UserState:
    # Merge new entities/themes/stressors into semantic memory.
    # Entities: dedupe by lowercase name; update in place, preserving order.
    existing_by_name = {e.name.lower(): i for i, e in enumerate(state.semantic.entities)}
    for new_ent in entities:
        key = new_ent.name.lower()
        if key in existing_by_name:
            idx = existing_by_name[key]
            current = state.semantic.entities[idx]
            if new_ent.relation:
                current.relation = new_ent.relation
            if new_ent.sentiment:
                current.sentiment = new_ent.sentiment
            if new_ent.context:
                current.context = new_ent.context
        else:
            state.semantic.entities.append(new_ent)
            existing_by_name[key] = len(state.semantic.entities) - 1

    # Themes: dedupe case-insensitively, preserving order.
    existing_themes = {t.lower() for t in state.semantic.themes}
    for theme in themes:
        if theme and theme.lower() not in existing_themes:
            state.semantic.themes.append(theme)
            existing_themes.add(theme.lower())

    # Stressors: dedupe case-insensitively, preserving order.
    existing_stressors = {s.lower() for s in state.semantic.stressors}
    for stressor in stressors:
        if stressor and stressor.lower() not in existing_stressors:
            state.semantic.stressors.append(stressor)
            existing_stressors.add(stressor.lower())

    return state


def flag_safety(
    state: UserState,
    flag_type: str,
    message: str,
    turn_index: int,
) -> UserState:
    """
    Record a safety flag and append to flagged_messages.
    flag_type: "si" (suicidal ideation) | "sh" (self-harm) | "hopelessness"
    """
    flag_type_normalized = (flag_type or "").lower().strip()

    if flag_type_normalized == "si":
        state.safety.suicidal_ideation = True
    elif flag_type_normalized == "sh":
        state.safety.self_harm_mention = True
    elif flag_type_normalized in ("hopelessness", "h"):
        # Escalate hopelessness one step unless already at severe.
        ladder = ["none", "mild", "moderate", "severe"]
        current = state.safety.hopelessness_level if state.safety.hopelessness_level in ladder else "none"
        idx = ladder.index(current)
        state.safety.hopelessness_level = ladder[min(idx + 1, len(ladder) - 1)]

    state.safety.flagged_messages.append({
        "turn": turn_index,
        "type": flag_type_normalized,
        "content": message,
        "date": now_iso(),
    })

    # Critical flags trigger escalation.
    if state.safety.suicidal_ideation or state.safety.self_harm_mention or state.safety.hopelessness_level == "severe":
        state.safety.escalation_triggered = True

    return state


def get_episodic_context(state: UserState) -> str:
     # Format last 5 turns as a readable string for prompt injection.
    if not state.episodic:
        return "(no prior turns in this session)"
    recent = state.episodic[-MAX_EPISODIC_TURNS:]
    lines = []
    for turn in recent:
        speaker = "User" if turn.role.lower() == "user" else "Assistant"
        lines.append(f"{speaker}: {turn.content}")
    return "\n".join(lines)


def get_semantic_context(state: UserState) -> str:
    """
    Format semantic memory as a readable string for prompt injection.
    """
    sm = state.semantic
    parts = []

    if sm.entities:
        ent_strs = []
        for e in sm.entities:
            base = f"{e.name} ({e.relation}, {e.sentiment}"
            if e.context:
                base += f" — {e.context}"
            base += ")"
            ent_strs.append(base)
        parts.append("Known entities: " + ", ".join(ent_strs))
    else:
        parts.append("Known entities: (none yet)")

    parts.append("Themes: " + (", ".join(sm.themes) if sm.themes else "(none)"))
    parts.append("Stressors: " + (", ".join(sm.stressors) if sm.stressors else "(none)"))
    parts.append("Triggers: " + (", ".join(sm.triggers) if sm.triggers else "(none)"))

    if sm.coping_tried:
        coping_strs = [f"{k} ({v})" for k, v in sm.coping_tried.items()]
        parts.append("Coping tried: " + ", ".join(coping_strs))
    else:
        parts.append("Coping tried: (none recorded)")

    return "\n".join(parts)
