# handoff_builder — convert a UserState into a Pre-Therapy Handoff Brief.
# This is the clinician-facing export: "the patient walks in warm".
from datetime import datetime
from typing import Any, Dict, List

from memory_state import UserState


def _today_str() -> str:
    # Human-readable date stamp used in the brief header.
    return datetime.now().strftime("%Y-%m-%d")


def _truncate(text: str, limit: int = 180) -> str:
    # Keep quoted user language short inside the brief.
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def synthesize_concerns(state: UserState) -> str:
    # Combine themes + stressors + last user utterance into one short paragraph.
    sm = state.semantic
    pieces: List[str] = []

    if sm.themes:
        pieces.append("Presenting themes include " + ", ".join(sm.themes) + ".")
    if sm.stressors:
        pieces.append("Current stressors: " + ", ".join(sm.stressors) + ".")

    # Quote the patient's own most recent words when we have them.
    user_turns = [t for t in state.episodic if t.role.lower() == "user"]
    if user_turns:
        quoted = _truncate(user_turns[-1].content)
        if quoted:
            pieces.append(f'In their own words: "{quoted}"')

    if not pieces:
        return "No presenting concerns have been articulated yet in this session."

    return " ".join(pieces)


def build_handoff_dict(state: UserState) -> Dict[str, Any]:
    # Structured form of the brief — used as JSON payload or PDF source.
    sm = state.semantic
    sf = state.safety
    return {
        "generated_at": _today_str(),
        "patient_id": state.user_id,
        "session_count": state.session_count,
        "tone": state.tone,
        "presenting_concerns": synthesize_concerns(state),
        "relationships": [e.model_dump() for e in sm.entities],
        "themes": list(sm.themes),
        "stressors": list(sm.stressors),
        "triggers": list(sm.triggers),
        "coping_strategies": dict(sm.coping_tried),
        "safety": {
            "suicidal_ideation": sf.suicidal_ideation,
            "self_harm_mention": sf.self_harm_mention,
            "hopelessness_level": sf.hopelessness_level,
            "escalation_triggered": sf.escalation_triggered,
            "flagged_messages": list(sf.flagged_messages),
        },
    }


def _format_safety_block(sf_dict: Dict[str, Any]) -> List[str]:
    # Safety section of the markdown brief.
    lines: List[str] = []
    lines.append(f"- Suicidal ideation: {'yes' if sf_dict['suicidal_ideation'] else 'no'}")
    lines.append(f"- Self-harm mention: {'yes' if sf_dict['self_harm_mention'] else 'no'}")
    lines.append(f"- Hopelessness level: {sf_dict['hopelessness_level']}")
    lines.append(f"- Escalation triggered: {'yes' if sf_dict['escalation_triggered'] else 'no'}")

    flagged = sf_dict.get("flagged_messages") or []
    if flagged:
        lines.append("- Flagged messages:")
        for fm in flagged:
            ftype = fm.get("type", "")
            fcontent = fm.get("content", "")
            fdate = fm.get("date", "")
            lines.append(f'  - [{ftype}] "{fcontent}" ({fdate})')

    needs_followup = (
        sf_dict["suicidal_ideation"]
        or sf_dict["self_harm_mention"]
        or sf_dict["hopelessness_level"] in ("moderate", "severe")
    )
    if needs_followup:
        lines.append("")
        lines.append("**Recommendation:** Clinician follow-up advised — safety flags present.")

    return lines


def build_handoff_markdown(state: UserState) -> str:
    # Therapist-readable markdown version of the brief.
    data = build_handoff_dict(state)
    lines: List[str] = []

    lines.append("# Pre-Therapy Handoff Brief")
    lines.append(f"**Generated:** {data['generated_at']} · {data['session_count']} sessions")
    lines.append("**CONFIDENTIAL**")
    lines.append("")

    lines.append("## Patient")
    lines.append(data["patient_id"])
    lines.append("")

    lines.append("## Presenting Concerns *(in patient's own framing)*")
    lines.append(data["presenting_concerns"])
    lines.append("")

    lines.append("## Key Relationships")
    if data["relationships"]:
        for ent in data["relationships"]:
            base = f"- **{ent['name']}** — {ent['relation']}; {ent['sentiment']}."
            if ent.get("context"):
                base += f" {ent['context']}"
            lines.append(base)
    else:
        lines.append("- (no relationships captured yet)")
    lines.append("")

    lines.append("## Coping Strategies Attempted")
    if data["coping_strategies"]:
        items = [f"{k} ({v})" for k, v in data["coping_strategies"].items()]
        lines.append(" · ".join(items))
    else:
        lines.append("(none recorded)")
    lines.append("")

    lines.append("## Triggers Identified")
    if data["triggers"]:
        for t in data["triggers"]:
            lines.append(f"- {t}")
    else:
        lines.append("- (none recorded)")
    lines.append("")

    lines.append("## Active Stressors")
    if data["stressors"]:
        for s in data["stressors"]:
            lines.append(f"- {s}")
    else:
        lines.append("- (none recorded)")
    lines.append("")

    lines.append("## Safety Screening")
    lines.extend(_format_safety_block(data["safety"]))

    lines.append("")
    lines.append(f"*Detected tone at handoff:* {data['tone']}")

    return "\n".join(lines) + "\n"
