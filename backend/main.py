# main.py — FastAPI orchestrator that wires state, routing, retrieval, and CoE.
import os
from contextlib import asynccontextmanager
from typing import Any, Dict, List

# Load backend/.env BEFORE importing child modules so LLAMA_* vars are visible
# when gemini_client reads them at import time.
from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from memory_state import (
    STATE_DIR,
    Entity,
    UserState,
    append_turn,
    flag_safety,
    load_state,
    save_state,
    update_semantic,
)
from router_validator import (
    check_safety,
    generate_casual_response,
    route_intent,
)
from coe_engine import CoEResult, generate_with_critique
from retrieval import retrieve_context
from handoff_builder import build_handoff_dict, build_handoff_markdown


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Make sure the per-user state directory exists on boot.
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(title="OpenAImer Track B — The Bridge", lifespan=lifespan)

# Permissive CORS — the frontend is served as a static file from a different origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Request / Response schemas ---

class ChatRequest(BaseModel):
    user_id: str
    message: str


class ChatResponse(BaseModel):
    response: str
    intent: str
    tone: str
    entities: List[Dict[str, Any]]
    themes: List[str]
    stressors: List[str]
    safety_alert: bool
    safety_message: str
    scratchpad: str = ""


class HandoffRequest(BaseModel):
    user_id: str


class HandoffResponse(BaseModel):
    markdown: str
    data: Dict[str, Any]


# --- Crisis copy ---

HELPLINE_MESSAGE = (
    "I notice you may be going through something really serious. "
    "I'm not equipped to handle this alone.\n\n"
    "Please reach out to:\n"
    "• iCALL: +91 9152987821\n"
    "• Vandrevala Foundation: 1860-2662-345 (24/7)\n\n"
    "You don't have to do this by yourself."
)

MODERATE_HELPLINE_MESSAGE = (
    "I want to make sure you're okay. If things feel too heavy, "
    "these are always available:\n"
    "• iCALL: +91 9152987821\n"
    "• Vandrevala Foundation: 1860-2662-345"
)


def _state_snapshot(state: UserState) -> Dict[str, List]:
    # Small projection of semantic memory used by the frontend Memory Monitor.
    return {
        "entities": [e.model_dump() for e in state.semantic.entities],
        "themes": list(state.semantic.themes),
        "stressors": list(state.semantic.stressors),
    }


# --- Endpoints ---

@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "openaimer-track-b"}


@app.get("/api/state/{user_id}")
async def get_state_endpoint(user_id: str):
    state = load_state(user_id)
    return state.model_dump()


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    # 1. Load state from disk.
    state = load_state(req.user_id)

    # 2. Synchronous crisis scan before any LLM call.
    safety = check_safety(req.message)

    if safety.severity == "critical":
        # Short-circuit: flag, record, respond with helpline, save.
        state = flag_safety(state, "si", req.message, len(state.episodic))
        state = append_turn(state, "user", req.message)
        state = append_turn(state, "assistant", HELPLINE_MESSAGE)
        state.tone = "crisis"
        state.last_bot_intent = "crisis_handoff"
        save_state(state)

        snap = _state_snapshot(state)
        return ChatResponse(
            response=HELPLINE_MESSAGE,
            intent="crisis",
            tone="crisis",
            entities=snap["entities"],
            themes=snap["themes"],
            stressors=snap["stressors"],
            safety_alert=True,
            safety_message=HELPLINE_MESSAGE,
        )

    # 3. Record the user turn in episodic memory.
    state = append_turn(state, "user", req.message)

    # 4. Route intent via Gemini Flash.
    route = await route_intent(req.message)

    # 5a. Casual path — fast warm reply.
    if route.intent == "casual":
        response_text = await generate_casual_response(req.message, state)
        state = append_turn(state, "assistant", response_text)
        state.tone = "neutral"
        state.last_bot_intent = "casual_response"
        save_state(state)

        snap = _state_snapshot(state)
        return ChatResponse(
            response=response_text,
            intent="casual",
            tone="neutral",
            entities=snap["entities"],
            themes=snap["themes"],
            stressors=snap["stressors"],
            safety_alert=False,
            safety_message="",
        )

    # 5b. Distress path — HyDE retrieval then CoE with critique loop.
    chunks = await retrieve_context(req.message, route.signals)
    coe: CoEResult = await generate_with_critique(req.message, state, chunks)

    # 6. Merge extracted semantic memory.
    state = update_semantic(
        state,
        entities=coe.extracted_entities,
        themes=coe.extracted_themes,
        stressors=coe.extracted_stressors,
    )

    # 7. Update state metadata.
    state.tone = coe.detected_tone or "neutral"
    state.last_bot_intent = "coe_empathy_response"

    # 8. Propagate mild/moderate hopelessness into safety memory.
    hl = (coe.safety_flags or {}).get("hopelessness", "none")
    if hl in ("mild", "moderate", "severe"):
        state = flag_safety(state, "hopelessness", req.message, len(state.episodic))
        state.safety.hopelessness_level = hl
    if (coe.safety_flags or {}).get("si"):
        state = flag_safety(state, "si", req.message, len(state.episodic))
    if (coe.safety_flags or {}).get("sh"):
        state = flag_safety(state, "sh", req.message, len(state.episodic))

    # 9. Decide whether to surface the softer helpline banner.
    safety_alert = False
    safety_message = ""
    if safety.severity == "moderate" or hl in ("moderate", "severe") or state.safety.escalation_triggered:
        safety_alert = True
        safety_message = MODERATE_HELPLINE_MESSAGE

    # 10. Record assistant turn and save. Fallback if CoE returned empty text.
    final_response = coe.response or (
        safety_message if safety_alert else
        "I'm here. Tell me a little more about what's sitting with you right now."
    )
    state = append_turn(state, "assistant", final_response)
    save_state(state)

    snap = _state_snapshot(state)
    return ChatResponse(
        response=final_response,
        intent="distress",
        tone=coe.detected_tone or "neutral",
        entities=snap["entities"],
        themes=snap["themes"],
        stressors=snap["stressors"],
        safety_alert=safety_alert,
        safety_message=safety_message,
        scratchpad=coe.scratchpad,
    )


@app.post("/api/export-handoff", response_model=HandoffResponse)
async def export_handoff(req: HandoffRequest):
    state = load_state(req.user_id)
    if not state.semantic.entities and not state.semantic.themes:
        raise HTTPException(
            status_code=400,
            detail="Not enough data to generate handoff. Continue chatting first.",
        )
    return HandoffResponse(
        markdown=build_handoff_markdown(state),
        data=build_handoff_dict(state),
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
