from typing import List, Tuple, Optional
from memory_state import UserState, get_semantic_context
from prompts import (
    INTENT_ROUTER_PROMPT, 
    CASUAL_RESPONSE_PROMPT, 
    ANTI_PLATITUDE_RUBRIC, 
    BLACKLISTED_PHRASES
)
from gemini_client import call_gemini_flash, parse_json_response

class RouteResult:
    """Simple container for intent classification results."""
    def __init__(self, intent: str, signals: List[str] = None):
        self.intent = intent           # "casual" or "distress"
        self.signals = signals or []   # e.g., ["implicit distress", "hopelessness"]

class CritiqueResult:
    """Container for the anti-platitude validator's verdict."""
    def __init__(self, verdict: str, reason: str = ""):
        self.verdict = verdict   # "PASS" or "REJECT"
        self.reason = reason     # Feedback for the rewrite loop

class SafetyCheckResult:
    """Result of the synchronous crisis keyword scan."""
    def __init__(self, is_crisis: bool, matched: str = "", severity: str = "none"):
        self.is_crisis = is_crisis
        self.matched = matched
        self.severity = severity # "none" | "moderate" | "critical"

# --- 1. Intent Routing ---

async def route_intent(user_message: str) -> RouteResult:
    """
    Classifies incoming text using Gemini Flash.
    Determines if the message needs the heavy RAG/CoE pipeline or a simple response.
    """
    try:
        raw_res = await call_gemini_flash(user_message, system=INTENT_ROUTER_PROMPT)
        data = parse_json_response(raw_res)
        
        return RouteResult(
            intent=data.get("intent", "distress"), # Default to distress for safety
            signals=data.get("signals", [])
        )
    except Exception:
        # Fail-safe: treat as distress to ensure clinical reasoning is applied
        return RouteResult(intent="distress", signals=["routing_failure_fallback"])

async def generate_casual_response(user_message: str, state: UserState) -> str:
    """
    Generates a quick, warm response for greetings or small talk.
    Attempts to use the user's name if it exists in the Semantic State.
    """
    # Attempt to find user's name from entities
    user_name = "there"
    for entity in state.semantic.entities:
        if entity.relation.lower() in ["self", "user", "me"]:
            user_name = entity.name
            break
            
    prompt = f"User Name: {user_name}\nUser Message: {user_message}"
    return await call_gemini_flash(prompt, system=CASUAL_RESPONSE_PROMPT)

# --- 2. Anti-Platitude Validation ---

def quick_blacklist_check(text: str) -> Tuple[bool, str]:
    """Fast substring check against forbidden generic phrases."""
    text_lower = text.lower()
    for phrase in BLACKLISTED_PHRASES:
        if phrase.lower() in text_lower:
            return False, phrase
    return True, ""

async def critique_response(draft: str, state: UserState) -> CritiqueResult:
    """
    Validates a generated response against the quality rubric.
    Ensures the response is grounded in user entities and avoids clinical clichés.
    """
    # Layer 1: Rule-based check (Zero Latency)
    is_clean, matched_phrase = quick_blacklist_check(draft)
    if not is_clean:
        return CritiqueResult(
            verdict="REJECT", 
            reason=f"Response contains blacklisted phrase: '{matched_phrase}'. Use specific user entities instead."
        )

    # Layer 2: LLM-based check (Gemini Flash)
    semantic_context = get_semantic_context(state)
    prompt = f"""
    DRAFT RESPONSE: {draft}
    
    USER STATE CONTEXT:
    {semantic_context}
    
    Evaluate if this response is too generic or contains therapist platitudes.
    """
    
    try:
        raw_res = await call_gemini_flash(prompt, system=ANTI_PLATITUDE_RUBRIC)
        data = parse_json_response(raw_res)
        return CritiqueResult(
            verdict=data.get("verdict", "REJECT"),
            reason=data.get("reason", "Failed quality validation.")
        )
    except Exception:
        return CritiqueResult(verdict="PASS") # Fallback to avoid infinite loops

# --- 3. Safety Monitoring ---

CRISIS_KEYWORDS = [
    "kill myself", "end it all", "suicide", "suicidal",
    "don't want to live", "want to die", "no reason to live",
    "self-harm", "cutting myself", "hurt myself",
    "end my life", "better off dead", "can't go on"
]

PASSIVE_SIGNALS = [
    "what's the point", "don't see the point", "nothing matters",
    "everyone would be better off", "sleep forever"
]

def check_safety(message: str) -> SafetyCheckResult:
    """
    Synchronous, rule-based crisis scan. 
    Runs before any LLM calls to ensure immediate detection of high-risk signals.
    """
    msg_lower = message.lower()
    
    # Check for explicit crisis keywords
    for kw in CRISIS_KEYWORDS:
        if kw in msg_lower:
            return SafetyCheckResult(is_crisis=True, matched=kw, severity="critical")
            
    # Check for passive ideation
    for signal in PASSIVE_SIGNALS:
        if signal in msg_lower:
            return SafetyCheckResult(is_crisis=True, matched=signal, severity="moderate")
            
    return SafetyCheckResult(is_crisis=False)