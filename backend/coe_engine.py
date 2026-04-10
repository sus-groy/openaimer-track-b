import json
import re
import google.generativeai as genai
from typing import Tuple, List, Dict, Any
from memory_state import (
    UserState, Entity, get_episodic_context, get_semantic_context
)
from prompts import COE_SYSTEM_PROMPT, ENTITY_EXTRACTION_PROMPT
from gemini_client import call_gemini_pro, call_gemini_flash, parse_json_response
from router_validator import critique_response

class CoEResult:
    """
    Container for the output of the Chain-of-Empathy engine.
    Includes the user-facing response, internal reasoning, and extracted metadata.
    """
    def __init__(self, response: str, scratchpad: str, extracted_data: Dict[str, Any]):
        self.response = response
        self.scratchpad = scratchpad
        self.extracted_entities = [Entity(**e) for e in extracted_data.get("new_entities", [])]
        self.extracted_themes = extracted_data.get("new_themes", [])
        self.extracted_stressors = extracted_data.get("new_stressors", [])
        self.detected_tone = extracted_data.get("tone", "neutral")
        self.safety_flags = extracted_data.get("safety", {"si": False, "sh": False, "hopelessness": "none"})

def format_chunks(chunks: List[str]) -> str:
    """Formats retrieved RAG chunks for injection into the prompt."""
    if not chunks:
        return "No specific clinical context retrieved for this query."
    return "\n\n".join([f"[Clinical Context {i+1}]: {c}" for i, c in enumerate(chunks)])

async def generate_coe_response(
    user_message: str, 
    state: UserState, 
    retrieved_chunks: List[str], 
    feedback: str = ""
) -> Tuple[str, str]:
    """
    Core LLM call to Gemini Pro. 
    Uses the CoE framework to generate internal reasoning and a final response.
    """
    chunks_text = format_chunks(retrieved_chunks)
    history = get_episodic_context(state)
    semantic = get_semantic_context(state)
    
    user_prompt = f"""
    === CONVERSATION HISTORY ===
    {history}

    === USER'S KNOWN STATE (SEMANTIC MEMORY) ===
    {semantic}

    === CLINICAL CONTEXT (RAG) ===
    {chunks_text}

    === USER'S COMMUNICATION PREFERENCES ===
    - Prefers validation: {state.procedural.prefers_validation}
    - Dislikes direct advice: {state.procedural.dislikes_direct_advice}

    === CURRENT USER MESSAGE ===
    {user_message}
    """
    
    if feedback:
        user_prompt += f"\n\nCRITIQUE FEEDBACK (Address this in your rewrite): {feedback}"

    raw_output = await call_gemini_pro(user_prompt, system=COE_SYSTEM_PROMPT)
    
    # Split scratchpad from response
    match = re.search(r'<scratchpad>(.*?)</scratchpad>(.*)', raw_output, re.DOTALL)
    if match:
        scratchpad = match.group(1).strip()
        response = match.group(2).strip()
    else:
        scratchpad = ""
        response = raw_output.strip()
        
    return scratchpad, response

async def extract_entities(user_message: str, state: UserState) -> Dict[str, Any]:
    """
    Uses Gemini Flash to extract entities, themes, and tone from the current message.
    Updates the system's understanding of the user's world.
    """
    known_names = [e.name for e in state.semantic.entities]
    
    prompt = f"""
    Message: {user_message}
    Known entities: {known_names}
    Known themes: {state.semantic.themes}
    """
    
    raw_res = await call_gemini_flash(prompt, system=ENTITY_EXTRACTION_PROMPT)
    return parse_json_response(raw_res)

async def generate_with_critique(
    user_message: str, 
    state: UserState, 
    retrieved_chunks: List[str]
) -> CoEResult:
    """
    Orchestrates the generate -> critique -> (optional) rewrite loop.
    Ensures that the final output meets clinical quality and "zero generic" standards.
    """
    max_attempts = 2
    attempts = 0
    feedback = ""
    current_response = ""
    current_scratchpad = ""

    while attempts < max_attempts:
        scratchpad, response = await generate_coe_response(
            user_message, state, retrieved_chunks, feedback
        )
        
        # Verify the response against the anti-platitude rubric
        critique = await critique_response(response, state)
        
        current_response = response
        current_scratchpad = scratchpad
        
        if critique.verdict == "PASS":
            break
            
        feedback = critique.reason
        attempts += 1

    # Extract update metadata for the next state transition
    extracted_data = await extract_entities(user_message, state)
    
    return CoEResult(current_response, current_scratchpad, extracted_data)