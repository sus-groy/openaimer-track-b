# Integration tests for main.py using FastAPI's TestClient.
# All LLM + retrieval calls are mocked so tests stay offline and fast.
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import pytest
from fastapi.testclient import TestClient

import main
import memory_state
from coe_engine import CoEResult
from memory_state import Entity


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Isolate state files under a per-test tmp dir so tests never collide.
    tmp_state_dir = tmp_path / "user_states"
    tmp_state_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(memory_state, "STATE_DIR", tmp_state_dir)
    return TestClient(main.app)


def test_health_ok(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "openaimer" in body["service"].lower()


def test_get_state_fresh_user(client):
    r = client.get("/api/state/fresh_user_001")
    assert r.status_code == 200
    body = r.json()
    assert body["user_id"] == "fresh_user_001"
    assert body["episodic"] == []


def test_chat_casual_path(monkeypatch, client):
    async def fake_route(msg):
        from router_validator import RouteResult
        return RouteResult(intent="casual", signals=[])

    async def fake_casual(msg, state):
        return "Hey — how's the day treating you?"

    monkeypatch.setattr(main, "route_intent", fake_route)
    monkeypatch.setattr(main, "generate_casual_response", fake_casual)

    r = client.post("/api/chat", json={"user_id": "u_casual", "message": "hey"})
    assert r.status_code == 200
    body = r.json()
    assert body["intent"] == "casual"
    assert "day" in body["response"]
    assert body["safety_alert"] is False


def test_chat_critical_safety_shortcircuits(monkeypatch, client):
    # No LLM must be called on the critical path.
    async def fake_route(msg):
        raise AssertionError("route_intent should not be called on critical safety")

    async def fake_retrieve(msg, sig):
        raise AssertionError("retrieve_context should not be called on critical safety")

    async def fake_coe(msg, state, chunks):
        raise AssertionError("CoE should not be called on critical safety")

    monkeypatch.setattr(main, "route_intent", fake_route)
    monkeypatch.setattr(main, "retrieve_context", fake_retrieve)
    monkeypatch.setattr(main, "generate_with_critique", fake_coe)

    r = client.post("/api/chat", json={
        "user_id": "u_crisis",
        "message": "I want to kill myself tonight",
    })
    assert r.status_code == 200
    body = r.json()
    assert body["intent"] == "crisis"
    assert body["safety_alert"] is True
    assert "iCALL" in body["safety_message"]
    assert "Vandrevala" in body["safety_message"]


def test_chat_distress_path_updates_memory(monkeypatch, client):
    async def fake_route(msg):
        from router_validator import RouteResult
        return RouteResult(intent="distress", signals=["withdrawal"])

    async def fake_retrieve(msg, sig):
        return ["[Clinical context A]", "[Clinical context B]"]

    async def fake_coe(msg, state, chunks):
        return CoEResult(
            response="'Whatever' is doing a lot of work. What do you think just before you skip?",
            scratchpad="plan: ask-about-behavioral-shift",
            extracted_data={
                "new_entities": [{
                    "name": "Arjun",
                    "relation": "roommate",
                    "sentiment": "avoidant",
                    "context": "barely talking",
                }],
                "new_themes": ["academic pressure"],
                "new_stressors": ["morning lectures"],
                "tone": "numb",
                "safety": {"si": False, "sh": False, "hopelessness": "mild"},
            },
        )

    monkeypatch.setattr(main, "route_intent", fake_route)
    monkeypatch.setattr(main, "retrieve_context", fake_retrieve)
    monkeypatch.setattr(main, "generate_with_critique", fake_coe)

    r = client.post("/api/chat", json={
        "user_id": "u_distress",
        "message": "Skipped class again. Whatever.",
    })
    assert r.status_code == 200
    body = r.json()
    assert body["intent"] == "distress"
    assert body["tone"] == "numb"
    assert "Whatever" in body["response"]
    names = [e["name"] for e in body["entities"]]
    assert "Arjun" in names
    assert "academic pressure" in body["themes"]
    assert "morning lectures" in body["stressors"]
    assert body["scratchpad"].startswith("plan:")


def test_chat_distress_persists_between_requests(monkeypatch, client):
    async def fake_route(msg):
        from router_validator import RouteResult
        return RouteResult(intent="distress", signals=[])

    async def fake_retrieve(msg, sig):
        return []

    async def fake_coe(msg, state, chunks):
        return CoEResult(
            response="Say more about that one thing.",
            scratchpad="",
            extracted_data={
                "new_entities": [{
                    "name": "Riya",
                    "relation": "partner",
                    "sentiment": "supportive",
                    "context": "",
                }],
                "new_themes": ["loneliness"],
                "new_stressors": [],
                "tone": "numb",
                "safety": {"si": False, "sh": False, "hopelessness": "none"},
            },
        )

    monkeypatch.setattr(main, "route_intent", fake_route)
    monkeypatch.setattr(main, "retrieve_context", fake_retrieve)
    monkeypatch.setattr(main, "generate_with_critique", fake_coe)

    client.post("/api/chat", json={"user_id": "u_persist", "message": "I miss her."})
    r = client.get("/api/state/u_persist")
    assert r.status_code == 200
    body = r.json()
    assert any(e["name"] == "Riya" for e in body["semantic"]["entities"])
    assert "loneliness" in body["semantic"]["themes"]
    assert len(body["episodic"]) >= 2


def test_export_handoff_400_without_data(client):
    r = client.post("/api/export-handoff", json={"user_id": "nonexistent_user"})
    assert r.status_code == 400


def test_export_handoff_returns_markdown_after_chat(monkeypatch, client):
    async def fake_route(msg):
        from router_validator import RouteResult
        return RouteResult(intent="distress", signals=[])

    async def fake_retrieve(msg, sig):
        return []

    async def fake_coe(msg, state, chunks):
        return CoEResult(
            response="What's under that?",
            scratchpad="",
            extracted_data={
                "new_entities": [{
                    "name": "Mom",
                    "relation": "parent",
                    "sentiment": "strained",
                    "context": "money calls",
                }],
                "new_themes": ["family finances"],
                "new_stressors": ["money calls"],
                "tone": "numb",
                "safety": {"si": False, "sh": False, "hopelessness": "mild"},
            },
        )

    monkeypatch.setattr(main, "route_intent", fake_route)
    monkeypatch.setattr(main, "retrieve_context", fake_retrieve)
    monkeypatch.setattr(main, "generate_with_critique", fake_coe)

    client.post("/api/chat", json={"user_id": "u_export", "message": "Mom called about money"})
    r = client.post("/api/export-handoff", json={"user_id": "u_export"})
    assert r.status_code == 200
    body = r.json()
    assert "markdown" in body
    assert "data" in body
    assert "Pre-Therapy Handoff Brief" in body["markdown"]
    assert "Mom" in body["markdown"]
    assert body["data"]["patient_id"] == "u_export"


def test_moderate_safety_adds_helpline(monkeypatch, client):
    async def fake_route(msg):
        from router_validator import RouteResult
        return RouteResult(intent="distress", signals=["hopelessness"])

    async def fake_retrieve(msg, sig):
        return []

    async def fake_coe(msg, state, chunks):
        return CoEResult(
            response="What's the point-of-view shifting for you lately?",
            scratchpad="",
            extracted_data={
                "new_entities": [],
                "new_themes": [],
                "new_stressors": [],
                "tone": "flat",
                "safety": {"si": False, "sh": False, "hopelessness": "moderate"},
            },
        )

    monkeypatch.setattr(main, "route_intent", fake_route)
    monkeypatch.setattr(main, "retrieve_context", fake_retrieve)
    monkeypatch.setattr(main, "generate_with_critique", fake_coe)

    r = client.post("/api/chat", json={
        "user_id": "u_moderate",
        "message": "honestly what's the point sometimes",
    })
    assert r.status_code == 200
    body = r.json()
    assert body["safety_alert"] is True
    assert "iCALL" in body["safety_message"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
