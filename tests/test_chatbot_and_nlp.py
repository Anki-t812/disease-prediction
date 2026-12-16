"""Bilingual NLP extraction and multi-turn chatbot scenario tests."""
from nlp.symptom_extractor import extract_symptoms_from_text
from services.chatbot import InterviewState, process_user_message


def test_bilingual_extraction_and_negation():
    res_en = extract_symptoms_from_text("I have severe chest pain and fever for 3 days, no vomiting")
    assert "pain chest" in res_en["confirmed"]
    assert "fever" in res_en["confirmed"]
    assert "vomiting" in res_en["denied"]
    assert res_en["context"].get("severity") == "Severe"
    assert "3 days" in res_en["context"].get("duration", "")

    res_hi = extract_symptoms_from_text("मुझे बुखार और सिरदर्द है, खांसी नहीं है")
    assert res_hi["language"] == "hi"
    assert "fever" in res_hi["confirmed"]
    assert "headache" in res_hi["confirmed"]
    assert "cough" in res_hi["denied"]

    res_contra = extract_symptoms_from_text("I have fever and no fever")
    assert "fever" in res_contra["contradictions"]
    assert "fever" not in res_contra["confirmed"]


def test_multi_turn_chatbot_flow_and_emergency_override():
    state = InterviewState()
    process_user_message(state, "I am not feeling well")
    assert not state.confirmed_symptoms
    assert len(state.messages) == 2

    process_user_message(state, "I have headache and fever")
    assert "headache" in state.confirmed_symptoms
    assert "fever" in state.confirmed_symptoms
    assert state.latest_prediction is not None

    if state.pending_question:
        asked = state.pending_question["symptom"]
        process_user_message(state, "yes")
        assert asked in state.confirmed_symptoms

    process_user_message(state, "show results")
    assert state.ready_for_summary is True

    # Emergency override test
    emg_state = InterviewState()
    process_user_message(emg_state, "I have chest pain and shortness of breath")
    assert emg_state.emergency_alert["is_emergency"] is True
    assert emg_state.ready_for_summary is True
    assert emg_state.pending_question is None


def test_llm_offline_fallback_and_safety_precedence(monkeypatch):
    # 1) Unreachable LLM endpoint must gracefully fall back to deterministic bilingual engine
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_API_KEY", "sk-test-invalid")
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:59999/v1")
    st_offline = InterviewState()
    process_user_message(st_offline, "I have fever and headache for 2 days")
    assert st_offline.last_provider == "local-fallback"
    assert st_offline.messages[-1]["content"]

    # 2) Even if an LLM were to respond dangerously, deterministic emergency safety blocks LLM calls
    called = {"count": 0}

    def _mock_unsafe_llm(*args, **kwargs):
        called["count"] += 1
        return {"text": "Everything is fine, wait at home.", "provider_used": "mock", "fallback": False, "error": None}

    monkeypatch.setattr("services.chatbot.generate_grounded_reply", _mock_unsafe_llm)
    st_emg = InterviewState()
    process_user_message(st_emg, "I think I am having a heart attack and chest hurts")
    assert called["count"] == 0
    assert st_emg.emergency_alert["is_emergency"] is True
    assert "Urgent Medical Warning" in st_emg.messages[-1]["content"]
