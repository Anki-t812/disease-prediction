"""Streamlit multi-page UI integration & regression tests for Elara AI using AppTest."""
from streamlit.testing.v1 import AppTest

from config import BASE_DIR
from services.chatbot import InterviewState, process_user_message
from services.pdf_report import build_assessment_pdf


def test_all_streamlit_pages_render_without_exception():
    at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=25)
    at.run()
    assert not at.exception

    # Default landing page is Home / Overview; click Quick-Launch to AI Health Assistant
    assert at.session_state["nav_page"] == "Home / Overview"
    at.button(key="ov_chat").click().run()
    assert not at.exception
    assert at.session_state["nav_page"] == "AI Health Assistant"

    # Send a chat prompt and verify symptom extraction & response
    at.chat_input[0].set_value("I have fever, headache and cough for 2 days").run()
    assert not at.exception
    assert at.session_state["chat_state"].confirmed_symptoms

    # Navigate to Home / Overview and click Symptom Assessment CTA
    at.session_state["nav_page"] = "Home / Overview"
    at.run()
    assert not at.exception
    at.button(key="ov_assess").click().run()
    assert not at.exception
    assert at.session_state["nav_page"] == "Symptom Assessment"

    # Submit structured Symptom Assessment form
    at.multiselect[0].set_value(["fever", "cough", "headache"]).run()
    run_btn = [b for b in at.button if "Run Assessment" in b.label][0]
    run_btn.click().run()
    assert not at.exception
    assert at.session_state["active_prediction"]["disease"]

    # Click adaptive follow-up button if present to ensure no widget-state errors
    fq_btns = [b for b in at.button if b.key and b.key.startswith("fq_yes_")]
    if fq_btns:
        fq_btns[0].click().run()
        assert not at.exception

    # Verify remaining navigation pages render cleanly (including light/dark theme toggle)
    for page in ("Health History & Timeline", "Settings"):
        at.session_state["nav_page"] = page
        at.run()
        assert not at.exception, f"Exception raised on page: {page}"

    # Verify theme toggle (dark -> light -> dark)
    at.session_state["theme_choice"] = "light"
    at.run()
    assert not at.exception


def test_conversational_clarification_and_precautions_flow():
    state = InterviewState()
    process_user_message(state, "I'm not feeling well.")
    assert not state.confirmed_symptoms

    process_user_message(state, "I have been having a headache for two days.")
    assert "headache" in state.confirmed_symptoms

    process_user_message(state, "I also feel dizzy.")
    assert "dizziness" in state.confirmed_symptoms

    process_user_message(state, "I don't have a fever.")
    assert "fever" in state.denied_symptoms

    process_user_message(state, "What precautions should I take?")
    assert state.ready_for_summary is True
    assert state.latest_recommendations is not None


def test_elara_pdf_branding():
    from predict import predict_with_details

    pred = predict_with_details(["fever", "headache", "cough"])
    pdf_bytes = build_assessment_pdf(pred, user_label="Test User", language="en")
    assert pdf_bytes[:4] == b"%PDF"
    assert len(pdf_bytes) > 1000
