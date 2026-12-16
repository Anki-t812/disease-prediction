"""Streamlit multi-page UI integration tests using AppTest."""
from streamlit.testing.v1 import AppTest

from config import BASE_DIR


def test_all_streamlit_pages_render_without_exception():
    at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=25)
    at.run()
    assert not at.exception

    # Default page is AI Health Chatbot; send a chat prompt and verify response
    at.chat_input[0].set_value("I have fever, headache and cough for 2 days").run()
    assert not at.exception
    assert at.session_state["chat_state"].confirmed_symptoms

    # Navigate to Home / Overview and verify Quick-Launch navigation button works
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

    for page in (
        "Explainable AI",
        "Knowledge Graph & KB",
        "Health History & Timeline",
        "Model Monitoring",
        "Settings",
    ):
        at.session_state["nav_page"] = page
        at.run()
        assert not at.exception, f"Exception raised on page: {page}"
