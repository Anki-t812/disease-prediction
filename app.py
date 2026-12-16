"""AI-Powered Healthcare Assistance & Disease Prediction Platform (Streamlit App).

Run locally:
    streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

from services.storage import init_db
from ui.assessment_view import render_assessment_view
from ui.chat_view import render_chat_view
from ui.graph_view import render_graph_view
from ui.history_view import render_history_view
from ui.monitoring_view import render_monitoring_view
from ui.overview_view import render_overview
from ui.settings_view import render_settings_view
from ui.theme_bridge import apply_oklch_theme
from ui.xai_view import render_xai_view

PAGES = [
    "Home / Overview",
    "AI Health Chatbot",
    "Symptom Assessment",
    "Explainable AI",
    "Knowledge Graph & KB",
    "Health History & Timeline",
    "Model Monitoring",
    "Settings",
]

st.set_page_config(
    page_title="MedPulse AI · Healthcare Assistance & Disease Prediction",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_db()

st.session_state.setdefault("nav_page", "AI Health Chatbot")
st.session_state.setdefault("sidebar_nav_radio", st.session_state["nav_page"])
st.session_state.setdefault("theme_choice", "dark")
st.session_state.setdefault("auth_user", None)

apply_oklch_theme(st.session_state["theme_choice"])

auth_user = st.session_state.get("auth_user")
user_id = auth_user["username"] if auth_user else "guest"
user_label = auth_user["display_name"] if auth_user else "Guest Session"


def _navigate_to(page_name: str):
    if page_name in PAGES:
        st.session_state["nav_page"] = page_name
        st.rerun()


def _sync_from_radio():
    st.session_state["nav_page"] = st.session_state["sidebar_nav_radio"]


with st.sidebar:
    st.markdown("### 🩺 MedPulse AI")
    st.caption("Adaptive Healthcare Assistance Platform")

    st.session_state["sidebar_nav_radio"] = st.session_state["nav_page"]

    st.radio(
        "Navigation",
        options=PAGES,
        key="sidebar_nav_radio",
        on_change=_sync_from_radio,
        label_visibility="collapsed",
    )

    st.divider()
    theme_toggle = st.toggle(
        "☀️ Light Mode" if st.session_state["theme_choice"] == "dark" else "🌙 Dark Mode",
        value=st.session_state["theme_choice"] == "light",
        key="quick_theme_toggle",
    )
    desired = "light" if theme_toggle else "dark"
    if desired != st.session_state["theme_choice"] and st.session_state["theme_choice"] != "system":
        st.session_state["theme_choice"] = desired
        st.rerun()

    st.caption(f"Profile: **{user_label}**")
    st.caption(
        "Educational prototype only. Not a medical diagnosis. "
        "Seek urgent care for emergencies."
    )

active_page = st.session_state["nav_page"]

if active_page == "Home / Overview":
    render_overview(user_id=user_id, navigate_cb=_navigate_to)
elif active_page == "AI Health Chatbot":
    render_chat_view(user_id=user_id, user_label=user_label)
elif active_page == "Symptom Assessment":
    render_assessment_view(user_id=user_id, user_label=user_label)
elif active_page == "Explainable AI":
    render_xai_view()
elif active_page == "Knowledge Graph & KB":
    render_graph_view()
elif active_page == "Health History & Timeline":
    render_history_view(user_id=user_id, user_label=user_label)
elif active_page == "Model Monitoring":
    render_monitoring_view(user_id=user_id)
elif active_page == "Settings":
    render_settings_view()
