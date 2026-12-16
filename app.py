"""Elara AI — Intelligent Health Insights Platform (Streamlit App).

Run locally:
    streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

from graph.knowledge_graph import get_knowledge_graph
from predict import _load as _load_ml_assets
from services.storage import init_db
from ui.assessment_view import render_assessment_view
from ui.chat_view import render_chat_view
from ui.history_view import render_history_view
from ui.overview_view import render_overview
from ui.settings_view import render_settings_view
from ui.theme_bridge import apply_oklch_theme

PAGES = [
    "Home / Overview",
    "AI Health Assistant",
    "Symptom Assessment",
    "Health History & Timeline",
    "Settings",
]

st.set_page_config(
    page_title="Elara AI · Intelligent Health Insights",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def _warm_platform_resources():
    """Load immutable ML models, metadata, and Knowledge Graph once per server process."""
    _load_ml_assets()
    get_knowledge_graph()
    return True


init_db()
_warm_platform_resources()

st.session_state.setdefault("nav_page", "Home / Overview")
if st.session_state["nav_page"] not in PAGES:
    st.session_state["nav_page"] = "Home / Overview"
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
    st.markdown(
        """
        <div class="elara-brand">
            <div class="elara-logo-mark">E</div>
            <div>
                <div style="font-weight:700;font-size:1.1rem;line-height:1.15;">Elara AI</div>
                <div style="font-size:0.75rem;opacity:0.75;">Intelligent Health Insights</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Understand Your Health Better.")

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
        "Elara AI provides educational health insights only — not a medical diagnosis. "
        "Seek urgent care for emergencies."
    )

active_page = st.session_state["nav_page"]

if active_page == "Home / Overview":
    render_overview(user_id=user_id, user_label=user_label, navigate_cb=_navigate_to)
elif active_page == "AI Health Assistant":
    render_chat_view(user_id=user_id, user_label=user_label)
elif active_page == "Symptom Assessment":
    render_assessment_view(user_id=user_id, user_label=user_label)
elif active_page == "Health History & Timeline":
    render_history_view(user_id=user_id, user_label=user_label)
elif active_page == "Settings":
    render_settings_view(user_id=user_id)
