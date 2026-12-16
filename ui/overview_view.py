"""Elara AI — Personalized Home / Health Overview dashboard."""
from __future__ import annotations

import html

import pandas as pd
import plotly.express as px
import streamlit as st

from graph.knowledge_graph import get_graph_stats
from services.llm_provider import is_llm_configured
from services.storage import get_analytics_summary
from ui.theme_bridge import plotly_layout_defaults, render_empty_state, render_hero


def render_overview(user_id: str, navigate_cb, user_label: str = "Guest Session"):
    greeting_name = user_label if user_label != "Guest Session" else "there"
    render_hero(
        f"Welcome to Elara AI, {greeting_name}",
        "Intelligent Health Insights. Understand Your Health Better.",
        badge="Health Companion",
    )

    stats = get_analytics_summary(user_id=user_id)
    kb_stats = get_graph_stats()
    has_active_chat = bool(
        st.session_state.get("chat_state") and st.session_state["chat_state"].messages
    )

    # Primary Actions
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            st.markdown("#### 🩺 Start a New Health Assessment")
            st.caption(
                "Select symptoms, add severity and duration, answer smart follow-up questions, "
                "and get explainable insights with downloadable PDF reports."
            )
            if st.button(
                "Start Symptom Assessment",
                type="primary",
                use_container_width=True,
                key="ov_assess",
            ):
                navigate_cb("Symptom Assessment")
    with c2:
        with st.container(border=True):
            chat_title = "💬 Continue Health Conversation" if has_active_chat else "💬 Talk to Elara AI Assistant"
            st.markdown(f"#### {chat_title}")
            st.caption(
                "Describe how you feel in English or Hindi using text or voice. "
                "Elara AI asks clarifying questions and checks for warning signs."
            )
            btn_label = "Continue Conversation" if has_active_chat else "Open AI Health Assistant"
            if st.button(btn_label, use_container_width=True, key="ov_chat"):
                navigate_cb("AI Health Assistant")

    # Meaningful KPIs
    k1, k2, k3, k4 = st.columns(4)
    kpis = [
        ("Saved Assessments", str(stats["total_assessments"])),
        ("Health Conversations", str(stats["total_chat_sessions"])),
        ("Knowledge Base", f"{kb_stats['diseases']} Conditions"),
        ("Assistant Mode", "LLM + Grounded" if is_llm_configured() else "Bilingual Offline AI"),
    ]
    for col, (lbl, val) in zip((k1, k2, k3, k4), kpis):
        with col:
            st.markdown(
                f'<div class="hc-kpi"><div class="hc-kpi-label">{lbl}</div>'
                f'<div class="hc-kpi-value">{val}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("")

    # Activity Timeline & Recent Assessments (only charts backed by real stored data)
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.markdown("#### Health Activity Timeline")
        if stats["recent_assessments"]:
            rows = [
                {
                    "Check-in": f"#{a['id']}",
                    "Date": a["created_at"][:10],
                    "Symptoms Reported": len(a["symptoms"]),
                    "Top Match": a["top_disease"],
                }
                for a in reversed(stats["recent_assessments"])
            ]
            df_tl = pd.DataFrame(rows)
            fig = px.bar(
                df_tl,
                x="Check-in",
                y="Symptoms Reported",
                hover_data=["Date", "Top Match"],
                color_discrete_sequence=["#6366f1"],
            )
            fig.update_layout(**plotly_layout_defaults(height=270, title="Symptoms per Saved Check-in"))
            st.plotly_chart(fig, use_container_width=True, key="ov_timeline_chart")
        else:
            render_empty_state(
                "No health activity recorded yet",
                "Your symptom timeline will appear here after you save your first assessment.",
                icon="📈",
            )

    with right:
        st.markdown("#### Recent Assessments")
        if stats["recent_assessments"]:
            for item in stats["recent_assessments"][:3]:
                syms = ", ".join(html.escape(s) for s in item["symptoms"][:4])
                more = f" +{len(item['symptoms']) - 4} more" if len(item["symptoms"]) > 4 else ""
                st.markdown(
                    f'<div class="hc-card">'
                    f'<strong>{html.escape(item["top_disease"])}</strong> '
                    f'<span class="hc-pill">{item["confidence_pct"]:.1f}% match</span> '
                    f'<span class="hc-pill hc-pill-accent">{html.escape(item["source_mode"])}</span><br>'
                    f'<span class="hc-muted">Symptoms: {syms}{more} · {item["created_at"][:16].replace("T", " ")} UTC</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            if st.button("View Full History & Compare", use_container_width=True, key="ov_history"):
                navigate_cb("Health History & Timeline")
        else:
            render_empty_state(
                "No saved assessments yet",
                "Run a Symptom Assessment or AI Health Assistant session and click Save.",
                icon="🗂️",
            )

    # Helpful Health Information & Trust Banner
    with st.expander("About Elara AI · Safety, Privacy & Limitations", expanded=False):
        st.markdown(
            """
            - **Educational Assistance Only:** Elara AI helps you organize symptoms and explore possible patterns from a 134-condition medical knowledge base. It is **not** a clinically validated diagnostic system.
            - **Deterministic Safety First:** Urgent red-flag symptoms (such as chest pain with shortness of breath) are checked immediately by deterministic safety rules before any AI response.
            - **Synthetic Training Basis:** Pattern-match scores are generated from models trained on synthetic combinations sampled from `disease_symptom_kb.csv`—always consult a qualified healthcare professional for medical decisions.
            """
        )
