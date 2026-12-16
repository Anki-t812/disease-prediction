"""Home / Overview dashboard view."""
from __future__ import annotations

import streamlit as st

from graph.knowledge_graph import get_graph_stats
from services.llm_provider import is_llm_configured
from services.storage import get_analytics_summary
from ui.theme_bridge import render_hero


def render_overview(user_id: str, navigate_cb):
    render_hero(
        "Intelligent Healthcare Assistance & Disease Prediction",
        "Research-grade symptom interviewer combining Expected Information Gain, "
        "Explainable ML, Uncertainty & OOD detection, and a provenance-tagged Medical Knowledge Graph.",
        badge="OKLCH Healthcare Platform",
    )

    st.warning(
        "**Medical Safety Notice:** This is an educational B.Tech AI/ML minor project prototype, "
        "**not** a clinical diagnostic device. Scores are relative pattern matches on synthetic data "
        "sampled from a disease-symptom knowledge base—never confirmed diagnoses or medication advice."
    )

    stats = get_analytics_summary(user_id=user_id)
    kb_stats = get_graph_stats()

    k1, k2, k3, k4 = st.columns(4)
    kpis = [
        ("Saved Assessments", str(stats["total_assessments"])),
        ("Chat Sessions", str(stats["total_chat_sessions"])),
        ("KB Diseases / Symptoms", f"{kb_stats['diseases']} / {kb_stats['symptoms']}"),
        ("AI Engine Mode", "LLM + Grounded" if is_llm_configured() else "Bilingual NLP + EIG"),
    ]
    for col, (lbl, val) in zip((k1, k2, k3, k4), kpis):
        with col:
            st.markdown(
                f'<div class="hc-kpi"><div class="hc-kpi-label">{lbl}</div>'
                f'<div class="hc-kpi-value">{val}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("#### Quick Launch")
    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.markdown("**💬 AI & Voice Health Interviewer**")
            st.caption(
                "Talk or type naturally in English or Hindi. Extracts symptoms, runs safety red-flag "
                "checks, and asks high-information-gain follow-up questions."
            )
            if st.button("Open AI Chatbot", type="primary", use_container_width=True, key="ov_chat"):
                navigate_cb("AI Health Chatbot")
    with c2:
        with st.container(border=True):
            st.markdown("**🩺 Structured Symptom Assessment**")
            st.caption(
                "Select symptoms with severity, duration, frequency, and age context. "
                "Inspect ranked predictions, uncertainty, and downloadable PDF reports."
            )
            if st.button("Open Symptom Assessment", use_container_width=True, key="ov_assess"):
                navigate_cb("Symptom Assessment")
    with c3:
        with st.container(border=True):
            st.markdown("**🔍 XAI, Knowledge Graph & Benchmarks**")
            st.caption(
                "Explore per-symptom log-odds attributions, model disagreement across classifiers, "
                "and NetworkX provenance graphs."
            )
            if st.button("Open XAI & Explanations", use_container_width=True, key="ov_xai"):
                navigate_cb("Explainable AI")

    if stats["recent_assessments"]:
        st.markdown("#### Recent Assessments")
        for item in stats["recent_assessments"][:3]:
            syms = ", ".join(item["symptoms"][:5])
            st.markdown(
                f'<div class="hc-card">'
                f'<strong>{item["top_disease"]}</strong> '
                f'<span class="hc-pill">{item["confidence_pct"]:.1f}% relative match</span> '
                f'<span class="hc-pill hc-pill-accent">{item["source_mode"]}</span><br>'
                f'<span class="hc-muted">Symptoms: {syms} · {item["created_at"][:16].replace("T", " ")} UTC</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
