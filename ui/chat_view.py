"""Conversational-First AI & Voice Health Interviewer View."""
from __future__ import annotations

import html

import streamlit as st

from components.voice_assistant import render_voice_input_widget, render_voice_tts
from services.chatbot import InterviewState, process_user_message
from services.storage import save_assessment, save_chat_session
from ui.theme_bridge import (
    render_emergency_banner,
    render_hero,
    render_pdf_download_button,
    render_recommendations_panel,
)


def _handle_turn(state: InterviewState, text: str, user_id: str, lang_override: str | None):
    process_user_message(state, text, language_override=lang_override)
    save_chat_session(user_id, state)
    if state.latest_prediction:
        st.session_state["active_prediction"] = state.latest_prediction
        st.session_state["active_recommendations"] = state.latest_recommendations
        st.session_state["active_safety"] = state.emergency_alert
    st.session_state["tts_pending_text"] = state.messages[-1]["content"] if state.messages else ""


def render_chat_view(user_id: str, user_label: str):
    render_hero(
        "AI Healthcare Interviewer & Voice Assistant",
        "Natural bilingual (English & Hindi) symptom interview driven by Expected Information Gain, "
        "deterministic red-flag safety checks, and grounded medical references.",
        badge="Adaptive Conversational AI",
    )

    if "chat_state" not in st.session_state:
        st.session_state["chat_state"] = InterviewState()
    state: InterviewState = st.session_state["chat_state"]

    # Controls row
    ctl1, ctl2, ctl3, ctl4 = st.columns([1.2, 1.2, 1.2, 1])
    with ctl1:
        lang_choice = st.selectbox(
            "Language / भाषा",
            options=["Auto", "English (en)", "हिन्दी (hi)"],
            index=0,
            key="chat_lang_select",
        )
    lang_override = (
        "en" if "English" in lang_choice else ("hi" if "hi" in lang_choice else None)
    )
    active_lang = lang_override or state.language

    with ctl2:
        tts_enabled = st.toggle("🔊 Voice Read-Aloud (TTS)", value=False, key="tts_toggle")
    with ctl3:
        st.caption(f"Engine: `{state.last_provider}` · Turn {state.turn_count}")
    with ctl4:
        if st.button("🔄 New Session", use_container_width=True, key="reset_chat_btn"):
            st.session_state["chat_state"] = InterviewState()
            st.session_state["tts_pending_text"] = ""
            st.rerun()

    # Voice Input Widget
    render_voice_input_widget(language=active_lang)

    # Real-time extracted symptom & context state bar
    with st.container(border=True):
        st.markdown("**Live Structured Symptom State**")
        if state.confirmed_symptoms:
            pills = "".join(
                f'<span class="hc-pill">✓ {html.escape(s)}</span>'
                for s in state.confirmed_symptoms
            )
            denied_pills = "".join(
                f'<span class="hc-pill hc-pill-warn">✕ not {html.escape(d)}</span>'
                for d in state.denied_symptoms
            )
            ctx_pills = "".join(
                f'<span class="hc-pill hc-pill-accent">{html.escape(k)}: {html.escape(str(v))}</span>'
                for k, v in state.context.items()
            )
            st.markdown(pills + denied_pills + ctx_pills, unsafe_allow_html=True)
        else:
            st.caption("No symptoms extracted yet. Describe how you feel below (e.g., 'I have fever and headache for 2 days').")

        if state.last_stop_reason:
            st.caption(f"Adaptive Interview Status: {state.last_stop_reason}")

    # Emergency escalation or prompt-evaluation caution banner (if triggered)
    if state.emergency_alert and (
        state.emergency_alert.get("is_emergency") or state.emergency_alert.get("has_caution")
    ):
        render_emergency_banner(state.emergency_alert)

    # Conversation transcript
    if not state.messages:
        with st.chat_message("assistant"):
            st.write(
                "Hello! I am your educational AI health assistant (not a doctor). "
                "Tell me what symptoms you're experiencing in **English** or **हिन्दी**, "
                "or tap the microphone above to speak."
            )

    for msg in state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Quick-reply buttons for active EIG follow-up question
    if state.pending_question and not (state.emergency_alert and state.emergency_alert.get("is_emergency")):
        q = state.pending_question
        st.info(
            f"**Adaptive EIG Follow-Up** *(EIG = {q['eig_bits']:.3f} bits; distinguishes: "
            f"{', '.join(q['distinguishes']) or 'top candidates'})*: "
            f"{q['question_hi'] if state.language == 'hi' else q['question_en']}"
        )
        qb1, qb2, qb3 = st.columns(3)
        if qb1.button(f"✓ Yes ({q['symptom']})", key="eig_yes", use_container_width=True):
            _handle_turn(state, "yes", user_id, lang_override)
            st.rerun()
        if qb2.button(f"✕ No ({q['symptom']})", key="eig_no", use_container_width=True):
            _handle_turn(state, "no", user_id, lang_override)
            st.rerun()
        if qb3.button("📊 Show Results Now", key="eig_show", use_container_width=True):
            _handle_turn(state, "show results", user_id, lang_override)
            st.rerun()

    # Chat input
    prompt = st.chat_input("Describe your symptoms (e.g. 'I have headache and fever since yesterday')...")
    if prompt:
        _handle_turn(state, prompt, user_id, lang_override)
        st.rerun()

    # Speak latest assistant message if TTS toggled on
    if tts_enabled and st.session_state.get("tts_pending_text"):
        render_voice_tts(st.session_state["tts_pending_text"], language=state.language, enabled=True)
        st.session_state["tts_pending_text"] = ""

    # Grounded prediction + precautions + save/PDF panel once symptoms exist
    if state.latest_prediction:
        with st.expander("📋 Live Candidate Matches, Uncertainty & Grounded Precautions", expanded=state.ready_for_summary):
            pred = state.latest_prediction
            unc = pred.get("uncertainty", {})
            c_left, c_right = st.columns([1, 1])
            with c_left:
                st.markdown("**Top KB Pattern Matches** *(not clinical probability)*")
                bars = ""
                for d_name, pct in pred["results"]:
                    bars += (
                        f'<div class="hc-bar-row"><span>{html.escape(d_name)}</span>'
                        f'<span>{pct:.1f}%</span></div>'
                        f'<div class="hc-bar-track"><div class="hc-bar-fill" style="width:{min(pct, 100):.0f}%"></div></div>'
                    )
                st.markdown(bars, unsafe_allow_html=True)
            with c_right:
                st.markdown("**Uncertainty & Reliability**")
                st.write(f"- Reliability Tier: **{unc.get('reliability', 'N/A')}**")
                st.write(f"- Normalized Entropy: **{unc.get('normalized_entropy', 'N/A')}**")
                st.write(f"- Model Disagreement: **{unc.get('disagreement', {}).get('disagreement_level', 'N/A')}**")
                if unc.get("ood", {}).get("is_ood"):
                    st.warning("OOD / Sparsity Note: " + " ".join(unc["ood"]["reasons"]))

            st.divider()
            render_recommendations_panel(state.latest_recommendations)

            act1, act2 = st.columns(2)
            with act1:
                if st.button("💾 Save Assessment to Health History", key="chat_save_btn", use_container_width=True):
                    rec_id = save_assessment(
                        user_id,
                        pred,
                        recommendations=state.latest_recommendations,
                        safety=state.emergency_alert,
                        source_mode="chat",
                    )
                    st.success(f"Saved assessment #{rec_id} to your health history.")
            with act2:
                render_pdf_download_button(
                    pred,
                    recommendations=state.latest_recommendations,
                    safety=state.emergency_alert,
                    user_label=user_label,
                    language=state.language,
                    key="chat_pdf_btn",
                )
