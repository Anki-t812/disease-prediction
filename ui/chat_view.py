"""Elara AI — Conversational Health Assistant & Voice Interviewer View."""
from __future__ import annotations

import html

import streamlit as st

from components.voice_assistant import render_voice_input_widget, render_voice_tts
from predict import get_symptom_list, predict_with_details
from services.chatbot import InterviewState, process_user_message
from services.recommendations import generate_recommendations
from services.safety import evaluate_safety
from services.storage import save_assessment, save_chat_session
from ui.graph_view import render_knowledge_explorer
from ui.theme_bridge import (
    render_emergency_banner,
    render_hero,
    render_pdf_download_button,
    render_recommendations_panel,
)
from ui.xai_view import render_xai_panel


@st.cache_data(show_spinner=False)
def _all_symptom_options():
    return get_symptom_list()


def _handle_turn(state: InterviewState, text: str, user_id: str, lang_override: str | None):
    process_user_message(state, text, language_override=lang_override)
    save_chat_session(user_id, state)
    if state.latest_prediction:
        st.session_state["active_prediction"] = state.latest_prediction
        st.session_state["active_recommendations"] = state.latest_recommendations
        st.session_state["active_safety"] = state.emergency_alert
    st.session_state["tts_pending_text"] = state.messages[-1]["content"] if state.messages else ""


def _recompute_chat_state(state: InterviewState, user_id: str):
    """Re-run safety, prediction, and recommendations after user edits extracted symptoms."""
    state.emergency_alert = evaluate_safety(
        symptoms=state.confirmed_symptoms,
        raw_text="",
        language=state.language,
    )
    if state.confirmed_symptoms:
        pred = predict_with_details(
            state.confirmed_symptoms,
            denied_symptoms=state.denied_symptoms,
            context=state.context,
            include_xai=True,
            include_uncertainty=True,
        )
        state.latest_prediction = pred
        state.latest_recommendations = generate_recommendations(
            state.confirmed_symptoms,
            top_disease=pred["disease"],
            context=state.context,
        )
        st.session_state["active_prediction"] = pred
        st.session_state["active_recommendations"] = state.latest_recommendations
        st.session_state["active_safety"] = state.emergency_alert
    else:
        state.latest_prediction = None
        state.latest_recommendations = None
    save_chat_session(user_id, state)


def render_chat_view(user_id: str, user_label: str):
    render_hero(
        "Elara AI · Health Assistant",
        "Describe how you feel in English or Hindi via text or voice. "
        "Elara AI extracts symptoms, asks clarifying questions, and checks for urgent warning signs.",
        badge="Bilingual Conversational AI",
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
        tts_enabled = st.toggle("🔊 Voice Read-Aloud", value=False, key="tts_toggle")
    with ctl3:
        engine_lbl = "Offline AI" if state.last_provider == "local-fallback" else state.last_provider
        st.caption(f"Engine: `{engine_lbl}` · Turn {state.turn_count}")
    with ctl4:
        if st.button("🔄 New Session", use_container_width=True, key="reset_chat_btn"):
            st.session_state["chat_state"] = InterviewState()
            st.session_state["tts_pending_text"] = ""
            st.rerun()

    # Voice Input Widget
    render_voice_input_widget(language=active_lang)

    # Real-time extracted symptom & context state bar with user correction
    with st.container(border=True):
        st.markdown("**Extracted Symptoms & Context**")
        if state.confirmed_symptoms or state.denied_symptoms:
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
            st.caption("No symptoms extracted yet. Tell Elara AI how you feel (e.g., 'I have had a headache for two days').")

        with st.expander("Correct or refine extracted symptoms", expanded=False):
            opts = _all_symptom_options()
            edited_confirmed = st.multiselect(
                "Confirmed symptoms",
                options=opts,
                default=[s for s in state.confirmed_symptoms if s in opts],
                key=f"chat_edit_conf_{state.session_id}_{state.turn_count}",
            )
            edited_denied = st.multiselect(
                "Ruled-out (denied) symptoms",
                options=opts,
                default=[d for d in state.denied_symptoms if d in opts and d not in edited_confirmed],
                key=f"chat_edit_den_{state.session_id}_{state.turn_count}",
            )
            if st.button("Apply Symptom Corrections", key="chat_apply_edits"):
                state.confirmed_symptoms = list(edited_confirmed)
                state.denied_symptoms = [d for d in edited_denied if d not in edited_confirmed]
                _recompute_chat_state(state, user_id)
                st.toast("Updated extracted symptoms.")
                st.rerun()

        if state.last_stop_reason:
            st.caption(f"Interview Status: {state.last_stop_reason}")

    # Emergency escalation or prompt-evaluation caution banner (if triggered)
    if state.emergency_alert and (
        state.emergency_alert.get("is_emergency") or state.emergency_alert.get("has_caution")
    ):
        render_emergency_banner(state.emergency_alert)

    # Conversation transcript
    if not state.messages:
        with st.chat_message("assistant"):
            st.write(
                "Hello! I'm **Elara AI**, your educational health assistant (not a doctor). "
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
            f"**Clarifying Question:** "
            f"{q['question_hi'] if state.language == 'hi' else q['question_en']}"
        )
        qb1, qb2, qb3 = st.columns(3)
        if qb1.button(f"✓ Yes ({q['symptom']})", key="eig_yes", use_container_width=True):
            _handle_turn(state, "yes", user_id, lang_override)
            st.rerun()
        if qb2.button(f"✕ No ({q['symptom']})", key="eig_no", use_container_width=True):
            _handle_turn(state, "no", user_id, lang_override)
            st.rerun()
        if qb3.button("📊 Show Insights Now", key="eig_show", use_container_width=True):
            _handle_turn(state, "show results", user_id, lang_override)
            st.rerun()

    # Chat input
    prompt = st.chat_input("Describe your symptoms (e.g. 'I have had a headache for two days')...")
    if prompt:
        with st.spinner("Elara AI is analyzing your symptoms..."):
            _handle_turn(state, prompt, user_id, lang_override)
        st.rerun()

    # Speak latest assistant message if TTS toggled on
    if tts_enabled and st.session_state.get("tts_pending_text"):
        render_voice_tts(st.session_state["tts_pending_text"], language=state.language, enabled=True)
        st.session_state["tts_pending_text"] = ""

    # Grounded prediction + XAI + Knowledge Graph + Precautions + Save/PDF panel
    if state.latest_prediction:
        with st.expander("📋 Elara AI Health Insights, Explanations & Precautions", expanded=state.ready_for_summary):
            pred = state.latest_prediction
            unc = pred.get("uncertainty", {})

            tab_sum, tab_xai, tab_kg = st.tabs(
                ["Matches & Precautions", "Why This Result? (XAI)", "Related Knowledge & Graph"]
            )

            with tab_sum:
                c_left, c_right = st.columns([1, 1])
                with c_left:
                    st.markdown("**Top Pattern Matches** *(educational only, not a diagnosis)*")
                    bars = ""
                    for d_name, pct in pred["results"]:
                        bars += (
                            f'<div class="hc-bar-row"><span>{html.escape(d_name)}</span>'
                            f'<span>{pct:.1f}%</span></div>'
                            f'<div class="hc-bar-track"><div class="hc-bar-fill" style="width:{min(pct, 100):.0f}%"></div></div>'
                        )
                    st.markdown(bars, unsafe_allow_html=True)
                with c_right:
                    st.markdown("**Confidence & Uncertainty**")
                    st.write(f"- Pattern Reliability: **{unc.get('reliability', 'N/A')}**")
                    st.write(f"- Lead Over #2 Match: **{unc.get('top1_top2_margin_pct', 'N/A')}%**")
                    st.write(f"- Model Agreement: **{unc.get('disagreement', {}).get('disagreement_level', 'N/A')}**")
                    if unc.get("ood", {}).get("is_ood"):
                        st.warning("Limited / Unusual Input Note: " + " ".join(unc["ood"]["reasons"]))

                st.divider()
                render_recommendations_panel(state.latest_recommendations)

            with tab_xai:
                render_xai_panel(pred, key_prefix="chat_xai")

            with tab_kg:
                render_knowledge_explorer(
                    disease_name=pred.get("disease"),
                    matched_symptoms=pred.get("used", []),
                    key_prefix="chat_kg",
                )

            st.divider()
            act1, act2 = st.columns(2)
            with act1:
                if st.button("💾 Save Assessment to History", key="chat_save_btn", use_container_width=True):
                    rec_id = save_assessment(
                        user_id,
                        pred,
                        recommendations=state.latest_recommendations,
                        safety=state.emergency_alert,
                        source_mode="chat",
                    )
                    st.toast(f"Saved assessment #{rec_id} to your Health History.")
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
