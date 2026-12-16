"""Elara AI — Smart Symptom Assessment View with adaptive follow-ups, XAI, and KG."""
from __future__ import annotations

import html

import streamlit as st

from config import MIN_SYMPTOMS_WARN
from graph.knowledge_graph import get_associated_symptoms
from predict import get_symptom_list, predict_with_details
from services.recommendations import generate_recommendations
from services.safety import evaluate_safety
from services.storage import save_assessment
from ui.graph_view import render_knowledge_explorer
from ui.theme_bridge import (
    render_emergency_banner,
    render_empty_state,
    render_hero,
    render_pdf_download_button,
    render_recommendations_panel,
)
from ui.xai_view import render_xai_panel

QUICK_ADD = [
    "fever", "cough", "nausea", "vomiting", "pain chest",
    "shortness of breath", "headache", "dizziness", "diarrhea",
]


@st.cache_data(show_spinner=False)
def _symptom_options():
    return get_symptom_list()


def _add_symptom(name: str):
    cur = list(st.session_state.get("form_symptoms", []))
    if name not in cur:
        cur.append(name)
    st.session_state["form_symptoms"] = cur


def _run_and_store_assessment(
    all_inputs: list[str],
    denied_input: list[str],
    context: dict,
    extra_text: str = "",
):
    pred = predict_with_details(
        all_inputs,
        denied_symptoms=denied_input,
        context=context,
        include_xai=True,
        include_uncertainty=True,
    )
    safety = evaluate_safety(symptoms=pred["used"], raw_text=extra_text)
    recs = generate_recommendations(
        pred["used"], top_disease=pred["disease"], context=context
    )
    st.session_state["active_prediction"] = pred
    st.session_state["active_recommendations"] = recs
    st.session_state["active_safety"] = safety
    st.session_state["last_assessment_context"] = context


def _answer_followup(symptom: str, is_present: bool):
    """Callback for adaptive follow-up Yes/No buttons inside assessment results."""
    confirmed = list(st.session_state.get("form_symptoms", []))
    denied = list(st.session_state.get("form_denied", []))
    if is_present:
        if symptom not in confirmed:
            confirmed.append(symptom)
        if symptom in denied:
            denied.remove(symptom)
    else:
        if symptom not in denied:
            denied.append(symptom)
        if symptom in confirmed:
            confirmed.remove(symptom)

    st.session_state["form_symptoms"] = confirmed
    st.session_state["form_denied"] = denied

    # Also include any previously resolved symptoms from active_prediction
    prev_used = list((st.session_state.get("active_prediction") or {}).get("used", []))
    all_syms = list(dict.fromkeys(prev_used + confirmed))
    if is_present and symptom not in all_syms:
        all_syms.append(symptom)
    elif not is_present and symptom in all_syms:
        all_syms.remove(symptom)

    if all_syms:
        ctx = st.session_state.get("last_assessment_context", {})
        _run_and_store_assessment(all_syms, denied, ctx)


def render_assessment_view(user_id: str, user_label: str):
    render_hero(
        "Elara AI · Smart Symptom Assessment",
        "Combine searchable symptom selection, natural-language entry, adaptive follow-up questions, "
        "and explainable insights with downloadable PDF reports.",
        badge="Smart Assessment",
    )

    st.session_state.setdefault("form_symptoms", [])
    st.session_state.setdefault("form_denied", [])
    st.session_state.setdefault("form_error", None)

    left, right = st.columns([1.05, 1.15], gap="large")

    with left:
        with st.container(border=True):
            st.markdown("#### 1. Select & Describe Symptoms")
            st.multiselect(
                "Search & select symptoms (376 medical concepts)",
                options=_symptom_options(),
                key="form_symptoms",
                placeholder="Type to search symptoms (e.g. fever, headache, pain chest)...",
            )

            st.caption("Quick-add common symptoms:")
            grid = st.columns(3)
            for idx, sym in enumerate(QUICK_ADD):
                grid[idx % 3].button(
                    f"+ {sym}",
                    key=f"qa_{sym}",
                    on_click=_add_symptom,
                    args=(sym,),
                    use_container_width=True,
                )

            extra_text = st.text_input(
                "Describe additional symptoms in plain English or Hindi",
                placeholder="e.g. chest pain, excessive thirst, बुखार",
            )

            st.multiselect(
                "Symptoms explicitly NOT present (optional)",
                options=_symptom_options(),
                key="form_denied",
                placeholder="Optional: rule out symptoms...",
            )

            st.markdown("#### 2. Context & Severity")
            c1, c2 = st.columns(2)
            severity = c1.selectbox("Severity", ["Mild", "Moderate", "Severe"], index=1)
            duration = c2.selectbox(
                "Duration",
                ["< 24 hours", "1–3 days", "4–7 days", "> 1 week", "> 1 month"],
                index=1,
            )
            c3, c4, c5 = st.columns(3)
            frequency = c3.selectbox("Frequency", ["Constant", "Intermittent", "Worsening"], index=0)
            age = c4.number_input("Age (years)", min_value=1, max_value=115, value=25, step=1)
            sex = c5.selectbox("Sex (context)", ["Prefer not to say", "Female", "Male", "Other"])

            predict_clicked = st.button("Run Assessment", type="primary", use_container_width=True)

    if predict_clicked:
        typed = [p.strip() for p in extra_text.split(",") if p.strip()]
        all_inputs = list(st.session_state["form_symptoms"]) + typed
        st.session_state["form_error"] = None
        if not all_inputs:
            st.session_state["form_error"] = "Please select or enter at least one symptom to run an assessment."
        else:
            context = {
                "severity": severity,
                "duration": duration,
                "frequency": frequency,
                "age": int(age),
                "sex": sex,
            }
            try:
                with st.spinner("Analyzing symptom patterns..."):
                    _run_and_store_assessment(
                        all_inputs,
                        list(st.session_state["form_denied"]),
                        context,
                        extra_text=extra_text,
                    )
            except ValueError as err:
                st.session_state["form_error"] = str(err)

    with right:
        with st.container(border=True):
            err = st.session_state.get("form_error")
            pred = st.session_state.get("active_prediction")
            recs = st.session_state.get("active_recommendations")
            safety = st.session_state.get("active_safety")

            if err:
                st.error(err)
            elif not pred:
                st.markdown("#### Assessment Results")
                render_empty_state(
                    "Ready for your symptom check",
                    "Select or type your symptoms on the left and click Run Assessment to view "
                    "ranked insights, explanations, follow-up questions, and precautions.",
                    icon="🩺",
                )
            else:
                render_emergency_banner(safety)

                top_name = html.escape(pred["disease"])
                unc = pred.get("uncertainty", {})
                rel_tier = unc.get("reliability", "N/A")
                st.markdown(
                    f"""
                    <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;flex-wrap:wrap;">
                        <div>
                            <div class="hc-kpi-label">Leading Pattern Match</div>
                            <h3 style="margin:0.15rem 0 0.4rem 0;">{top_name}</h3>
                        </div>
                        <span class="hc-pill">{pred['confidence']:.1f}% relative match</span>
                    </div>
                    <p class="hc-muted">Educational pattern match across 134 knowledge-base conditions—<strong>not</strong> a medical diagnosis.</p>
                    """,
                    unsafe_allow_html=True,
                )

                if pred.get("alias_hits"):
                    mapped = ", ".join(f"{k} → {v}" for k, v in pred["alias_hits"].items())
                    st.caption(f"Plain-language mappings: {mapped}")

                if pred["few_symptoms"]:
                    st.warning(
                        f"Only {len(pred['used'])} recognized symptom(s). Below {MIN_SYMPTOMS_WARN} symptoms, "
                        "many conditions overlap heavily."
                    )

                if unc.get("ood", {}).get("is_ood"):
                    st.warning("**Low Specificity / Unusual Combination:** " + " ".join(unc["ood"]["reasons"]))

                if pred.get("ignored"):
                    msg = "**Unrecognized terms:** " + ", ".join(pred["ignored"])
                    for k, v in pred.get("suggestions", {}).items():
                        msg += f"  \n*Did you mean for '{k}':* {', '.join(v)}"
                    st.warning(msg)

                # Adaptive Follow-Up Question (EIG)
                next_qs = pred.get("next_questions", {}).get("questions", [])
                if next_qs and not (safety and safety.get("is_emergency")):
                    top_q = next_qs[0]
                    st.info(
                        f"**Smart Follow-Up:** {top_q['question_en']} "
                        f"*(Helps distinguish: {', '.join(top_q['distinguishes']) or 'top matches'})*"
                    )
                    fq1, fq2 = st.columns(2)
                    fq1.button(
                        f"✓ Yes, I have {top_q['symptom']}",
                        key=f"fq_yes_{top_q['symptom']}",
                        on_click=_answer_followup,
                        args=(top_q["symptom"], True),
                        use_container_width=True,
                    )
                    fq2.button(
                        f"✕ No {top_q['symptom']}",
                        key=f"fq_no_{top_q['symptom']}",
                        on_click=_answer_followup,
                        args=(top_q["symptom"], False),
                        use_container_width=True,
                    )

                tab_overview, tab_xai, tab_kg = st.tabs(
                    ["Ranked Matches", "Why This Result? (XAI)", "Related Symptoms & Graph"]
                )

                with tab_overview:
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Reliability", rel_tier)
                    m2.metric("Lead Over #2", f"{unc.get('top1_top2_margin_pct', 0):.1f}%")
                    m3.metric("Model Agreement", unc.get("disagreement", {}).get("disagreement_level", "N/A"))

                    st.markdown("**Leading Pattern Matches**")
                    bars = ""
                    for d_name, pct in pred["results"]:
                        bars += (
                            f'<div class="hc-bar-row"><span>{html.escape(d_name)}</span>'
                            f'<span>{pct:.1f}%</span></div>'
                            f'<div class="hc-bar-track"><div class="hc-bar-fill" style="width:{min(pct, 100):.0f}%"></div></div>'
                        )
                    st.markdown(bars, unsafe_allow_html=True)

                with tab_xai:
                    render_xai_panel(pred, key_prefix="assess_xai")

                with tab_kg:
                    graph_sugs = get_associated_symptoms(pred["used"], limit=6)
                    if graph_sugs:
                        st.markdown("**Related Symptoms to Consider**")
                        s_cols = st.columns(3)
                        for i, item in enumerate(graph_sugs):
                            s_name = item["symptom"]
                            s_cols[i % 3].button(
                                f"+ {s_name}",
                                key=f"gsug_{s_name}",
                                on_click=_add_symptom,
                                args=(s_name,),
                                use_container_width=True,
                            )
                    with st.expander("Interactive Condition Relationship Explorer", expanded=False):
                        render_knowledge_explorer(
                            disease_name=pred.get("disease"),
                            matched_symptoms=pred.get("used", []),
                            key_prefix="assess_kg",
                        )

                st.divider()
                b1, b2 = st.columns(2)
                with b1:
                    if st.button("💾 Save Assessment", key="form_save_btn", use_container_width=True):
                        rec_id = save_assessment(
                            user_id,
                            pred,
                            recommendations=recs,
                            safety=safety,
                            source_mode="form",
                        )
                        st.toast(f"Saved assessment #{rec_id}!")
                        st.success(f"Saved assessment #{rec_id}!")
                with b2:
                    render_pdf_download_button(
                        pred,
                        recommendations=recs,
                        safety=safety,
                        user_label=user_label,
                        key="form_pdf_btn",
                    )

    if st.session_state.get("active_recommendations") and st.session_state.get("active_prediction"):
        with st.container(border=True):
            st.markdown("#### Precautions, Warning Signs & Medical References")
            render_recommendations_panel(st.session_state["active_recommendations"])
