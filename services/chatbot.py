"""Adaptive Conversational Health Interviewer (multi-turn, bilingual, grounded).

Orchestrates:
1. Bilingual NLP symptom & context extraction
2. Deterministic safety red-flag detection (runs before anything else)
3. ML prediction + uncertainty + XAI
4. Expected Information Gain (EIG) follow-up question selection
5. Evidence-grounded recommendations
6. Configurable LLM phrasing with deterministic bilingual fallback
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import uuid

from ml.question_engine import should_stop_interview
from nlp.symptom_extractor import (
    detect_language,
    extract_symptoms_from_text,
    parse_yes_no,
)
from predict import _load, predict_with_details
from services.llm_provider import generate_grounded_reply
from services.recommendations import generate_recommendations
from services.safety import evaluate_safety

RESULTS_REQUEST_TERMS = (
    "predict", "result", "results", "summary", "diagnos", "what could it be",
    "show prediction", "analyze", "report", "precaution", "precautions",
    "next step", "what should i do", "बताओ", "परिणाम", "रिपोर्ट",
    "क्या हो सकता", "सावधानी", "सावधानियां", "उपाय",
)

SYSTEM_PROMPT = """You are Elara AI, a cautious, empathetic AI healthcare information assistant ("Intelligent Health Insights. Understand Your Health Better.").
Strict Rules:
1. ONLY communicate symptoms, candidate educational disease matches, questions, precautions, and warnings explicitly provided in the structured JSON payload below.
2. NEVER invent medical facts, disease names, statistics, or clinical probabilities.
3. NEVER prescribe medications, dosages, or claim a condition is diagnosed.
4. Clearly remind the user that you are an educational assistant, not a doctor.
5. Respond in the requested language ('en' for English, 'hi' for Hindi). Keep responses concise, structured, and warm."""


@dataclass
class InterviewState:
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    language: str = "en"
    confirmed_symptoms: list[str] = field(default_factory=list)
    denied_symptoms: list[str] = field(default_factory=list)
    context: dict = field(default_factory=dict)
    turn_count: int = 0
    pending_question: dict | None = None
    messages: list[dict] = field(default_factory=list)
    latest_prediction: dict | None = None
    latest_recommendations: dict | None = None
    emergency_alert: dict | None = None
    ready_for_summary: bool = False
    last_stop_reason: str = ""
    last_provider: str = "local-fallback"


def _build_fallback_reply(state: InterviewState, extracted_now: list[str], ask_next: dict | None):
    lang = state.language

    if state.emergency_alert and state.emergency_alert.get("is_emergency"):
        alerts = state.emergency_alert["alerts"]
        lines = []
        if lang == "hi":
            lines.append("⚠️ **आपातकालीन चेतावनी (तुरंत ध्यान दें):**")
            for a in alerts:
                lines.append(f"- **{a['title']}**: {a['guidance_hi'] or a['guidance_en']}")
            lines.append("\nकृपया इस चैट की प्रतीक्षा न करें और तुरंत नजदीकी अस्पताल या इमरजेंसी सेवा (112 / 108) से संपर्क करें।")
        else:
            lines.append("⚠️ **Urgent Medical Warning — Seek Immediate Care:**")
            for a in alerts:
                lines.append(f"- **{a['title']}**: {a['guidance_en']}")
            lines.append("\nPlease do not rely on this educational tool during an emergency—seek urgent medical help right away.")
        return "\n".join(lines)

    if not state.confirmed_symptoms:
        if lang == "hi":
            return (
                "आपकी तबीयत ठीक नहीं सुनकर दुख हुआ। कृपया बताएं कि आप क्या महसूस कर रहे हैं—"
                "जैसे बुखार, सिरदर्द, खांसी, सीने में दर्द, कमजोरी या पेट दर्द, और यह कब से है?"
            )
        return (
            "I'm sorry you're feeling unwell. Could you describe what symptoms you're experiencing—"
            "for example, fever, headache, cough, body ache, dizziness, or nausea—along with how long they have lasted?"
        )

    ack = ""
    if extracted_now:
        joined = ", ".join(extracted_now)
        ack = (
            f"मैंने ये लक्षण नोट किए हैं: **{joined}**। "
            if lang == "hi"
            else f"I've noted: **{joined}**. "
        )

    # Ask follow-up if not yet ready for final summary
    if not state.ready_for_summary and ask_next:
        q_text = ask_next["question_hi"] if lang == "hi" else ask_next["question_en"]
        extra_ctx = ""
        if "duration" not in state.context and state.turn_count <= 2:
            extra_ctx = (
                " साथ ही, यह कितने समय से है और कितना गंभीर है?"
                if lang == "hi"
                else " Also, how long have these symptoms lasted and how severe do they feel (mild/moderate/severe)?"
            )
        note = (
            "\n\n*(नोट: यह जानकारी-संग्रह प्रश्नावली शैक्षिक है, चिकित्सकीय निदान नहीं। आप कभी भी 'परिणाम दिखाएं' कह सकते हैं।)*"
            if lang == "hi"
            else "\n\n*(Experimental info-gathering question to narrow KB overlap — not a medical diagnosis. You can type 'show results' anytime.)*"
        )
        return f"{ack}{q_text}{extra_ctx}{note}"

    # Present grounded summary
    pred = state.latest_prediction or {}
    recs = state.latest_recommendations or {}
    top_list = pred.get("results", [])[:3]
    matches_str = ", ".join(f"**{d}** ({p:.0f}% relative KB score)" for d, p in top_list)
    precautions = recs.get("precautions", [])[:3]
    consult = (recs.get("consult_doctor") or [""])[0]

    if lang == "hi":
        lines = [
            f"{ack}आपके बताए लक्षणों (**{', '.join(state.confirmed_symptoms)}**) के आधार पर डेटाबेस में सबसे करीबी पैटर्न ये हैं: {matches_str}।",
            "⚠️ यह केवल शैक्षिक ML अनुमान है, डॉक्टर का निदान नहीं।",
        ]
        if precautions:
            lines.append("\n**सामान्य सावधानियां:**")
            for p in precautions:
                lines.append(f"- {p}")
        if consult:
            lines.append(f"\n**डॉक्टर से कब मिलें:** {consult}")
        return "\n".join(lines)

    lines = [
        f"{ack}Based on your reported symptoms (**{', '.join(state.confirmed_symptoms)}**), the closest educational knowledge-base pattern matches are: {matches_str}.",
        "*(These are relative pattern-matching scores from a synthetic KB model, not confirmed diagnoses or clinical probabilities.)*",
    ]
    if precautions:
        lines.append("\n**General Precautions (Educational):**")
        for p in precautions:
            lines.append(f"- {p}")
    if consult:
        lines.append(f"\n**When to Consult a Doctor:** {consult}")
    return "\n".join(lines)


def process_user_message(state: InterviewState, user_message: str, language_override: str | None = None):
    """Advance the conversational interview by one user turn."""
    text = str(user_message or "").strip()
    if not text:
        return state

    state.turn_count += 1
    detected_lang = detect_language(text)
    if language_override in ("en", "hi"):
        state.language = language_override
    elif detected_lang == "hi":
        state.language = "hi"

    state.messages.append({"role": "user", "content": text})

    extracted_now = []
    # 1) Resolve pending binary follow-up if user answered yes/no directly.
    if state.pending_question:
        yn = parse_yes_no(text)
        pending_sym = state.pending_question["symptom"]
        if yn is True:
            if pending_sym not in state.confirmed_symptoms:
                state.confirmed_symptoms.append(pending_sym)
                extracted_now.append(pending_sym)
            if pending_sym in state.denied_symptoms:
                state.denied_symptoms.remove(pending_sym)
            state.pending_question = None
        elif yn is False:
            if pending_sym not in state.denied_symptoms:
                state.denied_symptoms.append(pending_sym)
            state.pending_question = None

    # 2) Extract symptoms, denials, and context from free text.
    parsed = extract_symptoms_from_text(text)
    for s in parsed["confirmed"]:
        if s not in state.confirmed_symptoms:
            state.confirmed_symptoms.append(s)
            extracted_now.append(s)
        if s in state.denied_symptoms:
            state.denied_symptoms.remove(s)
    for d in parsed["denied"]:
        if d not in state.denied_symptoms and d not in state.confirmed_symptoms:
            state.denied_symptoms.append(d)
    state.context.update(parsed["context"])

    # 3) Safety & Emergency detection FIRST (never delayed).
    safety = evaluate_safety(
        symptoms=state.confirmed_symptoms,
        raw_text=text,
        language=state.language,
    )
    if safety["is_emergency"]:
        state.emergency_alert = safety
        state.ready_for_summary = True
        state.pending_question = None
        state.last_stop_reason = "Emergency red-flag detected; immediate escalation."
    elif safety.get("has_caution"):
        state.emergency_alert = safety

    # 4) Run ML prediction + EIG + recommendations whenever at least 1 symptom is confirmed.
    ask_next = None
    if state.confirmed_symptoms:
        pred = predict_with_details(
            state.confirmed_symptoms,
            denied_symptoms=state.denied_symptoms,
            context=state.context,
            include_xai=True,
            include_uncertainty=True,
        )
        state.latest_prediction = pred

        if not safety["is_emergency"]:
            model, meta, _, _ = _load()
            sym_idx = {s: i for i, s in enumerate(meta["symptoms"])}
            import numpy as np

            x = np.zeros((1, len(meta["symptoms"])), dtype=np.uint8)
            for s in state.confirmed_symptoms:
                if s in sym_idx:
                    x[0, sym_idx[s]] = 1
            proba = model.predict_proba(x)[0]

            user_requested_results = any(term in text.lower() for term in RESULTS_REQUEST_TERMS)
            stop, stop_reason = should_stop_interview(
                proba,
                state.confirmed_symptoms,
                state.turn_count,
                emergency_triggered=False,
                max_turns=5,
            )
            if user_requested_results:
                stop = True
                stop_reason = "User requested candidate assessment results."

            state.ready_for_summary = stop
            state.last_stop_reason = stop_reason

            if not stop:
                q_list = pred.get("next_questions", {}).get("questions", [])
                if q_list:
                    ask_next = q_list[0]
                    state.pending_question = ask_next
                else:
                    state.ready_for_summary = True
            else:
                state.pending_question = None

        state.latest_recommendations = generate_recommendations(
            state.confirmed_symptoms,
            top_disease=pred["disease"],
            context=state.context,
        )

    # 5) Generate grounded conversational reply (LLM if configured, else deterministic fallback).
    reply_text = None
    if not (state.emergency_alert and state.emergency_alert.get("is_emergency")):
        grounded_payload = {
            "language": state.language,
            "confirmed_symptoms": state.confirmed_symptoms,
            "denied_symptoms": state.denied_symptoms,
            "newly_extracted": extracted_now,
            "context": state.context,
            "ready_for_summary": state.ready_for_summary,
            "next_eig_question": ask_next["question_en"] if ask_next else None,
            "top_kb_matches": (state.latest_prediction or {}).get("results", [])[:3],
            "uncertainty": (state.latest_prediction or {}).get("uncertainty", {}).get("reliability"),
            "precautions": (state.latest_recommendations or {}).get("precautions", [])[:3],
            "consult_doctor": (state.latest_recommendations or {}).get("consult_doctor", [])[:1],
        }
        llm_res = generate_grounded_reply(
            SYSTEM_PROMPT,
            f"Structured state JSON:\n{json.dumps(grounded_payload, ensure_ascii=False)}",
        )
        state.last_provider = llm_res["provider_used"]
        if not llm_res["fallback"] and llm_res["text"]:
            reply_text = llm_res["text"]

    if not reply_text:
        state.last_provider = "local-fallback"
        reply_text = _build_fallback_reply(state, extracted_now, ask_next)

    # Ensure ambiguous caution advice is never omitted even when an LLM generates the reply.
    if (
        state.emergency_alert
        and not state.emergency_alert.get("is_emergency")
        and state.emergency_alert.get("has_caution")
    ):
        caution_lines = "\n".join(
            f"⚠️ **{c['title']}:** {c['guidance']}"
            for c in state.emergency_alert.get("caution_alerts", [])
        )
        if caution_lines and caution_lines not in reply_text:
            reply_text = f"{caution_lines}\n\n{reply_text}"

    state.messages.append(
        {
            "role": "assistant",
            "content": reply_text,
            "extracted": extracted_now,
            "provider": state.last_provider,
            "is_emergency": bool(state.emergency_alert and state.emergency_alert.get("is_emergency")),
        }
    )
    return state
