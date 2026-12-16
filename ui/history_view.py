"""Health History, Symptom Timeline, and Assessment Comparison View."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from services.storage import compare_assessments, list_assessments, list_chat_sessions
from ui.theme_bridge import render_hero, render_pdf_download_button


def render_history_view(user_id: str, user_label: str):
    render_hero(
        "Personal Health History, Timeline & Comparisons",
        "Track how reported symptoms and pattern-match scores evolve across saved assessments, "
        "compare two check-ins side-by-side, and export past PDF reports.",
        badge="SQLite Persistence",
    )

    assessments = list_assessments(user_id=user_id, limit=50)
    chats = list_chat_sessions(user_id=user_id, limit=20)

    if not assessments and not chats:
        st.info(
            "No saved assessments or chat sessions yet for this profile. "
            "Complete an assessment or chat session and click **Save** to build your timeline."
        )
        return

    if assessments:
        # Timeline chart
        timeline_rows = [
            {
                "Assessment #": f"#{a['id']}",
                "Timestamp": a["created_at"][:16].replace("T", " "),
                "Top Disease": a["top_disease"],
                "Confidence (%)": a["confidence_pct"],
                "Symptom Count": len(a["symptoms"]),
                "Mode": a["source_mode"],
            }
            for a in reversed(assessments)
        ]
        df_t = pd.DataFrame(timeline_rows)

        c1, c2 = st.columns([1.3, 1])
        with c1:
            fig = px.line(
                df_t,
                x="Assessment #",
                y="Symptom Count",
                markers=True,
                hover_data=["Top Disease", "Confidence (%)", "Timestamp"],
                title="Symptom Count Timeline Across Saved Assessments",
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=300,
                margin=dict(l=10, r=10, t=40, b=10),
            )
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.markdown("**Saved Assessments Log**")
            st.dataframe(
                df_t[["Assessment #", "Top Disease", "Confidence (%)", "Symptom Count", "Mode"]],
                use_container_width=True,
                hide_index=True,
            )

        # Assessment Comparison
        if len(assessments) >= 2:
            st.divider()
            st.markdown("#### Compare Two Assessments")
            options = {
                f"#{a['id']} · {a['top_disease']} ({a['created_at'][:10]})": a["id"]
                for a in assessments
            }
            keys = list(options.keys())
            col_a, col_b = st.columns(2)
            sel_a = col_a.selectbox("Earlier Assessment", keys, index=min(1, len(keys) - 1))
            sel_b = col_b.selectbox("Later Assessment", keys, index=0)

            if options[sel_a] != options[sel_b]:
                diff = compare_assessments(options[sel_a], options[sel_b], user_id=user_id)
                if diff:
                    d1, d2, d3 = st.columns(3)
                    d1.metric("Confidence Shift", f"{diff['confidence_delta']:+.1f}%")
                    d2.metric("New Symptoms", len(diff["added_symptoms"]))
                    d3.metric("Resolved Symptoms", len(diff["resolved_symptoms"]))
                    st.write("**Added:**", ", ".join(diff["added_symptoms"]) or "None")
                    st.write("**Resolved:**", ", ".join(diff["resolved_symptoms"]) or "None")
                    st.write("**Persisting:**", ", ".join(diff["persisting_symptoms"]) or "None")

        # Export any saved assessment as PDF
        st.divider()
        latest = assessments[0]
        latest_pred_shape = {
            "used": latest["symptoms"],
            "denied": latest["denied"],
            "context": latest["context"],
            "results": latest["results"],
            "disease": latest["top_disease"],
            "confidence": latest["confidence_pct"],
            "uncertainty": latest["uncertainty"],
            "explanation": latest["xai"],
        }
        render_pdf_download_button(
            latest_pred_shape,
            recommendations=latest["recommendations"],
            safety={"is_emergency": latest["is_emergency"], "alerts": []},
            user_label=user_label,
            key="history_latest_pdf",
        )

    if chats:
        st.divider()
        st.markdown("#### Recent Chatbot Sessions")
        for c in chats[:5]:
            with st.expander(f"Session {c['session_id']} · {c['updated_at'][:16]} · Top: {c['top_disease'] or 'N/A'}"):
                st.write("**Extracted Symptoms:**", ", ".join(c["confirmed"]) or "None")
                for m in c["messages"]:
                    st.markdown(f"**{m['role'].capitalize()}:** {m['content']}")
