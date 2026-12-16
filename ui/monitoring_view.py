"""Model Evaluation, Research Benchmarks & System Monitoring View."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from config import ACCURACY_PLOT_PATH, COMPARISON_PATH, CONFUSION_PAIRS_PATH
from services.llm_provider import is_llm_configured
from services.storage import get_analytics_summary
from ui.theme_bridge import render_hero


def render_monitoring_view(user_id: str):
    render_hero(
        "Model Evaluation, Research Benchmarks & Monitoring",
        "Real benchmark metrics computed on an independent synthetic test simulator "
        "(Top-1/3/5 Accuracy, Macro Precision, Recall, F1, Confusion Pairs) plus live platform telemetry.",
        badge="Research & Monitoring",
    )

    summary = get_analytics_summary(user_id=None)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Platform Assessments", summary["total_assessments"])
    k2.metric("Total Chat Sessions", summary["total_chat_sessions"])
    k3.metric("Emergency Red-Flags Caught", summary["emergency_flags"])
    k4.metric("LLM Adapter", "API Active" if is_llm_configured() else "Deterministic Fallback")

    if COMPARISON_PATH.exists():
        df_cmp = pd.read_csv(COMPARISON_PATH)
        st.markdown("#### Multi-Model Evaluation Comparison")
        tests = list(df_cmp["test"].unique())
        chosen_test = st.selectbox("Select benchmark scenario", options=tests, index=0)
        sub = df_cmp[df_cmp["test"] == chosen_test]

        metric_cols = [c for c in ("top1", "top3", "top5", "precision_macro", "recall_macro", "f1_macro") if c in sub.columns]
        melted = sub.melt(id_vars="model", value_vars=metric_cols, var_name="Metric", value_name="Score")
        fig = px.bar(
            melted,
            x="model",
            y="Score",
            color="Metric",
            barmode="group",
            title=f"Benchmark: {chosen_test}",
            range_y=[0, 1.05],
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=360,
            margin=dict(l=10, r=10, t=42, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(sub.round(3), use_container_width=True, hide_index=True)
    else:
        st.info("Run `python compare_models.py` to generate full multi-model benchmark CSVs.")

    c1, c2 = st.columns(2)
    with c1:
        if CONFUSION_PAIRS_PATH.exists():
            st.markdown("#### Most Frequently Confused Disease Pairs")
            st.dataframe(pd.read_csv(CONFUSION_PAIRS_PATH).head(12), use_container_width=True, hide_index=True)
    with c2:
        if ACCURACY_PLOT_PATH.exists():
            st.markdown("#### Accuracy vs. Number of Symptoms")
            st.image(str(ACCURACY_PLOT_PATH), use_container_width=True)

    # Real session distribution charts (never fabricated)
    if summary["top_symptoms"] or summary["top_diseases"]:
        st.divider()
        st.markdown("#### Live Usage Distribution (From SQLite History)")
        u1, u2 = st.columns(2)
        with u1:
            if summary["top_symptoms"]:
                df_sym = pd.DataFrame(summary["top_symptoms"], columns=["Symptom", "Count"])
                fig_s = px.bar(df_sym, x="Count", y="Symptom", orientation="h", title="Frequently Reported Symptoms")
                fig_s.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=300)
                st.plotly_chart(fig_s, use_container_width=True)
        with u2:
            if summary["top_diseases"]:
                df_dis = pd.DataFrame(summary["top_diseases"], columns=["Disease", "Count"])
                fig_d = px.bar(df_dis, x="Count", y="Disease", orientation="h", title="Top Predicted KB Patterns")
                fig_d.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=300)
                st.plotly_chart(fig_d, use_container_width=True)

    with st.expander("Methodology & Synthetic Data Limitations (Academic Documentation)"):
        st.markdown(
            """
            - **Source Knowledge Base:** `data/disease_symptom_kb.csv` lists 134 diseases and 376 symptoms (`kept == True`, 1,788 edges) without individual patient clinical records.
            - **Dual-Simulator Separation (No Code Leakage):** Training (`simulate_train_patients`, seed `42`, 40,200 rows) uses linear rank-decay (`0.9 -> 0.3`) with random forgetting (`0.3..1.0`); testing (`simulate_test_patients`, seeds `42 + offset`, 5,360 rows per scenario) uses independent $1/\\sqrt{\\text{rank}}$ weighting plus optional distractor symptoms.
            - **Synthetic Feature-Vector Collision Analysis:** On `typical (2-6 symptoms)`, `1,047 / 5,360` (`19.5%`) synthetic test vectors match a training vector by discrete subset combinatorics (`16.9%` same-label, `2.6%` cross-disease). Collisions **do not inflate** accuracy: `Top-1` on colliding rows is `0.829` vs. `0.928` on strictly unseen test rows (`Top-3` unseen = `0.987`). On `4 symptoms + 1 wrong`, collisions drop to `1.2%` (`Top-1 = 0.953`).
            - **Key Limitation:** Evaluation accuracy measures how faithfully classifiers recover the KB under simulated symptom noise—it does **not** represent real-world hospital diagnostic accuracy.
            - **Adaptive EIG & Safety Checks:** Experimental information-gathering and rule-based educational safety checks only—not clinically complete or validated triage protocols.
            """
        )
