"""Internal System Diagnostics, Static Model Benchmarks & Evaluation View."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from config import ACCURACY_PLOT_PATH, COMPARISON_PATH, CONFUSION_PAIRS_PATH
from services.llm_provider import is_llm_configured
from services.storage import get_analytics_summary
from ui.theme_bridge import plotly_layout_defaults, render_hero


@st.cache_data(show_spinner=False)
def _load_benchmark_csvs():
    cmp_df = pd.read_csv(COMPARISON_PATH) if COMPARISON_PATH.exists() else None
    conf_df = pd.read_csv(CONFUSION_PAIRS_PATH) if CONFUSION_PAIRS_PATH.exists() else None
    return cmp_df, conf_df


def render_diagnostics_panel(user_id: str | None = None, key_prefix: str = "diag"):
    """Embeddable internal diagnostics & static benchmark panel (for Settings)."""
    st.info(
        "**Note on Benchmarks:** Model evaluation metrics below are computed offline on a "
        "synthetic test simulator (`results/model_comparison.csv`). They measure knowledge-base "
        "recovery under simulated noise—not live clinical diagnostic performance."
    )

    summary = get_analytics_summary(user_id=None)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Stored Assessments", summary["total_assessments"])
    k2.metric("Stored Chat Sessions", summary["total_chat_sessions"])
    k3.metric("Red-Flag Alerts Logged", summary["emergency_flags"])
    k4.metric("LLM Adapter", "API Active" if is_llm_configured() else "Offline Bilingual Fallback")

    df_cmp, df_conf = _load_benchmark_csvs()
    if df_cmp is not None:
        st.markdown("#### Offline Multi-Model Evaluation Benchmarks (Static CSV)")
        tests = list(df_cmp["test"].unique())
        chosen_test = st.selectbox(
            "Select benchmark scenario",
            options=tests,
            index=0,
            key=f"{key_prefix}_bench_select",
        )
        sub = df_cmp[df_cmp["test"] == chosen_test]

        metric_cols = [c for c in ("top1", "top3", "top5", "precision_macro", "recall_macro", "f1_macro") if c in sub.columns]
        melted = sub.melt(id_vars="model", value_vars=metric_cols, var_name="Metric", value_name="Score")
        fig = px.bar(
            melted,
            x="model",
            y="Score",
            color="Metric",
            barmode="group",
            range_y=[0, 1.05],
        )
        fig.update_layout(**plotly_layout_defaults(height=340, title=f"Static Benchmark: {chosen_test}"))
        st.plotly_chart(fig, use_container_width=True, key=f"{key_prefix}_bench_chart")
        st.dataframe(sub.round(3), use_container_width=True, hide_index=True)
    else:
        st.info("Run `python compare_models.py` to generate static multi-model benchmark CSVs.")

    c1, c2 = st.columns(2)
    with c1:
        if df_conf is not None:
            st.markdown("#### Frequently Confused Disease Pairs (Static)")
            st.dataframe(df_conf.head(12), use_container_width=True, hide_index=True)
    with c2:
        if ACCURACY_PLOT_PATH.exists():
            st.markdown("#### Accuracy vs. Symptom Count (Static)")
            st.image(str(ACCURACY_PLOT_PATH), use_container_width=True)

    with st.expander("Methodology & Synthetic Data Limitations"):
        st.markdown(
            """
            - **Source Knowledge Base:** `data/disease_symptom_kb.csv` lists 134 diseases and 376 symptoms (`kept == True`, 1,788 edges) without individual patient clinical records.
            - **Dual-Simulator Separation:** Training (`simulate_train_patients`, seed `42`, 40,200 rows) uses linear rank-decay (`0.9 -> 0.3`) with random forgetting (`0.3..1.0`); testing (`simulate_test_patients`, seeds `42 + offset`, 5,360 rows per scenario) uses independent $1/\\sqrt{\\text{rank}}$ weighting plus optional distractor symptoms.
            - **Key Limitation:** Evaluation accuracy measures how faithfully classifiers recover the KB under simulated symptom noise—it does **not** represent real-world hospital diagnostic accuracy.
            - **Adaptive EIG & Safety Checks:** Experimental information-gathering and rule-based educational safety checks only—not clinically complete or validated triage protocols.
            """
        )


def render_monitoring_view(user_id: str):
    """Standalone wrapper preserved for backward compatibility."""
    render_hero(
        "Elara AI · System Diagnostics & Benchmarks",
        "Static offline model benchmarks and local database health.",
        badge="Diagnostics",
    )
    render_diagnostics_panel(user_id=user_id, key_prefix="mon_page")
