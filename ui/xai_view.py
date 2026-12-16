"""Explainable AI (XAI) & Multi-Model Disagreement View."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from ui.theme_bridge import render_hero


def render_xai_view():
    render_hero(
        "Explainable AI & Model Disagreement",
        "Inspect why each condition ranked at the top via exact MultinomialNB log-odds contributions, "
        "contrastive Top-1 vs Top-2 reasoning, auxiliary feature importances, and cross-model agreement.",
        badge="Explainable AI (XAI)",
    )

    pred = st.session_state.get("active_prediction")
    if not pred:
        st.info(
            "No active prediction yet. Run a conversation in **AI Health Chatbot** or submit "
            "**Symptom Assessment** first to inspect live feature attributions."
        )
        return

    exp = pred.get("explanation", {})
    unc = pred.get("uncertainty", {})
    dis = unc.get("disagreement", {})

    explanations = exp.get("disease_explanations", [])
    if not explanations:
        st.warning("Explanation data unavailable for this input.")
        return

    top_exp = explanations[0]
    st.markdown(f"#### Why `{top_exp['disease']}` ranked #1 ({top_exp['score_pct']:.1f}% relative score)")
    st.write(top_exp.get("summary", ""))

    # 1) Feature Contribution Bar Chart
    c1, c2 = st.columns([1.25, 1])
    with c1:
        df_c = pd.DataFrame(top_exp["contributions"])
        if not df_c.empty:
            fig = px.bar(
                df_c.sort_values("contribution"),
                x="contribution",
                y="symptom",
                orientation="h",
                color="direction",
                color_discrete_map={"supports": "#10b981", "weakens": "#ef4444"},
                title=f"Symptom Log-Odds Contributions ({exp.get('method', 'NB')})",
                labels={"contribution": "Log-Likelihood Shift vs Mean Disease", "symptom": "Symptom"},
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=340,
                margin=dict(l=10, r=10, t=42, b=10),
            )
            st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown("**Missing Hallmark Symptoms (KB)**")
        if top_exp.get("missing_hallmarks"):
            st.caption("High-rank symptoms associated with this condition in the KB that were NOT reported:")
            for s in top_exp["missing_hallmarks"]:
                st.markdown(f"- `{s}`")
        else:
            st.success("You reported all top hallmark symptoms for this KB profile.")

        contrast = exp.get("contrastive")
        if contrast:
            st.markdown(f"**Contrastive: `{contrast['top_disease']}` vs `{contrast['runner_up']}`**")
            df_diff = pd.DataFrame(contrast["symptom_diffs"]).head(6)
            st.dataframe(df_diff, use_container_width=True, hide_index=True)

    # 2) Multi-Model Disagreement Visualization
    st.divider()
    st.markdown("#### Multi-Model Agreement & Disagreement")
    per_model = dis.get("per_model", [])
    if per_model:
        d_col1, d_col2 = st.columns([1, 1.2])
        with d_col1:
            st.metric("Agreement Ratio", f"{dis.get('agreement_ratio', 1.0):.0%}")
            st.metric("Disagreement Level", dis.get("disagreement_level", "N/A"))
            st.caption(
                "When different model families (Naive Bayes, Logistic Regression, Random Forest) "
                "disagree on the same symptoms, the prediction should be treated with extra caution."
            )
        with d_col2:
            df_m = pd.DataFrame(
                [
                    {
                        "Model": r["model"],
                        "Top-1 Prediction": r["top1_disease"],
                        "Score (%)": r["top1_score_pct"],
                        "Agrees with Primary": "Yes" if r["agrees_with_primary"] else "No",
                    }
                    for r in per_model
                ]
            )
            st.dataframe(df_m, use_container_width=True, hide_index=True)
    else:
        st.caption("Auxiliary comparison models not loaded. Run `python train_model.py` to enable multi-model comparison.")

    # 3) Auxiliary Attributions (LR / RF / SHAP)
    aux_atts = exp.get("auxiliary_attributions", [])
    if aux_atts:
        with st.expander("Auxiliary Model Feature Attributions (Logistic Regression & Random Forest / SHAP)"):
            for blk in aux_atts:
                st.markdown(f"**{blk['model']}** — *{blk['method']}*")
                st.dataframe(pd.DataFrame(blk["attributions"]), use_container_width=True, hide_index=True)
