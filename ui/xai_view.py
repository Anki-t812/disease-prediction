"""Explainable AI (XAI) & Multi-Model Disagreement components."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from ui.theme_bridge import plotly_layout_defaults, render_empty_state, render_hero


def render_xai_panel(pred: dict, key_prefix: str = "xai"):
    """Embeddable, user-friendly Explainable AI panel for any prediction result."""
    if not pred:
        render_empty_state(
            "No prediction to explain yet",
            "Complete an assessment or chat interview to see why Elara AI suggested its top matches.",
            icon="🔍",
        )
        return

    exp = pred.get("explanation", {})
    unc = pred.get("uncertainty", {})
    dis = unc.get("disagreement", {})

    explanations = exp.get("disease_explanations", [])
    if not explanations:
        st.info("Detailed feature explanations are unavailable for this input.")
        return

    top_exp = explanations[0]
    st.markdown(f"**Why `{top_exp['disease']}` ranked #1 ({top_exp['score_pct']:.1f}% relative match)**")
    st.write(top_exp.get("summary", ""))

    # Plain-language confidence & uncertainty summary
    rel = unc.get("reliability", "N/A")
    ent = unc.get("normalized_entropy", 0.0)
    margin = unc.get("top1_top2_margin_pct", 0.0)
    agree_lvl = dis.get("disagreement_level", "N/A")

    u1, u2, u3 = st.columns(3)
    u1.metric("Pattern Reliability", rel, help="Qualitative indicator based on symptom count, spread, and model agreement.")
    u2.metric("Lead Over #2 Match", f"{margin:.1f}%", help="How far ahead the #1 match is compared to #2.")
    u3.metric("Model Agreement", agree_lvl, help=f"Normalized entropy: {ent:.2f} (lower = more focused match).")

    c1, c2 = st.columns([1.2, 1])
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
                labels={"contribution": "Influence on Top Match", "symptom": "Symptom"},
            )
            fig.update_layout(**plotly_layout_defaults(height=300, title="How Each Symptom Influenced This Result"))
            st.plotly_chart(fig, use_container_width=True, key=f"{key_prefix}_contrib_chart")

    with c2:
        st.markdown("**Unreported Hallmark Symptoms**")
        if top_exp.get("missing_hallmarks"):
            st.caption("Commonly associated symptoms in the knowledge base that you haven't reported:")
            for s in top_exp["missing_hallmarks"]:
                st.markdown(f"- `{s}`")
        else:
            st.success("You reported the key hallmark symptoms for this KB pattern.")

        contrast = exp.get("contrastive")
        if contrast:
            st.markdown(f"**Comparing #1 `{contrast['top_disease']}` vs #2 `{contrast['runner_up']}`**")
            df_diff = pd.DataFrame(contrast["symptom_diffs"]).head(5)
            if not df_diff.empty:
                df_diff = df_diff.rename(columns={"symptom": "Symptom", "log_odds_diff": "Favors #1 (+) / #2 (-)"})
                st.dataframe(df_diff, use_container_width=True, hide_index=True)

    per_model = dis.get("per_model", [])
    if per_model:
        with st.expander(f"Technical Details: Multi-Model Consensus ({dis.get('agreement_ratio', 1.0):.0%} agreement)"):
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
            aux_atts = exp.get("auxiliary_attributions", [])
            if aux_atts:
                for blk in aux_atts:
                    st.markdown(f"**{blk['model']}** — *{blk['method']}*")
                    st.dataframe(pd.DataFrame(blk["attributions"]), use_container_width=True, hide_index=True)


def render_xai_view():
    """Standalone wrapper preserved for backward compatibility."""
    render_hero(
        "Elara AI · Explainable Insights",
        "Understand why each condition ranked at the top via symptom attributions, "
        "contrastive Top-1 vs Top-2 reasoning, and multi-model consensus.",
        badge="Explainable AI",
    )
    render_xai_panel(st.session_state.get("active_prediction"), key_prefix="xai_page")
