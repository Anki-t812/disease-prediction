"""OKLCH Theme injection and shared UI helper components."""
from __future__ import annotations

import html
import json

import streamlit as st

from config import BASE_DIR
from services.pdf_report import build_assessment_pdf

THEME_CSS_PATH = BASE_DIR / "assets" / "theme.css"
THEME_JS_PATH = BASE_DIR / "assets" / "theme.js"


@st.cache_data(show_spinner=False)
def _load_theme_assets() -> tuple[str, str]:
    css = THEME_CSS_PATH.read_text(encoding="utf-8") if THEME_CSS_PATH.exists() else ""
    js_code = THEME_JS_PATH.read_text(encoding="utf-8") if THEME_JS_PATH.exists() else ""
    return css, js_code


def apply_oklch_theme(theme_choice: str = "dark"):
    """Inject OKLCH CSS and ThemeManager JS synced with Streamlit session choice."""
    css, js_code = _load_theme_assets()
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

    sync_mode = theme_choice.lower()
    st.iframe(
        f"""
        <script>
        {js_code}
        (function() {{
            try {{
                const mgr = (window.parent && window.parent.ThemeManagerInstance) || window.ThemeManagerInstance;
                if (!mgr) return;
                const mode = {json.dumps(sync_mode)};
                if (mode === "light" || mode === "dark") {{
                    mgr.setTheme(mode);
                }} else {{
                    mgr.setTheme("system");
                }}
            }} catch (e) {{}}
        }})();
        </script>
        """,
        height=1,
    )


def render_empty_state(title: str, description: str, icon: str = "✨"):
    st.markdown(
        f"""
        <div class="elara-empty">
            <div style="font-size:1.5rem;margin-bottom:0.35rem;">{html.escape(icon)}</div>
            <div class="elara-empty-title">{html.escape(title)}</div>
            <div class="elara-empty-desc">{html.escape(description)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def plotly_layout_defaults(height: int = 340, title: str | None = None) -> dict:
    """Consistent, theme-adaptive Plotly layout for light and dark modes."""
    layout = {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "height": height,
        "margin": dict(l=10, r=10, t=40 if title else 20, b=10),
        "font": dict(family="Inter, system-ui, sans-serif"),
    }
    if title:
        layout["title"] = title
    return layout


def render_hero(title: str, subtitle: str, badge: str = "Elara AI"):
    st.markdown(
        f"""
        <div class="hc-hero">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;flex-wrap:wrap;">
                <div>
                    <h2 style="margin:0 0 0.35rem 0;">{html.escape(title)}</h2>
                    <div class="hc-muted">{html.escape(subtitle)}</div>
                </div>
                <span class="hc-pill hc-pill-accent">{html.escape(badge)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_emergency_banner(safety: dict):
    """Display an urgent care banner for emergency flags or prompt-evaluation cautions."""
    if not safety:
        return
    if safety.get("is_emergency"):
        blocks = []
        for alert in safety.get("alerts", []):
            blocks.append(
                f"<div style='margin-top:6px;'><strong>{html.escape(alert['title'])}</strong> "
                f"<span class='hc-pill hc-pill-danger'>Trigger: {html.escape(alert['matched_trigger'])}</span><br>"
                f"<span>{html.escape(alert['guidance'])}</span><br>"
                f"<span class='hc-muted'>Source: {html.escape(alert['source'])}</span></div>"
            )
        st.markdown(
            f"""
            <div class="hc-emergency-banner">
                <div style="font-size:1.05rem;font-weight:700;">
                    🚨 Urgent Medical Warning — Seek Immediate Professional Care
                </div>
                {''.join(blocks)}
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif safety.get("has_caution"):
        for c_alert in safety.get("caution_alerts", []):
            st.warning(f"**{c_alert['title']}** — {c_alert['guidance']} *(Source: {c_alert['source']})*")


def render_recommendations_panel(recs: dict):
    """Render evidence-grounded precautions, hydration/rest, warning signs, and sources."""
    if not recs:
        return

    if recs.get("context_notes"):
        for note in recs["context_notes"]:
            st.info(note)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**General Precautions**")
        for item in recs.get("precautions", []):
            st.markdown(f"- {item}")

        if recs.get("hydration_rest"):
            st.markdown("**Hydration & Rest**")
            for item in recs["hydration_rest"]:
                st.markdown(f"- {item}")

        if recs.get("helpful_habits"):
            st.markdown("**Helpful Habits & Foods**")
            for item in recs["helpful_habits"]:
                st.markdown(f"- {item}")

    with c2:
        if recs.get("avoid"):
            st.markdown("**Activities / Habits to Avoid**")
            for item in recs["avoid"]:
                st.markdown(f"- {item}")

        if recs.get("warning_signs"):
            st.markdown("**Warning Signs to Monitor**")
            for item in recs["warning_signs"]:
                st.markdown(f"- {item}")

        if recs.get("consult_doctor"):
            st.markdown("**When to Consult a Doctor**")
            for item in recs["consult_doctor"]:
                st.markdown(f"- {item}")

    if recs.get("references"):
        st.markdown("**Source Attribution**")
        for ref in recs["references"]:
            st.markdown(f"- [{ref['title']}]({ref['url']})")

    if recs.get("kb_provenance_note"):
        st.caption(recs["kb_provenance_note"])


@st.cache_data(show_spinner=False)
def _cached_pdf_bytes(
    pred_json: str,
    recs_json: str,
    safety_json: str,
    user_label: str,
    language: str,
) -> bytes:
    return build_assessment_pdf(
        json.loads(pred_json),
        recommendations=json.loads(recs_json) if recs_json else None,
        safety=json.loads(safety_json) if safety_json else None,
        user_label=user_label,
        language=language,
    )


def render_pdf_download_button(
    prediction: dict,
    recommendations: dict | None = None,
    safety: dict | None = None,
    user_label: str = "Guest Session",
    language: str = "en",
    key: str = "download_pdf",
):
    """Render a working PDF report download button."""
    if not prediction:
        return
    pdf_bytes = _cached_pdf_bytes(
        json.dumps(prediction, sort_keys=True, default=str),
        json.dumps(recommendations, sort_keys=True, default=str) if recommendations else "",
        json.dumps(safety, sort_keys=True, default=str) if safety else "",
        user_label,
        language,
    )
    st.download_button(
        label="📄 Download Elara AI PDF Report",
        data=pdf_bytes,
        file_name="elara_ai_health_report.pdf",
        mime="application/pdf",
        key=key,
        use_container_width=True,
    )
