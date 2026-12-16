"""Elara AI — Settings, Account, Theme & Internal System Diagnostics View."""
from __future__ import annotations

import streamlit as st

from config import get_llm_config
from services.llm_provider import is_llm_configured
from services.storage import authenticate_user, register_user
from ui.monitoring_view import render_diagnostics_panel
from ui.theme_bridge import render_hero


def render_settings_view(user_id: str = "guest"):
    render_hero(
        "Elara AI · Settings & Diagnostics",
        "Manage appearance, account profiles, AI engine status, and internal benchmark diagnostics.",
        badge="Settings",
    )

    tab_prefs, tab_diag = st.tabs(["Preferences & Account", "System Diagnostics & Benchmarks"])

    with tab_prefs:
        c1, c2 = st.columns(2, gap="large")

        with c1:
            with st.container(border=True):
                st.markdown("#### Appearance (OKLCH Theme)")
                current_theme = st.session_state.get("theme_choice", "dark")
                opts = ["Dark", "Light", "Auto (System)"]
                idx = 0 if current_theme == "dark" else (1 if current_theme == "light" else 2)
                picked = st.radio("Theme Mode", opts, index=idx, horizontal=True)
                new_mode = "dark" if picked == "Dark" else ("light" if picked == "Light" else "system")
                if new_mode != current_theme:
                    st.session_state["theme_choice"] = new_mode
                    st.rerun()

                st.divider()
                st.markdown("#### AI Engine Configuration (.env)")
                cfg = get_llm_config()
                st.write(f"- Configured Provider: `{cfg['provider'] or 'none'}`")
                st.write(f"- Model: `{cfg['model'] or 'default'}`")
                st.write(
                    f"- API Key Status: **{'Loaded (hidden)' if is_llm_configured() else 'Not set — using offline bilingual engine'}**"
                )
                st.caption("Configure `LLM_PROVIDER`, `LLM_MODEL`, and `LLM_API_KEY` in `.env` (see `.env.example`).")

        with c2:
            with st.container(border=True):
                st.markdown("#### User Profile (Persistent History)")
                cur_user = st.session_state.get("auth_user")
                if cur_user:
                    st.success(f"Signed in as **{cur_user['display_name']}** (`{cur_user['username']}`)")
                    if st.button("Sign Out to Guest Mode", use_container_width=True):
                        st.session_state["auth_user"] = None
                        st.toast("Signed out to Guest mode.")
                        st.rerun()
                else:
                    st.info("Currently using **Guest Session**. Sign in or create an account to keep your history separate.")
                    tab_in, tab_up = st.tabs(["Sign In", "Create Account"])
                    with tab_in:
                        u = st.text_input("Username", key="login_user")
                        p = st.text_input("Password", type="password", key="login_pw")
                        if st.button("Sign In", type="primary", key="login_btn", use_container_width=True):
                            auth = authenticate_user(u, p)
                            if auth:
                                st.session_state["auth_user"] = auth
                                st.toast(f"Welcome back, {auth['display_name']}!")
                                st.rerun()
                            else:
                                st.error("Invalid username or password.")
                    with tab_up:
                        nu = st.text_input("New Username", key="reg_user")
                        nd = st.text_input("Display Name", key="reg_disp")
                        npw = st.text_input("Password (min 6 chars)", type="password", key="reg_pw")
                        if st.button("Create Account", key="reg_btn", use_container_width=True):
                            try:
                                created = register_user(nu, npw, nd)
                                st.session_state["auth_user"] = created
                                st.toast("Account created!")
                                st.rerun()
                            except ValueError as err:
                                st.error(str(err))

    with tab_diag:
        render_diagnostics_panel(user_id=user_id, key_prefix="settings_diag")
