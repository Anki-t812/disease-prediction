"""Settings, User Authentication, OKLCH Theme & LLM Configuration View."""
from __future__ import annotations

import streamlit as st

from config import get_llm_config
from services.llm_provider import is_llm_configured
from services.storage import authenticate_user, register_user
from ui.theme_bridge import render_hero


def render_settings_view():
    render_hero(
        "Platform Settings, Theme & Account",
        "Manage light/dark OKLCH theme preferences, optional local account persistence, "
        "and verify environment-variable LLM configuration.",
        badge="Settings",
    )

    c1, c2 = st.columns(2, gap="large")

    with c1:
        with st.container(border=True):
            st.markdown("#### Appearance (OKLCH ThemeManager)")
            current_theme = st.session_state.get("theme_choice", "dark")
            opts = ["Dark", "Light", "Auto (System)"]
            idx = 0 if current_theme == "dark" else (1 if current_theme == "light" else 2)
            picked = st.radio("Theme Mode", opts, index=idx, horizontal=True)
            new_mode = "dark" if picked == "Dark" else ("light" if picked == "Light" else "system")
            if new_mode != current_theme:
                st.session_state["theme_choice"] = new_mode
                st.rerun()

            st.divider()
            st.markdown("#### LLM Provider Status (.env)")
            cfg = get_llm_config()
            st.write(f"- Configured Provider: `{cfg['provider'] or 'none'}`")
            st.write(f"- Model: `{cfg['model'] or 'default'}`")
            st.write(f"- API Key Loaded: **{'Yes (hidden)' if is_llm_configured() else 'No — using deterministic bilingual fallback'}**")
            st.caption("Configure `LLM_PROVIDER`, `LLM_MODEL`, and `LLM_API_KEY` in `.env` (see `.env.example`). Secrets are never sent to the frontend.")

    with c2:
        with st.container(border=True):
            st.markdown("#### User Profile (Optional Persistent History)")
            cur_user = st.session_state.get("auth_user")
            if cur_user:
                st.success(f"Signed in as **{cur_user['display_name']}** (`{cur_user['username']}`)")
                if st.button("Sign Out to Guest Mode", use_container_width=True):
                    st.session_state["auth_user"] = None
                    st.rerun()
            else:
                st.info("Currently using **Guest Session**. Sign in or create an account to separate your saved history.")
                tab_in, tab_up = st.tabs(["Sign In", "Create Account"])
                with tab_in:
                    u = st.text_input("Username", key="login_user")
                    p = st.text_input("Password", type="password", key="login_pw")
                    if st.button("Sign In", type="primary", key="login_btn", use_container_width=True):
                        auth = authenticate_user(u, p)
                        if auth:
                            st.session_state["auth_user"] = auth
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
                            st.success("Account created and signed in!")
                            st.rerun()
                        except ValueError as err:
                            st.error(str(err))
