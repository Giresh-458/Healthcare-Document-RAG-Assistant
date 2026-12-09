"""Sign-in / account-creation form shared by both Streamlit front-ends."""
from typing import Callable, Optional

import streamlit as st

# A callback gets (username, password) and returns an error message, or None on success.
Action = Callable[[str, str], Optional[str]]


def render_sign_in(sign_in: Action, register: Optional[Action] = None, notice: Optional[str] = None) -> None:
    """Show the sign-in form (plus a create-account tab when ``register`` is given).

    On success the page reruns, so the caller's gate sees the signed-in state.
    """
    left, middle, right = st.columns([1, 2, 1])
    with middle:
        st.markdown("## Healthcare Document Intelligence Platform")
        st.caption("Sign in to continue. Use synthetic documents only; this is not a HIPAA-compliant service.")
        if notice:
            st.warning(notice)
        tabs = st.tabs(["Sign in", "Create account"]) if register else [st.container()]
        with tabs[0]:
            with st.form("sign_in_form"):
                username = st.text_input("Username", max_chars=64)
                password = st.text_input("Password", type="password", max_chars=256)
                submitted = st.form_submit_button("Sign in", use_container_width=True)
            if submitted:
                error = sign_in(username, password)
                if error:
                    st.error(error)
                else:
                    st.rerun()
        if register:
            with tabs[1]:
                with st.form("register_form"):
                    new_username = st.text_input("Choose a username", max_chars=64)
                    new_password = st.text_input("Choose a password", type="password", max_chars=256)
                    created = st.form_submit_button("Create account", use_container_width=True)
                if created:
                    error = register(new_username, new_password)
                    if error:
                        st.error(error)
                    else:
                        st.success("Account created. Switch to the Sign in tab.")
