"""Sign-in / account-creation form shared by both Streamlit front-ends."""
from typing import Callable, Optional

import streamlit as st

# A callback gets (username, password) and returns an error message, or None on success.
Action = Callable[[str, str], Optional[str]]


def render_sign_in(
    sign_in: Action,
    register: Optional[Action] = None,
    notice: Optional[str] = None,
    sso_label: Optional[str] = None,
    sso_login: Optional[Callable[[], None]] = None,
    local_login: bool = True,
) -> None:
    """Show the sign-in options.

    * ``sso_login`` (with ``sso_label``) adds a single sign-on button.
    * ``local_login=False`` hides the password form (SSO only).
    * ``register`` adds a create-account tab to the password form.

    A successful password sign-in reruns the page, so the caller's gate sees the
    signed-in state. SSO redirects the browser to the identity provider and back.
    """
    left, middle, right = st.columns([1, 2, 1])
    with middle:
        st.markdown("## Healthcare Document Intelligence Platform")
        st.caption("Sign in to continue. Use synthetic documents only; this is not a HIPAA-compliant service.")
        if notice:
            st.warning(notice)

        if sso_login is not None:
            if st.button(f"Sign in with {sso_label or 'SSO'}", type="primary", use_container_width=True):
                sso_login()
            if local_login:
                st.markdown("<div style='text-align:center; opacity:0.7; margin:0.5rem 0'>or use a local account</div>", unsafe_allow_html=True)

        if not local_login:
            return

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
