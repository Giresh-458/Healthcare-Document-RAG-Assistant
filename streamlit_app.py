import streamlit as st
import requests
import os
import base64
import uuid
import html
import time
from dotenv import load_dotenv

from app.faq_content import show_faq_dialog
from app.bug_report import show_bug_report_dialog
from app.system1 import SYSTEM1_PROVIDERS
from app import auth as auth_store, oidc
from app.proxy import forwarded_client_ip
from app.ui_auth import render_consent, render_sign_in

load_dotenv()

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
APP_API_TOKEN = os.getenv("APP_API_TOKEN", "").strip()


# True only behind a reverse proxy that sets X-Forwarded-For itself (the Docker
# Compose setup). Otherwise any visitor could send their own value and use it
# to dodge the API's per-client login limit.
TRUST_FORWARDED_FOR = os.getenv("TRUST_FORWARDED_FOR", "false").strip().lower() in {"1", "true", "yes", "on"}


def _client_headers():
    """Pass the visitor's address on to the API, so its rate limits see real clients."""
    if not TRUST_FORWARDED_FOR:
        return {}
    try:
        ip = forwarded_client_ip(st.context.headers.get("X-Forwarded-For"))
    except Exception:
        return {}
    return {"X-Forwarded-For": ip} if ip else {}


def _gate_headers():
    headers = {"X-App-Token": APP_API_TOKEN} if APP_API_TOKEN else {}
    headers.update(_client_headers())
    return headers


def _api_headers():
    headers = {"X-App-Token": APP_API_TOKEN} if APP_API_TOKEN else {}
    headers.update(_client_headers())
    token = st.session_state.get("auth_token")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _on_response(response, *args, **kwargs):
    """Drop an expired or revoked login so the next interaction asks for a new one.

    Only the API's own sign-in failures carry WWW-Authenticate, so a 401 caused
    by a rejected LLM key does not sign the user out.
    """
    if response.status_code == 401 and "Bearer" in response.headers.get("WWW-Authenticate", ""):
        st.session_state.pop("auth_token", None)
        st.session_state["auth_notice"] = "Your session expired. Please sign in again."


_http = requests.Session()
_http.hooks["response"].append(_on_response)

# ──────────────────────── SESSION ISOLATION ────────────────────────
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

# ──────────────────────── PAGE CONFIG ────────────────────────
st.set_page_config(
    page_title="Healthcare Document RAG Platform",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ──────────────────────── AUTHENTICATION GATE ────────────────────────
@st.cache_data(ttl=30, show_spinner=False)
def _fetch_auth_config():
    """The API's sign-in settings; None when the backend cannot be reached."""
    try:
        res = requests.get(f"{API_URL}/auth/config", timeout=3)
        return res.json() if res.status_code == 200 else None
    except (requests.RequestException, ValueError):
        return None


def _sign_in(username, password):
    try:
        res = requests.post(
            f"{API_URL}/auth/login", json={"username": username, "password": password},
            headers=_gate_headers(), timeout=20,
        )
    except requests.RequestException:
        return "Could not reach the backend. Please try again."
    if res.status_code != 200:
        try:
            return str(res.json().get("detail", "Sign-in failed."))
        except ValueError:
            return "Sign-in failed."
    data = res.json()
    st.session_state.auth_token = data["access_token"]
    st.session_state.auth_username = data["username"]
    st.session_state.auth_expires_at = time.time() + max(60, int(data["expires_in"]) - 30)
    st.session_state.messages = []
    st.session_state.pop("auth_notice", None)
    st.session_state.pop("consent_ok", None)
    return None


def _create_account(username, password):
    try:
        res = requests.post(
            f"{API_URL}/auth/register", json={"username": username, "password": password},
            headers=_gate_headers(), timeout=20,
        )
    except requests.RequestException:
        return "Could not reach the backend. Please try again."
    if res.status_code == 201:
        return None
    try:
        return str(res.json().get("detail", "Could not create the account."))
    except ValueError:
        return "Could not create the account."


def _sso_logged_in():
    """Whether Streamlit holds a verified identity-provider session for this browser."""
    try:
        return bool(st.user.is_logged_in)
    except Exception:
        return False


def _exchange_sso():
    """Trade the verified SSO session for an API token.

    Returns (message, permanent): ``message`` is None on success; ``permanent`` is
    True when retrying cannot help (this account is refused), False for a
    temporary failure (API restarting, rate limit).
    """
    claims = oidc.claims_from_streamlit_user(st.user)
    if oidc.raw_session_expired(claims):
        # Streamlit's own sign-in cookie lasts weeks, so the provider has to be asked again.
        return oidc.SESSION_EXPIRED_MESSAGE, True
    try:
        res = requests.post(
            f"{API_URL}/auth/oidc/exchange",
            json=claims,
            headers={**_gate_headers(), "X-Service-Auth": auth_store.service_secret()},
            timeout=20,
        )
    except requests.RequestException:
        return "Could not reach the backend. Please try again.", False
    if res.status_code == 401:
        return ("Single sign-on is misconfigured: the web app and the API must use the same AUTH_SECRET_KEY. "
                "Ask an administrator."), True
    if res.status_code != 200:
        try:
            detail = str(res.json().get("detail", "Single sign-on failed."))
        except ValueError:
            detail = "Single sign-on failed."
        return detail, res.status_code == 403
    data = res.json()
    st.session_state.auth_token = data["access_token"]
    st.session_state.auth_username = data["username"]
    st.session_state.auth_expires_at = time.time() + max(60, int(data["expires_in"]) - 30)
    st.session_state.auth_via_sso = True
    st.session_state.pop("auth_notice", None)
    st.session_state.pop("consent_ok", None)
    return None, False


_auth_config = _fetch_auth_config() or {}
AUTH_ENABLED = bool(_auth_config.get("auth_enabled"))
_OIDC_ON = AUTH_ENABLED and bool(_auth_config.get("oidc_enabled"))
_STRICT = _auth_config.get("privacy_mode") == "strict"
if AUTH_ENABLED:
    if st.session_state.get("auth_token") and time.time() >= st.session_state.get("auth_expires_at", 0):
        st.session_state.pop("auth_token", None)
        st.session_state["auth_notice"] = "Your session expired. Please sign in again."
    if not st.session_state.get("auth_token") and _OIDC_ON and _sso_logged_in():
        # The identity provider already vouched for this browser. A refusal by the
        # allow-list is remembered, so reruns do not keep calling the API; a
        # temporary failure is retried on the next run (the "Try again" button).
        problem = st.session_state.get("sso_denied")
        if problem is None:
            problem, permanent = _exchange_sso()
            if problem and permanent:
                st.session_state["sso_denied"] = problem
        if problem:
            render_sign_in(
                _sign_in, None, notice=problem,
                local_login=bool(_auth_config.get("local_login_enabled", True)),
            )
            if "sso_denied" not in st.session_state:
                st.button("Try again", use_container_width=True)  # any click reruns the script
            if st.button("Sign in again" if problem == oidc.SESSION_EXPIRED_MESSAGE else "Sign out", use_container_width=True):
                st.session_state.pop("sso_denied", None)
                st.logout()  # ends Streamlit's sign-in cookie; the next sign-in goes back to the provider
            st.stop()
    if not st.session_state.get("auth_token"):
        render_sign_in(
            _sign_in,
            _create_account if _auth_config.get("registration_enabled") else None,
            notice=st.session_state.get("auth_notice"),
            sso_label=_auth_config.get("oidc_provider_name") if _OIDC_ON else None,
            sso_login=st.login if _OIDC_ON else None,
            local_login=bool(_auth_config.get("local_login_enabled", True)),
        )
        st.stop()

def _sign_out_everywhere():
    via_sso = st.session_state.get("auth_via_sso")
    for key in ("auth_token", "auth_username", "auth_expires_at", "auth_via_sso", "sso_denied", "messages", "consent_ok", "export_zip"):
        st.session_state.pop(key, None)
    if via_sso:
        st.logout()  # also ends the identity-provider session, or the next run would sign straight back in
    else:
        st.rerun()


def _accept_notice(version):
    try:
        res = _http.post(f"{API_URL}/me/consent", json={"version": version}, headers=_api_headers(), timeout=15)
    except requests.RequestException:
        return "Could not reach the backend. Please try again."
    if res.status_code != 200:
        try:
            return str(res.json().get("detail", "Could not record your acceptance."))
        except ValueError:
            return "Could not record your acceptance."
    st.session_state["consent_ok"] = True
    return None


if AUTH_ENABLED and not st.session_state.get("consent_ok"):
    try:
        _consent = _http.get(f"{API_URL}/me/consent", headers=_api_headers(), timeout=10).json()
        if _consent.get("required") and not _consent.get("accepted"):
            _notice = _http.get(f"{API_URL}/privacy/notice", timeout=10).json()
            render_consent(_notice["text"], lambda: _accept_notice(_notice["version"]), _sign_out_everywhere)
            st.stop()
        st.session_state["consent_ok"] = True
    except (requests.RequestException, ValueError, KeyError):
        st.error("Could not check the privacy notice. Please try again.")
        st.stop()

# ──────────────────────── CUSTOM CSS ────────────────────────
st.markdown("""
<style>
    /* Global font */
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* Hide Streamlit branding */
    #MainMenu, footer { visibility: hidden; }
    /* Keep Streamlit's header available so the sidebar expand/collapse control remains usable. */
    header[data-testid="stHeader"] { visibility: visible !important; background: transparent !important; }
    button[data-testid="collapsedControl"] { visibility: visible !important; display: flex !important; }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
    }
    section[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stTextInput label,
    section[data-testid="stSidebar"] .stCheckbox label,
    section[data-testid="stSidebar"] .stFileUploader label {
        color: #94a3b8 !important;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* Hero banner */
    .hero-banner {
        background: linear-gradient(135deg, #0ea5e9 0%, #6366f1 50%, #8b5cf6 100%);
        padding: 1.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        color: white;
    }
    .hero-banner h1 { margin: 0; font-size: 1.8rem; font-weight: 700; letter-spacing: -0.02em; }
    .hero-banner p { margin: 0.3rem 0 0 0; opacity: 0.88; font-size: 0.95rem; }

    /* Pipeline badge pills */
    .pipeline-bar {
        display: flex; gap: 6px; flex-wrap: wrap;
        margin-bottom: 1rem;
    }
    .pipeline-badge {
        background: #1e293b;
        color: #38bdf8;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        border: 1px solid #334155;
    }
    .pipeline-badge-highlight {
        background: #1e1b4b;
        color: #818cf8;
        border: 1px solid #4338ca;
    }

    /* Metrics card row */
    .metric-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 12px 16px;
        text-align: center;
    }
    .metric-card .label { font-size: 0.7rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.05em; }
    .metric-card .value { font-size: 1.3rem; font-weight: 700; margin-top: 2px; }
    .metric-card .value.high { color: #10b981; }
    .metric-card .value.medium { color: #f59e0b; }
    .metric-card .value.low { color: #ef4444; }
    .metric-card .value.blue { color: #3b82f6; }

    /* Entity tags */
    .entity-tag {
        display: inline-block;
        background: #ede9fe;
        color: #6d28d9;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        margin: 2px 3px;
    }

    /* Doctor review banner */
    .doctor-banner {
        background: #fffbeb;
        border-left: 4px solid #f59e0b;
        padding: 10px 16px;
        border-radius: 8px;
        font-size: 0.85rem;
        color: #92400e;
        margin-top: 8px;
    }

    /* Source chip */
    .source-chip {
        display: inline-block;
        background: #f1f5f9;
        border: 1px solid #cbd5e1;
        border-radius: 8px;
        padding: 5px 12px;
        font-size: 0.78rem;
        margin: 3px 4px;
        color: #334155;
    }

    /* Sidebar demo button */
    section[data-testid="stSidebar"] .stButton > button {
        background: linear-gradient(135deg, #0ea5e9, #6366f1) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        padding: 0.6rem 1rem !important;
        transition: transform 0.15s, box-shadow 0.15s;
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(99,102,241,0.4) !important;
    }

    /* Chat input styling */
    .stChatInput textarea { border-radius: 12px !important; }

    /* Sidebar doc list */
    .doc-item {
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 8px;
        padding: 6px 12px;
        margin: 4px 0;
        font-size: 0.82rem;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────── HERO BANNER ────────────────────────
st.markdown("""
<div class="hero-banner">
    <h1>Healthcare Document Intelligence Platform</h1>
    <p>Clinical report ingestion, adaptive hybrid retrieval, System 1 decision-making gate, and grounded System 2 LLM answers.</p>
</div>
""", unsafe_allow_html=True)

# Pipeline feature badges
st.markdown("""
<div class="pipeline-bar">
    <span class="pipeline-badge pipeline-badge-highlight">⚡ System 1 Decision Gate</span>
    <span class="pipeline-badge">Hybrid BM25 + Dense Retrieval</span>
    <span class="pipeline-badge">Reciprocal Rank Fusion</span>
    <span class="pipeline-badge">Adaptive Query Routing</span>
    <span class="pipeline-badge">PHI Redaction</span>
    <span class="pipeline-badge">Clinical NER</span>
    <span class="pipeline-badge">Live RAG Metrics</span>
    <span class="pipeline-badge">Structured Pydantic Output</span>
</div>
""", unsafe_allow_html=True)


def _your_data_panel():
    """Download everything held about the signed-in user, or erase it."""
    with st.expander("Your data"):
        st.caption("You can download a copy of your documents and activity, or permanently delete your account and everything you uploaded.")
        if st.button("Prepare my download", use_container_width=True):
            try:
                res = _http.get(f"{API_URL}/me/export", headers=_api_headers(), timeout=120)
                if res.status_code == 200:
                    st.session_state["export_zip"] = res.content
                else:
                    st.error(res.json().get("detail", "Could not prepare the download."))
            except (requests.RequestException, ValueError):
                st.error("Could not prepare the download.")
        if st.session_state.get("export_zip"):
            st.download_button("Download my data (.zip)", st.session_state["export_zip"], "my-data.zip", "application/zip", use_container_width=True)
        st.markdown("**Delete my account and all my data**")
        confirm = st.text_input("Type your username to confirm", key="erase_confirm")
        password = "" if st.session_state.get("auth_via_sso") else st.text_input("Password", type="password", key="erase_password")
        if st.button("Permanently delete everything", use_container_width=True):
            try:
                res = _http.post(f"{API_URL}/me/erase", json={"confirm_username": confirm, "password": password}, headers=_api_headers(), timeout=120)
            except requests.RequestException:
                st.error("Could not reach the backend.")
            else:
                if res.status_code == 200:
                    st.session_state["auth_notice"] = "Your account and all your documents have been deleted."
                    _sign_out_everywhere()
                else:
                    try:
                        st.error(res.json().get("detail", "Could not delete."))
                    except ValueError:
                        st.error("Could not delete.")


# ──────────────────────── SIDEBAR ────────────────────────
with st.sidebar:
    if AUTH_ENABLED:
        st.caption(f"Signed in as **{st.session_state.get('auth_username', '')}**")
        if st.button("Sign out", use_container_width=True):
            _sign_out_everywhere()
        _your_data_panel()
    col_help, col_bug = st.columns(2)
    with col_help:
        if st.button("❓ FAQ / Help", use_container_width=True, help="Open FAQ, API key setup instructions, free tier comparison, and troubleshooting"):
            show_faq_dialog()
    with col_bug:
        # Bug reports are emailed to a third party, and a user could paste patient text into one.
        if not _STRICT and st.button("🐞 Report Bug", use_container_width=True, help="Report a bug, error, or feedback directly to the maintainer"):
            show_bug_report_dialog()

    st.markdown("### System 2: Answer LLM")
    st.caption("Generates grounded medical answers and citations.")
    provider = st.selectbox("LLM Provider", ["local"] if _STRICT else ["groq", "openai", "gemini", "local"], index=0)
    if provider == "local":
        api_key = ""
        st.caption(
            f"Runs on this deployment's own model server ({_auth_config.get('local_llm_model') or 'model not set'}). "
            "Questions and document text are not sent to any outside service."
        )
    else:
        api_key = st.text_input("LLM API Key", type="password", placeholder="Paste Groq/OpenAI/Gemini key...")

    if _STRICT:
        # The gate sends evidence to an external service, which strict mode does not allow.
        system1_enabled, system1_provider, system1_api_key = False, "codiv", ""
        st.markdown("---")
        st.caption("System 1 gate: disabled in strict privacy mode (it would send evidence to an external service).")
    else:
        st.markdown("---")
        st.markdown("### System 1: Evidence Decision Gate")
        st.caption("Fast non-autoregressive decision model evaluating evidence sufficiency before LLM generation.")
    
        system1_enabled = st.checkbox("Enable System 1 Gate", value=True, help="When checked, System 1 validates evidence sufficiency and triggers bounded retrieval or safe abstention.")

        s1_provider_options = {
            "Codiv / OpenJev (openjev-latest) [Recommended]": "codiv",
            "JevModel (typesafe/jev-1.13)": "jevmodel",
            "Laya Studio (automatic routing)": "laya",
        }
        s1_label = st.selectbox("System 1 Provider", list(s1_provider_options.keys()), index=0)
        system1_provider = s1_provider_options[s1_label]

        _s1_meta = SYSTEM1_PROVIDERS[system1_provider]
        _s1_model_label = (
            "automatic routing (no `model` sent)" if system1_provider == "laya" else f"`{_s1_meta['model']}`"
        )
        st.info(
            f"**Provider:** {_s1_meta['name']}\n\n"
            f"**Model:** {_s1_model_label}\n\n"
            f"**Free Allowance:** {_s1_meta['free_tier_terms']}\n\n"
            f"*{_s1_meta['description']}*"
        )

        system1_api_key = st.text_input("System 1 API Key", type="password", placeholder="Paste System 1 key...")

        if st.button("Test System 1 Connection", use_container_width=True):
            if not system1_api_key.strip():
                st.error("Please enter a System 1 API key above to test connection.")
            else:
                with st.spinner("Sending probe request..."):
                    try:
                        probe_payload = {
                            "provider": system1_provider,
                            "api_key": system1_api_key.strip(),
                            "session_id": st.session_state.session_id,
                        }
                        probe_res = _http.post(
                            f"{API_URL}/system1/test",
                            json=probe_payload,
                            headers=_api_headers(),
                            timeout=15,
                        )
                        if probe_res.status_code == 200:
                            pdata = probe_res.json()
                            st.success(
                                f"Connection Verified!\n\n"
                                f"- **Model:** `{pdata['model']}`\n"
                                f"- **Latency:** {pdata['latency_ms']} ms\n"
                                f"- **Test Decision:** {pdata['sample_decision_probability']*100:.1f}% sufficiency\n\n"
                                f"**Allowance:** {pdata.get('free_tier_terms', 'Standard free terms apply.')}"
                            )
                        else:
                            try:
                                err_msg = probe_res.json().get("detail", probe_res.text)
                            except Exception:
                                err_msg = probe_res.text
                            st.error(f"Test Failed (HTTP {probe_res.status_code}):\n{err_msg}")
                    except Exception as ex:
                        st.error(f"Could not reach backend: {ex}")

        st.caption("🔒 **Security & Privacy:** Keys are request-scoped and never stored to disk or emitted in logs. Queries and retrieved passages are transmitted to the chosen provider. External free tiers are not HIPAA-compliant; do not upload real personal health information.")

    st.markdown("---")
    st.markdown("### Document Management")
    st.caption("Documents are filtered by session ID. IDs are not authentication. Use synthetic data; configure APP_API_TOKEN for a shared-token API gate.")

    # ONE-CLICK DEMO LOADER
    if st.button("Load Demo Report (Hemoglobin Lab)", use_container_width=True):
        demo_path = os.path.join("sample_documents", "hemoglobin-report-format.pdf")
        if os.path.exists(demo_path):
            with st.spinner("Indexing demo document..."):
                with open(demo_path, "rb") as f:
                    files = {"file": ("hemoglobin-report-format.pdf", f.read(), "application/pdf")}
                    data = {"session_id": st.session_state.session_id, "patient_label": "Demo Patient"}
                    try:
                        res = _http.post(f"{API_URL}/upload", files=files, data=data, headers=_api_headers(), timeout=60)
                        if res.status_code == 200 and res.json().get("duplicate"):
                            st.info("The demo report is already loaded.")
                        elif res.status_code == 200:
                            st.success("Demo report loaded successfully.")
                        else:
                            st.error(f"Upload error: {res.text}")
                    except Exception:
                        st.error("Backend offline. Ensure FastAPI is running on port 8000.")
        else:
            st.error("Demo file not found in sample_documents/ directory.")

    patient_label_input = st.text_input("Patient label for all selected PDFs (optional)", placeholder="e.g., Patient A; not identity verification")
    st.caption("This label is applied to every PDF in the selected batch. If the files belong to different patients, leave it blank or upload each PDF separately with its own label.")
    st.caption("Upload multiple synthetic clinical PDFs (5MB maximum per file).")
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        help="Select as many PDFs as you need. Each file must be 5MB or smaller.",
        # A new key empties the box after an upload, so the same files are not
        # submitted again by a second click.
        key=f"pdf_uploader_{st.session_state.setdefault('uploader_nonce', 0)}",
    )
    max_file_bytes = 5 * 1024 * 1024
    if uploaded_files:
        oversized = [file.name for file in uploaded_files if file.size > max_file_bytes]
        if oversized:
            st.error("These files exceed the 5MB per-file limit: " + ", ".join(oversized))
        else:
            st.caption(f"{len(uploaded_files)} PDF(s) selected · {sum(file.size for file in uploaded_files) / (1024 * 1024):.1f} MB total")
            if st.button("Upload Selected PDFs", use_container_width=True):
                succeeded = []
                skipped = []
                failed = []
                progress = st.progress(0, text="Preparing uploads...")
                for index, uploaded_file in enumerate(uploaded_files, start=1):
                    progress.progress((index - 1) / len(uploaded_files), text=f"Uploading {index}/{len(uploaded_files)}: {uploaded_file.name}")
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                    data = {
                        "session_id": st.session_state.session_id,
                        "patient_label": patient_label_input.strip(),
                    }
                    try:
                        res = _http.post(
                            f"{API_URL}/upload",
                            files=files,
                            data=data,
                            headers=_api_headers(),
                            timeout=120,
                        )
                        if res.status_code == 200 and res.json().get("duplicate"):
                            skipped.append(uploaded_file.name)
                        elif res.status_code == 200:
                            succeeded.append(uploaded_file.name)
                        else:
                            try:
                                detail = res.json().get("detail", res.text)
                            except ValueError:
                                detail = res.text
                            failed.append(f"{uploaded_file.name}: HTTP {res.status_code} — {detail}")
                    except requests.RequestException as exc:
                        failed.append(f"{uploaded_file.name}: backend/network error ({type(exc).__name__})")
                    progress.progress(index / len(uploaded_files), text=f"Processed {index}/{len(uploaded_files)} files")
                progress.empty()
                if succeeded:
                    st.success(f"Uploaded {len(succeeded)} PDF(s): " + ", ".join(succeeded))
                if skipped:
                    st.info("Already uploaded in this session, skipped: " + ", ".join(skipped))
                if failed:
                    st.error("Some uploads failed:\n" + "\n".join(failed))
                if not failed:
                    st.session_state.uploader_nonce += 1
                if succeeded:
                    st.rerun()

    st.markdown("---")
    st.markdown("### Chat Context")
    st.caption("Patient labels help scope a demo query; they are not verified identity or access control.")
    try:
        docs_response = _http.get(
            f"{API_URL}/documents",
            params={"session_id": st.session_state.session_id},
            headers=_api_headers(),
            timeout=3,
        )
        docs_payload = docs_response.json() if docs_response.status_code == 200 else {}
        records = docs_payload.get("records", [])
        docs = docs_payload.get("documents", [])
        labels = sorted({r.get("patient_label", "unspecified") for r in records if r.get("patient_label") not in {"unspecified", "mixed"}})
        patient_scope_options = ["No patient selected"] + labels
        selected_patient_scope = st.selectbox("Patient scope", patient_scope_options, index=0)
        patient_label_to_send = None if selected_patient_scope == "No patient selected" else selected_patient_scope
        if records:
            st.caption("Search within specific upload records (duplicate filenames remain separate):")
            record_labels = {
                f"{r['document_name']} · {r.get('patient_label', 'unspecified')} · {r['document_id'][-8:]}": r["document_id"]
                for r in records
            }
            selected_record_labels = st.multiselect(
                "Document Filter", list(record_labels.keys()), default=[],
                placeholder="Select documents to search...", label_visibility="collapsed"
            )
            docs_to_send = [record_labels[label] for label in selected_record_labels]
            st.markdown("**Currently Indexed Uploads:**")
            for record in records:
                st.markdown(
                    f'<div class="doc-item">{html.escape(str(record["document_name"]))} · '
                    f'{html.escape(str(record.get("patient_label", "unspecified")))} · '
                    f'{html.escape(str(record["document_id"][-8:]))}</div>',
                    unsafe_allow_html=True,
                )
        else:
            docs_to_send = []
            patient_label_to_send = None
            st.caption("No documents indexed yet.")
    except (requests.RequestException, ValueError, KeyError):
        docs, records, docs_to_send, patient_label_to_send = [], [], [], None
        st.caption("Backend offline or document index unavailable.")

    st.markdown("---")
    st.markdown("### Sample Queries")
    st.caption("Common evaluation queries:")
    sample_qs = [
        "What is the hemoglobin level?",
        "Are there any abnormal values?",
        "What was the patient's potassium level?",
        "Summarize the full report",
    ]
    for q in sample_qs:
        st.code(q, language=None)


# ──────────────────────── HELPER: RENDER ASSISTANT EXTRAS ────────────────────────
def render_assistant_extras(structured_data, route, metrics, sources):
    """Renders rich UI elements below an assistant message, including System 1 decisions."""

    # Doctor review warning
    if structured_data and structured_data.get("requires_doctor_review"):
        st.markdown(
            '<div class="doctor-banner"><strong>Clinical Notice:</strong> This response discusses medical metrics '
            'and requires independent clinical verification.</div>',
            unsafe_allow_html=True
        )

    # System 1 Gate Decision Banner
    s1_dec = (structured_data or {}).get("system1_decision") or (metrics or {}).get("system1_decision")
    if s1_dec:
        s1_status = s1_dec.get("status", "UNKNOWN")
        s1_prob = s1_dec.get("probability", 0.0)
        s1_model = s1_dec.get("model", "")
        s1_lat = s1_dec.get("latency_sec", 0.0)
        s1_retried = s1_dec.get("retry_performed", False)
        s1_err = s1_dec.get("error_message")

        if s1_status == "SUFFICIENT":
            border_color = "#10b981"
            status_text = "EVIDENCE SUFFICIENT"
            badge_bg = "#ecfdf5"
            badge_fg = "#065f46"
        elif s1_status == "INSUFFICIENT":
            border_color = "#f59e0b"
            status_text = "EVIDENCE INSUFFICIENT (ABSTAINED)"
            badge_bg = "#fffbeb"
            badge_fg = "#92400e"
        else:
            border_color = "#ef4444"
            # error_message can quote a provider's error body: escape before rendering as HTML.
            status_text = f"DECISION GATE ERROR ({html.escape(str(s1_err or 'Provider Error'))})"
            badge_bg = "#fef2f2"
            badge_fg = "#991b1b"

        retry_html = ' <span style="background:#e0e7ff; color:#3730a3; padding:2px 8px; border-radius:12px; font-size:0.72rem; font-weight:600;">Bounded Retry Triggered</span>' if s1_retried else ""
        if s1_dec.get("evidence_truncated"):
            retry_html += (
                ' <span style="background:#fef3c7; color:#92400e; padding:2px 8px; border-radius:12px; '
                'font-size:0.72rem; font-weight:600;">Gate saw truncated evidence (provider input limit)</span>'
            )

        st.markdown(
            f'<div style="background:{badge_bg}; border-left:4px solid {border_color}; padding:8px 14px; border-radius:8px; margin:8px 0; font-size:0.83rem; color:{badge_fg};">'
            f'<strong>⚡ System 1 Gate:</strong> <strong>{status_text}</strong> · '
            f'Model: <code>{html.escape(str(s1_model))}</code> · '
            f'Calibrated Sufficiency: <strong>{s1_prob*100:.1f}%</strong> · '
            f'Gate Latency: {s1_lat:.2f}s{retry_html}</div>',
            unsafe_allow_html=True,
        )

    # Metrics cards row
    if metrics or structured_data:
        cols = st.columns(4)
        with cols[0]:
            conf = (structured_data or {}).get("confidence", "—")
            color_class = {"high": "high", "medium": "medium", "low": "low"}.get(conf, "blue")
            st.markdown(
                f'<div class="metric-card"><div class="label">Confidence</div>'
                f'<div class="value {color_class}">{conf.upper() if conf != "—" else "—"}</div></div>',
                unsafe_allow_html=True
            )
        with cols[1]:
            st.markdown(
                f'<div class="metric-card"><div class="label">Route</div>'
                f'<div class="value blue">{route}</div></div>',
                unsafe_allow_html=True
            )
        with cols[2]:
            fp = (metrics or {}).get("answer_context_token_overlap_heuristic", "—")
            st.markdown(
                f'<div class="metric-card"><div class="label">Token Overlap (Heuristic)</div>'
                f'<div class="value blue">{fp}</div></div>',
                unsafe_allow_html=True
            )
        with cols[3]:
            lat = (metrics or {}).get("latency_sec", "—")
            st.markdown(
                f'<div class="metric-card"><div class="label">Total Latency</div>'
                f'<div class="value blue">{lat}s</div></div>',
                unsafe_allow_html=True
            )

    # Entity tags
    entities = (structured_data or {}).get("medical_entities", [])
    if entities:
        tags_html = " ".join([f'<span class="entity-tag">{html.escape(str(e))}</span>' for e in entities])
        st.markdown(f"**Entities Identified:** {tags_html}", unsafe_allow_html=True)

    # Source chips
    if sources:
        with st.expander("Source Citations"):
            chips = "".join([f'<span class="source-chip">{html.escape(str(s["document"]))} | Page {html.escape(str(s["page"]))}</span>' for s in sources])
            st.markdown(chips, unsafe_allow_html=True)


# ──────────────────────── TABS (CHAT & VIEWER) ────────────────────────
tab1, tab2 = st.tabs(["💬 Chat Interface", "📄 Document Viewer"])

with tab1:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    chat_container = st.container()

    # Render history
    with chat_container:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    render_assistant_extras(
                        msg.get("structured_data", {}),
                        msg.get("route", ""),
                        msg.get("metrics", {}),
                        msg.get("sources", [])
                    )

    # User input
    if prompt := st.chat_input("Ask about patient findings, lab values, or reference ranges..."):
        st.session_state.messages.append({"role": "user", "content": prompt})

        with chat_container:
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                if not docs:
                    st.error("⚠️ Please upload a document or load the demo report first.")
                elif not docs_to_send:
                    st.warning("⚠️ No documents are selected. Please select at least one PDF in Chat Context before asking a question.")
                elif provider != "local" and not api_key:
                    st.error("⚠️ Please provide a System 2 LLM API key in the sidebar configuration to proceed.")
                elif system1_enabled and not system1_api_key.strip():
                    st.warning("⚠️ System 1 Gate is enabled but no System 1 API key was provided. Enter a System 1 key in the sidebar, or uncheck the gate to run baseline System 2.")
                else:
                    with st.spinner("Retrieving evidence, evaluating System 1 gate, generating answer..."):
                        recent_history = [
                            {"role": m["role"], "content": m["content"]}
                            # The current question plus the 3 previous exchanges.
                            for m in st.session_state.messages[-7:]
                            if m.get("role") in {"user", "assistant"}
                        ]
                        payload = {
                            "question": prompt,
                            "provider": provider,
                            "api_key": api_key,
                            "document_ids": docs_to_send,
                            "patient_label": patient_label_to_send,
                            "session_id": st.session_state.session_id,
                            "system1_enabled": system1_enabled,
                            "system1_provider": system1_provider,
                            "system1_api_key": system1_api_key.strip(),
                            "conversation_history": recent_history,
                        }
                        try:
                            # One question can involve a routing call, up to two System 1
                            # gate calls (each with a bounded retry) and the answer LLM.
                            res = _http.post(f"{API_URL}/ask", json=payload, headers=_api_headers(), timeout=150)
                            if res.status_code == 200:
                                data = res.json()
                                answer = data.get("answer", "")
                                sources = data.get("sources", [])
                                metrics = data.get("metrics", {})
                                route = data.get("route", "FACTOID")
                                structured_data = data.get("structured_data", {})

                                st.markdown(answer)
                                render_assistant_extras(structured_data, route, metrics, sources)

                                st.session_state.messages.append({
                                    "role": "assistant",
                                    "content": answer,
                                    "sources": sources,
                                    "metrics": metrics,
                                    "route": route,
                                    "structured_data": structured_data
                                })
                            else:
                                st.error(f"Backend error: {res.text}")
                        except requests.exceptions.ConnectionError:
                            st.error("Unable to connect to FastAPI backend at port 8000.")
                        except Exception as e:
                            st.error(f"Unexpected error: {e}")

with tab2:
    st.markdown("### View Indexed Documents")
    # Set before st.rerun() by the delete button, shown once after the reload.
    flash = st.session_state.pop("viewer_flash", None)
    if flash:
        st.success(flash)
    try:
        docs_res = _http.get(f"{API_URL}/documents", params={"session_id": st.session_state.session_id}, headers=_api_headers(), timeout=3)
        if docs_res.status_code == 200:
            doc_records = docs_res.json().get("records", [])
            if doc_records:
                viewer_options = {f"{r['document_name']} · {r.get('patient_label', 'unspecified')} · {r['document_id'][-8:]}": r for r in doc_records}
                selected_doc_label = st.selectbox("Select an upload to view", list(viewer_options.keys()))
                selected_doc = viewer_options[selected_doc_label]

                if not str(selected_doc["document_id"]).startswith("legacy:"):
                    if st.button("🗑️ Delete this upload", help="Removes the PDF and its indexed text from this session."):
                        try:
                            del_res = _http.delete(
                                f"{API_URL}/documents/{selected_doc['document_id']}",
                                params={"session_id": st.session_state.session_id},
                                headers=_api_headers(),
                                timeout=30,
                            )
                            if del_res.status_code == 200:
                                st.session_state["viewer_flash"] = f"Deleted {selected_doc['document_name']}."
                                st.rerun()
                            else:
                                st.error(f"Could not delete (HTTP {del_res.status_code}): {del_res.text}")
                        except requests.RequestException:
                            st.error("Could not reach the backend to delete the document.")

                try:
                    pdf_res = _http.get(
                        f"{API_URL}/document-pdf",
                        params={
                            "document_id": selected_doc["document_id"],
                            "session_id": st.session_state.session_id,
                        },
                        headers=_api_headers(),
                        timeout=15,
                    )
                    if pdf_res.status_code == 200 and pdf_res.headers.get("content-type", "").lower().startswith("application/pdf"):
                        base64_pdf = base64.b64encode(pdf_res.content).decode("ascii")
                        pdf_display = f'<iframe src="data:application/pdf;base64,{base64_pdf}" width="100%" height="800" type="application/pdf"></iframe>'
                        st.markdown(pdf_display, unsafe_allow_html=True)
                    elif pdf_res.status_code == 404:
                        st.warning("The PDF file is not available in backend storage for this upload. Re-upload the document and try again.")
                    else:
                        st.error(f"Could not load PDF preview (HTTP {pdf_res.status_code}).")
                except requests.RequestException:
                    st.error("Could not connect to the PDF service. Please retry in a moment.")
            else:
                st.info("No documents uploaded yet. Please upload a document or load the demo from the sidebar.")
        else:
            st.error("Could not fetch documents from backend.")
    except Exception:
        st.error("Backend offline. Cannot fetch documents.")
