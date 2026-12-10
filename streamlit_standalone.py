import streamlit as st
import os
import uuid
import html
import base64
import time

# Import our backend logic directly instead of using requests!
from app import audit, auth, config, crypto, oidc
from app.config import METRICS_DIR, RETENTION_DAYS, configure_logging
from app.pdf_processor import PDF_MAGIC, process_pdf, sanitize_filename
from app.rate_limit import limiter
from app.storage import delete_upload, purge_expired, read_upload, seal_file, upload_path
from app.text_processor import chunk_text
from app.vector_store import add_documents, file_sha256, find_upload_by_hash, list_documents, list_document_records
from app.rag import answer_question
from app.system1 import get_system1_adapter
from app.faq_content import show_faq_dialog
from app.bug_report import show_bug_report_dialog
from app import data_rights, privacy
from app.ui_auth import render_consent, render_sign_in

configure_logging()


def _audit(event, **fields):
    """Record a security-relevant action. In strict mode an action that cannot be recorded does not happen."""
    user = st.session_state.get("auth_user")
    try:
        audit.record(event, user_id=getattr(user, "id", None) or "standalone", **fields)
    except audit.AuditError:
        if config.STRICT:
            st.error("The audit trail is unavailable, so this action was not carried out.")
            st.stop()

UPLOAD_DIR = os.getenv("UPLOAD_DIR", "data/uploads")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(5 * 1024 * 1024)))
MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "15"))

# ──────────────────────── SESSION ISOLATION ────────────────────────
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

# Ensure directories exist
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)


@st.cache_resource(ttl=3600)
def _apply_retention_policy() -> dict:
    """Run the RETENTION_DAYS purge at most once per hour per server process."""
    return purge_expired(UPLOAD_DIR, RETENTION_DAYS)


if RETENTION_DAYS > 0:
    _apply_retention_policy()


def _rate_limit_message(scope: str, per_session: int, global_limit: int):
    """Same per-session and global limits as the API. Returns an error message or None."""
    retry_after = limiter.check_session_and_global(scope, st.session_state.session_id, per_session, global_limit)
    if retry_after is None:
        return None
    return f"Too many {scope} requests. Please retry in {retry_after} seconds."

# ──────────────────────── PAGE CONFIG ────────────────────────
st.set_page_config(
    page_title="Healthcare Document RAG Platform",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ──────────────────────── AUTHENTICATION GATE ────────────────────────
# Runs the same accounts as the API in-process. A signed-in user's documents are
# keyed by their account, so signing in as someone else shows different data.
if config.AUTH_ENABLED:
    @st.cache_resource
    def _bootstrap_users() -> bool:
        auth.ensure_bootstrap_user()
        return True

    _bootstrap_users()

    def _sign_in(username, password):
        retry = limiter.check_session_and_global(
            "login", st.session_state.session_id, config.RATE_LIMIT_LOGIN_PER_IP, config.RATE_LIMIT_LOGIN_GLOBAL
        )
        if retry is not None:
            return f"Too many sign-in attempts. Please retry in {retry} seconds."
        try:
            user = auth.authenticate(username, password)
        except auth.AccountLocked as exc:
            _audit("login_locked")
            return str(exc)
        except auth.InvalidCredentials:
            _audit("login_failed")
            return "Invalid username or password."
        st.session_state.auth_user = user
        _audit("login")
        st.session_state.auth_expires_at = time.time() + auth.token_lifetime_seconds()
        st.session_state.messages = []
        st.session_state.pop("auth_notice", None)
        return None

    def _create_account(username, password):
        try:
            auth.create_user(username, password)
        except auth.AuthError as exc:
            return str(exc)
        return None

    def _sso_logged_in():
        try:
            return bool(st.user.is_logged_in)
        except Exception:
            return False

    def _exchange_sso():
        """Map the verified SSO session to a local account.

        Returns (message, permanent): ``message`` is None on success; ``permanent`` is
        True when retrying cannot help (this account is refused).
        """
        claims = oidc.claims_from_streamlit_user(st.user)
        if oidc.raw_session_expired(claims):
            # Streamlit's own sign-in cookie lasts weeks, so the provider has to be asked again.
            return oidc.SESSION_EXPIRED_MESSAGE, True
        try:
            user = oidc.provision_user(claims)
        except auth.AuthError as exc:
            _audit("sso_denied")
            return str(exc), True
        except Exception:
            return "Single sign-on is temporarily unavailable. Please try again.", False
        st.session_state.auth_user = user
        _audit("sso_login")
        st.session_state.auth_expires_at = time.time() + auth.token_lifetime_seconds()
        st.session_state.auth_via_sso = True
        st.session_state.pop("auth_notice", None)
        return None, False

    if st.session_state.get("auth_user") and time.time() >= st.session_state.get("auth_expires_at", 0):
        st.session_state.pop("auth_user", None)
        st.session_state["auth_notice"] = "Your session expired. Please sign in again."
    if not st.session_state.get("auth_user") and config.OIDC_ENABLED and _sso_logged_in():
        # A refusal is remembered so reruns do not repeat the check; a temporary
        # failure is retried on the next run (the "Try again" button).
        problem = st.session_state.get("sso_denied")
        if problem is None:
            problem, permanent = _exchange_sso()
            if problem and permanent:
                st.session_state["sso_denied"] = problem
        if problem:
            render_sign_in(_sign_in, None, notice=problem, local_login=config.LOCAL_LOGIN_ENABLED)
            if "sso_denied" not in st.session_state:
                st.button("Try again", use_container_width=True)  # any click reruns the script
            if st.button("Sign in again" if problem == oidc.SESSION_EXPIRED_MESSAGE else "Sign out", use_container_width=True):
                st.session_state.pop("sso_denied", None)
                st.logout()  # ends Streamlit's sign-in cookie; the next sign-in goes back to the provider
            st.stop()
    if not st.session_state.get("auth_user"):
        render_sign_in(
            _sign_in,
            _create_account if (config.ALLOW_REGISTRATION and config.LOCAL_LOGIN_ENABLED) else None,
            notice=st.session_state.get("auth_notice"),
            sso_label=config.OIDC_PROVIDER_NAME if config.OIDC_ENABLED else None,
            sso_login=st.login if config.OIDC_ENABLED else None,
            local_login=config.LOCAL_LOGIN_ENABLED,
        )
        st.stop()
    # The account, not a random browser ID, owns the documents.
    st.session_state.session_id = st.session_state.auth_user.owner_key

    def _sign_out_everywhere():
        via_sso = st.session_state.get("auth_via_sso")
        for key in ("auth_user", "auth_expires_at", "auth_via_sso", "sso_denied", "messages", "consent_ok", "export_zip"):
            st.session_state.pop(key, None)
        if via_sso:
            st.logout()  # also ends the identity-provider session, or the next run would sign straight back in
        else:
            st.rerun()

    def _accept_notice(version):
        _audit("consent_accepted", version=version)
        auth.record_consent(st.session_state.auth_user.id, version)
        st.session_state["consent_ok"] = True
        return None

    if config.REQUIRE_CONSENT and not st.session_state.get("consent_ok"):
        if auth.get_consent(st.session_state.auth_user.id) == privacy.notice_version():
            st.session_state["consent_ok"] = True
        else:
            render_consent(privacy.notice_text(), lambda: _accept_notice(privacy.notice_version()), _sign_out_everywhere)
            st.stop()

# ──────────────────────── CUSTOM CSS ────────────────────────
st.markdown("""
<style>
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    #MainMenu, footer { visibility: hidden; }
    header[data-testid="stHeader"] { visibility: visible !important; background: transparent !important; }
    button[data-testid="collapsedControl"] { visibility: visible !important; display: flex !important; }
    section[data-testid="stSidebar"] { background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%); }
    section[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
    .hero-banner { background: linear-gradient(135deg, #0ea5e9 0%, #6366f1 50%, #8b5cf6 100%); padding: 1.5rem 2rem; border-radius: 16px; margin-bottom: 1.5rem; color: white; }
    .hero-banner h1 { margin: 0; font-size: 1.8rem; font-weight: 700; }
    .pipeline-bar { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 1rem; }
    .pipeline-badge { background: #1e293b; color: #38bdf8; padding: 4px 10px; border-radius: 20px; font-size: 0.7rem; font-weight: 600; border: 1px solid #334155; }
    .metric-card { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 12px; padding: 12px 16px; text-align: center; }
    .metric-card .label { font-size: 0.7rem; color: #64748b; text-transform: uppercase; }
    .metric-card .value { font-size: 1.3rem; font-weight: 700; margin-top: 2px; }
    .metric-card .value.high { color: #10b981; }
    .entity-tag { display: inline-block; background: #ede9fe; color: #6d28d9; padding: 3px 10px; border-radius: 20px; font-size: 0.75rem; font-weight: 600; margin: 2px 3px; }
    .source-chip { display: inline-block; background: #f1f5f9; border: 1px solid #cbd5e1; border-radius: 8px; padding: 5px 12px; font-size: 0.78rem; margin: 3px 4px; color: #334155; }
    .doc-item { background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.1); border-radius: 8px; padding: 6px 12px; margin: 4px 0; font-size: 0.82rem; }
</style>
""", unsafe_allow_html=True)

# ──────────────────────── HERO BANNER ────────────────────────
st.markdown("""
<div class="hero-banner">
    <h1>Healthcare Document Intelligence Platform</h1>
    <p>Clinical report ingestion, adaptive hybrid retrieval, and grounded question answering with System 1 decision-making.</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="pipeline-bar">
    <span class="pipeline-badge" style="background:#1e1b4b; color:#818cf8; border-color:#4338ca;">⚡ System 1 Decision Gate</span>
    <span class="pipeline-badge">Hybrid BM25 + Dense Retrieval</span>
    <span class="pipeline-badge">Reciprocal Rank Fusion</span>
    <span class="pipeline-badge">Adaptive Query Routing</span>
    <span class="pipeline-badge">PHI Redaction</span>
    <span class="pipeline-badge">Clinical NER</span>
    <span class="pipeline-badge">Live RAG Metrics</span>
</div>
""", unsafe_allow_html=True)

def _your_data_panel():
    """Download everything held about the signed-in user, or erase it."""
    user = st.session_state.auth_user
    with st.expander("Your data"):
        st.caption("You can download a copy of your documents and activity, or permanently delete your account and everything you uploaded.")
        if st.button("Prepare my download", use_container_width=True):
            _audit("export")
            st.session_state["export_zip"] = data_rights.build_export(user, UPLOAD_DIR).read()
        if st.session_state.get("export_zip"):
            st.download_button("Download my data (.zip)", st.session_state["export_zip"], "my-data.zip", "application/zip", use_container_width=True)
        st.markdown("**Delete my account and all my data**")
        confirm = st.text_input("Type your username to confirm", key="erase_confirm")
        password = "" if st.session_state.get("auth_via_sso") else st.text_input("Password", type="password", key="erase_password")
        if st.button("Permanently delete everything", use_container_width=True):
            try:
                data_rights.erase_account(user, UPLOAD_DIR, confirm, password)
            except data_rights.ErasureRefused as exc:
                st.error(str(exc))
            except audit.AuditError:
                st.error("The audit trail is unavailable, so this was not carried out.")
            else:
                st.session_state["auth_notice"] = "Your account and all your documents have been deleted."
                _sign_out_everywhere()


# ──────────────────────── SIDEBAR ────────────────────────
with st.sidebar:
    if config.AUTH_ENABLED:
        st.caption(f"Signed in as **{st.session_state.auth_user.username}**")
        if st.button("Sign out", use_container_width=True):
            _sign_out_everywhere()
        _your_data_panel()
    col_help, col_bug = st.columns(2)
    with col_help:
        if st.button("❓ FAQ / Help", use_container_width=True, help="Open FAQ, API key setup instructions, free tier comparison, and troubleshooting"):
            show_faq_dialog()
    with col_bug:
        # Bug reports are emailed to a third party, and a user could paste patient text into one.
        if not config.STRICT and st.button("🐞 Report Bug", use_container_width=True, help="Report a bug, error, or feedback directly to the maintainer"):
            show_bug_report_dialog()

    st.markdown("### System 2: Answer LLM")
    provider = st.selectbox("Provider", ["local"] if config.STRICT else ["groq", "openai", "gemini", "local"], index=0)
    if provider == "local":
        api_key = ""
        st.caption(
            f"Runs on this deployment's own model server ({config.LOCAL_LLM_MODEL or 'model not set'}). "
            "Questions and document text are not sent to any outside service."
        )
    else:
        api_key = st.text_input("LLM API Key", type="password", placeholder="Paste API key here...")

    if config.STRICT:
        # The gate sends evidence to an external service, which strict mode does not allow.
        system1_enabled, system1_provider, system1_api_key = False, "codiv", ""
        st.markdown("---")
        st.caption("System 1 gate: disabled in strict privacy mode (it would send evidence to an external service).")
    else:
        st.markdown("---")
        st.markdown("### System 1: Evidence Gate")
        system1_enabled = st.checkbox("Enable System 1 Gate", value=True)
        s1_options = {
            "Codiv / OpenJev (openjev-latest) [Recommended]": "codiv",
            "JevModel (typesafe/jev-1.13)": "jevmodel",
            "Laya Studio (automatic routing)": "laya",
        }
        s1_label = st.selectbox("System 1 Provider", list(s1_options.keys()), index=0)
        system1_provider = s1_options[s1_label]
        system1_api_key = st.text_input("System 1 API Key", type="password", placeholder="Paste provider API key here...")

        if st.button("Test System 1 Connection", use_container_width=True):
            if not system1_api_key.strip():
                st.error("Please enter a System 1 API key above.")
            elif limit_msg := _rate_limit_message(
                "system1 test", config.RATE_LIMIT_SYSTEM1_TEST_PER_SESSION, config.RATE_LIMIT_SYSTEM1_TEST_GLOBAL
            ):
                st.error(limit_msg)
            else:
                with st.spinner("Testing connection..."):
                    try:
                        adapter = get_system1_adapter(system1_provider, api_key=system1_api_key.strip())
                        probe = adapter.test_connection()
                        st.success(f"Verified: {probe['model']} ({probe['latency_ms']}ms, {probe['sample_decision_probability']*100:.1f}%)")
                    except Exception as ex:
                        st.error(f"Connection failed: {ex}")

    st.markdown("---")
    st.markdown("### Document Management")
    st.caption("Local standalone mode: session IDs are isolation labels, not authentication. Use synthetic documents only.")

    if st.button("Load Demo Report (Hemoglobin Lab)", use_container_width=True):
        demo_path = os.path.join("sample_documents", "hemoglobin-report-format.pdf")
        if os.path.exists(demo_path):
            with open(demo_path, "rb") as demo_file:
                demo_sha256 = file_sha256(demo_file.read())
            if find_upload_by_hash(st.session_state.session_id, demo_sha256):
                st.info("The demo report is already loaded.")
            else:
                with st.spinner("Indexing demo document..."):
                    pages = process_pdf(demo_path, "hemoglobin-report-format.pdf")
                    chunks = chunk_text(pages)
                    add_documents(
                        chunks, st.session_state.session_id,
                        patient_label="Demo Patient", content_sha256=demo_sha256,
                    )
                    st.success("Demo report loaded successfully.")

    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        help=f"Select as many PDFs as you need. Each file must be {MAX_UPLOAD_BYTES // (1024 * 1024)}MB or smaller.",
        # A new key empties the box after an upload, so the same files are not
        # submitted again by a second click.
        key=f"pdf_uploader_{st.session_state.setdefault('uploader_nonce', 0)}",
    )
    max_file_bytes = MAX_UPLOAD_BYTES
    if uploaded_files:
        oversized = [file.name for file in uploaded_files if file.size > max_file_bytes]
        if oversized:
            st.error(
                f"These files exceed the {MAX_UPLOAD_BYTES // (1024 * 1024)}MB per-file limit: "
                + ", ".join(oversized)
            )
        else:
            total_mb = sum(file.size for file in uploaded_files) / (1024 * 1024)
            st.caption(f"{len(uploaded_files)} PDF(s) selected · {total_mb:.1f} MB total")
            if st.button("Upload Selected PDFs", use_container_width=True):
                succeeded = []
                skipped = []
                failed = []
                progress = st.progress(0, text="Preparing uploads...")
                for index, uploaded_file in enumerate(uploaded_files, start=1):
                    progress.progress(
                        (index - 1) / len(uploaded_files),
                        text=f"Processing {index}/{len(uploaded_files)}: {uploaded_file.name}"
                    )
                    display_name = uploaded_file.name
                    file_path = None
                    try:
                        limit_msg = _rate_limit_message(
                            "upload", config.RATE_LIMIT_UPLOAD_PER_SESSION, config.RATE_LIMIT_UPLOAD_GLOBAL
                        )
                        if limit_msg:
                            raise ValueError(limit_msg)
                        # Never trust the client-supplied name as a path component.
                        safe_name = sanitize_filename(uploaded_file.name)
                        if not safe_name.lower().endswith(".pdf"):
                            raise ValueError("Only PDF files are allowed.")
                        data_bytes = uploaded_file.getvalue()
                        if len(data_bytes) > MAX_UPLOAD_BYTES:
                            raise ValueError("PDF exceeds the configured upload limit.")
                        if not data_bytes.startswith(PDF_MAGIC):
                            raise ValueError("File does not have a valid PDF header.")
                        display_name = safe_name
                        content_sha256 = file_sha256(data_bytes)
                        if find_upload_by_hash(st.session_state.session_id, content_sha256):
                            skipped.append(safe_name)
                            continue
                        document_id = uuid.uuid4().hex
                        _audit("upload", document_id=document_id)
                        file_path = upload_path(UPLOAD_DIR, st.session_state.session_id, document_id, safe_name)
                        with open(file_path, "wb") as f:
                            f.write(data_bytes)
                        # Raises ValueError if the PDF exceeds MAX_PDF_PAGES.
                        pages = process_pdf(file_path, safe_name, max_pages=MAX_PDF_PAGES)
                        if not pages:
                            raise ValueError("No readable pages were extracted.")
                        chunks = chunk_text(pages)
                        if not chunks:
                            raise ValueError("No text chunks could be created from this PDF.")
                        add_documents(
                            chunks, st.session_state.session_id,
                            document_id=document_id, content_sha256=content_sha256,
                        )
                        # The plain file was only needed for reading; keep it encrypted from now on.
                        seal_file(file_path, st.session_state.session_id, document_id) if crypto.enabled() else None
                        succeeded.append(safe_name)
                    except Exception as exc:
                        if file_path and os.path.exists(file_path):
                            os.remove(file_path)
                        failed.append(f"{display_name}: {type(exc).__name__}: {exc}")
                    progress.progress(
                        index / len(uploaded_files),
                        text=f"Processed {index}/{len(uploaded_files)} files"
                    )
                progress.empty()
                if succeeded:
                    st.success(f"Processed {len(succeeded)} PDF(s): " + ", ".join(succeeded))
                if skipped:
                    st.info("Already uploaded in this session, skipped: " + ", ".join(skipped))
                if failed:
                    st.error("Some files failed:\n" + "\n".join(failed))
                if not failed:
                    st.session_state.uploader_nonce += 1
                if succeeded:
                    st.rerun()

    st.markdown("---")
    st.markdown("### Chat Context")
    records = list_document_records(st.session_state.session_id)
    docs = list_documents(st.session_state.session_id)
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

# ──────────────────────── HELPER ────────────────────────
def render_assistant_extras(structured_data, route, metrics, sources):
    s1_dec = (structured_data or {}).get("system1_decision") or (metrics or {}).get("system1_decision")
    if s1_dec:
        s1_status = s1_dec.get("status", "UNKNOWN")
        s1_prob = s1_dec.get("probability", 0.0)
        s1_model = s1_dec.get("model", "")
        s1_lat = s1_dec.get("latency_sec", 0.0)
        s1_retried = s1_dec.get("retry_performed", False)
        border_col = "#10b981" if s1_status == "SUFFICIENT" else ("#f59e0b" if s1_status == "INSUFFICIENT" else "#ef4444")
        retry_msg = " [Bounded Retry Used]" if s1_retried else ""
        if s1_dec.get("evidence_truncated"):
            retry_msg += " [Gate saw truncated evidence: provider input limit]"
        st.markdown(
            f'<div style="background:#f8fafc; border-left:4px solid {border_col}; padding:8px 12px; margin:6px 0; font-size:0.82rem;">'
            f'<strong>⚡ System 1 Gate:</strong> {html.escape(str(s1_status))} ({html.escape(str(s1_model))} · '
            f'{s1_prob*100:.1f}% sufficiency · {s1_lat:.2f}s{retry_msg})</div>',
            unsafe_allow_html=True
        )

    conf = (structured_data or {}).get("confidence", "N/A")
    st.markdown(f"**Confidence:** `{conf}`")
    entities = (structured_data or {}).get("medical_entities", [])
    if entities:
        tags_html = " ".join([f'<span class="entity-tag">{html.escape(str(e))}</span>' for e in entities])
        st.markdown(f"**Entities Identified:** {tags_html}", unsafe_allow_html=True)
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

    with chat_container:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    render_assistant_extras(msg.get("structured_data", {}), msg.get("route", ""), msg.get("metrics", {}), msg.get("sources", []))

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
                    st.error("⚠️ Please provide an API key in the sidebar configuration to proceed.")
                elif limit_msg := _rate_limit_message(
                    "ask", config.RATE_LIMIT_ASK_PER_SESSION, config.RATE_LIMIT_ASK_GLOBAL
                ):
                    st.error(f"⚠️ {limit_msg}")
                else:
                    with st.spinner("Routing query, retrieving context, generating response..."):
                        recent_history = [
                            {"role": m["role"], "content": m["content"]}
                            # The current question plus the 3 previous exchanges.
                            for m in st.session_state.messages[-7:]
                            if m.get("role") in {"user", "assistant"}
                        ]
                        try:
                            _audit("ask", documents=len(docs_to_send), provider=provider)
                            data = answer_question(
                                prompt, provider, api_key, None, st.session_state.session_id,
                                document_ids=docs_to_send,
                                patient_label=patient_label_to_send,
                                system1_enabled=system1_enabled,
                                system1_provider=system1_provider,
                                system1_api_key=system1_api_key.strip(),
                                conversation_history=recent_history,
                            )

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
                        except Exception as e:
                            st.error(f"Error: {e}")

with tab2:
    st.markdown("### View Indexed Documents")
    # Set before st.rerun() by the delete button, shown once after the reload.
    flash = st.session_state.pop("viewer_flash", None)
    if flash:
        st.success(flash)
    if records:
        viewer_options = {
            f"{r['document_name']} · {r.get('patient_label', 'unspecified')} · {r['document_id'][-8:]}": r
            for r in records
        }
        selected_record = viewer_options[st.selectbox("Select an upload to view", list(viewer_options.keys()))]
        # basename(): names indexed by older versions were not sanitized.
        selected_doc = os.path.basename(str(selected_record["document_name"]).replace("\\", "/"))

        if not str(selected_record["document_id"]).startswith("legacy:"):
            if st.button("🗑️ Delete this upload", help="Removes the PDF and its indexed text from this session."):
                _audit("delete", document_id=selected_record["document_id"])
                if delete_upload(UPLOAD_DIR, st.session_state.session_id, selected_record["document_id"]):
                    st.session_state["viewer_flash"] = f"Deleted {selected_doc}."
                    st.rerun()
                else:
                    st.error("Document not found.")

        found_path = None
        # Uploads are stored under their unique document ID, so duplicate
        # filenames always resolve to the selected upload.
        stored_path = upload_path(
            UPLOAD_DIR, st.session_state.session_id, selected_record["document_id"], selected_doc
        )
        demo_path = os.path.join("sample_documents", selected_doc)
        if os.path.isfile(stored_path):
            found_path = stored_path
        elif os.path.isfile(demo_path):
            found_path = demo_path

        if found_path:
            if found_path == stored_path:
                try:
                    pdf_bytes = read_upload(found_path, st.session_state.session_id, selected_record["document_id"])
                except crypto.DecryptionError:
                    st.error("The stored PDF could not be decrypted (check DATA_ENCRYPTION_KEYS).")
                    st.stop()
            else:
                with open(found_path, "rb") as f:
                    pdf_bytes = f.read()
            base64_pdf = base64.b64encode(pdf_bytes).decode('utf-8')
            pdf_display = f'<iframe src="data:application/pdf;base64,{base64_pdf}" width="100%" height="800" type="application/pdf"></iframe>'
            st.markdown(pdf_display, unsafe_allow_html=True)
        else:
            st.error("Document file not found on server disk.")
    else:
        st.info("No documents available. Upload one or load the demo.")
