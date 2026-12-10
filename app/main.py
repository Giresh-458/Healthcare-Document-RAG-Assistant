"""FastAPI endpoints for the local healthcare-document RAG demo.

With AUTH_ENABLED (the default) every data endpoint requires a signed-in user
(Authorization: Bearer <token> from POST /auth/login) and documents belong to
that user. With AUTH_ENABLED=false the legacy mode applies: session IDs are
client-chosen isolation labels, not authentication, and APP_API_TOKEN is an
optional shared gate for trusted networks only.
"""
import hashlib
import hmac
import logging
import os
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Dict, List, Literal, Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

from app import audit, auth, config, crypto, data_rights, oidc, privacy
from app.config import METRICS_DIR, configure_logging
from app.llm_errors import is_provider_auth_error
from app.pdf_processor import process_pdf
from app.rate_limit import limiter
from app.storage import delete_upload, purge_expired, read_upload, store_upload, upload_path
from app.text_processor import chunk_text
from app.vector_store import (
    add_documents,
    delete_document_by_id,
    find_upload_by_hash,
    get_embeddings_model,
    list_documents,
    list_document_records,
)
from app.hybrid_retriever import patient_mentions
from app.rag import enforce_privacy_mode, answer_question, asks_about_self, self_reference_response, _resolve_contextual_followup

configure_logging()
logger = logging.getLogger("healthrag.api")

RETENTION_CHECK_INTERVAL_SEC = 3600


def _retention_loop(stop: threading.Event) -> None:
    """Apply RETENTION_DAYS at startup and then hourly until shutdown."""
    while not stop.is_set():
        try:
            purge_expired(UPLOAD_DIR, config.RETENTION_DAYS)
        except Exception:
            logger.exception("Retention purge failed")
        stop.wait(RETENTION_CHECK_INTERVAL_SEC)


def _warm_embeddings() -> None:
    """Load the embedding model before the first request needs it."""
    try:
        get_embeddings_model()
        logger.info("Embedding model ready")
    except Exception:
        # Not fatal: the model is loaded again on first use, where a persistent
        # failure surfaces as a normal request error.
        logger.exception("Embedding model warm-up failed")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if config.WARMUP_EMBEDDINGS:
        threading.Thread(target=_warm_embeddings, name="embedding-warmup", daemon=True).start()
    if config.AUTH_ENABLED:
        try:
            auth.ensure_bootstrap_user()
        except auth.AuthError as exc:
            logger.error("Could not create the bootstrap user: %s", exc)
    stop = threading.Event()
    worker = None
    if config.RETENTION_DAYS > 0:
        logger.info("Retention enabled: uploads older than %d day(s) are deleted", config.RETENTION_DAYS)
        worker = threading.Thread(target=_retention_loop, args=(stop,), name="retention", daemon=True)
        worker.start()
    try:
        yield
    finally:
        stop.set()
        if worker is not None:
            worker.join(timeout=5)


app = FastAPI(title="Healthcare Document RAG API", lifespan=lifespan)
_default_origins = "http://localhost:8501,http://127.0.0.1:8501"
_allowed_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ALLOWED_ORIGINS", _default_origins).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "Authorization", "X-App-Token", "X-Request-ID"],
    expose_headers=["X-Request-ID", "Retry-After"],
)

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
access_logger = logging.getLogger("healthrag.access")


@app.middleware("http")
async def request_id_and_access_log(request: Request, call_next):
    """Tag each request with an ID and log method, path, status and duration.

    Only the path is logged: query strings and bodies can carry session IDs,
    questions and API keys.
    """
    incoming = request.headers.get("X-Request-ID", "")
    request_id = incoming if _REQUEST_ID_RE.match(incoming) else uuid.uuid4().hex
    request.state.request_id = request_id
    start = time.perf_counter()
    status = 500
    try:
        declared = request.headers.get("content-length", "")
        limit = MAX_UPLOAD_BYTES + 1024 * 1024 if request.url.path == "/upload" else MAX_BODY_BYTES
        if declared.isdigit() and int(declared) > limit:
            response = JSONResponse(status_code=413, content={"detail": "Request body is too large"})
        else:
            response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = request_id
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if request.url.path != "/health":
            # Responses carry health information: keep them out of shared caches.
            response.headers.setdefault("Cache-Control", "no-store")
        return response
    finally:
        duration_ms = (time.perf_counter() - start) * 1000
        level = logging.DEBUG if request.url.path == "/health" else logging.INFO
        access_logger.log(
            level, "%s %s -> %s in %.0f ms [request_id=%s]",
            request.method, request.url.path, status, duration_ms, request_id,
        )

UPLOAD_DIR = os.getenv("UPLOAD_DIR", "data/uploads")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(5 * 1024 * 1024)))
MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "15"))
# Cap for every non-upload request body (an /ask body is a few hundred KB at most).
MAX_BODY_BYTES = 1024 * 1024
APP_API_TOKEN = os.getenv("APP_API_TOKEN", "").strip()
if MAX_UPLOAD_BYTES <= 0 or MAX_PDF_PAGES <= 0:
    raise RuntimeError("MAX_UPLOAD_BYTES and MAX_PDF_PAGES must be positive")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)
if not config.AUTH_ENABLED and not APP_API_TOKEN:
    logger.warning(
        "AUTH_ENABLED is false and APP_API_TOKEN is not set: anyone who can reach this API "
        "can use it. Enable authentication for any deployment reachable by others."
    )


def require_app_token(x_app_token: Optional[str] = Header(default=None)):
    """Enforce an optional shared token; use real identity-based auth for multi-user deployments."""
    # Compare bytes: compare_digest raises TypeError (HTTP 500) for non-ASCII str.
    if APP_API_TOKEN and not hmac.compare_digest(
        (x_app_token or "").encode("utf-8"), APP_API_TOKEN.encode("utf-8")
    ):
        raise HTTPException(status_code=401, detail="Invalid or missing application token")


# Longer than any question (4000) or model answer; only bounds abusive requests.
MAX_HISTORY_MESSAGE_CHARS = 8000


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    provider: Literal["openai", "groq", "gemini", "local"] = "openai"
    api_key: str = Field(default="", max_length=512)
    document_names: Optional[List[str]] = None  # legacy filename filter
    document_ids: Optional[List[str]] = None
    patient_label: Optional[str] = Field(default=None, max_length=128)
    report_id: Optional[str] = Field(default=None, max_length=128)
    # Used only when AUTH_ENABLED is false; the signed-in user owns the data otherwise.
    session_id: Optional[str] = Field(default=None, min_length=1, max_length=128)
    system1_enabled: bool = False
    system1_provider: Literal["codiv", "jevmodel", "laya"] = "codiv"
    system1_api_key: str = Field(default="", max_length=512)
    system1_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    # The UIs send the last few turns; the model sees at most 6 earlier messages.
    conversation_history: Optional[List[Dict[str, str]]] = Field(default=None, max_length=20)

    @field_validator("conversation_history")
    @classmethod
    def _bound_history_messages(cls, history):
        """Cap each message so a few huge turns cannot be forwarded to the LLM."""
        if history is None:
            return history
        return [
            {"role": message.get("role", ""), "content": message.get("content", "")[:MAX_HISTORY_MESSAGE_CHARS]}
            for message in history
        ]


class System1TestRequest(BaseModel):
    provider: Literal["codiv", "jevmodel", "laya"] = "codiv"
    api_key: str = Field(min_length=1, max_length=512)
    session_id: Optional[str] = Field(default=None, min_length=1, max_length=128)


def _enforce_rate_limit(scope: str, session_key: str, per_session: int, global_limit: int) -> None:
    """Raise HTTP 429 (with Retry-After) when a per-session or global limit is hit."""
    retry_after = limiter.check_session_and_global(scope, session_key, per_session, global_limit)
    if retry_after is not None:
        raise HTTPException(
            status_code=429,
            detail=f"Too many {scope} requests. Please retry in {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )


# A session ID is the only thing separating one user's uploads from another's,
# so it must be unguessable: the UIs send a random UUID4 (36 characters). IDs
# are validated, never rewritten, so two different IDs can never collide, and
# there is no shared default session.
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{16,64}$")


def _require_session_id(value: str) -> str:
    if not _SESSION_ID_RE.match(value or ""):
        raise HTTPException(
            status_code=400,
            detail="Invalid session_id: use 16-64 letters, digits, '-' or '_' (for example a random UUID).",
        )
    return value


audit_logger = logging.getLogger("healthrag.audit")
_AUDIT_USERNAME_RE = re.compile(r"^[A-Za-z0-9_.@-]{1,64}$")


def current_user(authorization: Optional[str] = Header(default=None)) -> Optional[auth.User]:
    """The signed-in user, or None when authentication is disabled (legacy mode)."""
    if not config.AUTH_ENABLED:
        return None
    scheme, _, token = (authorization or "").partition(" ")
    user = auth.verify_token(token.strip()) if scheme.lower() == "bearer" and token.strip() else None
    if user is None:
        raise HTTPException(
            status_code=401,
            detail="Sign in required: missing, invalid or expired access token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def consenting_user(user: Optional[auth.User] = Depends(current_user)) -> Optional[auth.User]:
    """The signed-in user, once they have accepted the current privacy notice (when one is required)."""
    if user is not None and config.REQUIRE_CONSENT and auth.get_consent(user.id) != privacy.notice_version():
        raise HTTPException(
            status_code=403,
            detail="You must accept the current privacy notice before using this service.",
            headers={"X-Consent-Required": "true"},
        )
    return user


def _owner_key(user: Optional[auth.User], session_id: Optional[str]) -> str:
    """Who owns the data this request touches.

    A signed-in user always owns their own data: any session_id the client sends
    is ignored, so one user cannot name another user's data. Only the legacy
    no-authentication mode trusts a client-supplied session_id.
    """
    if user is not None:
        return user.owner_key
    if session_id is None:
        raise HTTPException(status_code=422, detail="session_id is required")
    return _require_session_id(session_id)


def _audit(event: str, user: Optional[auth.User], **fields) -> None:
    """One line per security-relevant action: who, what, which document. Never content."""
    who = user.id if user is not None else ("anonymous" if config.AUTH_ENABLED else "legacy-session")
    extras = " ".join(f"{key}={value}" for key, value in fields.items())
    audit_logger.info("%s user=%s %s", event, who, extras.strip())
    try:
        audit.record(event, user_id=who, ip=fields.get("ip"), **{k: v for k, v in fields.items() if k != "ip"})
    except audit.AuditError as exc:
        logger.error("Audit trail could not be written for %s: %s", event, exc)
        if config.STRICT:
            # Fail closed: an action that cannot be recorded is not carried out.
            raise HTTPException(status_code=503, detail="The audit trail is unavailable, so the request was not processed")


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _safe_component(value: str, label: str) -> str:
    if not value or value in {".", ".."}:
        raise HTTPException(status_code=400, detail=f"Invalid {label}")
    safe = re.sub(r"[^a-zA-Z0-9_.-]", "_", os.path.basename(value))
    if not safe or safe in {".", ".."}:
        raise HTTPException(status_code=400, detail=f"Invalid {label}")
    return safe[:128]


@app.get("/health")
def health_check():
    return {"status": "ok"}


class Credentials(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=1024)


class PasswordChange(BaseModel):
    current_password: str = Field(min_length=1, max_length=1024)
    new_password: str = Field(min_length=1, max_length=1024)


def _token_response(user: auth.User) -> dict:
    return {
        "access_token": auth.issue_token(user),
        "token_type": "bearer",
        "expires_in": auth.token_lifetime_seconds(),
        "username": user.username,
    }


def _require_auth_enabled() -> None:
    if not config.AUTH_ENABLED:
        raise HTTPException(status_code=404, detail="Authentication is disabled")


def _require_local_login() -> None:
    if not config.LOCAL_LOGIN_ENABLED:
        raise HTTPException(status_code=403, detail="Password sign-in is disabled. Use single sign-on.")


def _login_rate_limit(request: Request, scope: str) -> None:
    _enforce_rate_limit(scope, _client_ip(request), config.RATE_LIMIT_LOGIN_PER_IP, config.RATE_LIMIT_LOGIN_GLOBAL)


@app.get("/auth/config")
def auth_config():
    """What the UI needs to know before showing a sign-in form (public)."""
    return {
        "auth_enabled": config.AUTH_ENABLED,
        "registration_enabled": config.AUTH_ENABLED and config.LOCAL_LOGIN_ENABLED and config.ALLOW_REGISTRATION,
        "local_login_enabled": config.AUTH_ENABLED and config.LOCAL_LOGIN_ENABLED,
        "oidc_enabled": config.AUTH_ENABLED and config.OIDC_ENABLED,
        "oidc_provider_name": config.OIDC_PROVIDER_NAME,
        "privacy_mode": config.PRIVACY_MODE,
        "local_llm_model": config.LOCAL_LLM_MODEL,
    }


@app.post("/auth/login")
def login(credentials: Credentials, request: Request):
    _require_auth_enabled()
    _require_local_login()
    _login_rate_limit(request, "login")
    try:
        user = auth.authenticate(credentials.username, credentials.password)
    except auth.AccountLocked as exc:
        _audit("login_locked", None, ip=_client_ip(request))
        raise HTTPException(status_code=429, detail=str(exc), headers={"Retry-After": str(exc.retry_after)})
    except auth.InvalidCredentials:
        shown = credentials.username if _AUDIT_USERNAME_RE.match(credentials.username) else "<invalid>"
        _audit("login_failed", None, username=shown, ip=_client_ip(request))
        raise HTTPException(status_code=401, detail="Invalid username or password")
    _audit("login", user, ip=_client_ip(request))
    return _token_response(user)


@app.post("/auth/register", status_code=201)
def register(credentials: Credentials, request: Request):
    _require_auth_enabled()
    _require_local_login()
    if not config.ALLOW_REGISTRATION:
        raise HTTPException(status_code=403, detail="Registration is disabled. Ask an administrator for an account.")
    _login_rate_limit(request, "register")
    try:
        user = auth.create_user(credentials.username, credentials.password)
    except auth.UserExists as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except auth.AuthError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    _audit("register", user, ip=_client_ip(request))
    return {"username": user.username}


class OidcIdentity(BaseModel):
    """Claims of an identity-provider session that the Streamlit server has already verified."""
    issuer: str = Field(default="", max_length=512)
    subject: str = Field(default="", max_length=512)
    email: str = Field(default="", max_length=320)
    email_verified: bool = False
    name: str = Field(default="", max_length=256)
    issued_at: int = Field(default=0, ge=0)  # `iat` of the ID token (epoch seconds)


@app.post("/auth/oidc/exchange", dependencies=[Depends(require_app_token)])
def oidc_exchange(
    identity: OidcIdentity,
    request: Request,
    x_service_auth: Optional[str] = Header(default=None),
):
    """Turn a single sign-on identity into an API access token.

    Streamlit validates the user's ID token with the identity provider; the API
    trusts that only when the caller proves it is this deployment's own UI by
    presenting the service secret. Never publish this endpoint to the internet
    (Compose keeps the whole API private); the allow-list below still applies.
    """
    _require_auth_enabled()
    if not config.OIDC_ENABLED:
        raise HTTPException(status_code=404, detail="Single sign-on is not enabled")
    if not auth.verify_service_secret(x_service_auth or ""):
        _audit("sso_exchange_rejected", None, ip=_client_ip(request))
        raise HTTPException(status_code=401, detail="Invalid service credentials")
    # Limited per identity-provider account, not per address: in the default
    # setup every request comes from the web app, so an address-keyed bucket
    # would let one refused account lock everyone else out.
    identity_key = hashlib.sha256(f"{identity.issuer}\0{identity.subject}".encode("utf-8")).hexdigest()[:32]
    _enforce_rate_limit("sso", identity_key, config.RATE_LIMIT_SSO_PER_IDENTITY, config.RATE_LIMIT_LOGIN_GLOBAL)
    try:
        user = oidc.provision_user(identity.model_dump())
    except oidc.SsoDenied as exc:
        _audit("sso_denied", None, ip=_client_ip(request), reason=str(exc)[:60].replace(" ", "_"))
        raise HTTPException(status_code=403, detail=str(exc))
    except auth.InvalidCredentials as exc:
        _audit("sso_denied", None, ip=_client_ip(request), reason="disabled")
        raise HTTPException(status_code=403, detail=str(exc))
    _audit("sso_login", user, ip=_client_ip(request))
    return _token_response(user)


class ConsentAcceptance(BaseModel):
    version: str = Field(min_length=1, max_length=64)


class ErasureRequest(BaseModel):
    confirm_username: str = Field(min_length=1, max_length=64)
    password: str = Field(default="", max_length=1024)


@app.get("/privacy/notice")
def privacy_notice():
    """The notice people must accept (public, so it can be read before signing in)."""
    return privacy.notice()


@app.get("/me/consent")
def consent_status(user: Optional[auth.User] = Depends(current_user)):
    _require_auth_enabled()
    version = privacy.notice_version()
    return {
        "required": config.REQUIRE_CONSENT,
        "accepted": auth.get_consent(user.id) == version,
        "version": version,
    }


@app.post("/me/consent")
def accept_consent(acceptance: ConsentAcceptance, user: Optional[auth.User] = Depends(current_user)):
    _require_auth_enabled()
    if acceptance.version != privacy.notice_version():
        raise HTTPException(status_code=409, detail="The privacy notice has changed. Please read the current version.")
    _audit("consent_accepted", user, version=acceptance.version)
    auth.record_consent(user.id, acceptance.version)
    return {"accepted": True, "version": acceptance.version}


@app.get("/me/export")
async def export_my_data(user: Optional[auth.User] = Depends(current_user)):
    """A zip with the user's documents, a manifest and their activity."""
    _require_auth_enabled()
    _enforce_rate_limit("export", user.owner_key, 5, 60)
    await run_in_threadpool(_audit, "export", user)
    spool = await run_in_threadpool(data_rights.build_export, user, UPLOAD_DIR)

    def stream():
        try:
            while True:
                chunk = spool.read(1024 * 1024)
                if not chunk:
                    break
                yield chunk
        finally:
            spool.close()

    stamp = time.strftime("%Y%m%d", time.gmtime())
    return StreamingResponse(
        stream(), media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="healthrag-export-{stamp}.zip"'},
    )


@app.post("/me/erase")
async def erase_my_data(request_body: ErasureRequest, user: Optional[auth.User] = Depends(current_user)):
    """Permanently delete the user's account and every document they uploaded."""
    _require_auth_enabled()
    _enforce_rate_limit("erase", user.owner_key, 5, 60)
    try:
        result = await run_in_threadpool(
            data_rights.erase_account, user, UPLOAD_DIR, request_body.confirm_username, request_body.password,
        )
    except data_rights.ErasureRefused as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except audit.AuditError:
        raise HTTPException(status_code=503, detail="The audit trail is unavailable, so the request was not processed")
    logger.info("Account erased (%d document(s), %d file(s))", result["documents"], result["files"])
    return {"erased": True, **result}


@app.get("/auth/me")
def whoami(user: Optional[auth.User] = Depends(current_user)):
    _require_auth_enabled()
    return {"username": user.username}


@app.post("/auth/password")
def change_password(change: PasswordChange, request: Request, user: Optional[auth.User] = Depends(current_user)):
    """Change the password. All earlier tokens stop working; a fresh one is returned."""
    _require_auth_enabled()
    _login_rate_limit(request, "password")
    try:
        auth.change_password(user, change.current_password, change.new_password)
    except auth.InvalidCredentials as exc:
        _audit("password_change_failed", user)
        raise HTTPException(status_code=401, detail=str(exc))
    except auth.AuthError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    _audit("password_changed", user)
    return _token_response(user)


@app.post("/system1/test", dependencies=[Depends(require_app_token)])
def test_system1_endpoint(req: System1TestRequest, user: Optional[auth.User] = Depends(current_user)):
    """Probe connection to the selected System 1 provider with a non-sensitive sample."""
    from app.system1 import get_system1_adapter, System1AuthError, System1QuotaError, System1Error
    if config.STRICT:
        raise HTTPException(status_code=403, detail="Strict privacy mode: external System 1 services are disabled.")
    _enforce_rate_limit(
        "system1-test",
        user.owner_key if user is not None else _safe_component(req.session_id or "global", "session_id")[:64],  # rate-limit key only; no data access
        config.RATE_LIMIT_SYSTEM1_TEST_PER_SESSION,
        config.RATE_LIMIT_SYSTEM1_TEST_GLOBAL,
    )
    try:
        adapter = get_system1_adapter(req.provider, api_key=req.api_key)
        return adapter.test_connection()
    except System1AuthError as exc:
        raise HTTPException(status_code=401, detail=str(exc))
    except System1QuotaError as exc:
        raise HTTPException(status_code=429, detail=str(exc))
    except System1Error as exc:
        status = exc.status_code if exc.status_code and 400 <= exc.status_code < 600 else 502
        raise HTTPException(status_code=status, detail=str(exc))
    except Exception as exc:
        logger.exception("Unexpected error testing System 1 provider %s", req.provider)
        raise HTTPException(status_code=500, detail=f"Unexpected error testing System 1 connection: {type(exc).__name__}")


def _index_upload(
    temp_path: str,
    final_path: str,
    filename: str,
    session_id: str,
    document_id: str,
    patient_label: str,
    content_sha256: str,
):
    """Blocking half of an upload. Returns (pages, chunks).

    Either the PDF is both indexed and stored, or neither: an index entry
    without its file could never be previewed or fully deleted.
    """
    pages = process_pdf(temp_path, filename, max_pages=MAX_PDF_PAGES)
    chunks = chunk_text(pages)
    if not chunks:
        raise HTTPException(status_code=422, detail="No readable text found in the PDF")
    add_documents(
        chunks, session_id, document_id=document_id,
        patient_label=patient_label, content_sha256=content_sha256,
    )
    try:
        store_upload(temp_path, final_path, session_id, document_id)
    except OSError:
        delete_document_by_id(session_id, document_id)
        raise
    return len(pages), len(chunks)


@app.post("/upload", dependencies=[Depends(require_app_token)])
async def upload_document(
    file: UploadFile = File(...),
    session_id: Optional[str] = Form(None),
    patient_label: str = Form(""),
    user: Optional[auth.User] = Depends(consenting_user),
):
    safe_session = _owner_key(user, session_id)
    filename = _safe_component(file.filename or "", "filename")
    patient_label = (patient_label or "").strip()
    if len(patient_label) > 128:
        raise HTTPException(status_code=400, detail="Patient label must be 128 characters or fewer")
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")
    _enforce_rate_limit(
        "upload", safe_session, config.RATE_LIMIT_UPLOAD_PER_SESSION, config.RATE_LIMIT_UPLOAD_GLOBAL
    )
    if file.size is not None and file.size > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="PDF exceeds the configured upload limit")

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    document_id = uuid.uuid4().hex
    final_path = os.path.join(UPLOAD_DIR, f"{safe_session}_{document_id}_{filename}")
    temp_path = final_path + ".uploading"
    total = 0
    digest = crypto.content_fingerprint()
    try:
        with open(temp_path, "wb") as buffer:
            while True:
                block = await file.read(1024 * 1024)
                if not block:
                    break
                total += len(block)
                if total > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="PDF exceeds the configured upload limit")
                digest.update(block)
                buffer.write(block)

        with open(temp_path, "rb") as uploaded:
            if uploaded.read(5) != b"%PDF-":
                raise HTTPException(status_code=400, detail="File does not have a valid PDF header")

        # The same file twice in one session only duplicates every search hit.
        content_sha256 = digest.hexdigest()
        existing = await run_in_threadpool(find_upload_by_hash, safe_session, content_sha256)
        if existing:
            return {
                "message": "This file is already uploaded in this session",
                "duplicate": True,
                "document_id": existing["document_id"],
                "filename": existing["document_name"],
                "patient_label": existing["patient_label"],
                "chunks": 0,
                "pages_processed": 0,
            }

        await run_in_threadpool(_audit, "upload", user, document_id=document_id)  # file I/O: off the event loop
        # PDF parsing, OCR and embedding are CPU-bound and blocking: run them
        # in a worker thread so the event loop keeps serving other requests.
        page_count, chunk_count = await run_in_threadpool(
            _index_upload, temp_path, final_path, filename, safe_session,
            document_id, patient_label, content_sha256,
        )
        return {
            "message": "Upload processed",
            "duplicate": False,
            "document_id": document_id,
            "filename": filename,
            "patient_label": patient_label.strip() or "unspecified",
            "chunks": chunk_count,
            "pages_processed": page_count,
        }
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except OSError:
        logger.exception("Could not store uploaded PDF (document_id=%s)", document_id)
        raise HTTPException(status_code=500, detail="Could not store the uploaded PDF")
    except Exception:
        logger.exception("Could not process uploaded PDF (document_id=%s)", document_id)
        raise HTTPException(status_code=422, detail="Could not process this PDF")
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        await file.close()


@app.get("/document-pdf", dependencies=[Depends(require_app_token)])
def get_document_pdf(
    document_id: str,
    session_id: Optional[str] = None,
    user: Optional[auth.User] = Depends(consenting_user),
):
    """Serve a PDF by unique upload ID, never by a potentially duplicated filename."""
    safe_session = _owner_key(user, session_id)
    safe_id = _safe_component(document_id, "document_id")
    record = next(
        (item for item in list_document_records(safe_session) if item["document_id"] == safe_id),
        None,
    )
    if record is None or safe_id.startswith("legacy:"):
        raise HTTPException(status_code=404, detail="Document not found")
    filename = record["document_name"]
    pdf_path = upload_path(UPLOAD_DIR, safe_session, safe_id, filename)
    if not os.path.isfile(pdf_path):
        raise HTTPException(status_code=404, detail="PDF file is unavailable")
    try:
        content = read_upload(pdf_path, safe_session, safe_id)
    except crypto.DecryptionError:
        logger.error("Stored PDF could not be decrypted (document_id=%s)", safe_id)
        raise HTTPException(status_code=500, detail="The stored PDF could not be decrypted")
    return Response(
        content,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{filename}"'},
    )


@app.post("/ask", dependencies=[Depends(require_app_token)])
def ask_question_endpoint(req: AskRequest, user: Optional[auth.User] = Depends(consenting_user)):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    session_id = _owner_key(user, req.session_id)
    try:
        enforce_privacy_mode(req.provider, req.system1_enabled)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # Streamlit sends the current turn as the final history item. Remove it
    # before resolving a context-only follow-up, then pass the same clean
    # history to the RAG layer so the current turn is not replayed twice.
    conversation_history = list(req.conversation_history or [])
    if conversation_history:
        last_message = conversation_history[-1]
        if (
            last_message.get("role") == "user"
            and str(last_message.get("content", "")).strip() == question
        ):
            conversation_history = conversation_history[:-1]
    question = _resolve_contextual_followup(question, conversation_history)
    _enforce_rate_limit("ask", session_id, config.RATE_LIMIT_ASK_PER_SESSION, config.RATE_LIMIT_ASK_GLOBAL)
    if req.document_names is not None and len(req.document_names) > 100:
        raise HTTPException(status_code=400, detail="Too many document filters")
    if req.document_ids is not None and len(req.document_ids) > 500:
        raise HTTPException(status_code=400, detail="Too many document filters")

    # Phase 2 Case A: Explicit empty document selection fails closed
    if req.document_ids is not None and len(req.document_ids) == 0:
        return {
            "answer": "No documents are selected. Please select at least one PDF in Chat Context before asking a question.",
            "sources": [],
            "metrics": {"retrieved_chunks": 0},
            "route": "NO_SELECTION",
            "structured_data": {"confidence": "low", "medical_entities": [], "requires_doctor_review": False},
        }
    if req.document_names is not None and len(req.document_names) == 0:
        return {
            "answer": "No documents are selected. Please select at least one PDF in Chat Context before asking a question.",
            "sources": [],
            "metrics": {"retrieved_chunks": 0},
            "route": "NO_SELECTION",
            "structured_data": {"confidence": "low", "medical_entities": [], "requires_doctor_review": False},
        }

    # Missing selection is not permission to search the session/global index.
    if req.document_ids is None and req.document_names is None:
        return {
            "answer": "No documents are selected. Please select at least one PDF in Chat Context before asking a question.",
            "sources": [],
            "metrics": {"retrieved_chunks": 0},
            "route": "NO_SELECTION",
            "structured_data": {"confidence": "low", "medical_entities": [], "requires_doctor_review": False},
        }

    records = list_document_records(session_id)
    if req.document_ids is not None:
        allowed_ids = {record["document_id"] for record in records}
        if any(doc_id not in allowed_ids for doc_id in req.document_ids):
            raise HTTPException(status_code=404, detail="One or more documents were not found in this session")

    patient_label = (req.patient_label or "").strip()
    if asks_about_self(question):
        return self_reference_response()

    asks_multi_record = bool(re.search(r"\b(all|every|across|each|both|summarize\s+all|summarize\s+across)\b", question, re.IGNORECASE))
    selected_docs = req.document_ids if req.document_ids is not None else (req.document_names or [])
    selected_doc_count = len(selected_docs)

    selected_records = [
        record for record in records
        if (req.document_ids and record.get("document_id") in req.document_ids)
        or (req.document_names and record.get("document_name") in req.document_names)
    ]
    patient_in_q = bool(
        patient_mentions(question)
        or re.search(r"\b(?:Mr\.|Ms\.|Mrs\.|Dr\.)\s+[A-Za-z]+\b", question, re.I)
    )
    report_in_q = bool(re.search(r"\b(?:report|accession|reg(?:istration)?\.?)\b\s*(?:id|no|number|#)?\s*[:#-]?\s*[A-Za-z0-9_-]+", question, re.I))
    test_match = re.search(r"\b(hemoglobin|haemoglobin|hgb|hb|platelets?|glucose|cholesterol|potassium|sodium|wbc|rbc|creatinine|calcium|bilirubin|hba1c)\b", question, re.IGNORECASE)

    ambiguous_patient_scope = (
        not patient_label
        and not patient_in_q
        and not report_in_q
        and not asks_multi_record
        and (
            len(selected_records) > 1
            or selected_doc_count > 1
        )
    )
    if ambiguous_patient_scope:
        test_name = "hemoglobin" if (test_match and test_match.group(1).lower() in ["hb", "hgb", "haemoglobin"]) else (test_match.group(1).lower() if test_match else None)
        clarification_msg = (
            f"Which patient's or report's {test_name} level would you like to know?"
            if test_name
            else "These records are labelled for multiple patients or reports. Which patient's or report's records should I use? Select a patient label or restrict the query to one upload record. I will not combine patient records for a single-patient question."
        )
        return {
            "answer": clarification_msg,
            "clarification_required": True,
            "sources": [],
            "metrics": {"retrieved_chunks": 0},
            "route": "CLARIFICATION",
            "structured_data": {"confidence": "low", "medical_entities": [test_name] if test_name else [], "requires_doctor_review": True},
        }
    _audit("ask", user, documents=len(selected_docs), provider=req.provider)
    try:
        return answer_question(
            question, req.provider, req.api_key,
            req.document_names, session_id,
            document_ids=req.document_ids, patient_label=patient_label or None,
            system1_enabled=req.system1_enabled,
            system1_provider=req.system1_provider,
            system1_api_key=req.system1_api_key or None,
            system1_threshold=req.system1_threshold,
            conversation_history=conversation_history,
            report_id=req.report_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except crypto.DecryptionError:
        logger.error("Stored records could not be decrypted while answering a question")
        raise HTTPException(status_code=500, detail="Stored records could not be decrypted (check DATA_ENCRYPTION_KEYS)")
    except Exception as exc:
        if is_provider_auth_error(exc):
            logger.warning("System 2 provider %s rejected the API key or access", req.provider)
            raise HTTPException(
                status_code=401,
                detail=(
                    f"The {req.provider} API rejected the System 2 API key or account access. "
                    "Check the key, the account's model access and billing."
                ),
            )
        # Log the exception type and traceback only; the request body holds
        # API keys and health questions, so it is never logged.
        # Strict mode logs no traceback: provider errors can quote the prompt, which holds patient text.
        logger.error("Question could not be processed (provider=%s, error=%s)", req.provider, type(exc).__name__,
                     exc_info=not config.STRICT)
        raise HTTPException(
            status_code=502,
            detail=(
                "Question could not be processed. The selected System 2 provider may have rejected the "
                f"request ({type(exc).__name__}); check the API key, model access and quota."
            ),
        )


@app.get("/documents", dependencies=[Depends(require_app_token)])
def get_documents(session_id: Optional[str] = None, user: Optional[auth.User] = Depends(consenting_user)):
    safe_session = _owner_key(user, session_id)
    return {"documents": list_documents(safe_session), "records": list_document_records(safe_session)}


@app.delete("/documents/{document_id}", dependencies=[Depends(require_app_token)])
def delete_document_endpoint(
    document_id: str,
    session_id: Optional[str] = None,
    user: Optional[auth.User] = Depends(consenting_user),
):
    """Delete one upload (indexed chunks and stored PDF) from this session only."""
    safe_session = _owner_key(user, session_id)
    if document_id.startswith("legacy:"):
        raise HTTPException(
            status_code=400,
            detail="Uploads indexed before document IDs existed cannot be deleted individually.",
        )
    safe_id = _safe_component(document_id, "document_id")
    _audit("delete", user, document_id=safe_id)  # recorded first: a deletion that cannot be logged must not happen
    result = delete_upload(UPLOAD_DIR, safe_session, safe_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Document not found")
    logger.info("Deleted upload document_id=%s (%d file(s))", safe_id, result["files_removed"])
    return {"message": "Document deleted", **result}
