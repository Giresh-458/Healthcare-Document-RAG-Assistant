"""Central runtime configuration, read once from the environment (.env supported).

Provider API keys are NOT read here: the app accepts keys per request from the UI
and never uses server-side keys for answering questions.
"""
import base64
import binascii
import ipaddress
import logging
import os
from urllib.parse import urlparse

os.environ["USE_TF"] = "0"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


def _int_env(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer, got {raw!r}") from exc
    if value < minimum:
        raise RuntimeError(f"{name} must be >= {minimum}, got {value}")
    return value


# System 2 answer models (override per deployment). Defaults were checked
# against each provider's model/deprecation pages on 2026-12-06:
# - Groq lists openai/gpt-oss-120b as a production model.
# - Gemini 1.5 models are shut down; gemini-3.8-flash is stable with no
#   announced shutdown date.
# - OpenAI lists gpt-4o-mini for shutdown on 2027-01-14 with gpt-6-luna as
#   the recommended replacement.
GROQ_CHAT_MODEL = os.getenv("GROQ_CHAT_MODEL", "openai/gpt-oss-120b").strip()
GEMINI_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.8-flash").strip()
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-6-luna").strip()
# Per-call timeout for System 2 LLM requests, so a hung provider cannot hold a worker.
LLM_TIMEOUT_SECONDS = _int_env("LLM_TIMEOUT_SECONDS", 60)

# Chunking Config
CHUNK_SIZE = _int_env("CHUNK_SIZE", 800)
CHUNK_OVERLAP = _int_env("CHUNK_OVERLAP", 100, minimum=0)
if CHUNK_OVERLAP >= CHUNK_SIZE:
    raise RuntimeError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")

# Retrieval Config
TOP_K = _int_env("TOP_K", 4)

# Load the embedding model in the background when the API starts, so the first
# upload or question does not wait for it (and hit a client timeout).
WARMUP_EMBEDDINGS = os.getenv("WARMUP_EMBEDDINGS", "true").strip().lower() == "true"

# OCR Config
OCR_ENABLED = os.getenv("OCR_ENABLED", "true").strip().lower() == "true"
TESSERACT_CMD = os.getenv("TESSERACT_CMD", "tesseract")

# Storage locations (relative paths resolve against the working directory).
DATA_DIR = os.getenv("DATA_DIR", "data")
CHROMA_DIR = os.getenv("CHROMA_DIR", os.path.join(DATA_DIR, "chroma"))
METRICS_DIR = os.getenv("METRICS_DIR", os.path.join(DATA_DIR, "metrics"))

# Data retention: delete uploads (PDF files and indexed chunks) older than this
# many days. 0 disables automatic deletion.
RETENTION_DAYS = _int_env("RETENTION_DAYS", 0, minimum=0)
# Rotate metrics_log.jsonl when it exceeds this size (one previous file kept).
METRICS_MAX_BYTES = _int_env("METRICS_MAX_BYTES", 5 * 1024 * 1024)

# Rate limits (requests per minute; 0 disables a limit). Per-session limits
# apply to one browser session; global limits cap all sessions together.
RATE_LIMIT_ASK_PER_SESSION = _int_env("RATE_LIMIT_ASK_PER_SESSION", 10, minimum=0)
RATE_LIMIT_ASK_GLOBAL = _int_env("RATE_LIMIT_ASK_GLOBAL", 120, minimum=0)
RATE_LIMIT_UPLOAD_PER_SESSION = _int_env("RATE_LIMIT_UPLOAD_PER_SESSION", 20, minimum=0)
RATE_LIMIT_UPLOAD_GLOBAL = _int_env("RATE_LIMIT_UPLOAD_GLOBAL", 120, minimum=0)
RATE_LIMIT_SYSTEM1_TEST_PER_SESSION = _int_env("RATE_LIMIT_SYSTEM1_TEST_PER_SESSION", 5, minimum=0)
RATE_LIMIT_SYSTEM1_TEST_GLOBAL = _int_env("RATE_LIMIT_SYSTEM1_TEST_GLOBAL", 30, minimum=0)

# ── Authentication ─────────────────────────────────────────────────────────
# Off by default, so the app opens straight away (public demo, local use with
# synthetic data). Set AUTH_ENABLED=true for any deployment other people can reach:
# every data endpoint then needs a signed-in user and documents belong to that
# user, not to a client-chosen session ID. docker-compose.yml turns it on, and
# strict privacy mode requires it.
def _bool_env(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


AUTH_ENABLED = _bool_env("AUTH_ENABLED", False)
# Signs access tokens. At least 32 characters. When unset, a random key is
# generated once and kept in DATA_DIR/.auth_secret (fine for one instance).
AUTH_SECRET_KEY = os.getenv("AUTH_SECRET_KEY", "").strip()
AUTH_TOKEN_TTL_HOURS = _int_env("AUTH_TOKEN_TTL_HOURS", 8)
AUTH_DB_PATH = os.getenv("AUTH_DB_PATH", os.path.join(DATA_DIR, "auth.db"))
AUTH_MIN_PASSWORD_LENGTH = _int_env("AUTH_MIN_PASSWORD_LENGTH", 12, minimum=8)
AUTH_MAX_FAILED_ATTEMPTS = _int_env("AUTH_MAX_FAILED_ATTEMPTS", 5)
AUTH_LOCKOUT_MINUTES = _int_env("AUTH_LOCKOUT_MINUTES", 15)
# Self-service sign-up. Off by default: create users with the CLI or the
# bootstrap variables below.
ALLOW_REGISTRATION = _bool_env("ALLOW_REGISTRATION", False)
# Creates this user at start-up when no user exists yet (first-run setup).
AUTH_BOOTSTRAP_USERNAME = os.getenv("AUTH_BOOTSTRAP_USERNAME", "").strip()
AUTH_BOOTSTRAP_PASSWORD = os.getenv("AUTH_BOOTSTRAP_PASSWORD", "")
RATE_LIMIT_LOGIN_PER_IP = _int_env("RATE_LIMIT_LOGIN_PER_IP", 20, minimum=0)
RATE_LIMIT_LOGIN_GLOBAL = _int_env("RATE_LIMIT_LOGIN_GLOBAL", 200, minimum=0)
if AUTH_SECRET_KEY and len(AUTH_SECRET_KEY) < 32:
    raise RuntimeError("AUTH_SECRET_KEY must be at least 32 characters")

# ── Single sign-on (OpenID Connect) ────────────────────────────────────────
def _csv_env(name: str) -> tuple:
    return tuple(item.strip().lower() for item in os.getenv(name, "").split(",") if item.strip())


# Sign in through an existing identity provider (Microsoft Entra ID, Google,
# Okta, Keycloak, ...) instead of, or besides, local passwords.
OIDC_ENABLED = _bool_env("OIDC_ENABLED", False)
OIDC_PROVIDER_NAME = os.getenv("OIDC_PROVIDER_NAME", "").strip() or "SSO"
# The issuer URL; discovery is read from <issuer>/.well-known/openid-configuration
# and the token's `iss` claim must equal it.
OIDC_ISSUER = os.getenv("OIDC_ISSUER", "").strip().rstrip("/")
OIDC_CLIENT_ID = os.getenv("OIDC_CLIENT_ID", "").strip()
OIDC_CLIENT_SECRET = os.getenv("OIDC_CLIENT_SECRET", "").strip()
# Must be https://<your host>/oauth2callback (http only for localhost).
OIDC_REDIRECT_URI = os.getenv("OIDC_REDIRECT_URI", "").strip()
# Signs the sign-in cookie (32+ random characters).
OIDC_COOKIE_SECRET = os.getenv("OIDC_COOKIE_SECRET", "").strip()
OIDC_SCOPES = os.getenv("OIDC_SCOPES", "openid email profile").strip()
# Who may sign in. Fail closed: with none of these set, nobody is let in.
OIDC_ALLOWED_EMAIL_DOMAINS = _csv_env("OIDC_ALLOWED_EMAIL_DOMAINS")
OIDC_ALLOWED_EMAILS = _csv_env("OIDC_ALLOWED_EMAILS")
# Explicitly allow every account the identity provider can authenticate. Only
# safe when the provider itself is restricted to your organisation.
OIDC_ALLOW_ANY_USER = _bool_env("OIDC_ALLOW_ANY_USER", False)
# Some providers (Microsoft Entra ID) do not send email_verified.
OIDC_REQUIRE_EMAIL_VERIFIED = _bool_env("OIDC_REQUIRE_EMAIL_VERIFIED", True)
# false: password sign-in and registration are refused; SSO is the only way in.
LOCAL_LOGIN_ENABLED = _bool_env("LOCAL_LOGIN_ENABLED", True)
# How long a single sign-on session may last. Streamlit keeps its sign-in cookie
# for 30 days and does not ask the provider again, so the age of the ID token
# (its `iat` claim) is checked here instead: after this many hours the user must
# sign in at the provider again, which is when removal there takes effect.
OIDC_MAX_SESSION_HOURS = _int_env("OIDC_MAX_SESSION_HOURS", 8)
# Sign-in exchanges per minute for one identity-provider account (not per address).
RATE_LIMIT_SSO_PER_IDENTITY = _int_env("RATE_LIMIT_SSO_PER_IDENTITY", 10, minimum=0)


def _is_secure_url(url: str) -> bool:
    """https, or plain http only to the loopback host itself (local testing)."""
    parsed = urlparse(url)
    if parsed.scheme == "https":
        return bool(parsed.hostname)
    return parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}


if OIDC_ENABLED:
    if not AUTH_ENABLED:
        raise RuntimeError("OIDC_ENABLED requires AUTH_ENABLED=true")
    _missing = [
        name for name, value in (
            ("OIDC_ISSUER", OIDC_ISSUER), ("OIDC_CLIENT_ID", OIDC_CLIENT_ID),
            ("OIDC_CLIENT_SECRET", OIDC_CLIENT_SECRET), ("OIDC_REDIRECT_URI", OIDC_REDIRECT_URI),
            ("OIDC_COOKIE_SECRET", OIDC_COOKIE_SECRET),
        ) if not value
    ]
    if _missing:
        raise RuntimeError("OIDC_ENABLED is true but these settings are missing: " + ", ".join(_missing))
    if not _is_secure_url(OIDC_ISSUER):
        raise RuntimeError("OIDC_ISSUER must be an https:// URL (http:// is allowed only for localhost)")
    if not _is_secure_url(OIDC_REDIRECT_URI):
        raise RuntimeError("OIDC_REDIRECT_URI must be an https:// URL (http:// is allowed only for localhost)")
    if not urlparse(OIDC_REDIRECT_URI).path.endswith("/oauth2callback"):
        raise RuntimeError("OIDC_REDIRECT_URI must end with /oauth2callback")
    if OIDC_ALLOW_ANY_USER and (OIDC_ALLOWED_EMAIL_DOMAINS or OIDC_ALLOWED_EMAILS):
        raise RuntimeError(
            "OIDC_ALLOW_ANY_USER=true conflicts with OIDC_ALLOWED_EMAIL_DOMAINS / OIDC_ALLOWED_EMAILS: "
            "choose one (an allow-list, or everyone the provider authenticates)"
        )
    if not AUTH_SECRET_KEY:
        raise RuntimeError(
            "OIDC_ENABLED requires AUTH_SECRET_KEY (32+ characters), identical for the web app and the API: "
            "it also authenticates the web app to the API's sign-in exchange"
        )
    if len(OIDC_COOKIE_SECRET) < 32:
        raise RuntimeError("OIDC_COOKIE_SECRET must be at least 32 characters")
if AUTH_ENABLED and not OIDC_ENABLED and not LOCAL_LOGIN_ENABLED:
    # Would leave nobody able to sign in.
    raise RuntimeError("LOCAL_LOGIN_ENABLED=false requires OIDC_ENABLED=true")

LOG_LEVEL_NAME = os.getenv("LOG_LEVEL", "INFO").strip().upper()

# Tamper-evident audit trail (see app/audit.py).
AUDIT_DB_PATH = os.getenv("AUDIT_DB_PATH", os.path.join(DATA_DIR, "audit.db"))

# ── Encryption at rest ─────────────────────────────────────────────────────
def parse_encryption_keys(raw: str) -> tuple:
    """Base64 keys separated by commas or new lines; each must be exactly 32 bytes."""
    keys = []
    for item in raw.replace("\n", ",").split(","):
        item = item.strip()
        if not item:
            continue
        try:
            key = base64.urlsafe_b64decode(item + "=" * (-len(item) % 4))
        except (ValueError, binascii.Error):
            raise RuntimeError("DATA_ENCRYPTION_KEYS must contain base64-encoded keys")
        if len(key) != 32:
            raise RuntimeError(
                "Each key in DATA_ENCRYPTION_KEYS must decode to exactly 32 bytes "
                "(create one with: python -m app.crypto generate-key)"
            )
        keys.append(key)
    return tuple(keys)


def _read_key_file(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read()
    except OSError as exc:
        raise RuntimeError(f"DATA_ENCRYPTION_KEYS_FILE could not be read: {exc}")


# Encrypts uploaded PDFs and the stored text. The FIRST key encrypts; any others
# only decrypt older data (key rotation: add the new key first, run
# `python -m app.rekey`, then remove the old one). A file (for Docker/Kubernetes
# secrets) is read instead of the variable when DATA_ENCRYPTION_KEYS_FILE is set.
_keys_file = os.getenv("DATA_ENCRYPTION_KEYS_FILE", "").strip()
DATA_ENCRYPTION_KEYS = parse_encryption_keys(_read_key_file(_keys_file) if _keys_file else os.getenv("DATA_ENCRYPTION_KEYS", ""))
# While encryption is on, stored values that are not encrypted are refused: a plain value
# there is either forged or left over from before encryption. Set this to true ONLY while
# migrating older data (`python -m app.rekey` can always read it); never in strict mode.
DATA_ENCRYPTION_ALLOW_PLAINTEXT = _bool_env("DATA_ENCRYPTION_ALLOW_PLAINTEXT", False)

# Keys that sign the audit trail (same format as the data keys). The first signs new entries;
# older ones stay configured so earlier entries still verify. Keep them OUTSIDE the data
# directory and separate from the data keys. Without them the trail is signed with a key
# derived from AUTH_SECRET_KEY, which cannot be rotated without breaking verification.
_audit_keys_file = os.getenv("AUDIT_KEYS_FILE", "").strip()
AUDIT_KEYS = parse_encryption_keys(_read_key_file(_audit_keys_file) if _audit_keys_file else os.getenv("AUDIT_KEYS", ""))

# ── Privacy mode ───────────────────────────────────────────────────────────
# "strict" is for deployments that handle real patient data. It fails closed:
# patient text can only go to a model server you run yourself, nothing is sent
# to third-party services, and the app refuses to start unless the safeguards
# listed in docs/PRIVACY_AND_COMPLIANCE.md are configured.
PRIVACY_MODE = os.getenv("PRIVACY_MODE", "standard").strip().lower()
if PRIVACY_MODE not in {"standard", "strict"}:
    raise RuntimeError("PRIVACY_MODE must be 'standard' or 'strict'")
STRICT = PRIVACY_MODE == "strict"

# A model server you operate that speaks the OpenAI chat API (Ollama, vLLM,
# llama.cpp server, LM Studio, ...). Ollama's default address is used as the default.
LOCAL_LLM_BASE_URL = os.getenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:11434/v1").strip().rstrip("/")
LOCAL_LLM_MODEL = os.getenv("LOCAL_LLM_MODEL", "").strip()
LOCAL_LLM_API_KEY = os.getenv("LOCAL_LLM_API_KEY", "").strip()
LOCAL_LLM_TIMEOUT_SECONDS = _int_env("LOCAL_LLM_TIMEOUT_SECONDS", 180)
# Allow a model server on a public host name. Off by default so "local" cannot
# be pointed at a hosted service by mistake.
LOCAL_LLM_ALLOW_REMOTE = _bool_env("LOCAL_LLM_ALLOW_REMOTE", False)

# No telemetry from the libraries we use, in any mode.
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
if STRICT:
    # The embedding model must already be on disk (the Docker image bakes it in).
    os.environ.setdefault("HF_HUB_OFFLINE", "1")


def is_internal_host(hostname) -> bool:
    """Loopback, private-network addresses, and single-label or .internal/.local/.lan names."""
    if not hostname:
        return False
    host = hostname.strip("[]").lower()
    if host == "localhost":
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return "." not in host or host.endswith((".internal", ".local", ".lan", ".svc", ".cluster.local"))
    return address.is_private or address.is_loopback or address.is_link_local


def validate_local_llm_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise RuntimeError("LOCAL_LLM_BASE_URL must be an http(s) URL, e.g. http://127.0.0.1:11434/v1")
    if not LOCAL_LLM_ALLOW_REMOTE and not is_internal_host(parsed.hostname):
        raise RuntimeError(
            f"LOCAL_LLM_BASE_URL points at {parsed.hostname}, which is not a loopback, private-network or "
            "single-label host name. Use a model server on your own network, or set LOCAL_LLM_ALLOW_REMOTE=true "
            "if you are sure that host is under your control."
        )


# Who runs the service, and who people can contact about their data (shown in the privacy notice).
ORGANISATION_NAME = os.getenv("ORGANISATION_NAME", "").strip() or "the organisation that operates this service"
PRIVACY_CONTACT = os.getenv("PRIVACY_CONTACT", "").strip()
# Replace the built-in notice template with your own text (a file path).
PRIVACY_NOTICE_FILE = os.getenv("PRIVACY_NOTICE_FILE", "").strip()
# Users must accept the current notice before using the service (needs accounts).
REQUIRE_CONSENT = _bool_env("REQUIRE_CONSENT", STRICT)

if STRICT:
    _strict_problems = []
    if not PRIVACY_CONTACT:
        _strict_problems.append("PRIVACY_CONTACT must give people a way to contact you about their data")
    if not REQUIRE_CONSENT:
        _strict_problems.append("REQUIRE_CONSENT must stay true")
    if not AUTH_ENABLED:
        _strict_problems.append("AUTH_ENABLED must be true")
    if not LOCAL_LLM_MODEL:
        _strict_problems.append("LOCAL_LLM_MODEL must name the model your server runs")
    if RETENTION_DAYS <= 0:
        _strict_problems.append("RETENTION_DAYS must be greater than 0 (decide how long records are kept)")
    if not DATA_ENCRYPTION_KEYS:
        _strict_problems.append("DATA_ENCRYPTION_KEYS must hold an encryption key (python -m app.crypto generate-key)")
    if DATA_ENCRYPTION_ALLOW_PLAINTEXT:
        _strict_problems.append("DATA_ENCRYPTION_ALLOW_PLAINTEXT must not be set")
    if not AUDIT_KEYS:
        _strict_problems.append("AUDIT_KEYS must hold a key that signs the audit trail, kept outside the data directory")
    if not AUTH_SECRET_KEY:
        _strict_problems.append("AUTH_SECRET_KEY must be set explicitly (a generated key would sit next to the data)")
    if LOG_LEVEL_NAME == "DEBUG":
        _strict_problems.append("LOG_LEVEL must not be DEBUG")
    if _strict_problems:
        raise RuntimeError("PRIVACY_MODE=strict is not satisfied: " + "; ".join(_strict_problems))
    validate_local_llm_url(LOCAL_LLM_BASE_URL)

# Logging
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").strip().upper()


def configure_logging() -> None:
    """Configure root logging once; safe to call more than once."""
    level = getattr(logging, LOG_LEVEL, logging.INFO)
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    else:
        root.setLevel(level)
