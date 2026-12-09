"""Central runtime configuration, read once from the environment (.env supported).

Provider API keys are NOT read here: the app accepts keys per request from the UI
and never uses server-side keys for answering questions.
"""
import logging
import os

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
