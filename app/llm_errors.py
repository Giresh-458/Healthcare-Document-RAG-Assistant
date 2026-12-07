"""Classify System 2 provider exceptions without importing every provider SDK.

openai/groq SDK errors expose ``status_code``; google-genai errors expose
``code``. LangChain may wrap them, so the exception chain is inspected too.
"""
from typing import Optional

_AUTH_STATUSES = {401, 403}


def provider_status_code(exc: Optional[BaseException], max_depth: int = 5) -> Optional[int]:
    """Return the first HTTP status code found on the exception or its causes."""
    depth = 0
    while exc is not None and depth < max_depth:
        for attr in ("status_code", "code"):
            value = getattr(exc, attr, None)
            if isinstance(value, int) and 100 <= value <= 599:
                return value
        exc = exc.__cause__ or exc.__context__
        depth += 1
    return None


def is_provider_auth_error(exc: BaseException) -> bool:
    """True when a provider rejected the API key or access (HTTP 401/403)."""
    return provider_status_code(exc) in _AUTH_STATUSES
