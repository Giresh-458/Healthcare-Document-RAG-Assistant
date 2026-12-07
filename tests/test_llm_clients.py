"""Offline checks of the System 2 client configuration (no network calls).

These inspect the request each LangChain client would send; they do not prove
the provider accepts it. Live behaviour must be checked with real keys.
"""
import pytest
from langchain_core.messages import HumanMessage

from app import config
from app.rag import LLM_MAX_RETRIES, get_llm


def test_openai_client_uses_configured_model_and_omits_temperature():
    chat = get_llm("openai", "sk-test-not-a-real-key")
    assert chat.model_name == config.OPENAI_CHAT_MODEL
    assert chat.temperature is None
    assert chat.max_retries == LLM_MAX_RETRIES
    payload = chat._get_request_payload([HumanMessage(content="hi")])
    assert payload["model"] == config.OPENAI_CHAT_MODEL
    # OpenAI's GPT-6 migration guide: omit temperature on Chat Completions.
    assert "temperature" not in payload


def test_gemini_client_uses_configured_model_and_omits_temperature():
    chat = get_llm("gemini", "test-not-a-real-key")
    assert chat.model == config.GEMINI_CHAT_MODEL
    assert chat.temperature is None
    request = chat._prepare_request([HumanMessage(content="hi")])
    assert request["model"] == config.GEMINI_CHAT_MODEL
    # Gemini 3.6+ deprecates sampling parameters.
    assert getattr(request["config"], "temperature", None) is None
    # Google lists candidate count as unsupported on Gemini 3 and 4.
    assert getattr(request["config"], "candidate_count", None) is None


def test_gemini_structured_output_request_omits_candidate_count():
    from app.schemas import MedicalAnswer

    chat = get_llm("gemini", "test-not-a-real-key")
    structured = chat.with_structured_output(MedicalAnswer)
    # The structured-output runnable binds kwargs onto the same chat model.
    bound = structured.first if hasattr(structured, "first") else structured
    # ls_* kwargs are LangChain tracing metadata, removed before the request is built.
    kwargs = {k: v for k, v in getattr(bound, "kwargs", {}).items() if not k.startswith("ls_")}
    assert "response_json_schema" in kwargs  # structured output is really bound
    request = chat._prepare_request([HumanMessage(content="hi")], **kwargs)
    assert getattr(request["config"], "candidate_count", None) is None
    assert getattr(request["config"], "response_json_schema", None) is not None


def test_router_reraises_provider_auth_errors_but_tolerates_others():
    from unittest.mock import MagicMock

    from app.query_router import QueryRouter

    class FakeAuthError(Exception):
        status_code = 401

    chat = MagicMock()
    chat.invoke.side_effect = FakeAuthError("invalid key")
    with pytest.raises(FakeAuthError):
        QueryRouter.classify("What is the hemoglobin?", chat)

    chat.invoke.side_effect = RuntimeError("transient")
    assert QueryRouter.classify("What is the hemoglobin?", chat) == "FACTOID"


def test_provider_status_code_follows_wrapped_exceptions():
    from app.llm_errors import is_provider_auth_error, provider_status_code

    class GenaiLike(Exception):
        code = 403

    try:
        try:
            raise GenaiLike("denied")
        except GenaiLike as inner:
            raise RuntimeError("wrapped") from inner
    except RuntimeError as outer:
        assert provider_status_code(outer) == 403
        assert is_provider_auth_error(outer)
    assert not is_provider_auth_error(ValueError("no status"))


def test_groq_client_uses_configured_model():
    chat = get_llm("groq", "gsk-test-not-a-real-key")
    assert chat.model_name == config.GROQ_CHAT_MODEL
    # langchain-groq maps temperature=0 to 1e-08 itself.
    assert chat.temperature <= 1e-8
    assert chat.max_retries == LLM_MAX_RETRIES


@pytest.mark.parametrize("provider", ["groq", "gemini", "openai"])
def test_blank_key_is_rejected_before_any_client_is_built(provider):
    with pytest.raises(ValueError, match="API key"):
        get_llm(provider, "   ")


def test_unknown_provider_is_rejected():
    with pytest.raises(ValueError, match="Unsupported"):
        get_llm("other", "key")
