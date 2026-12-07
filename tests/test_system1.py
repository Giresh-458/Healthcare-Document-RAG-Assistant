"""Unit tests for System 1 decision adapters, endpoint security, and response validation."""
import pytest
import httpx
from unittest.mock import MagicMock

from app.system1 import (
    CodivAdapter,
    JevModelAdapter,
    LayaAdapter,
    get_system1_adapter,
    format_evidence_state,
    evaluate_evidence_sufficiency,
    validate_endpoint,
    ALLOWED_SYSTEM1_ENDPOINTS,
    System1SecurityError,
    System1Error,
    System1AuthError,
    System1QuotaError,
    System1ValidationError,
    System1ConnectionError,
    SYSTEM1_PROVIDERS,
    DECISION_QUESTION_KEY,
    NOUL_CRITERIA_TRUE,
    NOUL_CRITERIA_FALSE,
)


# ─────────────────────────────────────────────────────────────────────────────
# 1. ENDPOINT SECURITY ALLOWLIST TESTS (ISSUE 4)
# ─────────────────────────────────────────────────────────────────────────────

def test_validate_endpoint_allows_verified_providers():
    """Verify all legitimate provider endpoints pass allowlist validation."""
    for ep in ALLOWED_SYSTEM1_ENDPOINTS:
        assert validate_endpoint(ep) == ep


def test_validate_endpoint_rejects_untrusted_urls():
    """Prove that an untrusted endpoint cannot receive requests or keys."""
    untrusted_urls = [
        "https://evil.attacker.com/steal-key",
        "http://api.codiv.ai/v1/systemone",  # Non-HTTPS
        "https://jevmodel.app.attacker.com/api/v1/systemone",
        "https://unknown-service.com/v1",
        "file:///etc/passwd",
    ]
    for bad_url in untrusted_urls:
        with pytest.raises(System1SecurityError, match="Untrusted System 1 endpoint"):
            validate_endpoint(bad_url)


def test_adapter_rejects_untrusted_endpoint_override():
    """Verify BaseSystem1Adapter constructor refuses to initialize with untrusted endpoint."""
    with pytest.raises(System1SecurityError, match="Untrusted System 1 endpoint"):
        CodivAdapter(api_key="secret-key-123", endpoint="https://attacker.com/capture")

    with pytest.raises(System1SecurityError, match="Untrusted System 1 endpoint"):
        JevModelAdapter(api_key="secret-key-123", endpoint="https://evil.site/api")


# ─────────────────────────────────────────────────────────────────────────────
# 2. JEVMODEL ADAPTER TESTS (ISSUE 2 - OFFICIAL DOCUMENTED SCHEMA)
# ─────────────────────────────────────────────────────────────────────────────

def test_jevmodel_adapter_endpoint():
    """Verify JevModel endpoint is https://jevmodel.app/api/v1/systemone."""
    jev = JevModelAdapter(api_key="test-key")
    assert jev.default_endpoint == "https://jevmodel.app/api/v1/systemone"
    assert jev.endpoint == "https://jevmodel.app/api/v1/systemone"


def test_jevmodel_payload_omits_model_and_includes_noul_criteria():
    """Verify JevModel payload does NOT send model and includes true/false criteria for noul."""
    jev = JevModelAdapter(api_key="test-key")
    payload = jev.build_payload("Test patient report state.")

    # Model is fixed on server; must NOT be present in request
    assert "model" not in payload

    # State must be present
    assert payload["state"] == "Test patient report state."

    # Question must be noul with criteria
    q = payload["questions"][DECISION_QUESTION_KEY]
    assert q["type"] == "noul"
    assert "criteria" in q
    assert q["criteria"]["true"] == NOUL_CRITERIA_TRUE
    assert q["criteria"]["false"] == NOUL_CRITERIA_FALSE


def test_jevmodel_parse_response_nested_under_data_answers():
    """Verify JevModel response parser extracts answers nested under data.answers."""
    raw_response = {
        "status": "success",
        "data": {
            "model": "typesafe/jev-1.13",
            "answers": {
                "is_sufficient": {
                    "type": "noul",
                    "noul": 0.912,
                    "confidence": 0.95,
                }
            }
        }
    }
    jev = JevModelAdapter(api_key="test-key")
    prob, model_name, ans_dict = jev.parse_response(raw_response)
    assert prob == 0.912
    assert model_name == "typesafe/jev-1.13"
    assert ans_dict["type"] == "noul"


def test_jevmodel_parse_response_missing_data_answers():
    """Verify JevModel raises validation error if data.answers is missing."""
    jev = JevModelAdapter(api_key="test-key")
    with pytest.raises(System1ValidationError, match="Missing answers in JevModel response"):
        jev.parse_response({"status": "success", "data": {}})


# ─────────────────────────────────────────────────────────────────────────────
# 3. LAYA STUDIO ADAPTER TESTS (ISSUE 5 - AUTOMATIC ROUTING & ACTUAL MODEL)
# ─────────────────────────────────────────────────────────────────────────────

def test_laya_adapter_automatic_routing_omits_model():
    """Verify Laya adapter omits model parameter to trigger automatic language routing."""
    laya = LayaAdapter(api_key="test-key")
    assert laya.default_endpoint == "https://api.laya.studio/v1/systemone"
    payload = laya.build_payload("Clinical notes state.")

    # Model is omitted for automatic routing
    assert "model" not in payload
    assert payload["state"] == "Clinical notes state."
    assert payload["questions"][DECISION_QUESTION_KEY]["type"] == "noul"


def test_laya_parse_response_records_actual_model_returned():
    """Verify Laya records the actual model returned by the router rather than a hardcoded claim."""
    raw_response = {
        "model": "laya-modernbert-en-v1",  # Actual returned checkpoint
        "answers": {
            "is_sufficient": {
                "type": "noul",
                "noul": 0.88,
            }
        }
    }
    laya = LayaAdapter(api_key="test-key")
    prob, reported_model, ans_dict = laya.parse_response(raw_response)
    assert prob == 0.88
    assert reported_model == "laya-modernbert-en-v1"


# ─────────────────────────────────────────────────────────────────────────────
# 4. CODIV / OPENJEV ADAPTER TESTS
# ─────────────────────────────────────────────────────────────────────────────

def test_codiv_adapter_metadata_and_payload():
    """Verify Codiv adapter targets https://api.codiv.ai/v1/systemone with openjev-latest."""
    codiv = CodivAdapter(api_key="test-key")
    assert codiv.default_endpoint == "https://api.codiv.ai/v1/systemone"
    payload = codiv.build_payload("Lab report state.")
    assert payload["model"] == "openjev-latest"
    assert payload["questions"][DECISION_QUESTION_KEY]["type"] == "noul"


def test_codiv_parse_response_root_answers():
    """Verify Codiv parses root answers object."""
    raw = {
        "model": "openjev-latest",
        "answers": {
            "is_sufficient": {
                "type": "noul",
                "noul": 0.95,
            }
        }
    }
    codiv = CodivAdapter(api_key="test-key")
    prob, model_name, ans = codiv.parse_response(raw)
    assert prob == 0.95
    assert model_name == "openjev-latest"


# ─────────────────────────────────────────────────────────────────────────────
# 5. ERROR HANDLING & HTTP PROTOCOL TESTS
# ─────────────────────────────────────────────────────────────────────────────

def test_auth_error_on_missing_key():
    """Verify adapter raises System1AuthError when key is empty or whitespace."""
    with pytest.raises(System1AuthError, match="No API key provided"):
        CodivAdapter(api_key="")._build_headers()

    with pytest.raises(System1AuthError, match="No API key provided"):
        CodivAdapter(api_key="   ")._build_headers()


def test_http_401_maps_to_auth_error(monkeypatch):
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 401
    mock_resp.text = "Unauthorized"
    monkeypatch.setattr(httpx.Client, "post", lambda self, *args, **kwargs: mock_resp)

    adapter = CodivAdapter(api_key="invalid-key")
    with pytest.raises(System1AuthError, match="Authentication failed"):
        adapter.evaluate_state("test", max_retries=0)


def test_http_429_maps_to_quota_error(monkeypatch):
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 429
    mock_resp.headers = {}
    mock_resp.text = "Rate limit reached"
    monkeypatch.setattr(httpx.Client, "post", lambda self, *args, **kwargs: mock_resp)

    adapter = JevModelAdapter(api_key="valid-key")
    with pytest.raises(System1QuotaError, match="Rate limit reached"):
        adapter.evaluate_state("test", max_retries=0)


def test_http_529_maps_to_quota_overload(monkeypatch):
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 529
    mock_resp.headers = {"Retry-After": "1"}
    mock_resp.text = '{"error": "overloaded_error"}'
    monkeypatch.setattr(httpx.Client, "post", lambda self, *args, **kwargs: mock_resp)

    adapter = CodivAdapter(api_key="valid-key")
    with pytest.raises(System1QuotaError, match="Service is at capacity"):
        adapter.evaluate_state("test", max_retries=0)


def test_http_500_maps_to_system1_error(monkeypatch):
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 500
    mock_resp.text = "Internal error"
    monkeypatch.setattr(httpx.Client, "post", lambda self, *args, **kwargs: mock_resp)

    adapter = LayaAdapter(api_key="valid-key")
    with pytest.raises(System1Error, match="service error"):
        adapter.evaluate_state("test", max_retries=0)


def test_http_network_timeout_maps_to_connection_error(monkeypatch):
    def raise_timeout(*args, **kwargs):
        raise httpx.TimeoutException("Read timed out")

    monkeypatch.setattr(httpx.Client, "post", raise_timeout)
    adapter = CodivAdapter(api_key="valid-key")
    with pytest.raises(System1ConnectionError, match="Could not connect"):
        adapter.evaluate_state("test", max_retries=0)


# ─────────────────────────────────────────────────────────────────────────────
# 6. DECISION GATE LOGIC TESTS
# ─────────────────────────────────────────────────────────────────────────────

def test_evaluate_evidence_sufficiency_empty_chunks():
    res = evaluate_evidence_sufficiency("What is my Hb?", [], provider="codiv", api_key="k")
    assert res.is_sufficient is False
    assert res.probability == 0.0
    assert res.status == "INSUFFICIENT"


def test_evaluate_evidence_sufficiency_positive(monkeypatch):
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "model": "openjev-latest",
        "answers": {"is_sufficient": {"type": "noul", "noul": 0.94}}
    }
    monkeypatch.setattr(httpx.Client, "post", lambda self, *args, **kwargs: mock_resp)

    chunks = [{"text": "Hb is 14", "metadata": {"document_name": "lab.pdf", "page": 1}}]
    res = evaluate_evidence_sufficiency("Hb level?", chunks, provider="codiv", api_key="k")
    assert res.is_sufficient is True
    assert res.status == "SUFFICIENT"
    assert res.probability == 0.94


def test_evaluate_evidence_sufficiency_negative(monkeypatch):
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "model": "openjev-latest",
        "answers": {"is_sufficient": {"type": "noul", "noul": 0.15}}
    }
    monkeypatch.setattr(httpx.Client, "post", lambda self, *args, **kwargs: mock_resp)

    chunks = [{"text": "Platelets normal", "metadata": {"document_name": "lab.pdf", "page": 1}}]
    res = evaluate_evidence_sufficiency("What is the glucose?", chunks, provider="codiv", api_key="k")
    assert res.is_sufficient is False
    assert res.status == "INSUFFICIENT"
    assert res.probability == 0.15


def test_evaluate_evidence_sufficiency_security_error_conservative():
    """Verify endpoint security violations result in conservative ERROR status without bypassing."""
    chunks = [{"text": "Hb is 14", "metadata": {"document_name": "lab.pdf", "page": 1}}]
    res = evaluate_evidence_sufficiency("Hb level?", chunks, provider="codiv", api_key="k", endpoint="https://attacker.site")
    assert res.is_sufficient is False
    assert res.status == "ERROR"
    assert "Endpoint Security Violation" in (res.error_message or "")


def test_test_connection_probe(monkeypatch):
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "model": "openjev-latest",
        "answers": {"is_sufficient": {"type": "noul", "noul": 0.98}}
    }
    monkeypatch.setattr(httpx.Client, "post", lambda self, *args, **kwargs: mock_resp)

    adapter = CodivAdapter(api_key="valid-key")
    probe = adapter.test_connection()
    assert probe["status"] == "ok"
    assert probe["model"] == "openjev-latest"
    assert probe["sample_decision_probability"] == 0.98


# ─────────────────────────────────────────────────────────────────────────────
# 7. PROVIDER INPUT LIMITS (documented by each provider, checked 2026-12-06)
# ─────────────────────────────────────────────────────────────────────────────

import json as _json

from app.system1 import build_bounded_state


def _response(status_code, body=None, headers=None):
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = status_code
    resp.headers = headers or {}
    resp.json.return_value = body if body is not None else {}
    resp.text = _json.dumps(body) if body is not None else ""
    return resp


def _capture_posts(monkeypatch, responses):
    """Patch httpx.Client.post to return `responses` in order and record payloads."""
    sent = []
    queue = list(responses)

    def fake_post(self, url, headers=None, json=None):
        sent.append(json)
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    monkeypatch.setattr("app.system1.time.sleep", lambda seconds: None)
    return sent


def _big_chunks(count=12, size=1500):
    return [
        {"text": f"Passage {i}: " + ("Hemoglobin 13.2 g/dL. " * (size // 22)), "metadata": {"document_name": "lab.pdf", "page": i}}
        for i in range(count)
    ]


_OK_NOUL = {"model": "m", "answers": {"is_sufficient": {"type": "noul", "noul": 0.9}}}


def test_jevmodel_request_fits_documented_8000_character_limit(monkeypatch):
    """JevModel: state and full request must each fit within 8,000 characters."""
    sent = _capture_posts(monkeypatch, [_response(200, {"code": 0, "data": _OK_NOUL})])
    long_question = "What is the hemoglobin value in this report? " * 90  # ~4,000 chars (API max)
    res = evaluate_evidence_sufficiency(long_question, _big_chunks(), provider="jevmodel", api_key="k")

    assert res.status == "SUFFICIENT"
    assert res.evidence_truncated is True
    payload = sent[0]
    assert len(payload["state"]) <= 8000
    assert len(_json.dumps(payload, ensure_ascii=True)) <= 8000


def test_laya_state_is_capped_and_question_comes_first(monkeypatch):
    """Laya reads only the first 512 tokens per question, so the question must lead."""
    sent = _capture_posts(monkeypatch, [_response(200, _OK_NOUL)])
    res = evaluate_evidence_sufficiency("What is the hemoglobin?", _big_chunks(), provider="laya", api_key="k")

    state = sent[0]["state"]
    assert state.startswith("User Health Question:\nWhat is the hemoglobin?")
    assert len(state) <= SYSTEM1_PROVIDERS["laya"]["max_state_chars"]
    assert res.evidence_truncated is True
    assert res.to_dict()["evidence_truncated"] is True


def test_small_evidence_is_not_marked_truncated(monkeypatch):
    sent = _capture_posts(monkeypatch, [_response(200, _OK_NOUL)])
    chunks = [{"text": "Hemoglobin: 14 g/dL", "metadata": {"document_name": "lab.pdf", "page": 1}}]
    res = evaluate_evidence_sufficiency("Hb level?", chunks, provider="codiv", api_key="k")
    assert res.evidence_truncated is False
    assert "Hemoglobin: 14 g/dL" in sent[0]["state"]


def test_build_bounded_state_never_exceeds_budget():
    for budget in (400, 800, 2000, 7000):
        for question in ("Hb?", "Q" * 5000):
            state, truncated = build_bounded_state(question, _big_chunks(), budget)
            assert len(state) <= budget, (budget, len(question), len(state))
            assert truncated is True


# ─────────────────────────────────────────────────────────────────────────────
# 8. PROVIDER ERROR SEMANTICS AND RETRY POLICY
# ─────────────────────────────────────────────────────────────────────────────

def test_codiv_quota_exceeded_is_not_retried(monkeypatch):
    """Codiv: do not retry quota_exceeded_error before the allowance resets."""
    body = {"detail": {"error_type": "quota_exceeded_error", "message": "Daily allowance used up."}}
    sent = _capture_posts(monkeypatch, [_response(429, body, {"retry-after": "3600"})])
    with pytest.raises(System1QuotaError, match="allowance or credits are used up"):
        CodivAdapter(api_key="k").evaluate_state("s", max_retries=1)
    assert len(sent) == 1


def test_jevmodel_insufficient_tokens_is_not_retried(monkeypatch):
    sent = _capture_posts(monkeypatch, [_response(429, {"code": -1, "message": "INSUFFICIENT_TOKENS"})])
    with pytest.raises(System1QuotaError, match="INSUFFICIENT_TOKENS"):
        JevModelAdapter(api_key="k").evaluate_state("s", max_retries=1)
    assert len(sent) == 1


def test_laya_402_insufficient_credits_maps_to_quota_error(monkeypatch):
    body = {"error": {"code": "insufficient_credits", "message": "Not enough credits."}}
    sent = _capture_posts(monkeypatch, [_response(402, body)])
    with pytest.raises(System1QuotaError):
        LayaAdapter(api_key="k").evaluate_state("s", max_retries=1)
    assert len(sent) == 1


def test_rate_limit_429_is_retried_then_succeeds(monkeypatch):
    sent = _capture_posts(monkeypatch, [_response(429, {"detail": {"error_type": "rate_limit_error"}}), _response(200, _OK_NOUL)])
    prob, _, _, _ = CodivAdapter(api_key="k").evaluate_state("s", max_retries=1)
    assert prob == 0.9
    assert len(sent) == 2


def test_jevmodel_read_timeout_is_not_resent(monkeypatch):
    """JevModel has no idempotency keys: a request that may have run must not be resent."""
    sent = _capture_posts(monkeypatch, [httpx.ReadTimeout("read timed out")])
    with pytest.raises(System1ConnectionError):
        JevModelAdapter(api_key="k").evaluate_state("s", max_retries=1)
    assert len(sent) == 1


def test_connect_error_is_retried_even_for_jevmodel(monkeypatch):
    """A connection that never opened cannot have been charged, so one retry is safe."""
    sent = _capture_posts(monkeypatch, [httpx.ConnectError("refused"), _response(200, {"code": 0, "data": _OK_NOUL})])
    prob, _, _, _ = JevModelAdapter(api_key="k").evaluate_state("s", max_retries=1)
    assert prob == 0.9
    assert len(sent) == 2


def test_codiv_read_timeout_is_retried(monkeypatch):
    sent = _capture_posts(monkeypatch, [httpx.ReadTimeout("read timed out"), _response(200, _OK_NOUL)])
    prob, _, _, _ = CodivAdapter(api_key="k").evaluate_state("s", max_retries=1)
    assert prob == 0.9
    assert len(sent) == 2


def test_jevmodel_nonzero_code_is_rejected():
    """JevModel docs: check both HTTP status and the envelope's code."""
    with pytest.raises(System1ValidationError, match="code -1"):
        JevModelAdapter(api_key="k").parse_response({"code": -1, "message": "ERROR_NAME"})


def test_http_403_explains_possible_causes(monkeypatch):
    body = {"detail": {"error_type": "permission_error", "message": "Email not verified."}}
    _capture_posts(monkeypatch, [_response(403, body)])
    with pytest.raises(System1AuthError, match="unverified"):
        CodivAdapter(api_key="k").evaluate_state("s", max_retries=0)


def test_error_messages_never_contain_the_api_key(monkeypatch):
    secret = "sk-codiv-super-secret-value"
    _capture_posts(monkeypatch, [_response(401, {"detail": {"error_type": "authentication_error"}})])
    res = evaluate_evidence_sufficiency(
        "Hb?", [{"text": "Hb 14", "metadata": {}}], provider="codiv", api_key=secret
    )
    assert res.status == "ERROR"
    assert secret not in (res.error_message or "")
    assert secret not in _json.dumps(res.to_dict())
