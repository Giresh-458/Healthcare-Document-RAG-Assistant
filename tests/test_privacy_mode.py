"""Strict privacy mode: patient text only goes to a model server you run, and nothing else leaves."""
import base64
import os
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app import config, rag, vector_store
from app.main import app

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

STRICT_ENV = {
    "PRIVACY_MODE": "strict", "AUTH_ENABLED": "true", "LOCAL_LLM_MODEL": "llama3.1:8b",
    "LOCAL_LLM_BASE_URL": "http://127.0.0.1:11434/v1", "RETENTION_DAYS": "30",
    "DATA_ENCRYPTION_KEYS": base64.urlsafe_b64encode(b"k" * 32).decode(),
    "PRIVACY_CONTACT": "privacy@hospital.example",
    "AUTH_SECRET_KEY": "k" * 40,
    "AUDIT_KEYS": base64.urlsafe_b64encode(b"a" * 32).decode(),
}


def _config_result(**env):
    clean = {k: v for k, v in os.environ.items()
             if not k.startswith(("PRIVACY_", "LOCAL_LLM", "OIDC_", "AUTH_", "RETENTION", "LOG_LEVEL", "HF_HUB", "DATA_ENCRYPTION", "AUDIT_"))}
    clean.update(env)
    clean["DATA_DIR"] = os.environ["DATA_DIR"]
    return subprocess.run([sys.executable, "-c", "import app.config"], capture_output=True, text=True, env=clean, cwd=ROOT)


# ── startup validation ───────────────────────────────────────────────────────

def test_a_complete_strict_configuration_loads():
    assert _config_result(**STRICT_ENV).returncode == 0


@pytest.mark.parametrize("remove,message", [
    ("LOCAL_LLM_MODEL", "LOCAL_LLM_MODEL"),
    ("RETENTION_DAYS", "RETENTION_DAYS"),
    ("DATA_ENCRYPTION_KEYS", "DATA_ENCRYPTION_KEYS"),
    ("PRIVACY_CONTACT", "PRIVACY_CONTACT"),
    ("AUDIT_KEYS", "AUDIT_KEYS"),
    ("AUTH_SECRET_KEY", "AUTH_SECRET_KEY"),
])
def test_strict_mode_refuses_to_start_without_its_safeguards(remove, message):
    env = {k: v for k, v in STRICT_ENV.items() if k != remove}
    result = _config_result(**env)
    assert result.returncode != 0 and message in result.stderr


@pytest.mark.parametrize("overrides,message", [
    ({"AUTH_ENABLED": "false"}, "AUTH_ENABLED"),
    ({"LOG_LEVEL": "DEBUG"}, "LOG_LEVEL"),
    ({"LOCAL_LLM_BASE_URL": "https://api.openai.com/v1"}, "not a loopback"),
    ({"LOCAL_LLM_BASE_URL": "https://llm.example.com/v1"}, "not a loopback"),
    ({"LOCAL_LLM_BASE_URL": "ftp://127.0.0.1/v1"}, "http(s)"),
    ({"PRIVACY_MODE": "relaxed"}, "PRIVACY_MODE"),
    ({"REQUIRE_CONSENT": "false"}, "REQUIRE_CONSENT"),
])
def test_strict_mode_rejects_unsafe_settings(overrides, message):
    result = _config_result(**{**STRICT_ENV, **overrides})
    assert result.returncode != 0 and message in result.stderr


@pytest.mark.parametrize("url", [
    "http://localhost:11434/v1", "http://10.0.0.5:8000/v1", "http://192.168.1.20:8000/v1",
    "http://172.16.4.2:8000/v1", "http://ollama:11434/v1", "http://llm.internal:8000/v1", "http://[::1]:8000/v1",
])
def test_model_servers_on_the_local_network_are_accepted(url):
    assert _config_result(**{**STRICT_ENV, "LOCAL_LLM_BASE_URL": url}).returncode == 0


def test_a_remote_model_server_needs_an_explicit_override():
    env = {**STRICT_ENV, "LOCAL_LLM_BASE_URL": "https://models.mycompany.example/v1"}
    assert _config_result(**env).returncode != 0
    assert _config_result(**{**env, "LOCAL_LLM_ALLOW_REMOTE": "true"}).returncode == 0


@pytest.mark.parametrize("host,expected", [
    ("localhost", True), ("127.0.0.1", True), ("::1", True), ("[::1]", True), ("10.1.2.3", True),
    ("192.168.0.5", True), ("172.16.0.1", True), ("169.254.1.1", True), ("ollama", True),
    ("vllm.internal", True), ("model.lan", True), ("gpu.local", True),
    ("api.openai.com", False), ("8.8.8.8", False), ("example.com", False), ("", False), (None, False),
    ("localhost.evil.com", False), ("10.0.0.1.evil.com", False), ("172.32.0.1", False),
])
def test_internal_host_detection_cannot_be_fooled_by_lookalike_names(host, expected):
    assert config.is_internal_host(host) is expected


def test_strict_mode_makes_the_embedding_model_offline_and_telemetry_is_always_off():
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PRIVACY_", "HF_HUB", "ANONYMIZED"))}
    env.update({**STRICT_ENV, "DATA_DIR": os.environ["DATA_DIR"]})
    code = "import app.config, os; print(os.environ['HF_HUB_OFFLINE'], os.environ['HF_HUB_DISABLE_TELEMETRY'], os.environ['ANONYMIZED_TELEMETRY'])"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=ROOT)
    assert result.stdout.split() == ["1", "1", "False"], result.stderr[-300:]


def test_the_vector_store_does_not_send_telemetry():
    assert vector_store.chroma_client.get_settings().anonymized_telemetry is False


# ── provider enforcement ─────────────────────────────────────────────────────

@pytest.fixture
def strict(monkeypatch):
    monkeypatch.setattr(config, "STRICT", True)
    monkeypatch.setattr(config, "PRIVACY_MODE", "strict")
    monkeypatch.setattr(config, "AUTH_ENABLED", False)
    monkeypatch.setattr(main_module, "APP_API_TOKEN", "")


@pytest.mark.parametrize("provider", ["openai", "groq", "gemini"])
def test_external_providers_are_refused_by_the_engine_in_strict_mode(strict, provider):
    with pytest.raises(ValueError, match="only the local"):
        rag.answer_question("What is the hemoglobin?", provider, "key", document_ids=["d"], session_id="s" * 20)


def test_system_1_is_refused_by_the_engine_in_strict_mode(strict):
    with pytest.raises(ValueError, match="System 1"):
        rag.answer_question("q", "local", "", document_ids=["d"], session_id="s" * 20,
                            system1_enabled=True, system1_api_key="k")


def test_nothing_is_checked_or_sent_before_the_privacy_guard(strict, monkeypatch):
    called = []
    monkeypatch.setattr(rag, "get_llm", lambda *a, **k: called.append("llm"))
    monkeypatch.setattr(rag.HybridRetriever, "search", lambda *a, **k: called.append("search") or [])
    with pytest.raises(ValueError):
        rag.answer_question("q", "openai", "key", document_ids=["d"], session_id="s" * 20)
    assert called == []


def test_the_api_refuses_external_providers_and_system_1_in_strict_mode(strict):
    client = TestClient(app)
    base = {"question": "What is the hemoglobin?", "session_id": "s" * 20, "document_ids": ["d1"]}
    external = client.post("/ask", json={**base, "provider": "openai", "api_key": "k"})
    assert external.status_code == 400 and "only the local" in external.json()["detail"]
    gate = client.post("/ask", json={**base, "provider": "local", "system1_enabled": True, "system1_api_key": "k"})
    assert gate.status_code == 400 and "System 1" in gate.json()["detail"]
    probe = client.post("/system1/test", json={"provider": "codiv", "api_key": "k", "session_id": "s" * 20})
    assert probe.status_code == 403


def test_the_api_lets_the_local_provider_through(strict, monkeypatch):
    seen = {}
    monkeypatch.setattr(main_module, "list_document_records", lambda owner: [{"document_id": "d1", "document_name": "r.pdf", "patient_label": "Patient A"}])
    monkeypatch.setattr(main_module, "answer_question", lambda *a, **k: seen.update(provider=a[1]) or {"answer": "ok", "sources": []})
    response = TestClient(app).post("/ask", json={
        "question": "What is the hemoglobin?", "session_id": "s" * 20, "document_ids": ["d1"], "provider": "local",
    })
    assert response.status_code == 200 and seen["provider"] == "local"


def test_auth_config_tells_the_ui_about_strict_mode(strict, monkeypatch):
    monkeypatch.setattr(config, "LOCAL_LLM_MODEL", "llama3.1:8b")
    body = TestClient(app).get("/auth/config").json()
    assert body["privacy_mode"] == "strict" and body["local_llm_model"] == "llama3.1:8b"


def test_strict_mode_logs_no_traceback_for_failed_questions(strict, monkeypatch, caplog):
    """Provider errors can quote the prompt, which contains patient text."""
    import logging

    monkeypatch.setattr(main_module, "list_document_records", lambda owner: [{"document_id": "d1", "document_name": "r.pdf", "patient_label": "Patient A"}])

    def explode(*a, **k):
        raise RuntimeError("model said: patient Jane Doe has hemoglobin 9")

    monkeypatch.setattr(main_module, "answer_question", explode)
    with caplog.at_level(logging.ERROR, logger="healthrag.api"):
        response = TestClient(app, raise_server_exceptions=False).post("/ask", json={
            "question": "What is the hemoglobin?", "session_id": "s" * 20, "document_ids": ["d1"], "provider": "local",
        })
    assert response.status_code == 502
    assert "RuntimeError" in caplog.text
    assert "Jane Doe" not in caplog.text and "Traceback" not in caplog.text


# ── the local provider ───────────────────────────────────────────────────────

def test_the_local_provider_talks_to_the_configured_server_without_a_key(monkeypatch):
    monkeypatch.setattr(config, "LOCAL_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setattr(config, "LOCAL_LLM_MODEL", "llama3.1:8b")
    monkeypatch.setattr(config, "LOCAL_LLM_API_KEY", "")
    chat = rag.get_llm("local", "")
    assert chat.model_name == "llama3.1:8b"
    assert str(chat.openai_api_base) == "http://127.0.0.1:11434/v1"
    assert chat.temperature == 0


def test_the_local_provider_needs_a_configured_model(monkeypatch):
    monkeypatch.setattr(config, "LOCAL_LLM_MODEL", "")
    with pytest.raises(ValueError, match="LOCAL_LLM_MODEL"):
        rag.get_llm("local", "")


# ── no outside calls from the UI ─────────────────────────────────────────────

@pytest.mark.parametrize("path", ["streamlit_app.py", "streamlit_standalone.py"])
def test_the_ui_does_not_load_fonts_from_google(path):
    assert "fonts.googleapis" not in open(os.path.join(ROOT, path), encoding="utf-8").read()


def test_the_standalone_ui_offers_only_the_local_model_in_strict_mode(strict, monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(config, "LOCAL_LLM_MODEL", "llama3.1:8b")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    at = AppTest.from_file(os.path.join(ROOT, "streamlit_standalone.py"), default_timeout=120).run()
    assert not at.exception
    assert at.sidebar.selectbox[0].options == ["local"]
    labels = [b.label for b in at.sidebar.button]
    assert not any("Report Bug" in label for label in labels)
    assert not any("System 1" in label for label in labels)
    assert not any("LLM API Key" in (t.label or "") for t in at.sidebar.text_input)
    assert any("disabled in strict privacy mode" in c.value for c in at.sidebar.caption)


def test_the_standalone_ui_still_offers_everything_in_standard_mode(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    at = AppTest.from_file(os.path.join(ROOT, "streamlit_standalone.py"), default_timeout=120).run()
    assert not at.exception
    assert at.sidebar.selectbox[0].options == ["groq", "openai", "gemini", "local"]
    assert any("Report Bug" in b.label for b in at.sidebar.button)


# ── a real round trip to a (fake) local model server ─────────────────────────

@pytest.fixture
def fake_model_server():
    """An OpenAI-compatible chat server on loopback that records what it is sent."""
    import socket
    import threading
    import time

    import uvicorn
    from fastapi import FastAPI, Request

    received = []
    server_app = FastAPI()

    @server_app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        received.append(body)
        wants_tool = bool(body.get("tools") or body.get("functions") or body.get("response_format"))
        message = {"role": "assistant", "content": "The hemoglobin is 14 g/dL (Patient A, page 1)."}
        if wants_tool:
            # Many small models cannot do structured output: answer in plain text instead.
            message = {"role": "assistant", "content": "The hemoglobin is 14 g/dL (Patient A, page 1)."}
        return {
            "id": "x", "object": "chat.completion", "created": 0, "model": body.get("model", "m"),
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(server_app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 20
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started
    yield f"http://127.0.0.1:{port}/v1", received
    server.should_exit = True
    thread.join(timeout=10)


def test_a_question_is_answered_by_the_local_server_and_goes_nowhere_else(strict, monkeypatch, fake_model_server):
    import httpx

    base_url, received = fake_model_server
    monkeypatch.setattr(config, "LOCAL_LLM_BASE_URL", base_url)
    monkeypatch.setattr(config, "LOCAL_LLM_MODEL", "llama3.1:8b")
    chunk = {"id": "c1", "text": "Patient A Hemoglobin: 14 g/dL", "metadata": {
        "document_name": "r.pdf", "document_id": "d1", "page": 1, "patient_label": "Patient A"}}
    monkeypatch.setattr(rag.QueryRouter, "classify", staticmethod(lambda q, chat: "FACTOID"))
    monkeypatch.setattr(rag.HybridRetriever, "search", staticmethod(lambda *a, **k: [chunk]))
    monkeypatch.setattr(rag.HybridRetriever, "get_all_chunks", staticmethod(lambda *a, **k: [chunk]))

    # Any connection to a host other than the local server fails the test.
    real_send = httpx.Client.send
    contacted = []

    def only_local(self, request, **kwargs):
        contacted.append(request.url.host)
        if request.url.host not in {"127.0.0.1", "localhost"}:
            raise AssertionError(f"outside connection attempted: {request.url}")
        return real_send(self, request, **kwargs)

    monkeypatch.setattr(httpx.Client, "send", only_local)
    result = rag.answer_question(
        "What is Patient A's hemoglobin?", "local", "", document_ids=["d1"], session_id="s" * 20,
        patient_label="Patient A",
    )
    assert "14" in result["answer"]
    assert received, "the local model server was never called"
    sent = str(received[-1])
    assert "Patient A Hemoglobin: 14 g/dL" in sent          # the evidence went to the local server
    assert received[-1]["model"] == "llama3.1:8b"
    assert set(contacted) <= {"127.0.0.1", "localhost"}
