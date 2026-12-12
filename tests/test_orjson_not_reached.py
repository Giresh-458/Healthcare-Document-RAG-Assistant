"""Why the dependency audit may ignore the orjson advisories (PYSEC-2026-4403 to 4406).

orjson 3.13.0 has open advisories and no fixed release exists yet. It is installed only
because chromadb (HTTP client/server code) and langsmith (tracing) depend on it. This app
uses chromadb's embedded client and no tracing, so it should never call orjson. These
tests make that a checked fact: if a library update starts using orjson on our paths, they
fail and the ignore in .github/workflows/tests.yml must be reconsidered.
"""
import glob
import os

import chromadb
import orjson
import pytest
from chromadb.config import Settings
from fastapi.testclient import TestClient

import app.main as main_module
from app import auth, config, hybrid_retriever, vector_store
from app.main import app

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE_PDF = os.path.join(ROOT, "sample_documents", "hemoglobin-report-format.pdf")


class FakeEmbeddings:
    def embed_documents(self, texts):
        return [[0.1] * 384 for _ in texts]

    def embed_query(self, text):
        return [0.1] * 384


def test_our_own_code_never_imports_orjson():
    sources = glob.glob(os.path.join(ROOT, "app", "*.py")) + glob.glob(os.path.join(ROOT, "streamlit_*.py")) + [os.path.join(ROOT, "run.py")]
    assert [p for p in sources if "orjson" in open(p, encoding="utf-8").read()] == []


def test_real_upload_search_delete_and_erase_flows_never_call_orjson(monkeypatch, tmp_path):
    calls = []

    def tripwire(name):
        def fail(*args, **kwargs):
            calls.append(name)
            raise AssertionError(f"orjson.{name} was called")
        return fail

    monkeypatch.setattr(orjson, "loads", tripwire("loads"))
    monkeypatch.setattr(orjson, "dumps", tripwire("dumps"))

    monkeypatch.setattr(config, "AUTH_ENABLED", True)
    monkeypatch.setattr(config, "AUTH_DB_PATH", str(tmp_path / "auth.db"))
    monkeypatch.setattr(config, "AUDIT_DB_PATH", str(tmp_path / "audit.db"))
    monkeypatch.setattr(config, "AUTH_SECRET_KEY", "s" * 48)
    monkeypatch.setattr(config, "REQUIRE_CONSENT", False)
    monkeypatch.setattr(main_module, "APP_API_TOKEN", "")
    # The same embedded client the application uses (chromadb.PersistentClient).
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"), settings=Settings(anonymized_telemetry=False))
    collection = client.get_or_create_collection("healthcare_documents")
    for module in (vector_store, hybrid_retriever):
        monkeypatch.setattr(module, "collection", collection)
    monkeypatch.setattr(vector_store, "get_embeddings_model", lambda: FakeEmbeddings())
    monkeypatch.setattr(hybrid_retriever, "get_embeddings_model", lambda: FakeEmbeddings())
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(main_module, "UPLOAD_DIR", str(uploads))

    http = TestClient(app)
    user = auth.create_user("alice", "correct horse battery")
    headers = {"Authorization": f"Bearer {auth.issue_token(user)}"}
    upload = http.post("/upload", headers=headers, files={"file": ("r.pdf", open(SAMPLE_PDF, "rb").read(), "application/pdf")})
    assert upload.status_code == 200, upload.text
    document_id = upload.json()["document_id"]
    assert http.get("/documents", headers=headers).status_code == 200
    assert hybrid_retriever.HybridRetriever.search("hemoglobin", session_id=user.owner_key, document_ids=[document_id])
    assert http.get(f"/document-pdf", params={"document_id": document_id}, headers=headers).status_code == 200
    assert http.get("/me/export", headers=headers).status_code == 200
    assert http.delete(f"/documents/{document_id}", headers=headers).status_code == 200
    assert http.post("/me/erase", headers=headers, json={"confirm_username": "alice", "password": "correct horse battery"}).status_code == 200
    assert calls == []


def test_langsmith_tracing_is_not_switched_on():
    env = {k for k in os.environ if k.startswith(("LANGSMITH", "LANGCHAIN_TRACING", "LANGCHAIN_API"))}
    assert env == set()
