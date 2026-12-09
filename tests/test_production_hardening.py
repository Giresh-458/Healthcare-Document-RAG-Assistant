"""Rate limiting, deletion, retention, metrics rotation and request tracing."""
import os
import time
import uuid

import chromadb
import pytest
from fastapi.testclient import TestClient

import app.main as main_module
import app.vector_store as vector_store
from app import config
from app.main import app
from app.metrics import RagMetrics
from app.rate_limit import RateLimiter
from app.storage import delete_upload, purge_expired, upload_path

client = TestClient(app)


# ─────────────────────────────── rate limiter ────────────────────────────────

def test_rate_limiter_allows_up_to_limit_then_blocks_until_window_passes():
    rl = RateLimiter()
    for i in range(3):
        assert rl.check("ask", "s1", 3, now=100.0 + i) is None
    retry = rl.check("ask", "s1", 3, now=103.0)
    assert retry is not None and retry >= 1
    # Another session is unaffected.
    assert rl.check("ask", "s2", 3, now=103.0) is None
    # After the 60 s window the oldest hit expires.
    assert rl.check("ask", "s1", 3, now=161.0) is None


def test_global_rejection_does_not_use_up_the_session_quota():
    rl = RateLimiter()
    # Global cap of 1 is taken by another session.
    assert rl.check_session_and_global("ask", "other", 5, 1, now=100.0) is None
    # s1 is rejected by the global limit several times...
    for t in (101.0, 102.0, 103.0):
        assert rl.check_session_and_global("ask", "s1", 2, 1, now=t) is not None
    # ...and once the global window frees up, s1 still has its full quota of 2.
    assert rl.check_session_and_global("ask", "s1", 2, 100, now=161.0) is None
    assert rl.check_session_and_global("ask", "s1", 2, 100, now=162.0) is None
    assert rl.check_session_and_global("ask", "s1", 2, 100, now=163.0) is not None


def test_retry_after_reports_the_longer_wait_when_both_limits_are_hit():
    rl = RateLimiter()
    assert rl.check_session_and_global("ask", "s", 1, 1, now=100.0) is None
    assert rl.check_session_and_global("ask", "s", 1, 1, now=130.0) == 31


def test_rate_limit_of_zero_disables_the_check():
    rl = RateLimiter()
    for _ in range(100):
        assert rl.check("ask", "s", 0) is None


def test_ask_returns_429_with_retry_after_when_session_limit_hit(monkeypatch):
    monkeypatch.setattr(main_module, "APP_API_TOKEN", "")
    monkeypatch.setattr(config, "RATE_LIMIT_ASK_PER_SESSION", 2)
    payload = {"question": "What is the hemoglobin?", "session_id": "rl-session-000001"}
    # No documents selected: cheap NO_SELECTION answers, but still rate limited.
    assert client.post("/ask", json=payload).status_code == 200
    assert client.post("/ask", json=payload).status_code == 200
    blocked = client.post("/ask", json=payload)
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) >= 1
    # A different session still works.
    assert client.post("/ask", json={**payload, "session_id": "other-session-0001"}).status_code == 200


def test_ask_global_limit_caps_all_sessions(monkeypatch):
    monkeypatch.setattr(main_module, "APP_API_TOKEN", "")
    monkeypatch.setattr(config, "RATE_LIMIT_ASK_GLOBAL", 2)
    for session in ("session-a-0000001", "session-b-0000001"):
        assert client.post("/ask", json={"question": "Hb?", "session_id": session}).status_code == 200
    assert client.post("/ask", json={"question": "Hb?", "session_id": "session-c-0000001"}).status_code == 429


def test_system1_test_endpoint_is_rate_limited(monkeypatch):
    monkeypatch.setattr(main_module, "APP_API_TOKEN", "")
    monkeypatch.setattr(config, "RATE_LIMIT_SYSTEM1_TEST_PER_SESSION", 1)

    class FakeAdapter:
        def test_connection(self):
            return {"status": "ok"}

    monkeypatch.setattr("app.system1.get_system1_adapter", lambda provider, api_key: FakeAdapter())
    body = {"provider": "codiv", "api_key": "k", "session_id": "probe"}
    assert client.post("/system1/test", json=body).status_code == 200
    assert client.post("/system1/test", json=body).status_code == 429


# ─────────────────────── System 2 auth errors fail fast ──────────────────────

def test_ask_maps_provider_auth_error_to_401(monkeypatch):
    monkeypatch.setattr(main_module, "APP_API_TOKEN", "")
    monkeypatch.setattr(main_module, "list_document_records", lambda session_id: [{"document_id": "d1", "document_name": "a.pdf"}])

    class ProviderAuthError(Exception):
        status_code = 401

    def fail(*args, **kwargs):
        raise ProviderAuthError("Incorrect API key provided")

    monkeypatch.setattr(main_module, "answer_question", fail)
    response = client.post("/ask", json={"question": "What is the hemoglobin?", "document_ids": ["d1"], "session_id": "session-s-0000001"})
    assert response.status_code == 401
    assert "rejected the System 2 API key" in response.json()["detail"]


# ───────────────────────────── request tracing ───────────────────────────────

def test_responses_carry_request_id_and_echo_safe_incoming_ids():
    generated = client.get("/health")
    assert len(generated.headers["X-Request-ID"]) == 32
    echoed = client.get("/health", headers={"X-Request-ID": "trace-123"})
    assert echoed.headers["X-Request-ID"] == "trace-123"
    unsafe = client.get("/health", headers={"X-Request-ID": "bad id\r\nx"})
    assert unsafe.headers["X-Request-ID"] != "bad id\r\nx"


# ─────────────────────────── deletion and retention ──────────────────────────

class _FakeEmbeddings:
    def embed_documents(self, texts):
        return [[float(len(t) % 7), 1.0, 0.5] for t in texts]

    def embed_query(self, text):
        return [1.0, 1.0, 0.5]


@pytest.fixture
def real_collection(monkeypatch):
    """A real in-memory Chroma collection, so metadata filters are exercised for real."""
    chroma = chromadb.EphemeralClient()
    collection = chroma.get_or_create_collection(name=f"test_{uuid.uuid4().hex}")
    monkeypatch.setattr(vector_store, "collection", collection)
    monkeypatch.setattr(vector_store, "get_embeddings_model", lambda: _FakeEmbeddings())
    yield collection
    chroma.delete_collection(collection.name)


def _index(session, name, document_id):
    chunks = [{"text": f"{name} hemoglobin 14 g/dL page {p}", "metadata": {"document_name": name, "page": p}} for p in (1, 2)]
    vector_store.add_documents(chunks, session, document_id=document_id)


def test_delete_upload_removes_chunks_and_file_only_in_own_session(real_collection, tmp_path):
    _index("sess-a", "a.pdf", "doc-a")
    _index("sess-b", "b.pdf", "doc-b")
    stored = upload_path(str(tmp_path), "sess-a", "doc-a", "a.pdf")
    open(stored, "wb").write(b"%PDF-1.4")

    # Another session cannot delete sess-a's upload.
    assert delete_upload(str(tmp_path), "sess-b", "doc-a") is None
    assert os.path.exists(stored)

    result = delete_upload(str(tmp_path), "sess-a", "doc-a")
    assert result == {"document_id": "doc-a", "document_names": ["a.pdf"], "files_removed": 1}
    assert not os.path.exists(stored)
    assert vector_store.list_document_records("sess-a") == []
    assert [r["document_id"] for r in vector_store.list_document_records("sess-b")] == ["doc-b"]


def test_delete_endpoint(real_collection, tmp_path, monkeypatch):
    monkeypatch.setattr(main_module, "APP_API_TOKEN", "")
    monkeypatch.setattr(main_module, "UPLOAD_DIR", str(tmp_path))
    _index("sess-a-0000000001", "a.pdf", "doc-a")
    assert client.delete("/documents/doc-a", params={"session_id": "sess-b-0000000001"}).status_code == 404
    ok = client.delete("/documents/doc-a", params={"session_id": "sess-a-0000000001"})
    assert ok.status_code == 200 and ok.json()["document_id"] == "doc-a"
    assert client.delete("/documents/doc-a", params={"session_id": "sess-a-0000000001"}).status_code == 404
    assert client.delete("/documents/legacy:a.pdf", params={"session_id": "sess-a-0000000001"}).status_code == 400


def test_delete_endpoint_requires_token_when_configured(monkeypatch):
    monkeypatch.setattr(main_module, "APP_API_TOKEN", "secret")
    assert client.delete("/documents/doc-a", params={"session_id": "s"}).status_code == 401


def test_retention_purges_only_expired_uploads(real_collection, tmp_path):
    _index("s", "old.pdf", "doc-old")
    _index("s", "new.pdf", "doc-new")
    # Age the "old" upload's chunks by 10 days.
    old = real_collection.get(where={"document_id": "doc-old"})
    real_collection.update(
        ids=old["ids"],
        metadatas=[{**m, "uploaded_at": int(time.time()) - 10 * 86400} for m in old["metadatas"]],
    )
    old_file = upload_path(str(tmp_path), "s", "doc-old", "old.pdf")
    new_file = upload_path(str(tmp_path), "s", "doc-new", "new.pdf")
    for path in (old_file, new_file):
        open(path, "wb").write(b"%PDF-1.4")
    marker = tmp_path / ".gitkeep"
    marker.write_text("")
    os.utime(marker, (0, 0))

    result = purge_expired(str(tmp_path), retention_days=7)

    assert result["documents"] == 1
    assert not os.path.exists(old_file)
    assert os.path.exists(new_file)
    assert marker.exists()  # dotfiles are never purged
    assert [r["document_id"] for r in vector_store.list_document_records("s")] == ["doc-new"]


def _add_legacy_chunk(collection, session, document_id, name):
    """A chunk as indexed before uploaded_at existed."""
    collection.add(
        ids=[f"legacy-{document_id}"],
        documents=[f"{name} hemoglobin 14 g/dL"],
        embeddings=[[1.0, 1.0, 0.5]],
        metadatas=[{"session_id": session, "document_id": document_id, "document_name": name, "page": 1}],
    )


def test_retention_backfills_legacy_chunks_from_stored_file_age(real_collection, tmp_path):
    now = time.time()
    _add_legacy_chunk(real_collection, "s", "doc-old", "old.pdf")      # stored file is 10 days old
    _add_legacy_chunk(real_collection, "s", "doc-recent", "recent.pdf")  # stored file is 1 day old
    _add_legacy_chunk(real_collection, "s", "doc-nofile", "gone.pdf")    # no stored file
    for doc_id, name, age_days in (("doc-old", "old.pdf", 10), ("doc-recent", "recent.pdf", 1)):
        path = upload_path(str(tmp_path), "s", doc_id, name)
        open(path, "wb").write(b"%PDF-1.4")
        os.utime(path, (now - age_days * 86400, now - age_days * 86400))

    result = purge_expired(str(tmp_path), retention_days=7, now=now)

    assert result["documents"] == 1
    remaining = {r["document_id"] for r in vector_store.list_document_records("s")}
    assert remaining == {"doc-recent", "doc-nofile"}
    metas = {m["document_id"]: m for m in real_collection.get(include=["metadatas"])["metadatas"]}
    assert int(now - 86400) - 1 <= metas["doc-recent"]["uploaded_at"] <= int(now - 86400) + 1
    # Without a file the retention clock starts now: never deleted early.
    assert metas["doc-nofile"]["uploaded_at"] == int(now)
    # Original metadata is preserved by the backfill.
    assert metas["doc-nofile"]["document_name"] == "gone.pdf"


def test_backfill_leaves_timestamped_chunks_alone(real_collection):
    _index("s", "a.pdf", "doc-a")
    before = real_collection.get(include=["metadatas"])["metadatas"]
    assert vector_store.backfill_upload_timestamps(lambda meta: 0) == 0
    assert real_collection.get(include=["metadatas"])["metadatas"] == before


def test_retention_disabled_by_default_deletes_nothing(real_collection, tmp_path):
    _index("s", "a.pdf", "doc-a")
    assert purge_expired(str(tmp_path), retention_days=0) == {"documents": 0, "files": 0}
    assert len(vector_store.list_document_records("s")) == 1


def test_new_uploads_are_timestamped(real_collection):
    before = int(time.time())
    _index("s", "a.pdf", "doc-a")
    metas = real_collection.get(where={"document_id": "doc-a"})["metadatas"]
    assert all(before <= m["uploaded_at"] <= int(time.time()) for m in metas)


# ────────────────────────────── metrics rotation ─────────────────────────────

def test_metrics_log_rotates_at_size_limit(tmp_path, monkeypatch):
    import app.metrics as metrics_module

    monkeypatch.setattr(metrics_module, "METRICS_DIR", str(tmp_path))
    monkeypatch.setattr(metrics_module, "METRICS_MAX_BYTES", 300)
    for _ in range(20):
        RagMetrics.log_metrics("q", "a", [{"text": "t"}], 0.1)
    current = tmp_path / "metrics_log.jsonl"
    previous = tmp_path / "metrics_log.jsonl.1"
    assert current.exists() and previous.exists()
    assert previous.stat().st_size <= 300 + 200  # rotated close to the limit
    assert not (tmp_path / "metrics_log.jsonl.2").exists()


def test_metrics_never_store_question_or_answer_text(tmp_path, monkeypatch):
    import app.metrics as metrics_module

    monkeypatch.setattr(metrics_module, "METRICS_DIR", str(tmp_path))
    RagMetrics.log_metrics("secret question about Patient Z", "secret answer", [{"text": "doc"}], 0.2)
    content = (tmp_path / "metrics_log.jsonl").read_text()
    assert "secret" not in content and "Patient Z" not in content


# ───────────────────────────── cross-session isolation ───────────────────────

def test_another_session_cannot_list_view_ask_about_or_delete_an_upload(real_collection, tmp_path, monkeypatch):
    """End to end on a real Chroma collection: B never reaches A's upload by any route."""
    monkeypatch.setattr(main_module, "APP_API_TOKEN", "")
    monkeypatch.setattr(main_module, "UPLOAD_DIR", str(tmp_path))
    owner, intruder = str(uuid.uuid4()), str(uuid.uuid4())
    _index(owner, "a.pdf", "doc-a")
    open(upload_path(str(tmp_path), owner, "doc-a", "a.pdf"), "wb").write(b"%PDF-1.4")

    listed = client.get("/documents", params={"session_id": intruder}).json()
    assert listed == {"documents": [], "records": []}
    assert client.get("/document-pdf", params={"document_id": "doc-a", "session_id": intruder}).status_code == 404
    asked = client.post("/ask", json={"question": "What is the hemoglobin?", "document_ids": ["doc-a"], "session_id": intruder})
    assert asked.status_code == 404
    assert client.delete("/documents/doc-a", params={"session_id": intruder}).status_code == 404
    assert vector_store.search_documents("hemoglobin", intruder) == []

    # The owner still has everything.
    assert [r["document_id"] for r in client.get("/documents", params={"session_id": owner}).json()["records"]] == ["doc-a"]
    assert client.get("/document-pdf", params={"document_id": "doc-a", "session_id": owner}).status_code == 200
