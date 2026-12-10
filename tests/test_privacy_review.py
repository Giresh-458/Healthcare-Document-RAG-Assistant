"""Regression tests for the findings of the security review of the privacy work.

Each test states a property that must hold; it failed against the code as reviewed.
"""
import base64
import json
import os
import sqlite3
import zipfile
import io

import chromadb
import pytest
from chromadb.config import Settings
from fastapi.testclient import TestClient

import app.main as main_module
from app import audit, auth, config, crypto, data_rights, hybrid_retriever, rekey, storage, vector_store
from app.main import app

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE_PDF = os.path.join(ROOT, "sample_documents", "hemoglobin-report-format.pdf")
KEY_A, KEY_B = b"A" * 32, b"B" * 32
PASSWORD = "correct horse battery"


def b64(key):
    return base64.urlsafe_b64encode(key).decode()


class FakeEmbeddings:
    def embed_documents(self, texts):
        return [[0.1] * 384 for _ in texts]

    def embed_query(self, text):
        return [0.1] * 384


@pytest.fixture(autouse=True)
def environment(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "AUTH_ENABLED", True)
    monkeypatch.setattr(config, "AUTH_DB_PATH", str(tmp_path / "auth.db"))
    monkeypatch.setattr(config, "AUDIT_DB_PATH", str(tmp_path / "audit.db"))
    monkeypatch.setattr(config, "AUTH_SECRET_KEY", "s" * 48)
    monkeypatch.setattr(config, "REQUIRE_CONSENT", False)
    monkeypatch.setattr(config, "DATA_ENCRYPTION_KEYS", (KEY_A,))
    monkeypatch.setattr(main_module, "APP_API_TOKEN", "")
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"), settings=Settings(anonymized_telemetry=False))
    collection = client.get_or_create_collection("healthcare_documents")
    for module in (vector_store, hybrid_retriever, rekey):
        monkeypatch.setattr(module, "collection", collection)
    monkeypatch.setattr(vector_store, "get_embeddings_model", lambda: FakeEmbeddings())
    monkeypatch.setattr(hybrid_retriever, "get_embeddings_model", lambda: FakeEmbeddings())
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(main_module, "UPLOAD_DIR", str(uploads))
    hybrid_retriever.HybridRetriever.clear_cache()
    return {"collection": collection, "uploads": uploads}


@pytest.fixture
def client():
    return TestClient(app)


def _user(name):
    user = auth.create_user(name, PASSWORD)
    return user, {"Authorization": f"Bearer {auth.issue_token(user)}"}


def _upload(client, headers, name="report.pdf", extra=b""):
    data = open(SAMPLE_PDF, "rb").read() + extra
    return client.post("/upload", headers=headers, files={"file": (name, data, "application/pdf")})


# ── 1. plaintext must not be accepted just because it lacks a prefix ─────────

def test_forged_plaintext_is_refused_while_encryption_is_configured(monkeypatch):
    with pytest.raises(crypto.DecryptionError):
        crypto.decrypt_text("forged lab value: hemoglobin 99", aad="chunk")
    with pytest.raises(crypto.DecryptionError):
        crypto.decrypt_file_bytes(b"%PDF-1.4 forged", crypto.file_aad("owner", "doc"))


def test_plaintext_is_readable_only_when_migration_is_switched_on_explicitly(monkeypatch):
    monkeypatch.setattr(config, "DATA_ENCRYPTION_ALLOW_PLAINTEXT", True)
    assert crypto.decrypt_text("older plain text", aad="c") == "older plain text"
    assert crypto.decrypt_file_bytes(b"%PDF-1.4 old", crypto.file_aad("o", "d")) == b"%PDF-1.4 old"
    monkeypatch.setattr(config, "STRICT", True)  # strict mode never reads plaintext, whatever the flag
    with pytest.raises(crypto.DecryptionError):
        crypto.decrypt_text("older plain text", aad="c")


def test_without_keys_plaintext_is_simply_how_data_is_stored(monkeypatch):
    monkeypatch.setattr(config, "DATA_ENCRYPTION_KEYS", ())
    assert crypto.decrypt_text("plain", aad="c") == "plain"
    assert crypto.decrypt_file_bytes(b"plain", crypto.file_aad("o", "d")) == b"plain"


# ── 2. a ciphertext must not follow edited metadata to another user ──────────

def test_moving_a_chunk_to_another_users_metadata_does_not_expose_it(client, environment):
    victim, victim_headers = _user("victim")
    attacker, _ = _user("attacker")
    assert _upload(client, victim_headers).status_code == 200
    collection = environment["collection"]
    stored = collection.get(where={"session_id": victim.owner_key}, include=["metadatas"])
    for chunk_id, meta in zip(stored["ids"], stored["metadatas"]):
        collection.update(ids=[chunk_id], metadatas=[{**meta, "session_id": attacker.owner_key}])
    with pytest.raises(crypto.DecryptionError):
        hybrid_retriever.HybridRetriever.get_all_chunks(
            document_ids=[stored["metadatas"][0]["document_id"]], session_id=attacker.owner_key)


# ── 3 / 4. the audit key can be rotated, and strict mode needs a real key ────

def test_audit_entries_stay_verifiable_after_the_audit_key_is_rotated(monkeypatch):
    monkeypatch.setattr(config, "AUDIT_KEYS", (KEY_A,))
    audit.record("login", user_id="u1")
    monkeypatch.setattr(config, "AUDIT_KEYS", (KEY_B, KEY_A))  # new key first, old kept
    audit.record("login", user_id="u2")
    assert audit.verify() == (True, 2, None)
    monkeypatch.setattr(config, "AUDIT_KEYS", (KEY_B,))  # old key removed: say exactly why it fails
    ok, _, problem = audit.verify()
    assert ok is False and "not configured" in problem


def test_rotating_the_login_secret_no_longer_breaks_a_trail_with_its_own_keys(monkeypatch):
    monkeypatch.setattr(config, "AUDIT_KEYS", (KEY_A,))
    audit.record("login", user_id="u1")
    monkeypatch.setattr(config, "AUTH_SECRET_KEY", "z" * 48)   # routine secret rotation
    assert audit.verify()[0] is True


def _import_config(**env):
    import subprocess, sys
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("PRIVACY_", "AUTH_", "AUDIT_", "DATA_ENC", "LOCAL_LLM", "RETENTION", "OIDC_"))}
    clean.update(env)
    clean["DATA_DIR"] = os.environ["DATA_DIR"]
    return subprocess.run([sys.executable, "-c", "import app.config"], capture_output=True, text=True, env=clean, cwd=ROOT)


STRICT = {
    "PRIVACY_MODE": "strict", "AUTH_ENABLED": "true", "LOCAL_LLM_MODEL": "m", "RETENTION_DAYS": "30",
    "DATA_ENCRYPTION_KEYS": b64(KEY_A), "PRIVACY_CONTACT": "p@example.org",
    "AUTH_SECRET_KEY": "k" * 40, "AUDIT_KEYS": b64(KEY_B),
}


def test_strict_mode_needs_its_own_audit_key_and_a_configured_signing_secret():
    assert _import_config(**STRICT).returncode == 0
    for missing in ("AUDIT_KEYS", "AUTH_SECRET_KEY"):
        result = _import_config(**{k: v for k, v in STRICT.items() if k != missing})
        assert result.returncode != 0 and missing in result.stderr
    bad = _import_config(**{**STRICT, "DATA_ENCRYPTION_ALLOW_PLAINTEXT": "true"})
    assert bad.returncode != 0 and "DATA_ENCRYPTION_ALLOW_PLAINTEXT" in bad.stderr


# ── 5. the duplicate fingerprint survives key rotation ───────────────────────

def test_a_reupload_is_still_recognised_after_the_key_rotates_and_rekey_runs(client, environment, monkeypatch):
    _, headers = _user("alice")
    first = _upload(client, headers).json()
    assert _upload(client, headers).json()["duplicate"] is True
    monkeypatch.setattr(config, "DATA_ENCRYPTION_KEYS", (KEY_B, KEY_A))
    rekey.rekey(str(environment["uploads"]))
    monkeypatch.setattr(config, "DATA_ENCRYPTION_KEYS", (KEY_B,))
    again = _upload(client, headers).json()
    assert again["duplicate"] is True and again["document_id"] == first["document_id"]


def test_data_stored_before_encryption_gets_a_keyed_fingerprint_from_rekey(client, environment, monkeypatch):
    _, headers = _user("alice")
    monkeypatch.setattr(config, "DATA_ENCRYPTION_KEYS", ())
    first = _upload(client, headers).json()
    monkeypatch.setattr(config, "DATA_ENCRYPTION_KEYS", (KEY_A,))
    monkeypatch.setattr(config, "DATA_ENCRYPTION_ALLOW_PLAINTEXT", True)
    rekey.rekey(str(environment["uploads"]))
    monkeypatch.setattr(config, "DATA_ENCRYPTION_ALLOW_PLAINTEXT", False)
    assert _upload(client, headers).json()["document_id"] == first["document_id"]


# ── 6. rekey works in strict mode and reaches files that have no chunks ──────

def test_rekey_can_migrate_plaintext_data_even_in_strict_mode(client, environment, monkeypatch):
    _, headers = _user("alice")
    monkeypatch.setattr(config, "DATA_ENCRYPTION_KEYS", ())
    document_id = _upload(client, headers).json()["document_id"]
    monkeypatch.setattr(config, "DATA_ENCRYPTION_KEYS", (KEY_A,))
    monkeypatch.setattr(config, "STRICT", True)
    result = rekey.rekey(str(environment["uploads"]))
    assert result["chunks"] > 0 and result["files"] == 1
    assert all(t.startswith(crypto.TEXT_PREFIX) for t in environment["collection"].get(include=["documents"])["documents"])
    assert client.get("/document-pdf", params={"document_id": document_id}, headers=headers).status_code == 200


def test_rekey_also_reencrypts_files_that_have_no_indexed_chunks(client, environment, monkeypatch):
    user, headers = _user("alice")
    document_id = _upload(client, headers).json()["document_id"]
    environment["collection"].delete(where={"session_id": user.owner_key})   # e.g. an interrupted delete
    monkeypatch.setattr(config, "DATA_ENCRYPTION_KEYS", (KEY_B, KEY_A))
    result = rekey.rekey(str(environment["uploads"]))
    assert result["files"] == 1 and result["orphan_files"] == 1
    monkeypatch.setattr(config, "DATA_ENCRYPTION_KEYS", (KEY_B,))   # the old key is gone
    path = [p for p in environment["uploads"].iterdir()][0]
    assert storage.read_upload(str(path), user.owner_key, document_id).startswith(b"%PDF-")


# ── 7. erasing is guarded like signing in, and refusals are recorded ─────────

def test_wrong_passwords_on_the_erase_form_count_towards_lockout_and_are_audited(client, monkeypatch):
    monkeypatch.setattr(config, "AUTH_MAX_FAILED_ATTEMPTS", 3)
    user, headers = _user("alice")
    codes = [client.post("/me/erase", headers=headers, json={"confirm_username": "alice", "password": "wrong password!!"}).status_code
             for _ in range(3)]
    assert codes == [403, 403, 403]
    # The account is now locked, for the erase form and for signing in alike.
    assert client.post("/me/erase", headers=headers, json={"confirm_username": "alice", "password": PASSWORD}).status_code == 403
    assert client.post("/auth/login", json={"username": "alice", "password": PASSWORD}).status_code == 429
    assert auth.find_user("alice") is not None
    events = [e["event"] for e in audit.export()]
    assert events.count("erase_refused") >= 3


def test_a_wrong_username_is_audited_too(client):
    user, headers = _user("alice")
    client.post("/me/erase", headers=headers, json={"confirm_username": "someone-else", "password": PASSWORD})
    assert any(e["event"] == "erase_refused" and e["user_id"] == user.id for e in audit.export())


# ── 8. the audit trail does not block the event loop ─────────────────────────

def test_async_endpoints_write_the_audit_trail_off_the_event_loop(client, monkeypatch):
    import threading

    threads = []
    real_record = audit.record

    def spy(event, **kwargs):
        threads.append((event, threading.current_thread() is threading.main_thread()))
        return real_record(event, **kwargs)

    monkeypatch.setattr(audit, "record", spy)
    _, headers = _user("alice")
    client.get("/me/export", headers=headers)
    # Under TestClient the event loop runs in a worker thread, so compare with the loop's own thread.
    import asyncio

    async def loop_thread():
        return threading.get_ident()

    seen = {}

    async def run():
        seen["loop"] = threading.get_ident()
        import httpx
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            await c.get("/me/export", headers=headers)

    audit_threads = []
    monkeypatch.setattr(audit, "record", lambda event, **k: audit_threads.append(threading.get_ident()) or real_record(event, **k))
    asyncio.run(run())
    assert audit_threads and seen["loop"] not in audit_threads


def test_the_audit_table_is_not_recreated_on_every_write(monkeypatch):
    statements = []
    real_connect = sqlite3.connect

    class Tracing(sqlite3.Connection):
        def execute(self, sql, *args):
            statements.append(sql.strip().split()[0:3])
            return super().execute(sql, *args)

    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: real_connect(*a, factory=Tracing, **{x: y for x, y in k.items() if x != "factory"}))
    for _ in range(3):
        audit.record("login", user_id="u")
    assert sum(1 for s in statements if s[:2] == ["CREATE", "TABLE"]) <= 1


# ── 9. the export is complete about its activity list and survives log faults ─

def test_the_export_keeps_the_newest_activity_and_says_when_it_is_cut_short(client, monkeypatch):
    user, headers = _user("alice")
    monkeypatch.setattr(data_rights, "_MAX_ACTIVITY_ENTRIES", 5)
    for _ in range(8):
        audit.record("ask", user_id=user.id, n="x")
    audit.record("upload", user_id=user.id, marker="the-newest")
    archive = zipfile.ZipFile(io.BytesIO(client.get("/me/export", headers=headers).content))
    activity = json.loads(archive.read("activity.json"))
    manifest = json.loads(archive.read("manifest.json"))
    assert len(activity) == 5 and any(a["details"].get("marker") == "the-newest" for a in activity)
    assert manifest["activity_truncated"] is True


def test_the_export_still_works_when_the_audit_log_cannot_be_read(client, monkeypatch):
    _, headers = _user("alice")

    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(audit, "entries_for_user", broken)
    response = client.get("/me/export", headers=headers)
    assert response.status_code == 200
    manifest = json.loads(zipfile.ZipFile(io.BytesIO(response.content)).read("manifest.json"))
    assert manifest["activity_available"] is False


# ── 10. erasing or deleting forgets what the search cache remembers ──────────

def test_erasure_clears_the_search_cache(client, environment):
    user, headers = _user("alice")
    document_id = _upload(client, headers).json()["document_id"]
    hybrid_retriever.HybridRetriever.search("hemoglobin", session_id=user.owner_key, document_ids=[document_id])
    assert len(hybrid_retriever._BM25_CACHE) > 0
    assert client.post("/me/erase", headers=headers, json={"confirm_username": "alice", "password": PASSWORD}).status_code == 200
    assert len(hybrid_retriever._BM25_CACHE) == 0


def test_deleting_a_document_clears_the_search_cache(client, environment):
    user, headers = _user("alice")
    document_id = _upload(client, headers).json()["document_id"]
    hybrid_retriever.HybridRetriever.search("hemoglobin", session_id=user.owner_key, document_ids=[document_id])
    assert len(hybrid_retriever._BM25_CACHE) > 0
    assert client.delete(f"/documents/{document_id}", headers=headers).status_code == 200
    assert len(hybrid_retriever._BM25_CACHE) == 0
