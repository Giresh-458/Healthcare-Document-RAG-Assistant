"""Encryption of stored uploads and text."""
import base64
import hashlib
import os
import subprocess
import sys

import chromadb
import pytest
from chromadb.config import Settings
from fastapi.testclient import TestClient

import app.main as main_module
from app import config, crypto, hybrid_retriever, rekey, storage, vector_store
from app.main import app

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE_PDF = os.path.join(ROOT, "sample_documents", "hemoglobin-report-format.pdf")
KEY_A = b"A" * 32
KEY_B = b"B" * 32
SESSION = "crypto-session-00000001"


def b64(key: bytes) -> str:
    return base64.urlsafe_b64encode(key).decode()


@pytest.fixture
def keys(monkeypatch):
    """Set the configured keys; the first one encrypts."""
    def use(*material):
        monkeypatch.setattr(config, "DATA_ENCRYPTION_KEYS", tuple(material))
    use(KEY_A)
    return use


# ── primitives ───────────────────────────────────────────────────────────────

def test_text_round_trips_and_is_not_deterministic(keys):
    one, two = crypto.encrypt_text("Hemoglobin 14 g/dL", aad="c1"), crypto.encrypt_text("Hemoglobin 14 g/dL", aad="c1")
    assert one.startswith(crypto.TEXT_PREFIX) and "emoglobin" not in one
    assert one != two  # fresh nonce every time
    assert crypto.decrypt_text(one, aad="c1") == "Hemoglobin 14 g/dL"


def test_without_keys_text_is_stored_as_is(monkeypatch):
    monkeypatch.setattr(config, "DATA_ENCRYPTION_KEYS", ())
    assert crypto.enabled() is False
    assert crypto.encrypt_text("plain", aad="c") == "plain"
    assert crypto.decrypt_text("plain", aad="c") == "plain"


def test_a_tampered_ciphertext_is_detected(keys):
    value = crypto.encrypt_text("secret", aad="c1")
    prefix, body = value[:len(crypto.TEXT_PREFIX)], value[len(crypto.TEXT_PREFIX):]
    flipped = body[:-6] + ("A" if body[-6] != "A" else "B") + body[-5:]
    with pytest.raises(crypto.DecryptionError):
        crypto.decrypt_text(prefix + flipped, aad="c1")


def test_a_record_moved_to_another_slot_does_not_decrypt(keys):
    """The chunk ID is bound into the ciphertext: copying text between users or documents fails."""
    value = crypto.encrypt_text("belongs to user A", aad="chunk-of-user-a")
    with pytest.raises(crypto.DecryptionError, match="integrity"):
        crypto.decrypt_text(value, aad="chunk-of-user-b")


@pytest.mark.parametrize("junk", ["enc:v1:", "enc:v1:!!!!", "enc:v1:AAAA", "enc:v1:" + "A" * 64])
def test_malformed_values_raise_decryption_errors_not_crashes(keys, junk):
    with pytest.raises(crypto.DecryptionError):
        crypto.decrypt_text(junk, aad="c")


def test_the_wrong_key_cannot_decrypt_and_old_keys_still_can(keys):
    old = crypto.encrypt_text("written under key A", aad="c")
    keys(KEY_B)
    with pytest.raises(crypto.DecryptionError, match="not configured"):
        crypto.decrypt_text(old, aad="c")
    keys(KEY_B, KEY_A)  # rotation: the new key first, the old one kept for reading
    assert crypto.decrypt_text(old, aad="c") == "written under key A"
    new = crypto.encrypt_text("written under key B", aad="c")
    keys(KEY_B)
    assert crypto.decrypt_text(new, aad="c") == "written under key B"  # new data no longer needs key A


def test_plaintext_is_refused_while_keys_are_configured_unless_migrating(keys, monkeypatch):
    """A plain value in an encrypted store is forged or left over; reading it needs an explicit migration setting."""
    with pytest.raises(crypto.DecryptionError, match="not encrypted"):
        crypto.decrypt_text("older plain text", aad="c")
    with pytest.raises(crypto.DecryptionError, match="not encrypted"):
        crypto.decrypt_file_bytes(b"%PDF-1.4 old", crypto.file_aad("s", "d"))
    monkeypatch.setattr(config, "DATA_ENCRYPTION_ALLOW_PLAINTEXT", True)
    assert crypto.decrypt_text("older plain text", aad="c") == "older plain text"
    assert crypto.decrypt_file_bytes(b"%PDF-1.4 old", crypto.file_aad("s", "d")) == b"%PDF-1.4 old"
    monkeypatch.setattr(config, "STRICT", True)   # strict mode never reads plaintext, whatever the setting
    with pytest.raises(crypto.DecryptionError):
        crypto.decrypt_text("older plain text", aad="c")
    with pytest.raises(crypto.DecryptionError):
        crypto.decrypt_file_bytes(b"%PDF-1.4 old", crypto.file_aad("s", "d"))


def test_files_round_trip_and_are_bound_to_their_owner_and_document(keys):
    data = b"%PDF-1.4 " + os.urandom(2000)
    blob = crypto.encrypt_file_bytes(data, crypto.file_aad("owner", "doc1"))
    assert blob.startswith(crypto.FILE_MAGIC) and b"%PDF-" not in blob
    assert crypto.decrypt_file_bytes(blob, crypto.file_aad("owner", "doc1")) == data
    for other in (crypto.file_aad("owner", "doc2"), crypto.file_aad("someone-else", "doc1")):
        with pytest.raises(crypto.DecryptionError):
            crypto.decrypt_file_bytes(blob, other)
    corrupted = blob[:-1] + bytes([blob[-1] ^ 1])
    with pytest.raises(crypto.DecryptionError):
        crypto.decrypt_file_bytes(corrupted, crypto.file_aad("owner", "doc1"))


def test_the_upload_fingerprint_is_keyed_so_known_documents_cannot_be_confirmed(keys, monkeypatch):
    data = open(SAMPLE_PDF, "rb").read()

    def fingerprint():
        h = crypto.content_fingerprint()
        h.update(data)
        return h.hexdigest()

    keyed = fingerprint()
    assert keyed == fingerprint() and keyed != hashlib.sha256(data).hexdigest()
    keys(KEY_B)
    assert fingerprint() != keyed
    monkeypatch.setattr(config, "DATA_ENCRYPTION_KEYS", ())
    assert fingerprint() == hashlib.sha256(data).hexdigest()


# ── key configuration ────────────────────────────────────────────────────────

def test_key_parsing_accepts_both_base64_alphabets_and_several_keys():
    standard = base64.b64encode(bytes(range(32))).decode()
    assert config.parse_encryption_keys(f"{standard}, {b64(KEY_A)}\n{b64(KEY_B)}") == (bytes(range(32)), KEY_A, KEY_B)
    assert config.parse_encryption_keys("") == () == config.parse_encryption_keys(" , \n")


@pytest.mark.parametrize("bad", [b64(b"short"), b64(b"x" * 33), "not base64 !!!", "%%%%"])
def test_key_parsing_rejects_keys_of_the_wrong_size_or_format(bad):
    with pytest.raises(RuntimeError):
        config.parse_encryption_keys(bad)


def test_generated_keys_are_valid():
    assert len(config.parse_encryption_keys(crypto.generate_key())[0]) == 32
    assert crypto.generate_key() != crypto.generate_key()


def _import_config(**env):
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("DATA_ENCRYPTION", "PRIVACY_"))}
    clean.update(env)
    clean["DATA_DIR"] = os.environ["DATA_DIR"]
    code = "import app.config as c; print(len(c.DATA_ENCRYPTION_KEYS))"
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=clean, cwd=ROOT)


def test_keys_can_come_from_a_file(tmp_path):
    key_file = tmp_path / "keys"
    key_file.write_text(b64(KEY_A) + "\n" + b64(KEY_B) + "\n")
    result = _import_config(DATA_ENCRYPTION_KEYS_FILE=str(key_file))
    assert result.returncode == 0 and result.stdout.strip() == "2"
    missing = _import_config(DATA_ENCRYPTION_KEYS_FILE=str(tmp_path / "nope"))
    assert missing.returncode != 0 and "DATA_ENCRYPTION_KEYS_FILE" in missing.stderr
    assert _import_config(DATA_ENCRYPTION_KEYS=b64(b"short")).returncode != 0


# ── end to end through the API ───────────────────────────────────────────────

class FakeEmbeddings:
    def embed_documents(self, texts):
        return [[0.1] * 384 for _ in texts]

    def embed_query(self, text):
        return [0.1] * 384


@pytest.fixture
def store(monkeypatch, tmp_path):
    """An isolated vector store and upload folder, with embeddings faked."""
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"), settings=Settings(anonymized_telemetry=False))
    collection = client.get_or_create_collection("healthcare_documents")
    for module in (vector_store, hybrid_retriever, rekey):
        monkeypatch.setattr(module, "collection", collection)
    monkeypatch.setattr(vector_store, "get_embeddings_model", lambda: FakeEmbeddings())
    monkeypatch.setattr(hybrid_retriever, "get_embeddings_model", lambda: FakeEmbeddings())
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(main_module, "UPLOAD_DIR", str(uploads))
    monkeypatch.setattr(main_module, "APP_API_TOKEN", "")
    hybrid_retriever.HybridRetriever.clear_cache()
    return collection, uploads


def _upload(client, name="report.pdf", data=None):
    data = data if data is not None else open(SAMPLE_PDF, "rb").read()
    return client.post("/upload", files={"file": (name, data, "application/pdf")}, data={"session_id": SESSION, "patient_label": "Patient A"})


def test_uploads_are_encrypted_on_disk_and_in_the_index_but_still_usable(store, keys):
    collection, uploads = store
    client = TestClient(app)
    original = open(SAMPLE_PDF, "rb").read()
    response = _upload(client)
    assert response.status_code == 200, response.text
    document_id = response.json()["document_id"]

    stored = [path for path in uploads.iterdir() if not path.name.endswith((".uploading", ".sealing"))]
    assert len(stored) == 1
    blob = stored[0].read_bytes()
    assert blob.startswith(crypto.FILE_MAGIC) and b"%PDF-" not in blob and original[:2000] not in blob
    assert [p for p in uploads.iterdir() if p.name.endswith((".uploading", ".sealing"))] == []  # no plaintext left behind

    raw = collection.get(include=["documents"])["documents"]
    assert raw and all(text.startswith(crypto.TEXT_PREFIX) for text in raw)

    chunks = hybrid_retriever.HybridRetriever.get_all_chunks(document_ids=[document_id], session_id=SESSION)
    assert chunks and not any(c["text"].startswith(crypto.TEXT_PREFIX) for c in chunks)
    assert all(c["text"][:25] not in "".join(raw) for c in chunks)  # the plain text is nowhere in the index

    pdf = client.get("/document-pdf", params={"document_id": document_id, "session_id": SESSION})
    assert pdf.status_code == 200 and pdf.content == original
    assert pdf.headers["content-type"] == "application/pdf" and "inline" in pdf.headers["content-disposition"]

    again = _upload(client)
    assert again.json()["duplicate"] is True and again.json()["document_id"] == document_id

    assert client.delete(f"/documents/{document_id}", params={"session_id": SESSION}).status_code == 200
    assert [p for p in uploads.iterdir()] == [] and collection.count() == 0


def test_an_encrypted_file_moved_to_another_documents_slot_is_refused(store, keys):
    collection, uploads = store
    client = TestClient(app)
    first = _upload(client, "a.pdf").json()
    second = _upload(client, "b.pdf", open(SAMPLE_PDF, "rb").read() + b"\n% different content").json()
    path_a = storage.upload_path(str(uploads), SESSION, first["document_id"], "a.pdf")
    path_b = storage.upload_path(str(uploads), SESSION, second["document_id"], "b.pdf")
    with open(path_a, "rb") as source, open(path_b, "wb") as target:
        target.write(source.read())
    response = client.get("/document-pdf", params={"document_id": second["document_id"], "session_id": SESSION})
    assert response.status_code == 500 and "decrypted" in response.json()["detail"]


def test_questions_fail_clearly_when_the_key_is_missing(store, keys, monkeypatch):
    client = TestClient(app)
    document_id = _upload(client).json()["document_id"]
    keys(KEY_B)  # the operator lost or replaced the key
    # The model must never be reached (and no network used): decryption fails first.
    monkeypatch.setattr("app.rag.get_llm", lambda *a, **k: object())
    monkeypatch.setattr("app.rag.QueryRouter.classify", staticmethod(lambda question, chat: "FACTOID"))
    monkeypatch.setattr(main_module, "list_document_records", lambda owner: [
        {"document_id": document_id, "document_name": "report.pdf", "patient_label": "Patient A"}])
    response = client.post("/ask", json={
        "question": "What is the hemoglobin?", "session_id": SESSION, "document_ids": [document_id],
        "provider": "openai", "api_key": "k", "patient_label": "Patient A",
    })
    assert response.status_code == 500 and "DATA_ENCRYPTION_KEYS" in response.json()["detail"]


# ── key rotation and encrypting older data ───────────────────────────────────

def test_rekey_rotates_keys_and_encrypts_older_plain_data(store, keys, monkeypatch):
    collection, uploads = store
    client = TestClient(app)
    original = open(SAMPLE_PDF, "rb").read()

    # Data written before encryption existed.
    monkeypatch.setattr(config, "DATA_ENCRYPTION_KEYS", ())
    plain_id = _upload(client, "old.pdf").json()["document_id"]
    assert not any(t.startswith(crypto.TEXT_PREFIX) for t in collection.get(include=["documents"])["documents"])

    # Encryption is switched on: older data is readable only during the explicit migration window.
    keys(KEY_A)
    new_id = _upload(client, "new.pdf", original + b"\n% another").json()["document_id"]
    assert client.get("/document-pdf", params={"document_id": plain_id, "session_id": SESSION}).status_code == 500
    monkeypatch.setattr(config, "DATA_ENCRYPTION_ALLOW_PLAINTEXT", True)
    assert client.get("/document-pdf", params={"document_id": plain_id, "session_id": SESSION}).content == original
    monkeypatch.setattr(config, "DATA_ENCRYPTION_ALLOW_PLAINTEXT", False)

    # Rotate: key B first, key A kept; rekey brings everything under key B.
    keys(KEY_B, KEY_A)
    vectors_before = {i: list(v) for i, v in zip(*[collection.get(include=["embeddings"])[k] for k in ("ids", "embeddings")])}
    result = rekey.rekey(str(uploads))
    assert result["chunks"] > 0 and result["files"] == 2
    # Re-encrypting must not touch the search vectors (nor re-embed, which would need a model download).
    after = collection.get(include=["embeddings"])
    assert {i: list(v) for i, v in zip(after["ids"], after["embeddings"])} == vectors_before

    # Key A is no longer needed.
    keys(KEY_B)
    raw = collection.get(include=["documents"])["documents"]
    assert all(t.startswith(crypto.TEXT_PREFIX) for t in raw)
    for document_id, expected in ((plain_id, original), (new_id, original + b"\n% another")):
        pdf = client.get("/document-pdf", params={"document_id": document_id, "session_id": SESSION})
        assert pdf.status_code == 200 and pdf.content == expected
        assert hybrid_retriever.HybridRetriever.get_all_chunks(document_ids=[document_id], session_id=SESSION)


def test_rekey_needs_a_key(store, monkeypatch):
    monkeypatch.setattr(config, "DATA_ENCRYPTION_KEYS", ())
    with pytest.raises(RuntimeError, match="DATA_ENCRYPTION_KEYS"):
        rekey.rekey("data/uploads")
