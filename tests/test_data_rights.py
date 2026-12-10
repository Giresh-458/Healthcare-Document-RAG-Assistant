"""Consent, a copy of one's data, and erasure."""
import io
import json
import os
import zipfile

import chromadb
import pytest
from chromadb.config import Settings
from fastapi.testclient import TestClient

import app.main as main_module
from app import audit, auth, config, crypto, data_rights, hybrid_retriever, oidc, privacy, storage, vector_store
from app.main import app

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE_PDF = os.path.join(ROOT, "sample_documents", "hemoglobin-report-format.pdf")
PASSWORD = "correct horse battery"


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
    monkeypatch.setattr(config, "DATA_ENCRYPTION_KEYS", (b"K" * 32,))
    monkeypatch.setattr(main_module, "APP_API_TOKEN", "")
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"), settings=Settings(anonymized_telemetry=False))
    collection = client.get_or_create_collection("healthcare_documents")
    for module in (vector_store, hybrid_retriever):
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
    return client.post("/upload", headers=headers, files={"file": (name, data, "application/pdf")}, data={"patient_label": "Patient A"})


# ── the notice ───────────────────────────────────────────────────────────────

def test_the_default_notice_describes_the_deployment(monkeypatch):
    monkeypatch.setattr(config, "ORGANISATION_NAME", "Contoso Clinic")
    monkeypatch.setattr(config, "PRIVACY_CONTACT", "privacy@contoso.example")
    monkeypatch.setattr(config, "RETENTION_DAYS", 45)
    monkeypatch.setattr(config, "STRICT", True)
    text = privacy.notice_text()
    assert "Contoso Clinic" in text and "privacy@contoso.example" in text and "45 day(s)" in text
    assert "not sent to any outside service" in text and "not a doctor" in text
    monkeypatch.setattr(config, "STRICT", False)
    assert "may be sent to an AI provider" in privacy.notice_text()


def test_the_version_changes_whenever_the_wording_changes(monkeypatch, tmp_path):
    first = privacy.notice_version()
    monkeypatch.setattr(config, "PRIVACY_CONTACT", "someone-else@example.org")
    assert privacy.notice_version() != first
    custom = tmp_path / "notice.md"
    custom.write_text("Our own notice.", encoding="utf-8")
    monkeypatch.setattr(config, "PRIVACY_NOTICE_FILE", str(custom))
    assert privacy.notice_text() == "Our own notice."


def test_the_notice_can_be_read_before_signing_in(client, monkeypatch):
    monkeypatch.setattr(config, "REQUIRE_CONSENT", True)
    body = client.get("/privacy/notice").json()
    assert body["required"] is True and body["version"] == privacy.notice_version() and "Privacy notice" in body["text"]


# ── consent is enforced ──────────────────────────────────────────────────────

DATA_ENDPOINTS = [
    ("get", "/documents", {}),
    ("get", "/document-pdf", {"params": {"document_id": "x"}}),
    ("delete", "/documents/abc", {}),
    ("post", "/ask", {"json": {"question": "hb?", "document_ids": ["d"]}}),
    ("post", "/upload", {"files": {"file": ("a.pdf", b"%PDF-1.4", "application/pdf")}}),
]


@pytest.mark.parametrize("method,path,kwargs", DATA_ENDPOINTS)
def test_data_endpoints_refuse_users_who_have_not_accepted_the_notice(client, monkeypatch, method, path, kwargs):
    monkeypatch.setattr(config, "REQUIRE_CONSENT", True)
    _, headers = _user("alice")
    response = getattr(client, method)(path, headers=headers, **kwargs)
    assert response.status_code == 403 and response.headers["x-consent-required"] == "true"
    assert "privacy notice" in response.json()["detail"]


def test_accepting_unlocks_the_service_and_a_changed_notice_asks_again(client, monkeypatch):
    monkeypatch.setattr(config, "REQUIRE_CONSENT", True)
    user, headers = _user("alice")
    assert client.get("/me/consent", headers=headers).json() == {"required": True, "accepted": False, "version": privacy.notice_version()}
    assert client.post("/me/consent", headers=headers, json={"version": "stale-version"}).status_code == 409
    assert client.get("/documents", headers=headers).status_code == 403

    accepted = client.post("/me/consent", headers=headers, json={"version": privacy.notice_version()})
    assert accepted.status_code == 200
    assert client.get("/documents", headers=headers).status_code == 200
    assert client.get("/me/consent", headers=headers).json()["accepted"] is True
    assert any(e["event"] == "consent_accepted" and e["user_id"] == user.id for e in audit.export())

    monkeypatch.setattr(config, "PRIVACY_CONTACT", "new-contact@example.org")  # the wording changes
    assert client.get("/documents", headers=headers).status_code == 403
    assert client.get("/me/consent", headers=headers).json()["accepted"] is False


def test_consent_is_per_user(client, monkeypatch):
    monkeypatch.setattr(config, "REQUIRE_CONSENT", True)
    _, alice = _user("alice")
    _, bob = _user("bobby")
    client.post("/me/consent", headers=alice, json={"version": privacy.notice_version()})
    assert client.get("/documents", headers=alice).status_code == 200
    assert client.get("/documents", headers=bob).status_code == 403


def test_nothing_is_gated_when_consent_is_not_required(client):
    _, headers = _user("alice")
    assert client.get("/documents", headers=headers).status_code == 200


def test_exporting_and_erasing_never_wait_for_consent(client, monkeypatch):
    """A person must be able to get their data and leave without first agreeing to anything."""
    monkeypatch.setattr(config, "REQUIRE_CONSENT", True)
    _, headers = _user("alice")
    assert client.get("/me/export", headers=headers).status_code == 200
    assert client.post("/me/erase", headers=headers, json={"confirm_username": "alice", "password": PASSWORD}).status_code == 200


@pytest.mark.parametrize("method,path,kwargs", [
    ("get", "/me/consent", {}), ("post", "/me/consent", {"json": {"version": "x"}}),
    ("get", "/me/export", {}), ("post", "/me/erase", {"json": {"confirm_username": "a"}}),
])
def test_the_rights_endpoints_need_a_signed_in_user(client, method, path, kwargs):
    assert getattr(client, method)(path, **kwargs).status_code == 401


def test_rights_endpoints_do_not_exist_without_accounts(client, monkeypatch):
    monkeypatch.setattr(config, "AUTH_ENABLED", False)
    for path in ("/me/export", "/me/consent"):
        assert client.get(path).status_code == 404


# ── a copy of one's data ─────────────────────────────────────────────────────

def _zip(response):
    return zipfile.ZipFile(io.BytesIO(response.content))


def test_the_export_contains_the_users_documents_decrypted_and_only_theirs(client, environment):
    alice, alice_headers = _user("alice")
    _, bob_headers = _upload_for_two(client, alice_headers)
    original = open(SAMPLE_PDF, "rb").read()

    response = client.get("/me/export", headers=alice_headers)
    assert response.status_code == 200 and response.headers["content-type"] == "application/zip"
    assert "attachment" in response.headers["content-disposition"]
    archive = _zip(response)
    names = archive.namelist()
    manifest = json.loads(archive.read("manifest.json"))
    assert manifest["account"] == {"username": "alice"} and len(manifest["documents"]) == 1
    pdfs = [n for n in names if n.startswith("documents/")]
    assert len(pdfs) == 1 and archive.read(pdfs[0]) == original   # the plain file, not the stored ciphertext
    assert all(not n.startswith("/") and ".." not in n for n in names)
    activity = json.loads(archive.read("activity.json"))
    assert {a["event"] for a in activity} >= {"upload", "export"}


def _upload_for_two(client, alice_headers):
    bob, bob_headers = _user("bobby")
    assert _upload(client, alice_headers, "alice.pdf").status_code == 200
    assert _upload(client, bob_headers, "bob.pdf", extra=b"\n% bob's own").status_code == 200
    return bob, bob_headers


def test_one_users_export_never_includes_another_users_data(client):
    _, alice_headers = _user("alice")
    _upload_for_two(client, alice_headers)
    archive = _zip(client.get("/me/export", headers=alice_headers))
    blob = b"".join(archive.read(n) for n in archive.namelist())
    assert b"bob.pdf" not in blob and b"bobby" not in blob
    assert json.loads(archive.read("manifest.json"))["documents"][0]["document_name"] == "alice.pdf"


def test_the_export_lists_records_that_have_no_stored_file(client, environment):
    user, headers = _user("alice")
    environment["collection"].upsert(
        ids=["legacy-chunk"], embeddings=[[0.1] * 384], documents=["old text"],
        metadatas=[{"session_id": user.owner_key, "document_name": "old.pdf", "page": 1, "patient_label": "Patient A"}],
    )
    manifest = json.loads(_zip(client.get("/me/export", headers=headers)).read("manifest.json"))
    assert manifest["documents"] == [] and manifest["documents_without_a_stored_file"][0]["document_name"] == "old.pdf"


def test_the_export_is_rate_limited(client):
    _, headers = _user("alice")
    codes = [client.get("/me/export", headers=headers).status_code for _ in range(6)]
    assert codes == [200] * 5 + [429]


def test_the_export_never_contains_questions_or_answers(client, monkeypatch):
    user, headers = _user("alice")
    monkeypatch.setattr(main_module, "list_document_records", lambda owner: [
        {"document_id": "d1", "document_name": "r.pdf", "patient_label": "Patient A"}])
    monkeypatch.setattr(main_module, "answer_question", lambda *a, **k: {"answer": "ok", "sources": []})
    client.post("/ask", headers=headers, json={"question": "Does Jane Doe have anaemia?", "document_ids": ["d1"], "patient_label": "Patient A"})
    archive = _zip(client.get("/me/export", headers=headers))
    assert b"Jane Doe" not in archive.read("activity.json") and b"anaemia" not in archive.read("activity.json")


# ── erasure ──────────────────────────────────────────────────────────────────

def test_erasing_removes_the_account_and_everything_it_owns_and_nothing_else(client, environment):
    alice, alice_headers = _user("alice")
    bob, bob_headers = _upload_for_two(client, alice_headers)
    uploads, collection = environment["uploads"], environment["collection"]
    # an orphan file of Alice's, and one that merely looks similar
    (uploads / f"{alice.owner_key}_orphan_left-behind.pdf").write_bytes(b"x")
    (uploads / f"{alice.owner_key}x_{'a' * 32}_decoy.pdf").write_bytes(b"x")  # a different owner key
    before_bob = sorted(p.name for p in uploads.iterdir() if p.name.startswith(bob.owner_key))

    response = client.post("/me/erase", headers=alice_headers, json={"confirm_username": "alice", "password": PASSWORD})
    assert response.status_code == 200 and response.json()["erased"] is True and response.json()["documents"] == 1

    assert auth.find_user("alice") is None
    assert client.get("/documents", headers=alice_headers).status_code == 401           # the token no longer works
    assert collection.get(where={"session_id": alice.owner_key})["ids"] == []
    assert not [p for p in uploads.iterdir() if p.name.startswith(f"{alice.owner_key}_")]
    # Bob's account, index and files are exactly as they were.
    assert auth.find_user("bobby") is not None
    assert collection.get(where={"session_id": bob.owner_key})["ids"]
    assert sorted(p.name for p in uploads.iterdir() if p.name.startswith(bob.owner_key)) == before_bob
    assert (uploads / f"{alice.owner_key}x_{'a' * 32}_decoy.pdf").exists()
    assert client.get("/documents", headers=bob_headers).json()["records"][0]["document_name"] == "bob.pdf"


@pytest.mark.parametrize("body,fragment", [
    ({"confirm_username": "someone-else", "password": PASSWORD}, "username"),
    ({"confirm_username": "alice", "password": "wrong password!!"}, "password"),
    ({"confirm_username": "alice", "password": ""}, "password"),
])
def test_erasure_needs_the_username_and_password_and_changes_nothing_otherwise(client, environment, body, fragment):
    alice, headers = _user("alice")
    _upload(client, headers)
    response = client.post("/me/erase", headers=headers, json=body)
    assert response.status_code == 403 and fragment in response.json()["detail"]
    assert auth.find_user("alice") is not None
    assert environment["collection"].get(where={"session_id": alice.owner_key})["ids"]


def test_a_single_sign_on_user_erases_with_the_username_alone_and_can_start_fresh(client, monkeypatch):
    monkeypatch.setattr(config, "OIDC_ENABLED", True)
    monkeypatch.setattr(config, "OIDC_ISSUER", "https://idp.example.org")
    monkeypatch.setattr(config, "OIDC_ALLOWED_EMAIL_DOMAINS", ("corp.example",))
    claims = {"iss": "https://idp.example.org", "sub": "sub-1", "email": "alice@corp.example", "email_verified": True, "iat": int(__import__("time").time())}
    sso = oidc.provision_user(claims)
    headers = {"Authorization": f"Bearer {auth.issue_token(sso)}"}
    assert auth.has_password(sso.id) is False
    assert client.post("/me/erase", headers=headers, json={"confirm_username": "nope"}).status_code == 403
    assert client.post("/me/erase", headers=headers, json={"confirm_username": sso.username}).status_code == 200
    assert auth.find_user(sso.username) is None
    again = oidc.provision_user(claims)   # signing in again creates a brand-new account
    assert again.id != sso.id


def test_the_audit_trail_keeps_only_the_pseudonymous_id_after_erasure(client):
    alice, headers = _user("alice")
    client.get("/documents", headers=headers)
    client.post("/auth/login", json={"username": "alice", "password": PASSWORD})
    client.post("/me/erase", headers=headers, json={"confirm_username": "alice", "password": PASSWORD})
    ok, checked, _ = audit.verify()
    assert ok is True and checked >= 2
    erased = [e for e in audit.export() if e["event"] == "erase_account"]
    assert len(erased) == 1 and erased[0]["user_id"] == alice.id
    assert "alice" not in json.dumps(list(audit.export()))


def test_wrong_passwords_on_the_erase_form_count_towards_lockout(client, monkeypatch):
    """Guessing a password through the erase form is guessing like any other, and is limited alike."""
    monkeypatch.setattr(config, "AUTH_MAX_FAILED_ATTEMPTS", 2)
    _, headers = _user("alice")
    for _ in range(2):
        client.post("/me/erase", headers=headers, json={"confirm_username": "alice", "password": "wrong password!!"})
    assert client.post("/auth/login", json={"username": "alice", "password": PASSWORD}).status_code == 429
    assert auth.find_user("alice") is not None


def _break_audit(monkeypatch, tmp_path):
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("x")
    monkeypatch.setattr(config, "AUDIT_DB_PATH", str(blocker / "audit.db"))


def test_strict_mode_does_not_erase_when_the_erasure_cannot_be_recorded(client, monkeypatch, tmp_path, environment):
    alice, headers = _user("alice")
    _upload(client, headers)
    _break_audit(monkeypatch, tmp_path)
    monkeypatch.setattr(config, "STRICT", True)
    response = client.post("/me/erase", headers=headers, json={"confirm_username": "alice", "password": PASSWORD})
    assert response.status_code == 503
    assert auth.find_user("alice") is not None and environment["collection"].get(where={"session_id": alice.owner_key})["ids"]


def test_standard_mode_still_erases_when_the_audit_trail_is_broken(client, monkeypatch, tmp_path):
    _user("alice")
    headers = {"Authorization": f"Bearer {auth.issue_token(auth.find_user('alice'))}"}
    _break_audit(monkeypatch, tmp_path)
    assert client.post("/me/erase", headers=headers, json={"confirm_username": "alice", "password": PASSWORD}).status_code == 200


def test_an_administrator_can_erase_a_person_from_the_command_line(client, environment, capsys):
    alice, headers = _user("alice")
    _upload(client, headers)
    os.environ["UPLOAD_DIR"] = str(environment["uploads"])
    try:
        assert auth._cli(["erase-user", "alice"]) == 0
        assert "1 document(s)" in capsys.readouterr().out
        assert auth._cli(["erase-user", "alice"]) == 1  # already gone
    finally:
        os.environ["UPLOAD_DIR"] = os.path.join(os.environ["DATA_DIR"], "uploads")
    assert auth.find_user("alice") is None and environment["collection"].get(where={"session_id": alice.owner_key})["ids"] == []
    assert any(e["event"] == "erase_account" and e["user_id"] == "cli" for e in audit.export())
