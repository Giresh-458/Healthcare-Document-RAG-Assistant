"""Authentication: accounts, lockout, tokens, endpoint protection and per-user isolation."""
import base64
import json
import logging

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app import auth, config
from app.main import app

PASSWORD = "correct horse battery"


@pytest.fixture(autouse=True)
def auth_on(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "AUTH_ENABLED", True)
    monkeypatch.setattr(config, "AUTH_DB_PATH", str(tmp_path / "auth.db"))
    monkeypatch.setattr(config, "AUTH_SECRET_KEY", "s" * 48)
    monkeypatch.setattr(config, "ALLOW_REGISTRATION", False)
    monkeypatch.setattr(main_module, "APP_API_TOKEN", "")
    monkeypatch.setattr(main_module, "UPLOAD_DIR", str(tmp_path / "uploads"))


@pytest.fixture
def client():
    return TestClient(app)


def _login(client, username="alice", password=PASSWORD):
    return client.post("/auth/login", json={"username": username, "password": password})


def _bearer(client, username="alice", password=PASSWORD, create=True):
    if create:
        auth.create_user(username, password)
    token = _login(client, username, password).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


# ── passwords and accounts ───────────────────────────────────────────────────

def test_password_hash_roundtrip_and_unique_salt():
    first, second = auth.hash_password("pw-one-pw-one"), auth.hash_password("pw-one-pw-one")
    assert first != second
    assert auth.verify_password("pw-one-pw-one", first)
    assert not auth.verify_password("pw-two-pw-two", first)
    assert not auth.verify_password("x", "not-a-hash")
    assert not auth.verify_password("x", "bcrypt$1$2$3$4$5")


@pytest.mark.parametrize("username,password", [
    ("ab", PASSWORD),                    # username too short
    ("bad name", PASSWORD),              # space not allowed
    ("alice", "short"),                  # below minimum length
    ("alice@example.com", "alice@example.com"),  # password equals username
    ("alice", "x" * 300),                # above maximum length
])
def test_create_user_rejects_invalid_input(username, password):
    with pytest.raises(auth.InvalidInput):
        auth.create_user(username, password)


def test_usernames_are_unique_ignoring_case():
    auth.create_user("Alice", PASSWORD)
    with pytest.raises(auth.UserExists):
        auth.create_user("alice", PASSWORD)


def test_unknown_user_and_wrong_password_look_the_same():
    auth.create_user("alice", PASSWORD)
    with pytest.raises(auth.InvalidCredentials) as unknown:
        auth.authenticate("nobody", PASSWORD)
    with pytest.raises(auth.InvalidCredentials) as wrong:
        auth.authenticate("alice", "wrong password!!")
    assert str(unknown.value) == str(wrong.value)


def test_account_locks_after_repeated_failures_then_recovers(monkeypatch):
    monkeypatch.setattr(config, "AUTH_MAX_FAILED_ATTEMPTS", 3)
    monkeypatch.setattr(config, "AUTH_LOCKOUT_MINUTES", 10)
    auth.create_user("alice", PASSWORD)
    for _ in range(2):
        with pytest.raises(auth.InvalidCredentials):
            auth.authenticate("alice", "wrong password!!", now=1000)
    with pytest.raises(auth.AccountLocked):
        auth.authenticate("alice", "wrong password!!", now=1000)
    # Even the right password is refused while locked...
    with pytest.raises(auth.AccountLocked) as locked:
        auth.authenticate("alice", PASSWORD, now=1100)
    assert 0 < locked.value.retry_after <= 500
    # ...and works once the lock has expired.
    assert auth.authenticate("alice", PASSWORD, now=1000 + 601).username == "alice"


def test_successful_login_resets_the_failure_counter(monkeypatch):
    monkeypatch.setattr(config, "AUTH_MAX_FAILED_ATTEMPTS", 3)
    auth.create_user("alice", PASSWORD)
    for _ in range(2):
        with pytest.raises(auth.InvalidCredentials):
            auth.authenticate("alice", "wrong password!!")
    auth.authenticate("alice", PASSWORD)
    for _ in range(2):  # would have locked without the reset
        with pytest.raises(auth.InvalidCredentials):
            auth.authenticate("alice", "wrong password!!")


def test_enable_user_clears_a_lockout(monkeypatch):
    monkeypatch.setattr(config, "AUTH_MAX_FAILED_ATTEMPTS", 2)
    auth.create_user("alice", PASSWORD)
    for _ in range(2):
        with pytest.raises((auth.InvalidCredentials, auth.AccountLocked)):
            auth.authenticate("alice", "wrong password!!")
    with pytest.raises(auth.AccountLocked):
        auth.authenticate("alice", PASSWORD)
    assert auth.set_disabled("alice", False)
    assert auth.authenticate("alice", PASSWORD).username == "alice"


def test_disabled_user_cannot_sign_in_or_use_tokens():
    user = auth.create_user("alice", PASSWORD)
    token = auth.issue_token(user)
    assert auth.set_disabled("alice", True)
    with pytest.raises(auth.InvalidCredentials):
        auth.authenticate("alice", PASSWORD)
    assert auth.verify_token(token) is None


def test_password_hashing_never_runs_while_holding_the_shared_lock(monkeypatch):
    """scrypt under the lock let a flood of logins stall every authenticated request."""
    user = auth.create_user("alice", PASSWORD)
    real_verify = auth.verify_password
    held = []

    def watching_verify(password, stored):
        held.append(auth._LOCK.locked())
        return real_verify(password, stored)

    monkeypatch.setattr(auth, "verify_password", watching_verify)
    auth.authenticate("alice", PASSWORD)
    with pytest.raises(auth.InvalidCredentials):
        auth.authenticate("alice", "wrong password!!")
    with pytest.raises(auth.InvalidCredentials):
        auth.authenticate("nobody", PASSWORD)  # unknown user: dummy hash
    auth.change_password(user, PASSWORD, "another long passphrase")
    assert held and not any(held)


def test_concurrent_wrong_guesses_are_all_counted(monkeypatch):
    import threading

    monkeypatch.setattr(config, "AUTH_MAX_FAILED_ATTEMPTS", 6)
    auth.create_user("alice", PASSWORD)
    results = []

    def guess():
        try:
            auth.authenticate("alice", "wrong password!!")
        except auth.AuthError as exc:
            results.append(type(exc).__name__)

    threads = [threading.Thread(target=guess) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    # Six simultaneous guesses must reach the limit, not undercount it.
    with pytest.raises(auth.AccountLocked):
        auth.authenticate("alice", PASSWORD)
    assert results.count("AccountLocked") == 1


# ── tokens ───────────────────────────────────────────────────────────────────

def test_token_roundtrip_expiry_and_tampering():
    user = auth.create_user("alice", PASSWORD)
    token = auth.issue_token(user, now=1_000)
    assert auth.verify_token(token, now=1_001).id == user.id
    assert auth.verify_token(token, now=1_000 + config.AUTH_TOKEN_TTL_HOURS * 3600) is None  # expired

    body, signature = token.split(".")
    claims = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
    claims["sub"] = "someone-else"
    forged = base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=").decode()
    assert auth.verify_token(f"{forged}.{signature}", now=1_001) is None
    # Always change the signature (a fixed replacement would sometimes equal the real one).
    other = "B" if signature[-1] != "B" else "C"
    assert auth.verify_token(f"{body}.{signature[:-1]}{other}", now=1_001) is None
    for junk in ("", "abc", "a.b.c", "....", None):
        assert auth.verify_token(junk) is None


def test_token_signed_with_another_key_is_rejected(monkeypatch):
    user = auth.create_user("alice", PASSWORD)
    token = auth.issue_token(user)
    monkeypatch.setattr(config, "AUTH_SECRET_KEY", "z" * 48)
    assert auth.verify_token(token) is None


def test_changing_the_password_invalidates_earlier_tokens():
    user = auth.create_user("alice", PASSWORD)
    old_token = auth.issue_token(user)
    auth.change_password(user, PASSWORD, "a brand new passphrase")
    assert auth.verify_token(old_token) is None
    assert auth.verify_token(auth.issue_token(user)).id == user.id


def test_generated_secret_is_persisted_when_no_key_is_configured(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "AUTH_SECRET_KEY", "")
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(auth, "_secret_cache", {})
    user = auth.create_user("alice", PASSWORD)
    token = auth.issue_token(user)
    monkeypatch.setattr(auth, "_secret_cache", {})  # simulate a restart
    assert auth.verify_token(token).id == user.id
    assert (tmp_path / "data" / ".auth_secret").exists()


# ── bootstrap and CLI ────────────────────────────────────────────────────────

def test_bootstrap_user_is_created_once(monkeypatch):
    monkeypatch.setattr(config, "AUTH_BOOTSTRAP_USERNAME", "admin")
    monkeypatch.setattr(config, "AUTH_BOOTSTRAP_PASSWORD", PASSWORD)
    assert auth.ensure_bootstrap_user().username == "admin"
    assert auth.ensure_bootstrap_user() is None
    assert auth.user_count() == 1


def test_bootstrap_warns_when_unconfigured(monkeypatch, caplog):
    monkeypatch.setattr(config, "AUTH_BOOTSTRAP_USERNAME", "")
    with caplog.at_level(logging.WARNING, logger="healthrag.auth"):
        assert auth.ensure_bootstrap_user() is None
    assert "no user exists" in caplog.text


def test_cli_creates_a_user(monkeypatch, capsys):
    monkeypatch.setattr(auth.getpass, "getpass", lambda prompt="": PASSWORD)
    assert auth._cli(["create-user", "carol"]) == 0
    assert auth.authenticate("carol", PASSWORD).username == "carol"
    assert auth._cli(["create-user", "carol"]) == 1  # already exists
    assert auth._cli(["nonsense"]) == 2


# ── endpoints ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("method,path,kwargs", [
    ("get", "/documents", {}),
    ("get", "/auth/me", {}),
    ("get", "/document-pdf", {"params": {"document_id": "x"}}),
    ("delete", "/documents/abc", {}),
    ("post", "/ask", {"json": {"question": "hb?"}}),
    ("post", "/system1/test", {"json": {"api_key": "k"}}),
    ("post", "/upload", {"files": {"file": ("a.pdf", b"%PDF-1.4", "application/pdf")}}),
    ("post", "/auth/password", {"json": {"current_password": "a", "new_password": "b"}}),
])
def test_data_endpoints_require_a_signed_in_user(client, method, path, kwargs):
    response = getattr(client, method)(path, **kwargs)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize("header", ["Bearer", "Bearer not-a-token", "Basic abc", "abc.def", ""])
def test_malformed_authorization_headers_are_rejected(client, header):
    assert client.get("/documents", headers={"Authorization": header}).status_code == 401


def test_health_and_auth_config_stay_public(client):
    assert client.get("/health").status_code == 200
    assert client.get("/auth/config").json() == {
        "auth_enabled": True, "registration_enabled": False, "local_login_enabled": True,
        "oidc_enabled": False, "oidc_provider_name": config.OIDC_PROVIDER_NAME,
        "privacy_mode": "standard", "local_llm_model": config.LOCAL_LLM_MODEL,
    }


def test_login_success_and_failure(client):
    auth.create_user("alice", PASSWORD)
    ok = _login(client)
    assert ok.status_code == 200
    body = ok.json()
    assert body["token_type"] == "bearer" and body["expires_in"] == config.AUTH_TOKEN_TTL_HOURS * 3600
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {body['access_token']}"}).json() == {"username": "alice"}

    wrong_user = _login(client, "nobody")
    wrong_pass = _login(client, "alice", "wrong password!!")
    assert wrong_user.status_code == wrong_pass.status_code == 401
    assert wrong_user.json() == wrong_pass.json()


def test_login_locks_out_with_429_and_retry_after(client, monkeypatch):
    monkeypatch.setattr(config, "AUTH_MAX_FAILED_ATTEMPTS", 2)
    auth.create_user("alice", PASSWORD)
    assert _login(client, password="wrong password!!").status_code == 401
    locked = _login(client, password="wrong password!!")
    assert locked.status_code == 429 and int(locked.headers["retry-after"]) > 0
    assert _login(client).status_code == 429  # right password, still locked


def test_login_attempts_are_rate_limited_per_client_ip(client, monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_LOGIN_PER_IP", 3)
    for _ in range(3):
        assert _login(client, "nobody").status_code == 401
    blocked = _login(client, "nobody")
    assert blocked.status_code == 429 and "retry-after" in blocked.headers


def test_registration_is_closed_by_default(client):
    response = client.post("/auth/register", json={"username": "mallory", "password": PASSWORD})
    assert response.status_code == 403
    assert auth.user_count() == 0


def test_registration_when_enabled(client, monkeypatch):
    monkeypatch.setattr(config, "ALLOW_REGISTRATION", True)
    assert client.get("/auth/config").json()["registration_enabled"] is True
    created = client.post("/auth/register", json={"username": "bob", "password": PASSWORD})
    assert created.status_code == 201 and "password" not in created.text
    assert client.post("/auth/register", json={"username": "BOB", "password": PASSWORD}).status_code == 409
    assert client.post("/auth/register", json={"username": "eve", "password": "short"}).status_code == 422
    assert _login(client, "bob").status_code == 200


def test_password_change_via_api(client):
    headers = _bearer(client)
    wrong = client.post("/auth/password", headers=headers,
                        json={"current_password": "nope nope nope", "new_password": "another long passphrase"})
    assert wrong.status_code == 401
    weak = client.post("/auth/password", headers=headers,
                       json={"current_password": PASSWORD, "new_password": "short"})
    assert weak.status_code == 422
    changed = client.post("/auth/password", headers=headers,
                          json={"current_password": PASSWORD, "new_password": "another long passphrase"})
    assert changed.status_code == 200
    assert client.get("/auth/me", headers=headers).status_code == 401  # old token revoked
    fresh = {"Authorization": f"Bearer {changed.json()['access_token']}"}
    assert client.get("/auth/me", headers=fresh).status_code == 200
    assert _login(client, password=PASSWORD).status_code == 401
    assert _login(client, password="another long passphrase").status_code == 200


def test_auth_endpoints_are_404_when_authentication_is_disabled(client, monkeypatch):
    monkeypatch.setattr(config, "AUTH_ENABLED", False)
    assert _login(client).status_code == 404
    assert client.get("/auth/config").json() == {
        "auth_enabled": False, "registration_enabled": False, "local_login_enabled": False,
        "oidc_enabled": False, "oidc_provider_name": config.OIDC_PROVIDER_NAME,
        "privacy_mode": "standard", "local_llm_model": config.LOCAL_LLM_MODEL,
    }


# ── per-user ownership ───────────────────────────────────────────────────────

def test_each_user_only_reaches_their_own_data_and_client_session_ids_are_ignored(client, monkeypatch):
    seen = []
    monkeypatch.setattr(main_module, "list_documents", lambda owner: seen.append(owner) or [])
    monkeypatch.setattr(main_module, "list_document_records", lambda owner: [])
    alice_headers = _bearer(client, "alice")
    bob_headers = _bearer(client, "bobby")
    alice = auth.authenticate("alice", PASSWORD)
    bob = auth.authenticate("bobby", PASSWORD)
    assert alice.owner_key != bob.owner_key

    client.get("/documents", headers=alice_headers)
    client.get("/documents", headers=bob_headers)
    # Alice names Bob's key, and a made-up one: both are ignored.
    client.get("/documents", params={"session_id": bob.owner_key}, headers=alice_headers)
    client.get("/documents", params={"session_id": "x" * 20}, headers=alice_headers)
    assert seen == [alice.owner_key, bob.owner_key, alice.owner_key, alice.owner_key]


def test_upload_and_delete_use_the_signed_in_users_key(client, monkeypatch):
    captured = {}
    monkeypatch.setattr(main_module, "find_upload_by_hash", lambda owner, digest: None)
    monkeypatch.setattr(main_module, "process_pdf", lambda *a, **k: [{"text": "Hb 14", "page": 1, "document_name": "r.pdf"}])
    monkeypatch.setattr(main_module, "chunk_text", lambda pages: [{"text": "Hb 14", "metadata": {"document_name": "r.pdf", "page": 1}}])
    monkeypatch.setattr(main_module, "add_documents", lambda chunks, owner, **k: captured.update(owner=owner))
    monkeypatch.setattr(main_module, "delete_upload", lambda upload_dir, owner, doc: captured.update(deleted_for=owner) or {"document_id": doc, "document_names": [], "files_removed": 0})
    headers = _bearer(client)
    alice = auth.authenticate("alice", PASSWORD)

    response = client.post(
        "/upload", headers=headers, data={"session_id": "attacker-chosen-session"},
        files={"file": ("r.pdf", b"%PDF-1.4 body", "application/pdf")},
    )
    assert response.status_code == 200, response.text
    assert captured["owner"] == alice.owner_key
    assert client.delete("/documents/abc123", headers=headers, params={"session_id": "other-session-000000"}).status_code == 200
    assert captured["deleted_for"] == alice.owner_key


def test_ask_does_not_need_a_session_id_when_signed_in(client, monkeypatch):
    seen = {}
    monkeypatch.setattr(main_module, "list_document_records", lambda owner: seen.setdefault("owner", owner) and [{"document_id": "d1", "document_name": "r.pdf", "patient_label": "Patient A"}])
    monkeypatch.setattr(main_module, "answer_question", lambda *a, **k: {"answer": "ok", "sources": []})
    headers = _bearer(client)
    response = client.post("/ask", headers=headers, json={"question": "What is the hemoglobin?", "document_ids": ["d1"]})
    assert response.status_code == 200
    assert seen["owner"] == auth.authenticate("alice", PASSWORD).owner_key


def test_shared_app_token_is_still_enforced_on_top_of_user_auth(client, monkeypatch):
    monkeypatch.setattr(main_module, "APP_API_TOKEN", "gate")
    headers = _bearer(client)
    assert client.get("/documents", headers=headers).status_code == 401
    assert client.get("/documents", headers={**headers, "X-App-Token": "gate"}).status_code == 200


# ── hardening ────────────────────────────────────────────────────────────────

def test_security_headers_and_no_store(client):
    headers = _bearer(client)
    response = client.get("/documents", headers=headers)
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["cache-control"] == "no-store"
    assert "no-store" not in client.get("/health").headers.get("cache-control", "")


def test_oversized_request_bodies_are_rejected_early(client):
    headers = _bearer(client)
    response = client.post("/ask", headers={**headers, "Content-Type": "application/json"},
                           content=b"x" * (main_module.MAX_BODY_BYTES + 10))
    assert response.status_code == 413


def test_audit_log_never_contains_passwords(client, caplog):
    auth.create_user("alice", PASSWORD)
    with caplog.at_level(logging.INFO, logger="healthrag.audit"):
        _login(client, "alice", "wrong password!!")
        _login(client, "alice", PASSWORD)
        _login(client, "bad name; drop table", "pw")
    assert "login_failed" in caplog.text and "login user=" in caplog.text
    assert "wrong password" not in caplog.text and PASSWORD not in caplog.text
    assert "drop table" not in caplog.text and "<invalid>" in caplog.text
