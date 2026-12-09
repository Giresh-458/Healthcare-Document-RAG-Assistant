"""Single sign-on: who may sign in, how identities map to accounts, and the API exchange."""
import os
import subprocess
import sys
import tomllib

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app import auth, config, oidc
from app.main import app

ISSUER = "https://idp.example.org"
PASSWORD = "correct horse battery"


@pytest.fixture(autouse=True)
def sso_on(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "AUTH_ENABLED", True)
    monkeypatch.setattr(config, "AUTH_DB_PATH", str(tmp_path / "auth.db"))
    monkeypatch.setattr(config, "AUTH_SECRET_KEY", "s" * 48)
    monkeypatch.setattr(config, "ALLOW_REGISTRATION", False)
    monkeypatch.setattr(config, "LOCAL_LOGIN_ENABLED", True)
    monkeypatch.setattr(config, "OIDC_ENABLED", True)
    monkeypatch.setattr(config, "OIDC_ISSUER", ISSUER)
    monkeypatch.setattr(config, "OIDC_ALLOWED_EMAIL_DOMAINS", ("corp.example",))
    monkeypatch.setattr(config, "OIDC_ALLOWED_EMAILS", ())
    monkeypatch.setattr(config, "OIDC_ALLOW_ANY_USER", False)
    monkeypatch.setattr(config, "OIDC_REQUIRE_EMAIL_VERIFIED", True)
    monkeypatch.setattr(config, "OIDC_PROVIDER_NAME", "Corp SSO")
    monkeypatch.setattr(main_module, "APP_API_TOKEN", "")


def claims(**overrides):
    base = {"iss": ISSUER, "sub": "sub-123", "email": "alice@corp.example", "email_verified": True, "name": "Alice"}
    base.update(overrides)
    return base


@pytest.fixture
def client():
    return TestClient(app)


# ── policy ───────────────────────────────────────────────────────────────────

def test_allowed_domain_signs_in():
    assert oidc.provision_user(claims()).username == "alice@corp.example"


def test_sso_disabled_denies_everyone(monkeypatch):
    monkeypatch.setattr(config, "OIDC_ENABLED", False)
    with pytest.raises(oidc.SsoDenied):
        oidc.provision_user(claims())


def test_fails_closed_without_an_allow_list(monkeypatch):
    monkeypatch.setattr(config, "OIDC_ALLOWED_EMAIL_DOMAINS", ())
    with pytest.raises(oidc.SsoDenied, match="allow-list"):
        oidc.provision_user(claims())
    assert auth.user_count() == 0


def test_allow_any_user_must_be_switched_on_explicitly(monkeypatch):
    monkeypatch.setattr(config, "OIDC_ALLOWED_EMAIL_DOMAINS", ())
    monkeypatch.setattr(config, "OIDC_ALLOW_ANY_USER", True)
    assert oidc.provision_user(claims(email="anyone@elsewhere.example", sub="x")).username == "anyone@elsewhere.example"


@pytest.mark.parametrize("email", [
    "mallory@evil.example",
    "alice@corp.example.evil.example",   # suffix trick
    "alice@evilcorp.example",
    "alice@sub.corp.example",            # subdomains are not implied
    "alice@corp.example@evil.example",   # two @
    "@corp.example",
    "alice@",
    "corp.example",
    "",
])
def test_only_the_exact_domain_is_admitted(email):
    with pytest.raises(oidc.SsoDenied):
        oidc.provision_user(claims(email=email))


def test_domain_and_email_matching_ignore_case(monkeypatch):
    assert oidc.provision_user(claims(email="Alice@CORP.Example")).username == "alice@corp.example"
    monkeypatch.setattr(config, "OIDC_ALLOWED_EMAIL_DOMAINS", ())
    monkeypatch.setattr(config, "OIDC_ALLOWED_EMAILS", ("bob@other.example",))
    assert oidc.provision_user(claims(email="BOB@other.example", sub="b")).username == "bob@other.example"
    with pytest.raises(oidc.SsoDenied):
        oidc.provision_user(claims(email="eve@other.example", sub="e"))


@pytest.mark.parametrize("verified", [False, None, "false", "no", 0])
def test_unverified_email_is_refused(verified):
    with pytest.raises(oidc.SsoDenied, match="not verified"):
        oidc.provision_user(claims(email_verified=verified))


def test_missing_email_verified_claim_is_refused_but_can_be_relaxed(monkeypatch):
    raw = claims()
    del raw["email_verified"]
    with pytest.raises(oidc.SsoDenied):
        oidc.provision_user(raw)
    assert oidc.provision_user(claims(email_verified="true")).username == "alice@corp.example"
    monkeypatch.setattr(config, "OIDC_REQUIRE_EMAIL_VERIFIED", False)
    assert oidc.provision_user(raw).username == "alice@corp.example"


@pytest.mark.parametrize("issuer", ["https://other-idp.example.org", "", "http://idp.example.org"])
def test_tokens_from_another_issuer_are_refused(issuer):
    with pytest.raises(oidc.SsoDenied, match="trust"):
        oidc.provision_user(claims(iss=issuer))


def test_trailing_slash_on_the_issuer_is_tolerated():
    assert oidc.provision_user(claims(iss=ISSUER + "/")).username == "alice@corp.example"


@pytest.mark.parametrize("subject", ["", "   ", "x" * 300])
def test_unusable_subjects_are_refused(subject):
    with pytest.raises(oidc.SsoDenied):
        oidc.provision_user(claims(sub=subject))


# ── account mapping ──────────────────────────────────────────────────────────

def test_same_identity_maps_to_the_same_account_and_distinct_ones_to_distinct():
    first = oidc.provision_user(claims())
    again = oidc.provision_user(claims(email="renamed@corp.example"))  # email changed at the provider
    other = oidc.provision_user(claims(sub="sub-999", email="bob@corp.example"))
    assert again.id == first.id and again.owner_key == first.owner_key
    assert other.id != first.id
    assert auth.user_count() == 2


def test_same_subject_from_a_different_issuer_is_a_different_account(monkeypatch):
    first = oidc.provision_user(claims())
    monkeypatch.setattr(config, "OIDC_ISSUER", "https://idp2.example.org")
    second = oidc.provision_user(claims(iss="https://idp2.example.org"))
    assert first.id != second.id


def test_an_email_never_attaches_to_an_existing_local_account():
    """Whoever controls alice@corp.example at the provider must not inherit a local 'alice@corp.example'."""
    local = auth.create_user("alice@corp.example", PASSWORD)
    sso = oidc.provision_user(claims())
    assert sso.id != local.id and sso.owner_key != local.owner_key
    assert sso.username == "alice@corp.example-sso"
    assert auth.authenticate("alice@corp.example", PASSWORD).id == local.id


def test_sso_accounts_have_no_password():
    sso = oidc.provision_user(claims())
    assert not auth.verify_password("!", auth.SSO_NO_PASSWORD)
    for guess in ("!", PASSWORD, "", auth.SSO_NO_PASSWORD):
        with pytest.raises(auth.InvalidCredentials):
            auth.authenticate(sso.username, guess)
    with pytest.raises(auth.InvalidCredentials):
        auth.change_password(sso, "!", "a brand new passphrase")


def test_sso_users_get_working_tokens_and_can_be_disabled():
    sso = oidc.provision_user(claims())
    token = auth.issue_token(sso)
    assert auth.verify_token(token).id == sso.id
    assert auth.set_disabled(sso.username, True)
    assert auth.verify_token(token) is None
    with pytest.raises(auth.InvalidCredentials, match="disabled"):
        oidc.provision_user(claims())


def test_usernames_from_odd_emails_are_made_valid():
    user = oidc.provision_user(claims(email="we ird+tag@corp.example", sub="w"))
    assert auth._USERNAME_RE.match(user.username)


# ── Streamlit [auth] secrets ─────────────────────────────────────────────────

def test_streamlit_secrets_toml_is_valid_and_complete(monkeypatch):
    monkeypatch.setattr(config, "OIDC_CLIENT_ID", "client-id")
    monkeypatch.setattr(config, "OIDC_CLIENT_SECRET", 'se"cret\\value')
    monkeypatch.setattr(config, "OIDC_COOKIE_SECRET", "c" * 40)
    monkeypatch.setattr(config, "OIDC_REDIRECT_URI", "https://healthrag.example.org/oauth2callback")
    monkeypatch.setattr(config, "OIDC_SCOPES", "email profile")
    section = tomllib.loads(oidc.streamlit_secrets_toml())["auth"]
    assert section["client_secret"] == 'se"cret\\value'  # quoting survives
    assert section["server_metadata_url"] == ISSUER + "/.well-known/openid-configuration"
    assert section["redirect_uri"].endswith("/oauth2callback")
    assert section["client_kwargs"]["scope"] == "openid email profile"  # openid is always requested


def test_secrets_file_is_written_where_asked(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "OIDC_CLIENT_ID", "client-id")
    monkeypatch.setattr(config, "OIDC_CLIENT_SECRET", "secret")
    monkeypatch.setattr(config, "OIDC_COOKIE_SECRET", "c" * 40)
    monkeypatch.setattr(config, "OIDC_REDIRECT_URI", "https://h.example/oauth2callback")
    path = oidc.write_streamlit_secrets(str(tmp_path / "nested" / "s.toml"))
    assert tomllib.loads(open(path, encoding="utf-8").read())["auth"]["client_id"] == "client-id"
    if os.name != "nt":
        assert oct(os.stat(path).st_mode & 0o777) == "0o600"


# ── API ──────────────────────────────────────────────────────────────────────

def _exchange(client, identity=None, secret=None):
    headers = {"X-Service-Auth": auth.service_secret() if secret is None else secret}
    return client.post("/auth/oidc/exchange", json=identity or {
        "issuer": ISSUER, "subject": "sub-123", "email": "alice@corp.example",
        "email_verified": True, "name": "Alice",
    }, headers=headers)


def test_auth_config_advertises_sso(client):
    body = client.get("/auth/config").json()
    assert body["oidc_enabled"] is True and body["oidc_provider_name"] == "Corp SSO"
    assert body["local_login_enabled"] is True


def test_exchange_returns_a_working_token(client):
    response = _exchange(client)
    assert response.status_code == 200, response.text
    token = response.json()["access_token"]
    me = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.json() == {"username": "alice@corp.example"}


@pytest.mark.parametrize("secret", ["", "wrong", "0" * 64])
def test_exchange_requires_the_service_secret(client, secret):
    assert _exchange(client, secret=secret).status_code == 401
    assert auth.user_count() == 0


def test_exchange_without_any_header_is_refused(client):
    response = client.post("/auth/oidc/exchange", json={"issuer": ISSUER, "subject": "s", "email": "a@corp.example", "email_verified": True})
    assert response.status_code == 401


def test_service_secret_depends_on_the_signing_key(monkeypatch):
    first = auth.service_secret()
    monkeypatch.setattr(config, "AUTH_SECRET_KEY", "z" * 48)
    assert auth.service_secret() != first
    assert not auth.verify_service_secret(first)


def test_exchange_applies_the_allow_list(client):
    response = _exchange(client, {"issuer": ISSUER, "subject": "e", "email": "eve@evil.example", "email_verified": True})
    assert response.status_code == 403
    assert auth.user_count() == 0
    unverified = _exchange(client, {"issuer": ISSUER, "subject": "u", "email": "u@corp.example", "email_verified": False})
    assert unverified.status_code == 403


def test_exchange_is_404_when_sso_is_disabled(client, monkeypatch):
    monkeypatch.setattr(config, "OIDC_ENABLED", False)
    assert _exchange(client).status_code == 404


def test_exchange_is_rate_limited(client, monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_LOGIN_PER_IP", 2)
    codes = [_exchange(client).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_exchange_honours_the_shared_api_gate(client, monkeypatch):
    monkeypatch.setattr(main_module, "APP_API_TOKEN", "gate")
    assert _exchange(client).status_code == 401
    ok = client.post("/auth/oidc/exchange", headers={"X-Service-Auth": auth.service_secret(), "X-App-Token": "gate"},
                     json={"issuer": ISSUER, "subject": "s", "email": "a@corp.example", "email_verified": True})
    assert ok.status_code == 200


def test_exchange_rejects_oversized_fields(client):
    response = _exchange(client, {"issuer": ISSUER, "subject": "x" * 600, "email": "a@corp.example", "email_verified": True})
    assert response.status_code == 422


def test_sso_users_data_is_separate_from_everyone_elses(client, monkeypatch):
    seen = []
    monkeypatch.setattr(main_module, "list_documents", lambda owner: seen.append(owner) or [])
    monkeypatch.setattr(main_module, "list_document_records", lambda owner: [])
    alice = _exchange(client).json()["access_token"]
    bob = _exchange(client, {"issuer": ISSUER, "subject": "b", "email": "bob@corp.example", "email_verified": True}).json()["access_token"]
    client.get("/documents", headers={"Authorization": f"Bearer {alice}"})
    client.get("/documents", headers={"Authorization": f"Bearer {bob}"})
    assert len(set(seen)) == 2


def test_password_sign_in_can_be_turned_off(client, monkeypatch):
    auth.create_user("alice", PASSWORD)
    monkeypatch.setattr(config, "LOCAL_LOGIN_ENABLED", False)
    monkeypatch.setattr(config, "ALLOW_REGISTRATION", True)
    assert client.post("/auth/login", json={"username": "alice", "password": PASSWORD}).status_code == 403
    assert client.post("/auth/register", json={"username": "bob", "password": PASSWORD}).status_code == 403
    body = client.get("/auth/config").json()
    assert body["local_login_enabled"] is False and body["registration_enabled"] is False
    # SSO keeps working.
    assert _exchange(client).status_code == 200


# ── startup validation ───────────────────────────────────────────────────────

def _import_config(**env):
    clean = {key: value for key, value in os.environ.items() if not key.startswith(("OIDC_", "LOCAL_LOGIN", "AUTH_"))}
    clean.update(env)
    clean["DATA_DIR"] = os.environ["DATA_DIR"]
    return subprocess.run(
        [sys.executable, "-c", "import app.config"], capture_output=True, text=True, env=clean,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    )


VALID = {
    "AUTH_ENABLED": "true", "OIDC_ENABLED": "true", "OIDC_ISSUER": ISSUER, "OIDC_CLIENT_ID": "id",
    "OIDC_CLIENT_SECRET": "secret", "OIDC_REDIRECT_URI": "https://h.example/oauth2callback",
    "OIDC_COOKIE_SECRET": "c" * 32,
}


def test_a_complete_sso_configuration_loads():
    assert _import_config(**VALID).returncode == 0


@pytest.mark.parametrize("missing", ["OIDC_ISSUER", "OIDC_CLIENT_ID", "OIDC_CLIENT_SECRET", "OIDC_REDIRECT_URI", "OIDC_COOKIE_SECRET"])
def test_missing_sso_settings_stop_the_start_up(missing):
    result = _import_config(**{**VALID, missing: ""})
    assert result.returncode != 0 and missing in result.stderr


@pytest.mark.parametrize("overrides,message", [
    ({"OIDC_REDIRECT_URI": "https://h.example/callback"}, "/oauth2callback"),
    ({"OIDC_COOKIE_SECRET": "short"}, "at least 32"),
    ({"OIDC_ISSUER": "http://idp.example.org"}, "https"),
    ({"AUTH_ENABLED": "false"}, "AUTH_ENABLED"),
])
def test_unsafe_sso_settings_are_rejected(overrides, message):
    result = _import_config(**{**VALID, **overrides})
    assert result.returncode != 0 and message in result.stderr


def test_disabling_password_login_without_sso_is_rejected():
    result = _import_config(AUTH_ENABLED="true", LOCAL_LOGIN_ENABLED="false")
    assert result.returncode != 0 and "OIDC_ENABLED" in result.stderr
