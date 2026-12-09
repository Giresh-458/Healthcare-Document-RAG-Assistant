"""Single sign-on: who may sign in, how identities map to accounts, and the API exchange."""
import os
import subprocess
import sys
import time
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
    base = {"iss": ISSUER, "sub": "sub-123", "email": "alice@corp.example", "email_verified": True,
            "name": "Alice", "iat": int(time.time())}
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
    payload = {"issued_at": int(time.time()), **(identity or {
        "issuer": ISSUER, "subject": "sub-123", "email": "alice@corp.example",
        "email_verified": True, "name": "Alice",
    })}
    return client.post("/auth/oidc/exchange", json=payload, headers=headers)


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


def test_exchange_is_rate_limited_per_identity(client, monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_SSO_PER_IDENTITY", 2)
    codes = [_exchange(client).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_one_refused_identity_cannot_lock_everyone_else_out(client, monkeypatch):
    """Every request comes from the web app's address, so the limit must not be keyed on it."""
    monkeypatch.setattr(config, "RATE_LIMIT_SSO_PER_IDENTITY", 2)
    attacker = {"issuer": ISSUER, "subject": "mallory", "email": "m@evil.example", "email_verified": True}
    assert [_exchange(client, attacker).status_code for _ in range(4)] == [403, 403, 429, 429]
    # A different person, from the very same client address, is unaffected.
    assert _exchange(client).status_code == 200


def test_exchange_refuses_a_stale_or_untimed_session(client):
    stale = int(time.time()) - (config.OIDC_MAX_SESSION_HOURS * 3600 + 60)
    identity = {"issuer": ISSUER, "subject": "s", "email": "a@corp.example", "email_verified": True}
    for issued_at in (stale, 0, int(time.time()) + 3600):
        headers = {"X-Service-Auth": auth.service_secret()}
        response = client.post("/auth/oidc/exchange", json={**identity, "issued_at": issued_at}, headers=headers)
        assert response.status_code == 403, issued_at
        assert "expired" in response.json()["detail"]
    assert auth.user_count() == 0


def test_exchange_honours_the_shared_api_gate(client, monkeypatch):
    monkeypatch.setattr(main_module, "APP_API_TOKEN", "gate")
    assert _exchange(client).status_code == 401
    ok = client.post("/auth/oidc/exchange", headers={"X-Service-Auth": auth.service_secret(), "X-App-Token": "gate"},
                     json={"issuer": ISSUER, "subject": "s", "email": "a@corp.example", "email_verified": True,
                           "issued_at": int(time.time())})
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
    "AUTH_ENABLED": "true", "AUTH_SECRET_KEY": "k" * 40, "OIDC_ENABLED": "true", "OIDC_ISSUER": ISSUER, "OIDC_CLIENT_ID": "id",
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


@pytest.mark.parametrize("overrides", [
    {"OIDC_ISSUER": "http://localhost.evil.example"},       # prefix match used to let these through
    {"OIDC_ISSUER": "http://127.0.0.1.evil.example"},
    {"OIDC_ISSUER": "http://localhost@evil.example"},
    {"OIDC_ISSUER": "ftp://idp.example.org"},
    {"OIDC_ISSUER": "https://"},
    {"OIDC_REDIRECT_URI": "http://app.example.com/oauth2callback"},
    {"OIDC_REDIRECT_URI": "http://localhost.evil.example/oauth2callback"},
])
def test_plain_http_is_only_allowed_for_the_loopback_host_itself(overrides):
    result = _import_config(**{**VALID, **overrides})
    assert result.returncode != 0 and ("https" in result.stderr), result.stderr[-300:]


@pytest.mark.parametrize("overrides", [
    {"OIDC_ISSUER": "http://localhost:9100", "OIDC_REDIRECT_URI": "http://localhost:8501/oauth2callback"},
    {"OIDC_ISSUER": "http://127.0.0.1:9100", "OIDC_REDIRECT_URI": "http://127.0.0.1:8501/oauth2callback"},
    {"OIDC_ISSUER": "https://login.microsoftonline.com/tenant/v2.0"},
])
def test_loopback_http_and_https_issuers_are_accepted(overrides):
    assert _import_config(**{**VALID, **overrides}).returncode == 0


def test_allow_any_user_together_with_an_allow_list_is_rejected_at_startup():
    result = _import_config(**{**VALID, "OIDC_ALLOW_ANY_USER": "true", "OIDC_ALLOWED_EMAIL_DOMAINS": "contoso.com"})
    assert result.returncode != 0 and "conflicts" in result.stderr


def test_sso_requires_an_explicit_signing_key():
    result = _import_config(**{**VALID, "AUTH_SECRET_KEY": ""})
    assert result.returncode != 0 and "AUTH_SECRET_KEY" in result.stderr


def test_an_allow_list_always_wins_over_allow_any_user_at_runtime(monkeypatch):
    """Defence in depth: even if the settings were combined, the list is not widened."""
    monkeypatch.setattr(config, "OIDC_ALLOW_ANY_USER", True)
    with pytest.raises(oidc.SsoDenied, match="permitted"):
        oidc.provision_user(claims(email="someone@gmail.example", sub="g"))
    assert oidc.provision_user(claims()).username == "alice@corp.example"


# ── session age ──────────────────────────────────────────────────────────────

def test_sessions_older_than_the_limit_are_refused_and_fresh_ones_pass(monkeypatch):
    monkeypatch.setattr(config, "OIDC_MAX_SESSION_HOURS", 8)
    now = 1_000_000_000
    assert oidc.provision_user(claims(iat=now - 7 * 3600), now=now).username == "alice@corp.example"
    with pytest.raises(oidc.SsoDenied, match="expired"):
        oidc.provision_user(claims(iat=now - 9 * 3600), now=now)


@pytest.mark.parametrize("iat", [0, None, "soon", -5])
def test_a_session_without_a_usable_timestamp_is_refused(iat):
    with pytest.raises(oidc.SsoDenied, match="expired"):
        oidc.provision_user(claims(iat=iat))


def test_a_timestamp_from_the_future_is_refused_beyond_clock_skew():
    now = 1_000_000_000
    assert oidc.provision_user(claims(iat=now + 120), now=now)  # two minutes of skew is fine
    with pytest.raises(oidc.SsoDenied, match="expired"):
        oidc.provision_user(claims(iat=now + 3600, sub="other"), now=now)


def test_streamlit_claims_carry_the_issue_time():
    class FakeUser(dict):
        def to_dict(self):
            return dict(self)

    raw = oidc.claims_from_streamlit_user(FakeUser(iss=ISSUER, sub="s", email="a@corp.example", iat=1234))
    assert raw["issued_at"] == 1234 and oidc.normalize_claims(raw).issued_at == 1234


# ── signing key file ─────────────────────────────────────────────────────────

def test_an_empty_signing_key_file_is_never_used(monkeypatch, tmp_path):
    """A half-written key would make every signature, and the UI-to-API secret, guessable."""
    monkeypatch.setattr(config, "AUTH_SECRET_KEY", "")
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(auth, "_secret_cache", {})
    monkeypatch.setattr(auth.time, "sleep", lambda seconds: None)
    (tmp_path / ".auth_secret").write_bytes(b"")
    with pytest.raises(RuntimeError, match="empty or incomplete"):
        auth.service_secret()


def test_a_key_that_finishes_being_written_is_picked_up(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "AUTH_SECRET_KEY", "")
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(auth, "_secret_cache", {})
    path = tmp_path / ".auth_secret"
    path.write_bytes(b"")
    calls = []

    def finish_writing(seconds):
        calls.append(seconds)
        path.write_bytes(b"k" * 64)

    monkeypatch.setattr(auth.time, "sleep", finish_writing)
    assert auth.service_secret() == auth.service_secret()
    assert calls  # it waited instead of caching the empty key
    assert auth._secret_cache[str(path)] == b"k" * 64


# ── run.py: Streamlit secrets handling ───────────────────────────────────────

@pytest.fixture
def run_module(monkeypatch, tmp_path):
    import importlib

    home, project = tmp_path / "home", tmp_path / "project"
    (home / ".streamlit").mkdir(parents=True)
    (project / ".streamlit").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.chdir(project)
    monkeypatch.delenv("STREAMLIT_SECRETS_FILES", raising=False)
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path / "data"))
    for name, value in (("OIDC_CLIENT_ID", "id"), ("OIDC_CLIENT_SECRET", "secret"),
                        ("OIDC_COOKIE_SECRET", "c" * 40), ("OIDC_REDIRECT_URI", "https://h.example/oauth2callback")):
        monkeypatch.setattr(config, name, value)
    return importlib.import_module("run"), home, project


def test_generated_secrets_keep_the_default_secrets_files_working(run_module, monkeypatch):
    run, home, project = run_module
    (project / ".streamlit" / "secrets.toml").write_text('SMTP_HOST = "mail.example"\n', encoding="utf-8")
    run._prepare_sso_secrets()
    files = os.environ["STREAMLIT_SECRETS_FILES"].split(" ")
    assert files[0].endswith(os.path.join(".streamlit", "secrets.toml")) and "project" in files[0]
    assert files[-1].endswith(".streamlit-secrets.toml")  # generated last, so it takes precedence
    assert "auth" in tomllib.loads(open(files[-1], encoding="utf-8").read())


def test_an_operators_own_auth_section_is_left_alone(run_module):
    run, home, project = run_module
    (home / ".streamlit" / "secrets.toml").write_text('[auth]\nclient_id = "theirs"\n', encoding="utf-8")
    run._prepare_sso_secrets()
    assert "STREAMLIT_SECRETS_FILES" not in os.environ
    assert not os.path.exists(os.path.join(config.DATA_DIR, ".streamlit-secrets.toml"))


def test_an_explicit_streamlit_secrets_files_setting_is_respected(run_module, monkeypatch):
    run, home, project = run_module
    monkeypatch.setenv("STREAMLIT_SECRETS_FILES", "/somewhere/else.toml")
    run._prepare_sso_secrets()
    assert os.environ["STREAMLIT_SECRETS_FILES"] == "/somewhere/else.toml"


def test_a_secrets_path_with_a_space_stops_the_start_up_with_an_explanation(run_module, monkeypatch, tmp_path):
    run, home, project = run_module
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path / "my data"))
    with pytest.raises(SystemExit) as exit_info:
        run._prepare_sso_secrets()
    assert "space" in str(exit_info.value)
