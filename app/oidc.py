"""Single sign-on with OpenID Connect.

Streamlit performs the OIDC dance itself (``st.login()``: authorization code
flow, state and nonce checks, ID-token validation against the provider's keys)
and exposes the verified claims as ``st.user``. This module decides what happens
next, in one place for both front-ends and the API:

* ``check_policy`` - may this identity sign in? Fails closed.
* ``provision_user`` - map the identity to a local account, creating it on first use.
* ``streamlit_secrets_toml`` - the ``[auth]`` secrets Streamlit needs, built from OIDC_* settings.

An identity provider authenticates people; it does not know who is allowed to
see health documents here. Without an allow-list (OIDC_ALLOWED_EMAIL_DOMAINS,
OIDC_ALLOWED_EMAILS) or an explicit OIDC_ALLOW_ANY_USER=true, nobody can sign in.
"""
import os
import sys
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from app import auth, config


class SsoDenied(auth.AuthError):
    """The identity provider vouched for the user but this deployment does not admit them."""


@dataclass(frozen=True)
class Claims:
    issuer: str
    subject: str
    email: str
    email_verified: bool
    name: str


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() == "true"


def normalize_claims(raw: Mapping[str, Any]) -> Claims:
    """Pick the fields we use out of ID-token claims, tolerating missing ones."""
    return Claims(
        issuer=str(raw.get("issuer") or raw.get("iss") or "").strip().rstrip("/"),
        subject=str(raw.get("subject") or raw.get("sub") or "").strip(),
        email=str(raw.get("email") or "").strip().lower(),
        email_verified=_truthy(raw.get("email_verified", False)),
        name=str(raw.get("name") or "").strip(),
    )


def _email_domain(email: str) -> Optional[str]:
    local, sep, domain = email.partition("@")
    if not sep or not local or not domain or "@" in domain:
        return None
    return domain


def check_policy(claims: Claims) -> None:
    """Raise SsoDenied unless this identity may sign in."""
    if not config.OIDC_ENABLED:
        raise SsoDenied("Single sign-on is not enabled.")
    if not claims.subject or len(claims.subject) > 255:
        raise SsoDenied("The identity provider did not return a usable account identifier.")
    if claims.issuer != config.OIDC_ISSUER:
        raise SsoDenied("The sign-in came from an identity provider this deployment does not trust.")
    if config.OIDC_REQUIRE_EMAIL_VERIFIED and not claims.email_verified:
        raise SsoDenied("Your email address is not verified by the identity provider.")

    if config.OIDC_ALLOW_ANY_USER:
        return
    if not (config.OIDC_ALLOWED_EMAIL_DOMAINS or config.OIDC_ALLOWED_EMAILS):
        raise SsoDenied("Single sign-on is enabled but no one is allowed yet. An administrator must set an allow-list.")
    domain = _email_domain(claims.email)
    if claims.email in config.OIDC_ALLOWED_EMAILS:
        return
    # Exact domain match only: "user@good.example.evil.com" must not pass "good.example".
    if domain is not None and domain in config.OIDC_ALLOWED_EMAIL_DOMAINS:
        return
    raise SsoDenied("Your account is not on this deployment's list of permitted users.")


def provision_user(raw_claims: Mapping[str, Any]) -> auth.User:
    """The local user for an identity-provider account, after the policy check."""
    claims = normalize_claims(raw_claims)
    check_policy(claims)
    return auth.find_or_create_oidc_user(claims.issuer, claims.subject, claims.email or claims.name)


def claims_from_streamlit_user(user: Any) -> dict:
    """The claims of the signed-in ``st.user`` as a plain dict."""
    data = user.to_dict() if hasattr(user, "to_dict") else dict(user)
    return {
        "issuer": data.get("iss", ""),
        "subject": data.get("sub", ""),
        "email": data.get("email", ""),
        "email_verified": data.get("email_verified", False),
        "name": data.get("name", ""),
    }


# ── Streamlit [auth] secrets ─────────────────────────────────────────────────

def _toml_string(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def streamlit_secrets_toml() -> str:
    """The ``[auth]`` section Streamlit's ``st.login()`` reads, from the OIDC_* settings."""
    scopes = [scope for scope in config.OIDC_SCOPES.replace(",", " ").split() if scope] or ["openid"]
    if "openid" not in scopes:
        scopes.insert(0, "openid")
    return "\n".join([
        "[auth]",
        f"redirect_uri = {_toml_string(config.OIDC_REDIRECT_URI)}",
        f"cookie_secret = {_toml_string(config.OIDC_COOKIE_SECRET)}",
        f"client_id = {_toml_string(config.OIDC_CLIENT_ID)}",
        f"client_secret = {_toml_string(config.OIDC_CLIENT_SECRET)}",
        f"server_metadata_url = {_toml_string(config.OIDC_ISSUER + '/.well-known/openid-configuration')}",
        f"client_kwargs = {{ scope = {_toml_string(' '.join(scopes))} }}",
        "",
    ])


def write_streamlit_secrets(path: str) -> str:
    """Write the secrets file readable only by the current user; returns ``path``."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(streamlit_secrets_toml())
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return path


if __name__ == "__main__":
    # `python -m app.oidc secrets` prints the [auth] section, e.g. to paste into
    # .streamlit/secrets.toml or the Streamlit Community Cloud secrets editor.
    if sys.argv[1:] == ["secrets"] and config.OIDC_ENABLED:
        sys.stdout.write(streamlit_secrets_toml())
    else:
        print("usage: OIDC_ENABLED=true OIDC_*=... python -m app.oidc secrets", file=sys.stderr)
        sys.exit(2)
