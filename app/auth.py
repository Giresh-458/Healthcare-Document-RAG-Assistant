"""User accounts and signed access tokens, using only the standard library.

- Passwords are hashed with scrypt (random salt, parameters stored per hash).
- A user is locked out for AUTH_LOCKOUT_MINUTES after AUTH_MAX_FAILED_ATTEMPTS
  wrong passwords in a row.
- Access tokens are HMAC-SHA256 signed and expire. They embed a fingerprint of
  the password hash, so changing a password invalidates every earlier token.
- A user's documents are keyed by ``User.owner_key`` (derived from a random user
  ID), so the owner is decided by the server and never by the client.

- Users created through single sign-on (app/oidc.py) have no password: their
  stored hash is the marker below, which can never verify. They are linked to
  the identity provider by (issuer, subject), never by email address.

Create the first user with ``python -m app.auth create-user NAME`` or with the
AUTH_BOOTSTRAP_USERNAME / AUTH_BOOTSTRAP_PASSWORD variables.
"""
import base64
import getpass
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import sqlite3
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Optional

from app import config

logger = logging.getLogger("healthrag.auth")

_SCRYPT_N, _SCRYPT_R, _SCRYPT_P = 2 ** 15, 8, 1
_SCRYPT_MAXMEM = 2 ** 27
_MAX_PASSWORD_CHARS = 256  # bounds the work an attacker can force per request
_USERNAME_RE = re.compile(r"^[A-Za-z0-9_.@-]{3,64}$")
# Stored in place of a password hash for single sign-on users. It is not a valid
# scrypt string, so verify_password() is always False for it.
SSO_NO_PASSWORD = "!"


class AuthError(Exception):
    """Base class; the message is safe to show to the user."""


class InvalidCredentials(AuthError):
    pass


class AccountLocked(AuthError):
    def __init__(self, retry_after: int):
        super().__init__(f"Too many failed attempts. Try again in {retry_after} seconds.")
        self.retry_after = retry_after


class InvalidInput(AuthError):
    pass


class UserExists(AuthError):
    pass


@dataclass(frozen=True)
class User:
    id: str
    username: str

    @property
    def owner_key(self) -> str:
        """Key that owns this user's documents (matches the 16-64 char session ID format)."""
        return f"u{self.id}"


# ── password hashing ─────────────────────────────────────────────────────────

def _b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64d(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P,
        maxmem=_SCRYPT_MAXMEM, dklen=32,
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${_b64e(salt)}${_b64e(digest)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt, digest = stored.split("$")
        if scheme != "scrypt":
            return False
        expected = _b64d(digest)
        actual = hashlib.scrypt(
            password.encode("utf-8"), salt=_b64d(salt), n=int(n), r=int(r), p=int(p),
            maxmem=_SCRYPT_MAXMEM, dklen=len(expected),
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


_DUMMY_HASH = None


def _dummy_hash() -> str:
    """Verified against for unknown usernames, so timing does not reveal them."""
    global _DUMMY_HASH
    if _DUMMY_HASH is None:
        _DUMMY_HASH = hash_password(secrets.token_urlsafe(16))
    return _DUMMY_HASH


# ── storage ──────────────────────────────────────────────────────────────────

_LOCK = threading.Lock()


def _connect() -> sqlite3.Connection:
    path = config.AUTH_DB_PATH
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE IF NOT EXISTS users ("
        " id TEXT PRIMARY KEY,"
        " username TEXT NOT NULL,"
        " username_key TEXT NOT NULL UNIQUE,"
        " password_hash TEXT NOT NULL,"
        " created_at INTEGER NOT NULL,"
        " failed_attempts INTEGER NOT NULL DEFAULT 0,"
        " locked_until INTEGER NOT NULL DEFAULT 0,"
        " disabled INTEGER NOT NULL DEFAULT 0)"
    )
    if "consent_version" not in {row[1] for row in conn.execute("PRAGMA table_info(users)")}:
        conn.execute("ALTER TABLE users ADD COLUMN consent_version TEXT NOT NULL DEFAULT ''")
        conn.execute("ALTER TABLE users ADD COLUMN consented_at INTEGER NOT NULL DEFAULT 0")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS oidc_identities ("
        " issuer TEXT NOT NULL,"
        " subject TEXT NOT NULL,"
        " user_id TEXT NOT NULL REFERENCES users(id),"
        " created_at INTEGER NOT NULL,"
        " PRIMARY KEY (issuer, subject))"
    )
    return conn


def _validate_username(username: str) -> str:
    username = (username or "").strip()
    if not _USERNAME_RE.match(username):
        raise InvalidInput("Username must be 3-64 characters: letters, digits and . _ @ -")
    return username


def validate_password(password: str, username: str = "") -> None:
    if len(password or "") < config.AUTH_MIN_PASSWORD_LENGTH:
        raise InvalidInput(f"Password must be at least {config.AUTH_MIN_PASSWORD_LENGTH} characters.")
    if len(password) > _MAX_PASSWORD_CHARS:
        raise InvalidInput(f"Password must be at most {_MAX_PASSWORD_CHARS} characters.")
    if username and password.casefold() == username.casefold():
        raise InvalidInput("Password must not be the same as the username.")


def create_user(username: str, password: str) -> User:
    username = _validate_username(username)
    validate_password(password, username)
    user_id = uuid.uuid4().hex
    password_hash = hash_password(password)
    with _LOCK, _connect() as conn:
        try:
            conn.execute(
                "INSERT INTO users (id, username, username_key, password_hash, created_at) VALUES (?,?,?,?,?)",
                (user_id, username, username.casefold(), password_hash, int(time.time())),
            )
        except sqlite3.IntegrityError:
            raise UserExists("That username is already taken.")
    return User(id=user_id, username=username)


def user_count() -> int:
    with _LOCK, _connect() as conn:
        return conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]


def set_disabled(username: str, disabled: bool) -> bool:
    with _LOCK, _connect() as conn:
        # Enabling an account also clears any lockout, so an administrator can
        # restore access without waiting for it to expire.
        cur = conn.execute(
            "UPDATE users SET disabled=?, failed_attempts=CASE WHEN ?=0 THEN 0 ELSE failed_attempts END, "
            "locked_until=CASE WHEN ?=0 THEN 0 ELSE locked_until END WHERE username_key=?",
            (1 if disabled else 0, 1 if disabled else 0, 1 if disabled else 0, username.strip().casefold()),
        )
        return cur.rowcount > 0


def authenticate(username: str, password: str, now: Optional[float] = None) -> User:
    """Return the user for valid credentials; raise InvalidCredentials or AccountLocked.

    scrypt takes ~100 ms, so it runs outside the lock: a flood of login attempts
    must not stall every other request that needs the same lock.
    """
    now = int(time.time() if now is None else now)
    key = (username or "").strip().casefold()
    password = password or ""
    if len(password) > _MAX_PASSWORD_CHARS:
        raise InvalidCredentials("Invalid username or password.")
    with _LOCK, _connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE username_key=?", (key,)).fetchone()
    if row is None or row["disabled"] or row["password_hash"] == SSO_NO_PASSWORD:
        # Unknown, disabled and password-less (SSO) accounts all look the same.
        verify_password(password, _dummy_hash())
        raise InvalidCredentials("Invalid username or password.")
    if row["locked_until"] > now:
        raise AccountLocked(int(row["locked_until"] - now))
    if verify_password(password, row["password_hash"]):
        with _LOCK, _connect() as conn:
            conn.execute("UPDATE users SET failed_attempts=0, locked_until=0 WHERE id=?", (row["id"],))
        return User(id=row["id"], username=row["username"])

    # Wrong password. Count it atomically (concurrent guesses must all count),
    # and commit before raising: leaving the `with` block by an exception would
    # roll the counter back and defeat the lockout.
    locked = False
    with _LOCK, _connect() as conn:
        conn.execute("UPDATE users SET failed_attempts = failed_attempts + 1 WHERE id=?", (row["id"],))
        attempts = conn.execute("SELECT failed_attempts FROM users WHERE id=?", (row["id"],)).fetchone()[0]
        if attempts >= config.AUTH_MAX_FAILED_ATTEMPTS:
            conn.execute(
                "UPDATE users SET failed_attempts=0, locked_until=? WHERE id=?",
                (now + config.AUTH_LOCKOUT_MINUTES * 60, row["id"]),
            )
            locked = True
    if locked:
        raise AccountLocked(config.AUTH_LOCKOUT_MINUTES * 60)
    raise InvalidCredentials("Invalid username or password.")


def change_password(user: User, current_password: str, new_password: str) -> None:
    """Set a new password. Every token issued before this call stops working."""
    validate_password(new_password, user.username)
    with _LOCK, _connect() as conn:
        row = conn.execute("SELECT password_hash FROM users WHERE id=?", (user.id,)).fetchone()
    if row is None or not verify_password(current_password or "", row["password_hash"]):
        raise InvalidCredentials("Current password is incorrect.")
    new_hash = hash_password(new_password)
    with _LOCK, _connect() as conn:
        # Only replace the hash that was verified: a concurrent change wins cleanly.
        changed = conn.execute(
            "UPDATE users SET password_hash=? WHERE id=? AND password_hash=?",
            (new_hash, user.id, row["password_hash"]),
        ).rowcount
    if not changed:
        raise InvalidCredentials("Current password is incorrect.")


def _unique_username(conn: sqlite3.Connection, hint: str, subject: str) -> str:
    """A free username derived from ``hint``; never an existing account's name."""
    base = re.sub(r"[^A-Za-z0-9_.@-]", "_", (hint or "").strip())[:56]
    if len(base) < 3:
        base = "sso-" + hashlib.sha256(subject.encode("utf-8")).hexdigest()[:10]
    candidate, counter = base, 1
    while conn.execute("SELECT 1 FROM users WHERE username_key=?", (candidate.casefold(),)).fetchone():
        counter += 1
        candidate = f"{base}-sso" if counter == 2 else f"{base}-sso{counter - 1}"
    return candidate


def find_or_create_oidc_user(issuer: str, subject: str, username_hint: str = "") -> User:
    """The local user linked to this identity-provider account, created on first sign-in.

    The link is the (issuer, subject) pair. An email address is only used to
    suggest a username: it is never matched to an existing account, because
    that would let anyone who controls an address at the provider take over a
    local account with the same name.
    """
    with _LOCK, _connect() as conn:
        row = conn.execute(
            "SELECT u.* FROM oidc_identities i JOIN users u ON u.id = i.user_id WHERE i.issuer=? AND i.subject=?",
            (issuer, subject),
        ).fetchone()
        if row is not None:
            if row["disabled"]:
                raise InvalidCredentials("This account is disabled.")
            return User(id=row["id"], username=row["username"])
        user_id = uuid.uuid4().hex
        username = _unique_username(conn, username_hint, subject)
        conn.execute(
            "INSERT INTO users (id, username, username_key, password_hash, created_at) VALUES (?,?,?,?,?)",
            (user_id, username, username.casefold(), SSO_NO_PASSWORD, int(time.time())),
        )
        conn.execute(
            "INSERT INTO oidc_identities (issuer, subject, user_id, created_at) VALUES (?,?,?,?)",
            (issuer, subject, user_id, int(time.time())),
        )
    return User(id=user_id, username=username)


def get_consent(user_id: str) -> str:
    """The privacy-notice version this user accepted ("" if none)."""
    with _LOCK, _connect() as conn:
        row = conn.execute("SELECT consent_version FROM users WHERE id=?", (user_id,)).fetchone()
    return row["consent_version"] if row else ""


def record_consent(user_id: str, version: str) -> None:
    with _LOCK, _connect() as conn:
        conn.execute("UPDATE users SET consent_version=?, consented_at=? WHERE id=?", (version, int(time.time()), user_id))


def has_password(user_id: str) -> bool:
    """False for single sign-on users, who have no local password."""
    with _LOCK, _connect() as conn:
        row = conn.execute("SELECT password_hash FROM users WHERE id=?", (user_id,)).fetchone()
    return bool(row) and row["password_hash"] != SSO_NO_PASSWORD


def check_password(user_id: str, password: str) -> bool:
    """Whether ``password`` is right for this user (does not count as a failed sign-in)."""
    with _LOCK, _connect() as conn:
        row = conn.execute("SELECT password_hash FROM users WHERE id=?", (user_id,)).fetchone()
    return bool(row) and len(password or "") <= _MAX_PASSWORD_CHARS and verify_password(password or "", row["password_hash"])


def find_user(username: str) -> Optional[User]:
    with _LOCK, _connect() as conn:
        row = conn.execute("SELECT id, username FROM users WHERE username_key=?", ((username or "").strip().casefold(),)).fetchone()
    return User(id=row["id"], username=row["username"]) if row else None


def erase_user_row(user_id: str) -> None:
    """Delete the account and its single sign-on links. Documents are erased by app/data_rights.py."""
    with _LOCK, _connect() as conn:
        conn.execute("DELETE FROM oidc_identities WHERE user_id=?", (user_id,))
        conn.execute("DELETE FROM users WHERE id=?", (user_id,))


def service_secret() -> str:
    """Proves a request to /auth/oidc/exchange comes from this deployment's own UI.

    Derived from the token signing key, so the UI and the API (which share it in
    the container) agree without another setting to manage.
    """
    return hmac.new(_secret(), b"healthrag-oidc-exchange-v1", hashlib.sha256).hexdigest()


def verify_service_secret(candidate: str) -> bool:
    return hmac.compare_digest((candidate or "").encode("utf-8"), service_secret().encode("utf-8"))


def ensure_bootstrap_user() -> Optional[User]:
    """First-run setup: create the AUTH_BOOTSTRAP_* user when no user exists."""
    if user_count() > 0:
        return None
    if not (config.AUTH_BOOTSTRAP_USERNAME and config.AUTH_BOOTSTRAP_PASSWORD):
        logger.warning(
            "Authentication is enabled but no user exists. Create one with "
            "'python -m app.auth create-user NAME' or set AUTH_BOOTSTRAP_USERNAME "
            "and AUTH_BOOTSTRAP_PASSWORD."
        )
        return None
    user = create_user(config.AUTH_BOOTSTRAP_USERNAME, config.AUTH_BOOTSTRAP_PASSWORD)
    logger.info("Created bootstrap user %s", user.username)
    return user


# ── tokens ───────────────────────────────────────────────────────────────────

_secret_cache = {}
_MIN_SECRET_BYTES = 32


def _secret() -> bytes:
    if config.AUTH_SECRET_KEY:
        return config.AUTH_SECRET_KEY.encode("utf-8")
    path = os.path.join(config.DATA_DIR, ".auth_secret")
    if path not in _secret_cache:
        os.makedirs(config.DATA_DIR, exist_ok=True)
        value = b""
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            # Another process created it a moment ago and may still be writing.
            # An empty or half-written key must never be used: it would sign
            # (and authenticate the UI to the API) with a guessable secret.
            for _ in range(40):
                with open(path, "rb") as handle:
                    value = handle.read().strip()
                if len(value) >= _MIN_SECRET_BYTES:
                    break
                time.sleep(0.05)
        else:
            value = secrets.token_urlsafe(48).encode("ascii")
            with os.fdopen(fd, "wb") as handle:
                handle.write(value)
            logger.warning(
                "AUTH_SECRET_KEY is not set: generated a signing key in %s. "
                "Set AUTH_SECRET_KEY when running more than one instance.", path,
            )
        if len(value) < _MIN_SECRET_BYTES:
            raise RuntimeError(
                f"The signing key file {path} is empty or incomplete. Delete it, or set AUTH_SECRET_KEY."
            )
        _secret_cache[path] = value
    return _secret_cache[path]


def _sign(payload: str) -> str:
    return _b64e(hmac.new(_secret(), payload.encode("ascii"), hashlib.sha256).digest())


def _password_fingerprint(password_hash: str) -> str:
    return hashlib.sha256(password_hash.encode("utf-8")).hexdigest()[:16]


def issue_token(user: User, now: Optional[float] = None) -> str:
    now = int(time.time() if now is None else now)
    with _LOCK, _connect() as conn:
        row = conn.execute("SELECT password_hash FROM users WHERE id=?", (user.id,)).fetchone()
    if row is None:
        raise InvalidCredentials("Unknown user.")
    body = _b64e(json.dumps({
        "sub": user.id,
        "iat": now,
        "exp": now + config.AUTH_TOKEN_TTL_HOURS * 3600,
        "pv": _password_fingerprint(row["password_hash"]),
    }, separators=(",", ":")).encode("utf-8"))
    return f"{body}.{_sign(body)}"


def token_lifetime_seconds() -> int:
    return config.AUTH_TOKEN_TTL_HOURS * 3600


def verify_token(token: str, now: Optional[float] = None) -> Optional[User]:
    """The user a valid, unexpired token belongs to; None for anything else."""
    now = int(time.time() if now is None else now)
    try:
        body, signature = (token or "").split(".")
        if not hmac.compare_digest(signature, _sign(body)):
            return None
        claims = json.loads(_b64d(body))
        if int(claims["exp"]) <= now:
            return None
        user_id, fingerprint = str(claims["sub"]), str(claims["pv"])
    except (ValueError, KeyError, TypeError, UnicodeError):
        return None
    with _LOCK, _connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
    if row is None or row["disabled"]:
        return None
    if not hmac.compare_digest(fingerprint, _password_fingerprint(row["password_hash"])):
        return None
    return User(id=row["id"], username=row["username"])


# ── command line ─────────────────────────────────────────────────────────────

def _record_admin(event: str, **details) -> None:
    """Administrative actions from the command line go into the audit trail too."""
    from app import audit

    try:
        audit.record(event, user_id="cli", **details)
    except audit.AuditError as exc:
        print(f"Warning: {exc}", file=sys.stderr)


def _cli(argv) -> int:
    usage = "usage: python -m app.auth create-user NAME | disable-user NAME | enable-user NAME | erase-user NAME"
    if len(argv) != 2 or argv[0] not in {"create-user", "disable-user", "enable-user", "erase-user"}:
        print(usage, file=sys.stderr)
        return 2
    command, name = argv
    try:
        if command == "create-user":
            password = getpass.getpass("Password: ")
            if password != getpass.getpass("Repeat password: "):
                print("Passwords do not match.", file=sys.stderr)
                return 1
            user = create_user(name, password)
            _record_admin("admin_create_user", target=user.id)
            print(f"Created user {user.username}")
        elif command == "erase-user":
            # An administrator carrying out a person's erasure request: all their documents and the account.
            from app import data_rights

            target = find_user(name)
            if target is None:
                print("No such user.", file=sys.stderr)
                return 1
            result = data_rights.erase_account(target, os.getenv("UPLOAD_DIR", "data/uploads"), "", "", actor="cli")
            print(f"Erased {name}: {result['documents']} document(s), {result['files']} file(s).")
        else:
            if not set_disabled(name, command == "disable-user"):
                print("No such user.", file=sys.stderr)
                return 1
            _record_admin("admin_disable_user" if command == "disable-user" else "admin_enable_user", target=name)
            print(f"{'Disabled' if command == 'disable-user' else 'Enabled'} {name}")
    except AuthError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(_cli(sys.argv[1:]))
