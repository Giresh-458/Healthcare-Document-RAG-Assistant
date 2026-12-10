"""Tamper-evident audit trail of security-relevant events.

Every entry is chained to the one before it with an HMAC, so editing a row, deleting
one from the middle, or inserting a forged one makes ``verify`` fail at that point,
and nobody without the key can repair the chain. Entries record who did what and to
which document ID, never passwords, questions, answers or document text.

Keys. Entries are signed with the first key in AUDIT_KEYS and carry that key's ID, so
keys can be rotated: put the new key first and keep the old ones, and every entry
still verifies. Keep these keys OUTSIDE the data directory: a key stored next to the
log would let anyone who can read the volume rewrite it. Without AUDIT_KEYS (standard
mode only) a key derived from AUTH_SECRET_KEY is used, which cannot be rotated
without breaking verification of earlier entries.

Limits: removing the *newest* entries cannot be seen from the log alone. Copy the
head (``python -m app.audit head``) somewhere the application cannot write, and pass
it to ``verify --expect-head`` later. See docs/PRIVACY_AND_COMPLIANCE.md.

    python -m app.audit verify [--expect-head MAC]
    python -m app.audit head
    python -m app.audit export [--since YYYY-MM-DD]
"""
import hashlib
import hmac
import json
import os
import re
import sqlite3
import sys
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional, Tuple

from app import config

GENESIS = "0" * 64
_LOCK = threading.Lock()
_MAX_VALUE_CHARS = 200
_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{0,40}$")
_READY = set()  # database files whose table has been created and migrated in this process


class AuditError(Exception):
    """The audit trail could not be written."""


def _path() -> str:
    return config.AUDIT_DB_PATH


def _connect() -> sqlite3.Connection:
    path = _path()
    conn = sqlite3.connect(path, timeout=10, isolation_level=None)
    if path not in _READY:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS audit_log ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " ts_ms INTEGER NOT NULL,"
            " event TEXT NOT NULL,"
            " user_id TEXT NOT NULL,"
            " ip TEXT NOT NULL,"
            " details TEXT NOT NULL,"
            " prev_mac TEXT NOT NULL,"
            " mac TEXT NOT NULL)"
        )
        if "kid" not in {row[1] for row in conn.execute("PRAGMA table_info(audit_log)")}:
            conn.execute("ALTER TABLE audit_log ADD COLUMN kid TEXT NOT NULL DEFAULT ''")
        _READY.add(path)
    return conn


# ── keys ─────────────────────────────────────────────────────────────────────

def _key_id(key: bytes) -> str:
    return hashlib.sha256(b"healthrag-audit-key-id" + key).hexdigest()[:8]


def _derived_key() -> bytes:
    from app import auth  # imported late: auth records admin actions here, too

    return hmac.new(auth._secret(), b"healthrag-audit-v1", hashlib.sha256).digest()


def _active_key() -> Tuple[str, bytes]:
    """(key ID, key) that signs new entries. The ID is "" for the derived fallback key."""
    if config.AUDIT_KEYS:
        return _key_id(config.AUDIT_KEYS[0]), config.AUDIT_KEYS[0]
    return "", _derived_key()


def _key_for(key_id: str) -> Optional[bytes]:
    if key_id == "":
        return _derived_key()
    return next((key for key in config.AUDIT_KEYS if _key_id(key) == key_id), None)


def _mac(key: bytes, prev_mac: str, ts_ms: int, event: str, user_id: str, ip: str, details: str, key_id: str = "") -> str:
    fields = [ts_ms, event, user_id, ip, details] + ([key_id] if key_id else [])
    body = json.dumps(fields, separators=(",", ":"), ensure_ascii=True)
    return hmac.new(key, (prev_mac + body).encode("ascii"), hashlib.sha256).hexdigest()


def _clean_details(details: Dict[str, Any]) -> str:
    cleaned = {}
    for name, value in details.items():
        if not _KEY_RE.match(name):
            continue
        cleaned[name] = str(value).replace("\r", " ").replace("\n", " ")[:_MAX_VALUE_CHARS]
    return json.dumps(cleaned, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def record(event: str, user_id: Optional[str] = None, ip: Optional[str] = None, **details: Any) -> None:
    """Append one entry. Raises AuditError if it cannot be stored.

    This does blocking file I/O: call it from a worker thread, not from the event loop.
    """
    try:
        key_id, key = _active_key()
        ts_ms = int(time.time() * 1000)
        user, address = (user_id or "-"), (ip or "-")
        detail_text = _clean_details(details)
        with _LOCK:
            conn = _connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute("SELECT mac FROM audit_log ORDER BY id DESC LIMIT 1").fetchone()
                prev = row[0] if row else GENESIS
                mac = _mac(key, prev, ts_ms, event, user, address, detail_text, key_id)
                conn.execute(
                    "INSERT INTO audit_log (ts_ms, event, user_id, ip, details, prev_mac, mac, kid) VALUES (?,?,?,?,?,?,?,?)",
                    (ts_ms, event, user, address, detail_text, prev, mac, key_id),
                )
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK") if conn.in_transaction else None
                raise
            finally:
                conn.close()
    except AuditError:
        raise
    except Exception as exc:
        raise AuditError(f"audit trail unavailable: {type(exc).__name__}") from exc


# ── reading ──────────────────────────────────────────────────────────────────

_COLUMNS = "id, ts_ms, event, user_id, ip, details, prev_mac, mac, kid"


def _rows() -> Iterator[Tuple]:
    conn = _connect()
    try:
        yield from conn.execute(f"SELECT {_COLUMNS} FROM audit_log ORDER BY id")
    finally:
        conn.close()


def head() -> Tuple[int, str]:
    """(number of entries, MAC of the newest one): keep it outside the application."""
    conn = _connect()
    try:
        count = conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]
        row = conn.execute("SELECT mac FROM audit_log ORDER BY id DESC LIMIT 1").fetchone()
    finally:
        conn.close()
    return count, (row[0] if row else GENESIS)


def verify(expect_head: Optional[str] = None) -> Tuple[bool, int, Optional[str]]:
    """Check the whole chain. Returns (ok, entries checked, description of the first problem)."""
    prev, expected_id, checked = GENESIS, 1, 0
    for row_id, ts_ms, event, user_id, ip, details, prev_mac, mac, key_id in _rows():
        if row_id != expected_id:
            return False, checked, f"entry {expected_id} is missing (found {row_id} next)"
        if prev_mac != prev:
            return False, checked, f"entry {row_id} does not follow the previous entry"
        key = _key_for(key_id)
        if key is None:
            return False, checked, f"entry {row_id} was signed with audit key {key_id}, which is not configured (AUDIT_KEYS)"
        if not hmac.compare_digest(mac, _mac(key, prev_mac, ts_ms, event, user_id, ip, details, key_id)):
            return False, checked, f"entry {row_id} was altered or was not written by this application"
        prev, expected_id, checked = mac, expected_id + 1, checked + 1
    if expect_head is not None and not hmac.compare_digest(prev, expect_head):
        return False, checked, "the newest entry is not the one that was recorded (entries may have been removed)"
    return True, checked, None


def _entry(row) -> Dict[str, Any]:
    row_id, ts_ms, event, user_id, ip, details, _prev, mac, _kid = row
    return {
        "id": row_id,
        "time": datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).isoformat(),
        "event": event, "user_id": user_id, "ip": ip,
        "details": json.loads(details), "mac": mac,
    }


def export(since: Optional[float] = None) -> Iterator[Dict[str, Any]]:
    for row in _rows():
        if since is not None and row[1] / 1000 < since:
            continue
        yield _entry(row)


def entries_for_user(user_id: str, limit: int) -> Tuple[List[Dict[str, Any]], bool]:
    """The newest ``limit`` entries about one user, oldest first, and whether older ones were left out.

    Uses the database index, so it does not scan everyone else's entries.
    """
    conn = _connect()
    try:
        rows = conn.execute(
            f"SELECT {_COLUMNS} FROM audit_log WHERE user_id=? ORDER BY id DESC LIMIT ?", (user_id, limit + 1)
        ).fetchall()
    finally:
        conn.close()
    truncated = len(rows) > limit
    return [_entry(row) for row in reversed(rows[:limit])], truncated


def _cli(argv) -> int:
    usage = "usage: python -m app.audit verify [--expect-head MAC] | head | export [--since YYYY-MM-DD]"
    if not argv:
        print(usage, file=sys.stderr)
        return 2
    command, rest = argv[0], argv[1:]
    if command == "head" and not rest:
        count, mac = head()
        print(f"{count} {mac}")
        return 0
    if command == "verify":
        expected = rest[1] if rest[:1] == ["--expect-head"] and len(rest) == 2 else None
        if rest and expected is None:
            print(usage, file=sys.stderr)
            return 2
        ok, checked, problem = verify(expected)
        print(f"OK: {checked} entries verified" if ok else f"FAILED after {checked} verified entries: {problem}")
        return 0 if ok else 1
    if command == "export":
        since = None
        if rest[:1] == ["--since"] and len(rest) == 2:
            since = datetime.strptime(rest[1], "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()
        elif rest:
            print(usage, file=sys.stderr)
            return 2
        for entry in export(since):
            print(json.dumps(entry))
        return 0
    print(usage, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(_cli(sys.argv[1:]))
