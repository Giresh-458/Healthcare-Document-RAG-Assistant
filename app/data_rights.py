"""A person's rights over their own data: a copy of it, and its erasure.

Used by the API and by the standalone UI, so both behave the same.
"""
import io
import json
import os
import re
import tempfile
import zipfile
from datetime import datetime, timezone
from typing import Optional

from app import audit, auth, config, crypto
from app.storage import erase_owner_files, forget_search_caches, read_upload, upload_path
from app.vector_store import delete_all_for_session, list_document_records

_MAX_ACTIVITY_ENTRIES = 10_000
_SAFE_NAME = re.compile(r"[^A-Za-z0-9_.-]")


def _refuse(user: auth.User, reason: str, message: str) -> None:
    """Record a refused erasure (a guessing attempt looks exactly like this), then refuse."""
    try:
        audit.record("erase_refused", user_id=user.id, reason=reason)
    except audit.AuditError:
        pass  # a refusal changes nothing, so a logging fault must not turn it into an error
    raise ErasureRefused(message)


class ErasureRefused(Exception):
    """The confirmation did not match; the message is safe to show."""


def build_export(user: auth.User, upload_dir: str):
    """A zip with the user's documents (decrypted), a manifest and their activity.

    Returns a file object positioned at the start. It spools to disk for large exports.
    """
    spool = tempfile.SpooledTemporaryFile(max_size=32 * 1024 * 1024)
    documents, skipped = [], []
    with zipfile.ZipFile(spool, "w", zipfile.ZIP_DEFLATED) as archive:
        for record in list_document_records(user.owner_key):
            entry = {key: record.get(key, "") for key in ("document_id", "document_name", "patient_label", "report_id", "report_date")}
            document_id = str(record["document_id"])
            path = upload_path(upload_dir, user.owner_key, document_id, record["document_name"])
            if document_id.startswith("legacy:") or not os.path.isfile(path):
                skipped.append(entry)
                continue
            try:
                content = read_upload(path, user.owner_key, document_id)
            except crypto.DecryptionError:
                skipped.append({**entry, "reason": "could not be decrypted"})
                continue
            archive_name = f"documents/{document_id[:8]}_{_SAFE_NAME.sub('_', os.path.basename(record['document_name']))}"
            archive.writestr(archive_name, content)
            documents.append({**entry, "file": archive_name})
        activity, truncated, available = [], False, True
        try:
            entries, truncated = audit.entries_for_user(user.id, _MAX_ACTIVITY_ENTRIES)
            activity = [{k: item[k] for k in ("time", "event", "ip", "details")} for item in entries]
        except Exception:
            # A locked or unreadable log must not stop people getting their documents.
            available = False
        archive.writestr("manifest.json", json.dumps({
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "account": {"username": user.username},
            "documents": documents,
            "documents_without_a_stored_file": skipped,
            "activity_available": available,
            "activity_truncated": truncated,
            "note": "Documents are your uploaded files. Activity lists actions on your account; it never contains document text or questions.",
        }, indent=2))
        archive.writestr("activity.json", json.dumps(activity, indent=2))
    spool.seek(0)
    return spool


def erase_account(user: auth.User, upload_dir: str, confirm_username: str, password: str = "", actor: Optional[str] = None) -> dict:
    """Delete the user's documents (index and files), identity links and account.

    The caller must have confirmed: the username is retyped and, for accounts
    with a password, the password re-entered. ``actor`` is set for an
    administrator acting on someone's request, which skips those two checks.
    The audit entry is written first and keeps only the pseudonymous user ID.
    """
    if actor is None:
        if (confirm_username or "").strip().casefold() != user.username.casefold():
            _refuse(user, "username", "Type your username exactly to confirm.")
        if auth.has_password(user.id):
            # The same checks as signing in: wrong guesses count towards the lockout.
            try:
                auth.authenticate(user.username, password or "")
            except auth.AccountLocked as exc:
                _refuse(user, "locked", str(exc))
            except auth.InvalidCredentials:
                _refuse(user, "password", "The password is incorrect.")
    try:
        audit.record("erase_account", user_id=actor or user.id, target=user.id)
    except audit.AuditError:
        if config.STRICT:  # fail closed; otherwise the person's right to erasure is not held up by a logging fault
            raise
    records = delete_all_for_session(user.owner_key)
    files = erase_owner_files(upload_dir, user.owner_key, records)
    auth.erase_user_row(user.id)
    forget_search_caches()  # cached search indexes hold the words of what was just erased
    return {"documents": len(records), "files": files}
