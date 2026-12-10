"""Stored-PDF paths and deletion, shared by the API and the standalone UI."""
import logging
import os
import time
from typing import Callable, Dict, Iterable, Optional

from app import crypto
from app.vector_store import (
    backfill_upload_timestamps,
    delete_document_by_id,
    purge_expired_documents,
)

logger = logging.getLogger("healthrag.storage")


def upload_path(upload_dir: str, session_id: str, document_id: str, filename: str) -> str:
    """Path of a stored upload. All three components must already be sanitized."""
    return os.path.join(upload_dir, f"{session_id}_{document_id}_{os.path.basename(filename)}")


def store_upload(temp_path: str, final_path: str, session_id: str, document_id: str) -> None:
    """Move a fully processed upload to its final place, encrypted when keys are configured."""
    if not crypto.enabled():
        os.replace(temp_path, final_path)
        return
    with open(temp_path, "rb") as handle:
        blob = crypto.encrypt_file_bytes(handle.read(), crypto.file_aad(session_id, document_id))
    staging = final_path + ".sealing"
    with open(staging, "wb") as handle:
        handle.write(blob)
    os.replace(staging, final_path)


def seal_file(path: str, session_id: str, document_id: str) -> bytes:
    """Encrypt a stored file in place with the current key (also re-encrypts under a new key).

    Reads plain files too: this is the migration path. Returns the plain bytes, so the
    caller can fingerprint them.
    """
    aad = crypto.file_aad(session_id, document_id)
    with open(path, "rb") as handle:
        plain = crypto.decrypt_file_bytes(handle.read(), aad, allow_plaintext=True)
    staging = path + ".sealing"
    with open(staging, "wb") as handle:
        handle.write(crypto.encrypt_file_bytes(plain, aad))
    os.replace(staging, path)
    return plain


def read_upload(path: str, session_id: str, document_id: str) -> bytes:
    """The plain bytes of a stored upload, decrypted if it is encrypted."""
    with open(path, "rb") as handle:
        return crypto.decrypt_file_bytes(handle.read(), crypto.file_aad(session_id, document_id))


def _remove_file(path: str) -> bool:
    try:
        os.remove(path)
        return True
    except FileNotFoundError:
        return False
    except OSError:
        logger.warning("Could not delete stored upload %s", os.path.basename(path), exc_info=True)
        return False


def _forget_search_caches() -> None:
    """Drop cached search indexes: they hold the words of documents that were just deleted."""
    from app.hybrid_retriever import HybridRetriever

    HybridRetriever.clear_cache()


def delete_upload(upload_dir: str, session_id: str, document_id: str) -> Optional[Dict]:
    """Delete one upload's indexed chunks and stored PDF. None if it does not exist."""
    records = delete_document_by_id(session_id, document_id)
    if not records:
        return None
    _forget_search_caches()
    files_removed = sum(
        _remove_file(upload_path(upload_dir, session_id, document_id, r["document_name"]))
        for r in records
    )
    return {
        "document_id": document_id,
        "document_names": [r["document_name"] for r in records],
        "files_removed": files_removed,
    }


def forget_search_caches() -> None:
    _forget_search_caches()


def erase_owner_files(upload_dir: str, owner_key: str, records: Iterable[Dict]) -> int:
    """Remove every stored file of one owner: the known uploads and any leftovers.

    The sweep matches the owner's exact file-name prefix (``<owner>_``), so another
    owner's files are never touched: owner keys have a fixed length and no underscore.
    """
    removed = 0
    for record in records:
        removed += _remove_file(upload_path(upload_dir, owner_key, record["document_id"], record["document_name"]))
    if os.path.isdir(upload_dir):
        prefix = f"{owner_key}_"
        for name in os.listdir(upload_dir):
            if name.startswith(prefix):
                removed += _remove_file(os.path.join(upload_dir, name))
    return removed


def purge_expired(upload_dir: str, retention_days: int, now: Optional[float] = None) -> Dict[str, int]:
    """Apply the retention policy: delete expired chunks and stored PDFs.

    Stored files older than the cutoff are removed even when they have no
    timestamped chunks (for example uploads indexed by older versions).
    """
    if retention_days <= 0:
        return {"documents": 0, "files": 0}
    now = time.time() if now is None else now
    backfilled = backfill_upload_timestamps(_legacy_timestamp_estimator(upload_dir, now))
    if backfilled:
        logger.info("Retention: timestamped %d chunk(s) indexed before upload times were recorded", backfilled)
    records = purge_expired_documents(retention_days, now=now)
    if records:
        _forget_search_caches()
    files = 0
    for r in records:
        if r["session_id"] and r["document_id"] and r["document_name"]:
            files += _remove_file(upload_path(upload_dir, r["session_id"], r["document_id"], r["document_name"]))

    cutoff = now - retention_days * 86400
    if os.path.isdir(upload_dir):
        for entry in _iter_files(upload_dir):
            try:
                if os.path.getmtime(entry) < cutoff:
                    files += _remove_file(entry)
            except OSError:
                continue
    if records or files:
        logger.info("Retention purge removed %d upload(s) and %d file(s)", len(records), files)
    return {"documents": len(records), "files": files}


def _legacy_timestamp_estimator(upload_dir: str, now: float) -> Callable[[Dict], int]:
    """Estimate upload time for chunks indexed before it was recorded.

    Uses the stored PDF's modification time when the file can be found, else
    ``now``. ``now`` starts the retention clock today, so an upload is never
    deleted earlier than its real age would allow.
    """
    cache: Dict[tuple, int] = {}

    def estimate(meta: Dict) -> int:
        key = (meta.get("session_id"), meta.get("document_id"), meta.get("document_name"))
        if key not in cache:
            ts = int(now)
            if all(key):
                try:
                    ts = int(min(os.path.getmtime(upload_path(upload_dir, *key)), now))
                except (OSError, TypeError, ValueError):
                    pass
            cache[key] = ts
        return cache[key]

    return estimate


def _iter_files(directory: str) -> Iterable[str]:
    for name in os.listdir(directory):
        if name.startswith("."):
            continue  # keep .gitkeep and similar markers
        path = os.path.join(directory, name)
        if os.path.isfile(path):
            yield path
