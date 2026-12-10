"""Re-encrypt all stored data with the current key.

Use it to (a) rotate keys: put the new key first in DATA_ENCRYPTION_KEYS, keep the
old one after it, run this, then remove the old key; or (b) encrypt data that was
stored before encryption was switched on (it reads plain data on purpose, also in
strict mode, so only run it on data you trust).

    python -m app.rekey

It re-encrypts every text chunk and every stored file (including files with no
indexed chunks), keeps the search vectors, and recomputes the duplicate-upload
fingerprint of each document under the current key. Safe to repeat. Stop the API
while it runs so no upload or deletion races it. Exits non-zero if anything could
not be processed; do not remove the old key until it reports no failures.
"""
import logging
import os
import re
import sys

from app import crypto
from app.storage import seal_file, upload_path
from app.vector_store import collection

logger = logging.getLogger("healthrag.rekey")
_BATCH = 500
_STAGING_SUFFIXES = (".uploading", ".sealing")
_UPLOAD_NAME = re.compile(r"^(?P<session>[A-Za-z0-9_-]{16,64}?)_(?P<document>[0-9a-f]{32})_(?P<name>.+)$")


def _refingerprint(session_id: str, document_id: str, plain: bytes) -> None:
    """Store the duplicate-upload fingerprint of ``plain`` under the current key on the document's chunks."""
    fingerprint = crypto.content_fingerprint()
    fingerprint.update(plain)
    found = collection.get(where={"$and": [{"session_id": session_id}, {"document_id": document_id}]}, include=["metadatas"])
    ids = found.get("ids") or []
    if ids:
        collection.update(
            ids=ids,
            metadatas=[{**(meta or {}), "content_sha256": fingerprint.hexdigest()} for meta in found["metadatas"]],
        )


def rekey(upload_dir: str) -> dict:
    if not crypto.enabled():
        raise RuntimeError("DATA_ENCRYPTION_KEYS is not set: there is no key to encrypt with.")
    chunks = files = orphans = 0
    failed = []
    records = {}
    offset = 0
    while True:
        page = collection.get(include=["documents", "metadatas", "embeddings"], limit=_BATCH, offset=offset)
        ids = page.get("ids") or []
        if not ids:
            break
        offset += len(ids)
        update_ids, update_documents, update_embeddings = [], [], []
        for position, (chunk_id, text, meta) in enumerate(zip(ids, page["documents"], page["metadatas"])):
            aad = crypto.chunk_aad(chunk_id, meta)
            try:
                plain = crypto.decrypt_text(text, aad, allow_plaintext=True)
            except crypto.DecryptionError as exc:
                failed.append(f"chunk {chunk_id[:12]}: {exc}")
                continue
            update_ids.append(chunk_id)
            update_documents.append(crypto.encrypt_text(plain, aad))
            update_embeddings.append(page["embeddings"][position])
            key = ((meta or {}).get("session_id"), (meta or {}).get("document_id"), (meta or {}).get("document_name"))
            if all(key):
                records[key] = True
        if update_ids:
            # The stored vectors are passed back unchanged. Without them Chroma would
            # re-embed the text with its default model: that downloads a model from the
            # internet and replaces our vectors with ones from a different model.
            collection.update(ids=update_ids, embeddings=update_embeddings, documents=update_documents)
            chunks += len(update_ids)

    handled = set()
    for session_id, document_id, name in records:
        path = upload_path(upload_dir, session_id, document_id, name)
        if os.path.isfile(path):
            handled.add(os.path.abspath(path))
            try:
                _refingerprint(session_id, document_id, seal_file(path, session_id, document_id))
                files += 1
            except crypto.DecryptionError as exc:
                failed.append(f"file {os.path.basename(path)[:40]}: {exc}")

    # Files whose chunks are gone (an interrupted delete, a failed upload) would otherwise keep
    # the old key, and become unreadable the moment that key is removed.
    if os.path.isdir(upload_dir):
        for entry in sorted(os.listdir(upload_dir)):
            path = os.path.abspath(os.path.join(upload_dir, entry))
            match = _UPLOAD_NAME.match(entry)
            if entry.endswith(_STAGING_SUFFIXES) or path in handled or not match or not os.path.isfile(path):
                continue
            try:
                seal_file(path, match["session"], match["document"])
                files += 1
                orphans += 1
            except crypto.DecryptionError as exc:
                failed.append(f"file {entry[:40]}: {exc}")
    return {"chunks": chunks, "files": files, "orphan_files": orphans, "failed": failed}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    outcome = rekey(os.getenv("UPLOAD_DIR", "data/uploads"))
    print(f"Re-encrypted {outcome['chunks']} text chunk(s) and {outcome['files']} file(s) ({outcome['orphan_files']} without indexed text).")
    for problem in outcome["failed"]:
        print("FAILED:", problem, file=sys.stderr)
    if outcome["failed"]:
        print(f"{len(outcome['failed'])} item(s) could not be processed: keep the old key.", file=sys.stderr)
    sys.exit(1 if outcome["failed"] else 0)
