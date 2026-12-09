"""Re-encrypt all stored data with the current key.

Use it to (a) rotate keys: put the new key first in DATA_ENCRYPTION_KEYS, keep the
old one after it, run this, then remove the old key; or (b) encrypt data that was
stored before encryption was switched on.

    python -m app.rekey

Safe to repeat. Stop the API while it runs so no upload or deletion races it.
"""
import logging
import os
import sys

from app import config, crypto
from app.storage import seal_file, upload_path
from app.vector_store import collection

logger = logging.getLogger("healthrag.rekey")
_BATCH = 500


def rekey(upload_dir: str) -> dict:
    if not crypto.enabled():
        raise RuntimeError("DATA_ENCRYPTION_KEYS is not set: there is no key to encrypt with.")
    chunks = files = 0
    offset = 0
    records = {}
    while True:
        page = collection.get(include=["documents", "metadatas", "embeddings"], limit=_BATCH, offset=offset)
        ids = page.get("ids") or []
        if not ids:
            break
        documents, metadatas = page["documents"], page["metadatas"]
        # The stored vectors are passed back unchanged. Without them Chroma would
        # re-embed the text with its default model: that downloads a model from the
        # internet and replaces our vectors with ones from a different model.
        collection.update(
            ids=ids,
            embeddings=page["embeddings"],
            documents=[crypto.encrypt_text(crypto.decrypt_text(text, aad=i), aad=i) for i, text in zip(ids, documents)],
        )
        chunks += len(ids)
        for meta in metadatas:
            key = (meta.get("session_id"), meta.get("document_id"), meta.get("document_name"))
            if all(key):
                records[key] = True
        offset += len(ids)
    for session_id, document_id, name in records:
        path = upload_path(upload_dir, session_id, document_id, name)
        if os.path.isfile(path):
            seal_file(path, session_id, document_id)
            files += 1
    return {"chunks": chunks, "files": files}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    result = rekey(os.getenv("UPLOAD_DIR", "data/uploads"))
    print(f"Re-encrypted {result['chunks']} text chunk(s) and {result['files']} file(s).")
    sys.exit(0)
