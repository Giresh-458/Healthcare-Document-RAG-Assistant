"""Local persistent vector store for the educational RAG prototype."""
import hashlib
import os
import re
import threading
import time
import uuid
from typing import Callable, Dict, List, Optional

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import chromadb
from chromadb.config import Settings

from app import crypto
from app.config import CHROMA_DIR

os.makedirs(CHROMA_DIR, exist_ok=True)
chroma_client = chromadb.PersistentClient(path=CHROMA_DIR, settings=Settings(anonymized_telemetry=False))
collection = chroma_client.get_or_create_collection(name="healthcare_documents")
_embeddings_instance = None
_embeddings_lock = threading.Lock()


def get_embeddings_model():
    """Load the optional embedding dependency and model only when retrieval needs it."""
    global _embeddings_instance
    if _embeddings_instance is None:
        # Requests run on worker threads: without the lock, simultaneous first
        # requests would each load the model into memory.
        with _embeddings_lock:
            if _embeddings_instance is None:
                import sys
                if "langchain_core.pydantic_v1" not in sys.modules:
                    try:
                        import pydantic.v1 as pydantic_v1
                        sys.modules["langchain_core.pydantic_v1"] = pydantic_v1
                    except ImportError:
                        pass
                from langchain_huggingface import HuggingFaceEmbeddings
                _embeddings_instance = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )
    return _embeddings_instance


def _chunk_id(session_id: str, document_id: str, page: int, index: int) -> str:
    raw = f"{session_id}\0{document_id}\0{page}\0{index}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _infer_patient_label(chunks: List[Dict], document_name: str) -> str:
    """Infer only explicit synthetic Patient X labels; never infer real names."""
    labels = set()
    for chunk in chunks:
        text = str(chunk.get("text", "") or "")
        for match in re.finditer(r"\bPatient\s+([A-Za-z]|[0-9]{1,3})\b", text, re.I):
            token = match.group(1)
            labels.add(token.upper() if token.isalpha() else token)

    if len(labels) > 1:
        # A mixed-record PDF must not be assigned to whichever patient happens
        # to appear first. Keep it visibly distinct and require explicit scope.
        return "mixed"
    if len(labels) == 1:
        return f"Patient {next(iter(labels))}"

    filename_match = re.search(r"(?:^|[^A-Za-z0-9])patient[_-]([a-z0-9]+)(?=[^A-Za-z0-9]|$)", document_name, re.I)
    if filename_match:
        return f"Patient {filename_match.group(1).upper()}"
    return "unspecified"


def add_documents(
    chunks: List[Dict],
    session_id: str = "global",
    document_id: Optional[str] = None,
    patient_label: str = "",
    content_sha256: str = "",
):
    """Index one upload under a unique ID; same-name uploads never replace each other.

    ``content_sha256`` (the PDF's SHA-256) lets ``find_upload_by_hash`` spot a
    second upload of the same file in the same session.
    """
    if not chunks:
        return
    document_name = chunks[0]["metadata"]["document_name"]
    if any(c.get("metadata", {}).get("document_name") != document_name for c in chunks):
        raise ValueError("add_documents expects chunks from exactly one document")

    document_id = document_id or uuid.uuid4().hex
    inferred_patient_label = _infer_patient_label(chunks, document_name)
    supplied_patient_label = patient_label.strip()
    if inferred_patient_label == "mixed":
        effective_patient_label = "mixed"
    elif (
        supplied_patient_label
        and inferred_patient_label != "unspecified"
        and supplied_patient_label.casefold() != inferred_patient_label.casefold()
    ):
        # A conflicting upload label must not silently override the PDF's
        # explicit pseudonymous patient label.
        effective_patient_label = "mixed"
    else:
        effective_patient_label = supplied_patient_label or inferred_patient_label
    uploaded_at = int(time.time())
    texts, metadatas, ids = [], [], []
    for index, chunk in enumerate(chunks):
        metadata = chunk["metadata"].copy()
        metadata.update({
            "session_id": session_id,
            "document_id": document_id,
            "patient_label": effective_patient_label,
            "report_id": metadata.get("report_id", ""),
            "report_date": metadata.get("report_date", ""),
            # Used by retention purges (RETENTION_DAYS).
            "uploaded_at": uploaded_at,
        })
        if content_sha256:
            metadata["content_sha256"] = content_sha256
        metadatas.append(metadata)
        texts.append(chunk["text"])
        ids.append(_chunk_id(session_id, document_id, int(metadata["page"]), index))

    # Embed before writing, so embedding failures do not leave a partial upload.
    vectors = get_embeddings_model().embed_documents(texts)
    # The vectors are computed from the plain text above; only the stored text is encrypted.
    stored_texts = [
        crypto.encrypt_text(text, aad=crypto.chunk_aad(chunk_id, meta))
        for text, chunk_id, meta in zip(texts, ids, metadatas)
    ]
    collection.upsert(ids=ids, embeddings=vectors, metadatas=metadatas, documents=stored_texts)


def file_sha256(data: bytes) -> str:
    fingerprint = crypto.content_fingerprint()
    fingerprint.update(data)
    return fingerprint.hexdigest()


def find_upload_by_hash(session_id: str, content_sha256: str) -> Optional[Dict]:
    """The upload in ``session_id`` with this file content, if there is one.

    Scoped to one session: another session's identical file is never reported.
    Uploads indexed before fingerprints were stored are not detected.
    """
    if not content_sha256:
        return None
    found = collection.get(
        where={"$and": [{"session_id": session_id}, {"content_sha256": content_sha256}]},
        include=["metadatas"],
        limit=1,
    )
    metadatas = found.get("metadatas") or []
    if not metadatas:
        return None
    meta = metadatas[0] or {}
    return {
        "document_id": meta.get("document_id", ""),
        "document_name": meta.get("document_name", ""),
        "patient_label": meta.get("patient_label") or "unspecified",
    }


def search_documents(question: str, session_id: str = "global") -> List[Dict]:
    """Simple dense-only utility scoped to session_id for compatibility."""
    count = collection.count()
    if count == 0:
        return []
    embeddings = get_embeddings_model()
    result = collection.query(
        query_embeddings=[embeddings.embed_query(question)],
        n_results=min(4, count),
        where={"session_id": session_id},
    )
    return [
        {"text": crypto.decrypt_text(text, aad=crypto.chunk_aad(chunk_id, metadata)), "metadata": metadata}
        for chunk_id, text, metadata in zip(
            (result.get("ids") or [[]])[0],
            (result.get("documents") or [[]])[0],
            (result.get("metadatas") or [[]])[0],
        )
    ]


def delete_document(document_name: str, session_id: str = "global", document_id: Optional[str] = None):
    clauses = [{"document_name": document_name}, {"session_id": session_id}]
    if document_id:
        clauses.append({"document_id": document_id})
    collection.delete(where={"$and": clauses})


def delete_document_by_id(session_id: str, document_id: str) -> List[Dict]:
    """Delete every chunk of one upload in one session.

    Returns the distinct (document_id, document_name) records that were deleted,
    so the caller can remove the stored PDF file. Scoped by session_id, so one
    session can never delete another session's upload.
    """
    where = {"$and": [{"session_id": session_id}, {"document_id": document_id}]}
    found = collection.get(where=where, include=["metadatas"])
    ids = found.get("ids") or []
    if not ids:
        return []
    names = {
        (meta or {}).get("document_name", "")
        for meta in (found.get("metadatas") or [])
    }
    collection.delete(ids=ids)
    return [{"document_id": document_id, "document_name": name} for name in sorted(names) if name]


def delete_all_for_session(session_id: str) -> List[Dict]:
    """Delete every chunk owned by ``session_id`` (a user's whole index).

    Returns the distinct (document_id, document_name) records, so the caller can
    remove the stored files. Scoped by owner: it can never touch another user's data.
    """
    found = collection.get(where={"session_id": session_id}, include=["metadatas"])
    ids = found.get("ids") or []
    if not ids:
        return []
    records = {
        ((meta or {}).get("document_id", ""), (meta or {}).get("document_name", ""))
        for meta in (found.get("metadatas") or [])
    }
    collection.delete(ids=ids)
    return [{"document_id": d, "document_name": n} for d, n in sorted(records) if d and n]


def purge_expired_documents(retention_days: int, now: Optional[float] = None) -> List[Dict]:
    """Delete chunks uploaded more than ``retention_days`` ago.

    Returns the deleted (session_id, document_id, document_name) records so the
    caller can remove stored PDF files. Chunks indexed before ``uploaded_at``
    existed are only matched after ``backfill_upload_timestamps`` has run.
    """
    if retention_days <= 0:
        return []
    cutoff = int((now if now is not None else time.time()) - retention_days * 86400)
    found = collection.get(where={"uploaded_at": {"$lt": cutoff}}, include=["metadatas"])
    ids = found.get("ids") or []
    if not ids:
        return []
    records = {
        (
            (meta or {}).get("session_id", ""),
            (meta or {}).get("document_id", ""),
            (meta or {}).get("document_name", ""),
        )
        for meta in (found.get("metadatas") or [])
    }
    collection.delete(ids=ids)
    return [
        {"session_id": s, "document_id": d, "document_name": n}
        for s, d, n in sorted(records)
    ]


_BACKFILL_BATCH = 1000


def backfill_upload_timestamps(timestamp_for: Callable[[Dict], int]) -> int:
    """Give chunks indexed before ``uploaded_at`` existed a timestamp.

    ``timestamp_for(metadata)`` returns the timestamp to store for a chunk.
    Chroma cannot filter on a missing key, so this scans chunk metadata only
    (never text or embeddings). Returns the number of chunks updated.
    """
    found = collection.get(include=["metadatas"])
    ids, metadatas = [], []
    for chunk_id, meta in zip(found.get("ids") or [], found.get("metadatas") or []):
        meta = meta or {}
        if "uploaded_at" in meta:
            continue
        ids.append(chunk_id)
        metadatas.append({**meta, "uploaded_at": int(timestamp_for(meta))})
    for start in range(0, len(ids), _BACKFILL_BATCH):
        collection.update(
            ids=ids[start:start + _BACKFILL_BATCH],
            metadatas=metadatas[start:start + _BACKFILL_BATCH],
        )
    return len(ids)


def list_document_records(session_id: str = "global") -> List[Dict]:
    """Return one record per upload, inferring legacy labels from filenames only."""
    # Keep this listing lightweight: Streamlit calls it during reruns, so do not
    # fetch every chunk's full text merely to populate the document selector.
    results = collection.get(where={"session_id": session_id}, include=["metadatas"])
    records = {}
    for metadata in (results.get("metadatas") or []):
        if not metadata or not metadata.get("document_name"):
            continue
        # Legacy chunks did not have document_id; keep them visible as a legacy record.
        doc_id = metadata.get("document_id") or f"legacy:{metadata['document_name']}"
        rec = records.get(doc_id)
        if rec is None:
            records[doc_id] = {
                "document_id": doc_id,
                "document_name": metadata["document_name"],
                "patient_label": metadata.get("patient_label") or "unspecified",
                "session_id": metadata.get("session_id", session_id),
                "report_id": metadata.get("report_id") or "",
                "report_date": metadata.get("report_date") or "",
            }
        else:
            if not rec.get("report_id") and metadata.get("report_id"):
                rec["report_id"] = metadata["report_id"]
            if not rec.get("report_date") and metadata.get("report_date"):
                rec["report_date"] = metadata["report_date"]

    for record in records.values():
        stored_label = record.get("patient_label") or "unspecified"
        inferred_label = _infer_patient_label([], record["document_name"])
        if (
            stored_label != "unspecified"
            and inferred_label != "unspecified"
            and stored_label.casefold() != inferred_label.casefold()
        ):
            record["patient_label"] = "mixed"
        elif stored_label == "unspecified":
            record["patient_label"] = inferred_label

    return sorted(records.values(), key=lambda item: (item["document_name"].casefold(), item["document_id"]))


def list_documents(session_id: str = "global") -> List[str]:
    """Backward-compatible list of unique filenames (not unique upload records)."""
    return sorted({record["document_name"] for record in list_document_records(session_id)})
