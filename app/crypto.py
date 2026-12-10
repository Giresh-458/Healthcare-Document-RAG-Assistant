"""Encryption of stored patient data: uploaded PDFs and the extracted text.

AES-256-GCM with a random nonce per item. Every ciphertext is bound to *where it
belongs* through its associated data (owner and document for files, the chunk
ID for text), so a record copied into another user's or document's slot fails
to decrypt instead of being served.

Keys come from DATA_ENCRYPTION_KEYS (or DATA_ENCRYPTION_KEYS_FILE): a comma
separated list of base64 32-byte keys. The first key encrypts; the others are
only used to read older data, which is how keys are rotated (see app/rekey.py).

What is NOT encrypted here, and why: the index's metadata (file names, patient
labels, report IDs and dates, detected term names) and the embedding vectors
must stay readable for filtering and search. Use disk or volume encryption as
well; docs/PRIVACY_AND_COMPLIANCE.md lists exactly what each layer covers.
"""
import base64
import hashlib
import hmac
import os
import sys
from typing import List, Optional

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from app import config

FILE_MAGIC = b"HRAGENC1"
TEXT_PREFIX = "enc:v1:"
_KID_LEN = 4
_NONCE_LEN = 12


class DecryptionError(Exception):
    """Stored data could not be decrypted: wrong or missing key, tampering, or a moved record."""


def enabled() -> bool:
    return bool(config.DATA_ENCRYPTION_KEYS)


def _kid(key: bytes) -> bytes:
    return hashlib.sha256(b"healthrag-key-id" + key).digest()[:_KID_LEN]


def _active_key() -> bytes:
    return config.DATA_ENCRYPTION_KEYS[0]


def _key_for(kid: bytes) -> Optional[bytes]:
    return next((key for key in config.DATA_ENCRYPTION_KEYS if _kid(key) == kid), None)


def _seal(data: bytes, aad: bytes) -> bytes:
    key = _active_key()
    nonce = os.urandom(_NONCE_LEN)
    return _kid(key) + nonce + AESGCM(key).encrypt(nonce, data, aad)


def _open(blob: bytes, aad: bytes) -> bytes:
    if len(blob) < _KID_LEN + _NONCE_LEN + 16:
        raise DecryptionError("Stored record is truncated.")
    kid, nonce, ciphertext = blob[:_KID_LEN], blob[_KID_LEN:_KID_LEN + _NONCE_LEN], blob[_KID_LEN + _NONCE_LEN:]
    key = _key_for(kid)
    if key is None:
        raise DecryptionError("Stored record was encrypted with a key that is not configured.")
    try:
        return AESGCM(key).decrypt(nonce, ciphertext, aad)
    except InvalidTag:
        raise DecryptionError("Stored record failed its integrity check (wrong key, tampering, or moved record).")


# ── files ────────────────────────────────────────────────────────────────────

def file_aad(session_id: str, document_id: str) -> bytes:
    return f"file|{session_id}|{document_id}".encode("utf-8")


def is_encrypted_file(blob: bytes) -> bool:
    return blob.startswith(FILE_MAGIC)


def encrypt_file_bytes(data: bytes, aad: bytes) -> bytes:
    return FILE_MAGIC + _seal(data, aad)


def _plaintext_acceptable(allow_plaintext: Optional[bool]) -> bool:
    """Whether a stored value that is not encrypted may be used as it is.

    Without keys nothing is encrypted, so plain data is normal. With keys it is not:
    anyone who can write to the store could otherwise swap a ciphertext for forged
    plain text. Only an explicit migration setting (never in strict mode) allows it.
    """
    if allow_plaintext:
        return True  # an explicit migration call (app/rekey.py); nothing else passes this
    if config.STRICT:
        return False
    if not enabled():
        return True
    return config.DATA_ENCRYPTION_ALLOW_PLAINTEXT


def decrypt_file_bytes(blob: bytes, aad: bytes, allow_plaintext: Optional[bool] = None) -> bytes:
    """Plain bytes of a stored file."""
    if is_encrypted_file(blob):
        return _open(blob[len(FILE_MAGIC):], aad)
    if _plaintext_acceptable(allow_plaintext):
        return blob
    raise DecryptionError("Stored file is not encrypted although encryption is required here.")


# ── text ─────────────────────────────────────────────────────────────────────

def encrypt_text(text: str, aad: str) -> str:
    """Encrypted form of ``text`` (unchanged when encryption is off)."""
    if not enabled():
        return text
    return TEXT_PREFIX + base64.urlsafe_b64encode(_seal(text.encode("utf-8"), aad.encode("utf-8"))).decode("ascii")


def decrypt_text(value: str, aad: str, allow_plaintext: Optional[bool] = None) -> str:
    """Plain text of a stored value."""
    if value.startswith(TEXT_PREFIX):
        try:
            blob = base64.urlsafe_b64decode(value[len(TEXT_PREFIX):].encode("ascii"))
        except ValueError:
            raise DecryptionError("Stored record is malformed.")
        return _open(blob, aad.encode("utf-8")).decode("utf-8")
    if _plaintext_acceptable(allow_plaintext):
        return value
    raise DecryptionError("Stored text is not encrypted although encryption is required here.")


def chunk_aad(chunk_id: str, metadata: Optional[dict]) -> str:
    """What a stored text chunk is bound to: its ID AND the owner and document its metadata names.

    The metadata is not authenticated by itself. Binding it here means a chunk whose
    session_id or document_id was edited (to hand it to another user) fails to decrypt.
    """
    metadata = metadata or {}
    return f"{chunk_id}|{metadata.get('session_id', '')}|{metadata.get('document_id', '')}"


# ── duplicate detection ──────────────────────────────────────────────────────

def content_fingerprint():
    """A hash object for fingerprinting an upload (call ``.update()`` then ``.hexdigest()``).

    With encryption on this is HMAC-SHA256 under a key derived from the data key,
    so someone holding only the index cannot test whether a known document was
    uploaded. Without it, plain SHA-256.
    """
    if not enabled():
        return hashlib.sha256()
    derived = hmac.new(_active_key(), b"healthrag-dedupe-v1", hashlib.sha256).digest()
    return hmac.new(derived, digestmod=hashlib.sha256)


# ── command line ─────────────────────────────────────────────────────────────

def generate_key() -> str:
    return base64.urlsafe_b64encode(os.urandom(32)).decode("ascii")


if __name__ == "__main__":
    if sys.argv[1:] == ["generate-key"]:
        print(generate_key())
    else:
        print("usage: python -m app.crypto generate-key", file=sys.stderr)
        sys.exit(2)
