"""The privacy notice users must accept before using the service.

The default text is a TEMPLATE that describes how this application behaves. It is
not legal advice and not a complete notice: your organisation's legal or privacy
team must review it, and replace it with its own text through PRIVACY_NOTICE_FILE
where the law requires more (lawful basis, named data fiduciary, cross-border
transfers, children's data, and so on).

The notice has a version (a hash of its text). Accepting is recorded per user with
that version, and everyone is asked again whenever the wording changes.
"""
import hashlib
from typing import Dict

from app import config

_DEFAULT_TEMPLATE = """\
# Privacy notice

**Who is responsible.** {organisation} operates this service and decides why and how your information is used.

**What we process.** The documents you upload (such as medical reports), the text extracted from them, the questions you ask and the answers produced, and your account details (username and, for single sign-on, the identifier your identity provider gives us). Technical logs record who did what and when, never the content of documents or questions.

**Why.** To let you ask questions about the documents you upload. We do not use your information for any other purpose, and we do not sell or share it.

**Where it is processed.** On this service's own servers. {processing}

**How it is protected.** Documents and extracted text are stored encrypted, access is limited to your account, and actions are recorded in a tamper-evident log.

**How long we keep it.** Uploaded documents are deleted automatically after {retention_days} day(s), or sooner when you delete them. Audit records, which contain identifiers and not content, are kept to show the service was used properly.

**Your rights.** In the "Your data" section of the sidebar you can download a copy of your documents and activity, and delete your account together with all your documents at any time. To ask about anything else, or to raise a complaint, contact: {contact}.

**Important.** This service answers questions about documents using software and can be wrong. It is not a doctor and does not give medical advice; check anything important with a qualified professional.

By continuing you confirm that you have read this notice and agree to your information being processed as described.
"""


def _processing_sentence() -> str:
    if config.STRICT:
        return "Questions and document text are answered by software running on those servers and are not sent to any outside service."
    return "Depending on how it is set up, questions and document text may be sent to an AI provider; ask the operator which."


def notice_text() -> str:
    if config.PRIVACY_NOTICE_FILE:
        with open(config.PRIVACY_NOTICE_FILE, encoding="utf-8") as handle:
            return handle.read().strip()
    return _DEFAULT_TEMPLATE.format(
        organisation=config.ORGANISATION_NAME,
        processing=_processing_sentence(),
        retention_days=config.RETENTION_DAYS if config.RETENTION_DAYS > 0 else "a configurable number of",
        contact=config.PRIVACY_CONTACT or "the administrator of this service",
    ).strip()


def notice_version() -> str:
    return hashlib.sha256(notice_text().encode("utf-8")).hexdigest()[:12]


def notice() -> Dict[str, object]:
    return {"version": notice_version(), "text": notice_text(), "required": config.REQUIRE_CONSENT and config.AUTH_ENABLED}
