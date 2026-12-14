import re
from typing import Dict, List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.config import CHUNK_SIZE, CHUNK_OVERLAP
from app.phi_redactor import PHIRedactor
from app.medical_ner import MedicalNER


def clean_text(text: str) -> str:
    """
    Cleans the extracted text by removing excessive spaces and newlines
    while preserving important medical terms, numbers, and punctuation.
    """
    text = re.sub(r'\n+', '\n', text)
    text = re.sub(r' +', ' ', text)
    return text.strip()


def _extract_page_metadata(text: str) -> Dict[str, str]:
    """Extract report ID and report date from page text if explicitly present."""
    meta = {"report_id": "", "report_date": ""}
    # The keyword must be a whole word ("Reported on" is not a report ID) and the
    # ID must contain a digit, so "Reg. no." or "REPORT - fictional" yield nothing.
    id_match = re.search(
        r"(?i)\b(?:report|reg(?:istration)?|accession)\b\.?\s*(?:(?:id|no|num|number)\b\.?\s*)?"
        r"[:#-]?\s*([A-Za-z0-9_-]*\d[A-Za-z0-9_-]*)\b",
        text,
    )
    if id_match:
        val = id_match.group(1).strip()
        if not val.startswith("[REDACTED"):
            meta["report_id"] = val

    date_match = re.search(
        r"(?i)\b(?:collected|received|reported|registered|date)\s*(?:on|date)?\s*[:#-]?\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2})",
        text,
    )
    if date_match:
        val = date_match.group(1).strip()
        if not val.startswith("[REDACTED"):
            meta["report_date"] = val
    return meta


_PATIENT_LABEL_LINE = re.compile(r"(?im)^[ \t]*patient label[ \t]*:[ \t]*(.+?)[ \t]*$")
_RECORD_HEADING = re.compile(r"(?im)^[ \t]*record[ \t]+\d+\b")
_TRAILING_SECTION = re.compile(r"(?im)^[ \t]*(?:test|sample)?[ \t]*questions[ \t]*:?[ \t]*$")


def _split_multi_patient_page(text: str) -> List[str]:
    """Split a page into one segment per record when it labels several different patients.

    A page that holds Patient G's and Patient H's records in one chunk can never be
    scoped to either patient, because a chunk naming two patients is withheld from
    single-patient answers. Pages with at most one patient label are returned whole.
    """
    labels = {re.sub(r"[\s./]+$", "", m.group(1)).casefold() for m in _PATIENT_LABEL_LINE.finditer(text)}
    if len(labels) < 2:
        return [text]
    starts = [m.start() for m in _RECORD_HEADING.finditer(text)]
    if len(starts) < 2:
        starts = [m.start() for m in _PATIENT_LABEL_LINE.finditer(text)]
    if len(starts) < 2:
        return [text]
    starts += [m.start() for m in _TRAILING_SECTION.finditer(text)]
    bounds = sorted({0, len(text), *starts})
    segments = [text[a:b].strip() for a, b in zip(bounds, bounds[1:])]
    return [segment for segment in segments if segment]


def chunk_text(pages: List[Dict]) -> List[Dict]:
    """
    Splits text into smaller chunks for embeddings.
    Applies PII/PHI redaction and extracts medical entities as metadata.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""]
    )

    chunks = []
    for page_data in pages:
        # Redact PHI before extracting metadata or storing chunks
        redacted_text = PHIRedactor.redact(page_data.get("text", ""))
        page_meta = _extract_page_metadata(redacted_text)
        
        cleaned_text = clean_text(redacted_text)
        if not cleaned_text:
            continue

        segments = _split_multi_patient_page(cleaned_text)
        for segment in segments:
            # A multi-record page keeps each record's own report ID and date; a normal
            # page uses the page-level values exactly as before.
            segment_meta = page_meta if len(segments) == 1 else _extract_page_metadata(segment)
            for chunk in text_splitter.split_text(segment):
                # Extract medical entities for metadata
                entities = MedicalNER.extract_entities(chunk)
                entities_str = ",".join(entities) if entities else "none"

                chunks.append({
                    "text": chunk,
                    "metadata": {
                        "document_name": page_data["document_name"],
                        "page": page_data["page"],
                        "medical_entities": entities_str,
                        "report_id": segment_meta.get("report_id", ""),
                        "report_date": segment_meta.get("report_date", ""),
                    }
                })

    return chunks
