import pytest
from app.text_processor import clean_text, chunk_text

def test_clean_text():
    """Test the text cleaner function."""
    raw_text = "This   is \n\n\n a test   \n string."
    cleaned = clean_text(raw_text)
    assert cleaned == "This is \n a test \n string."

def test_chunking():
    """Test the document chunking logic."""
    pages = [
        {"text": "A" * 1000, "page": 1, "document_name": "test.pdf"}
    ]
    
    # We expect chunks to split at CHUNK_SIZE=800
    chunks = chunk_text(pages)
    
    assert len(chunks) > 1
    assert "metadata" in chunks[0]
    assert chunks[0]["metadata"]["document_name"] == "test.pdf"
    assert chunks[0]["metadata"]["page"] == 1


def test_phi_redaction_patterns():
    from app.phi_redactor import PHIRedactor

    text = "Email jane@example.com, DOB: 01/02/1990, MRN: ABC1234"
    redacted = PHIRedactor.redact(text)
    assert "jane@example.com" not in redacted
    assert "01/02/1990" not in redacted
    assert "ABC1234" not in redacted
    assert "[REDACTED_EMAIL]" in redacted
    assert "[REDACTED_DOB_LABELLED]" in redacted
    assert "[REDACTED_MRN_LABELLED]" in redacted


def test_empty_question_overlap_metric_is_zero():
    from app.metrics import RagMetrics

    assert RagMetrics.calculate_context_precision("", [{"text": "some text"}]) == 0.0


def test_overlap_metric_is_bounded():
    from app.metrics import RagMetrics

    score = RagMetrics.calculate_faithfulness(
        "Hemoglobin is 14 g/dL",
        [{"text": "Hemoglobin measured 14 g/dL"}],
    )
    assert 0.0 <= score <= 1.0


MULTI_RECORD_PAGE = """Synthetic Conflicting Reports
Patient label: Patient G / H test Report ID: SYN-GH-008
Record 1
Patient label: Patient G.
Report ID: SYN-G-008A.
Collection date: 2026-08-10.
Hemoglobin: 12.2 g/dL.
Record 2
Patient label: Patient G.
Report ID: SYN-G-008B.
Collection date: 2026-10-05.
Hemoglobin: 13.1 g/dL.
Record 3 - Different patient
Patient label: Patient H.
Report ID: SYN-H-008C.
Collection date: 2026-10-06.
Hemoglobin: 15.0 g/dL.
Test questions
List Patient G's hemoglobin values with report dates.
Does the assistant keep Patient G and Patient H records separate?
"""


def _chunks_for(page_text, name="doc.pdf"):
    return chunk_text([{"text": page_text, "page": 1, "document_name": name}])


def test_page_with_several_patients_is_split_so_no_chunk_holds_two_records():
    chunks = _chunks_for(MULTI_RECORD_PAGE)
    holding_values = [c for c in chunks if "Hemoglobin:" in c["text"]]
    assert len(holding_values) == 3
    for chunk in holding_values:
        assert not ("Patient G" in chunk["text"] and "Patient H" in chunk["text"])


def test_each_record_keeps_its_own_report_id_and_date():
    chunks = _chunks_for(MULTI_RECORD_PAGE)
    by_value = {c["text"].split("Hemoglobin:")[1].split("g/dL")[0].strip(): c["metadata"] for c in chunks if "Hemoglobin:" in c["text"]}
    assert by_value["12.2"]["report_id"] == "SYN-G-008A" and by_value["12.2"]["report_date"] == "2026-08-10"
    assert by_value["13.1"]["report_id"] == "SYN-G-008B" and by_value["13.1"]["report_date"] == "2026-10-05"
    assert by_value["15.0"]["report_id"] == "SYN-H-008C" and by_value["15.0"]["report_date"] == "2026-10-06"


def test_single_patient_page_is_not_split():
    page = "Patient label: Patient A Report ID: SYN-A-001\nHemoglobin: 13.4 g/dL.\nSample collection date: 2026-09-12.\nTest questions\nWhat is Patient A's hemoglobin?"
    chunks = _chunks_for(page)
    assert len(chunks) == 1
    assert chunks[0]["metadata"]["report_id"] == "SYN-A-001"
