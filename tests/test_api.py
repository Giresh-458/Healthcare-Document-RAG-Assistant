import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_check():
    """Test the health endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_upload_invalid_file_type():
    """Test uploading a non-PDF file."""
    # Simulate a txt file upload
    files = {'file': ('test.txt', b'fake content')}
    response = client.post("/upload", files=files, data={"session_id": "test-session-0001"})
    assert response.status_code == 400
    assert "Only PDF files are allowed" in response.json()["detail"]

def test_ask_empty_question():
    """Test asking an empty question."""
    response = client.post("/ask", json={"question": "   ", "session_id": "test-session-0001"})
    assert response.status_code == 400
    assert "Question cannot be empty" in response.json()["detail"]


def test_upload_rejects_fake_pdf_header(tmp_path, monkeypatch):
    import app.main as main_module

    monkeypatch.setattr(main_module, "APP_API_TOKEN", "")
    monkeypatch.setattr(main_module, "UPLOAD_DIR", str(tmp_path))
    response = client.post(
        "/upload",
        files={"file": ("fake.pdf", b"not a PDF", "application/pdf")},
        data={"session_id": "test-session-0001"},
    )
    assert response.status_code == 400
    assert "PDF header" in response.json()["detail"]
    assert list(tmp_path.iterdir()) == []


def test_api_token_gate_rejects_missing_token(monkeypatch):
    import app.main as main_module

    monkeypatch.setattr(main_module, "APP_API_TOKEN", "test-secret")
    response = client.get("/documents", params={"session_id": "test-session-0001"})
    assert response.status_code == 401


def test_api_token_gate_accepts_correct_token(monkeypatch):
    import app.main as main_module

    monkeypatch.setattr(main_module, "APP_API_TOKEN", "test-secret")
    response = client.get(
        "/documents",
        params={"session_id": "test-session-0001"},
        headers={"X-App-Token": "test-secret"},
    )
    assert response.status_code == 200
    assert "documents" in response.json()

def test_upload_requires_token_when_configured(monkeypatch):
    import app.main as main_module

    monkeypatch.setattr(main_module, "APP_API_TOKEN", "test-secret")
    response = client.post(
        "/upload",
        files={"file": ("report.pdf", b"%PDF-1.4 fake", "application/pdf")},
        data={"session_id": "test-session-0001"},
    )
    assert response.status_code == 401



def test_document_pdf_serves_unique_upload_by_id(tmp_path, monkeypatch):
    import app.main as main_module

    monkeypatch.setattr(main_module, "APP_API_TOKEN", "")
    monkeypatch.setattr(main_module, "UPLOAD_DIR", str(tmp_path))
    document_id = "abc123"
    monkeypatch.setattr(
        main_module,
        "list_document_records",
        lambda session_id: [{"document_id": document_id, "document_name": "report.pdf"}]
        if session_id == "session-a-000001" else [],
    )
    (tmp_path / f"session-a-000001_{document_id}_report.pdf").write_bytes(b"%PDF-1.4 test")
    response = client.get(
        "/document-pdf",
        params={"document_id": document_id, "session_id": "session-a-000001"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.content == b"%PDF-1.4 test"


def test_document_pdf_does_not_serve_another_session(tmp_path, monkeypatch):
    import app.main as main_module

    monkeypatch.setattr(main_module, "APP_API_TOKEN", "")
    monkeypatch.setattr(main_module, "UPLOAD_DIR", str(tmp_path))
    monkeypatch.setattr(main_module, "list_document_records", lambda session_id: [])
    response = client.get(
        "/document-pdf",
        params={"document_id": "abc123", "session_id": "session-b-000001"},
    )
    assert response.status_code == 404


def test_document_pdf_requires_shared_token_when_configured(monkeypatch):
    import app.main as main_module

    monkeypatch.setattr(main_module, "APP_API_TOKEN", "test-secret")
    response = client.get(
        "/document-pdf",
        params={"document_id": "abc123", "session_id": "session-a-000001"},
    )
    assert response.status_code == 401


def test_same_filename_uploads_get_distinct_document_ids(tmp_path, monkeypatch):
    import app.main as main_module

    monkeypatch.setattr(main_module, "APP_API_TOKEN", "")
    monkeypatch.setattr(main_module, "UPLOAD_DIR", str(tmp_path))
    monkeypatch.setattr(main_module, "process_pdf", lambda path, filename, max_pages: [{"text": "Hemoglobin 12.4 g/dL", "page": 1, "document_name": filename}])
    monkeypatch.setattr(main_module, "chunk_text", lambda pages: [{"text": pages[0]["text"], "metadata": {"document_name": pages[0]["document_name"], "page": 1, "medical_entities": "hemoglobin"}}])
    indexed = []
    monkeypatch.setattr(main_module, "add_documents", lambda chunks, session_id, document_id, patient_label, content_sha256: indexed.append((document_id, patient_label)))

    first = client.post(
        "/upload",
        files={"file": ("same.pdf", b"%PDF-1.4 first", "application/pdf")},
        data={"session_id": "test-session-0001", "patient_label": "Patient A"},
    )
    second = client.post(
        "/upload",
        files={"file": ("same.pdf", b"%PDF-1.4 second", "application/pdf")},
        data={"session_id": "test-session-0001", "patient_label": "Patient B"},
    )

    assert first.status_code == second.status_code == 200
    first_data, second_data = first.json(), second.json()
    assert first_data["document_id"] != second_data["document_id"]
    assert first_data["filename"] == second_data["filename"] == "same.pdf"
    assert len(indexed) == 2
    assert indexed[0][1] == "Patient A"
    assert indexed[1][1] == "Patient B"
    assert (tmp_path / f"test-session-0001_{first_data['document_id']}_same.pdf").exists()
    assert (tmp_path / f"test-session-0001_{second_data['document_id']}_same.pdf").exists()


def test_ambiguous_multi_patient_question_requests_clarification(monkeypatch):
    import app.main as main_module

    monkeypatch.setattr(main_module, "APP_API_TOKEN", "")
    monkeypatch.setattr(main_module, "list_document_records", lambda session_id: [
        {"document_id": "doc-a", "document_name": "same.pdf", "patient_label": "Patient A"},
        {"document_id": "doc-b", "document_name": "same.pdf", "patient_label": "Patient B"},
    ])
    monkeypatch.setattr(main_module, "answer_question", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should not answer ambiguous question")))
    response = client.post("/ask", json={
        "question": "What is the hemoglobin level?",
        "session_id": "test-session-0001",
        "document_ids": ["doc-a", "doc-b"],
    })
    assert response.status_code == 200
    assert response.json()["clarification_required"] is True
    assert response.json()["route"] == "CLARIFICATION"
    assert "Which patient's or report's hemoglobin level" in response.json()["answer"]
    assert "available_patient_labels" not in response.json()


def test_my_question_does_not_assume_uploader_is_patient(monkeypatch):
    import app.main as main_module

    monkeypatch.setattr(main_module, "APP_API_TOKEN", "")
    monkeypatch.setattr(main_module, "list_document_records", lambda session_id: [
        {"document_id": "doc-a", "document_name": "report.pdf", "patient_label": "Patient A"},
    ])
    response = client.post("/ask", json={
        "question": "What is my hemoglobin level?",
        "session_id": "test-session-0001",
        "document_ids": ["doc-a"],
    })
    assert response.status_code == 200
    assert response.json()["clarification_required"] is True


def test_all_hemoglobin_scan_checks_all_chunks_and_reports_sources():
    from app.rag import _all_hemoglobin_candidates

    chunks = [
        {"text": "Hemoglobin: 12.4 g/dL", "metadata": {"document_id": "doc-1", "document_name": "report.pdf", "patient_label": "Patient A", "page": 1}},
        {"text": "Hb 10.8 g/dL", "metadata": {"document_id": "doc-2", "document_name": "report.pdf", "patient_label": "Patient B", "page": 2}},
        {"text": "Platelets 250", "metadata": {"document_id": "doc-3", "document_name": "other.pdf", "patient_label": "Patient C", "page": 1}},
    ]
    result = _all_hemoglobin_candidates("List all hemoglobin levels", chunks, 0.0)
    assert result["route"] == "EXHAUSTIVE_HEMOGLOBIN_SCAN"
    assert result["metrics"]["documents_scanned"] == 3
    assert "12.4" in result["answer"]
    assert "10.8" in result["answer"]
    assert "Patient A" in result["answer"]
    assert "Patient B" in result["answer"]
    assert len(result["sources"]) == 2


def test_my_question_still_requires_verified_identity_even_with_selected_label(monkeypatch):
    import app.main as main_module

    monkeypatch.setattr(main_module, "APP_API_TOKEN", "")
    monkeypatch.setattr(main_module, "list_document_records", lambda session_id: [
        {"document_id": "doc-a", "document_name": "report.pdf", "patient_label": "Patient A"},
    ])
    response = client.post(
        "/ask",
        json={"question": "What is my hemoglobin level?", "patient_label": "Patient A", "session_id": "test-session-0001", "document_ids": ["doc-a"]},
    )
    assert response.status_code == 200
    assert response.json()["clarification_required"] is True


def test_explicit_all_hemoglobin_query_is_not_blocked_as_ambiguous(monkeypatch):
    import app.main as main_module

    monkeypatch.setattr(main_module, "APP_API_TOKEN", "")
    monkeypatch.setattr(main_module, "list_document_records", lambda session_id: [
        {"document_id": "doc-a", "document_name": "a.pdf", "patient_label": "Patient A"},
        {"document_id": "doc-b", "document_name": "b.pdf", "patient_label": "Patient B"},
    ])
    monkeypatch.setattr(main_module, "answer_question", lambda *args, **kwargs: {"route": "EXHAUSTIVE_HEMOGLOBIN_SCAN"})
    response = client.post("/ask", json={
        "question": "List all hemoglobin levels across all patients",
        "session_id": "test-session-0001",
        "document_ids": ["doc-a", "doc-b"],
    })
    assert response.status_code == 200
    assert response.json()["route"] == "EXHAUSTIVE_HEMOGLOBIN_SCAN"



def test_ask_without_document_selection_fails_closed_before_lookup_or_generation(monkeypatch):
    """A missing selection must not inspect the index or call the RAG pipeline."""
    import app.main as main_module

    monkeypatch.setattr(main_module, "APP_API_TOKEN", "")
    monkeypatch.setattr(
        main_module,
        "list_document_records",
        lambda session_id: (_ for _ in ()).throw(AssertionError("must not inspect indexed records")),
    )
    monkeypatch.setattr(
        main_module,
        "answer_question",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must not generate an answer")),
    )

    response = client.post(
        "/ask",
        json={"question": "Give hemoglobin level", "session_id": "test-session-0001"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["route"] == "NO_SELECTION"
    assert "No documents are selected" in data["answer"]
    assert data["sources"] == []
    assert data["metrics"]["retrieved_chunks"] == 0


def test_api_resolves_contextual_followup_before_patient_ambiguity_gate(monkeypatch):
    import app.main as main_module

    monkeypatch.setattr(main_module, "APP_API_TOKEN", "")
    monkeypatch.setattr(main_module, "list_document_records", lambda session_id: [
        {"document_id": "doc-a", "document_name": "a.pdf", "patient_label": "Patient A"},
        {"document_id": "doc-b", "document_name": "b.pdf", "patient_label": "Patient B"},
    ])
    captured = {}

    def fake_answer_question(question, *args, **kwargs):
        captured["question"] = question
        captured["history"] = kwargs.get("conversation_history")
        return {"answer": "grounded test response", "route": "FACTOID", "sources": []}

    monkeypatch.setattr(main_module, "answer_question", fake_answer_question)
    response = client.post("/ask", json={
        "question": "from the uploaded records",
        "session_id": "test-session-0001",
        "document_ids": ["doc-a", "doc-b"],
        "conversation_history": [
            {"role": "user", "content": "What is Patient A's hemoglobin level?"},
            {"role": "assistant", "content": "I can check Patient A's report."},
            {"role": "user", "content": "from the uploaded records"},
        ],
    })

    assert response.status_code == 200
    assert captured["question"] == "What is Patient A's hemoglobin level (using the selected uploaded records)"
    assert captured["history"] == [
        {"role": "user", "content": "What is Patient A's hemoglobin level?"},
        {"role": "assistant", "content": "I can check Patient A's report."},
    ]



def test_upload_reports_configured_page_limit_without_indexing(tmp_path, monkeypatch):
    import app.main as main_module

    monkeypatch.setattr(main_module, "APP_API_TOKEN", "")
    monkeypatch.setattr(main_module, "UPLOAD_DIR", str(tmp_path))
    monkeypatch.setattr(
        main_module,
        "process_pdf",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            ValueError("PDF contains 16 pages; the configured limit is 15. Split the PDF or increase MAX_PDF_PAGES.")
        ),
    )
    monkeypatch.setattr(
        main_module,
        "add_documents",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must not index a rejected PDF")),
    )

    response = client.post(
        "/upload",
        files={"file": ("long-report.pdf", b"%PDF-1.4 test", "application/pdf")},
        data={"session_id": "test-session-0001"},
    )

    assert response.status_code == 422
    assert "PDF contains 16 pages" in response.json()["detail"]
    assert list(tmp_path.iterdir()) == []


import pytest


@pytest.mark.parametrize("bad", ["", "global", "short", "s" * 65, "a b c d e f g h i j", "x" * 15 + "/", "../" * 6])
def test_invalid_session_ids_are_rejected_not_rewritten(monkeypatch, bad):
    """No shared default session, no truncation or character rewriting that could merge two IDs."""
    import app.main as main_module

    monkeypatch.setattr(main_module, "APP_API_TOKEN", "")
    monkeypatch.setattr(main_module, "list_document_records", lambda session_id: pytest.fail("must not read data"))
    monkeypatch.setattr(main_module, "list_documents", lambda session_id: pytest.fail("must not read data"))
    assert client.get("/documents", params={"session_id": bad}).status_code == 400
    assert client.post("/ask", json={"question": "Hb?", "session_id": bad}).status_code in (400, 422)
    assert client.delete("/documents/doc-1", params={"session_id": bad}).status_code == 400
    assert client.get("/document-pdf", params={"document_id": "doc-1", "session_id": bad}).status_code == 400


def test_session_id_is_required_everywhere_data_is_touched(monkeypatch):
    import app.main as main_module

    monkeypatch.setattr(main_module, "APP_API_TOKEN", "")
    assert client.get("/documents").status_code == 422
    assert client.post("/ask", json={"question": "Hb?"}).status_code == 422
    assert client.delete("/documents/doc-1").status_code == 422
    assert client.get("/document-pdf", params={"document_id": "doc-1"}).status_code == 422
    files = {"file": ("a.pdf", b"%PDF-1.4")}
    assert client.post("/upload", files=files).status_code == 422


def test_a_uuid_session_id_is_accepted(monkeypatch):
    import app.main as main_module
    import uuid

    monkeypatch.setattr(main_module, "APP_API_TOKEN", "")
    monkeypatch.setattr(main_module, "list_document_records", lambda session_id: [])
    monkeypatch.setattr(main_module, "list_documents", lambda session_id: [])
    assert client.get("/documents", params={"session_id": str(uuid.uuid4())}).status_code == 200
