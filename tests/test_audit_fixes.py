"""Regression tests for defects found in the production-readiness audit.

Each test failed against the code as audited and passes with the fix.
"""
import asyncio
import time
from unittest.mock import MagicMock

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

import app.main as main_module
from app import pdf_processor
from app.hybrid_retriever import HybridRetriever, _stored_values, _where_clause
from app.llm_text import message_text
from app.main import app
from app.rag import _resolve_contextual_followup, answer_question

SESSION = "audit-session-0000001"


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    monkeypatch.setattr(main_module, "APP_API_TOKEN", "")
    monkeypatch.setattr(main_module, "UPLOAD_DIR", str(tmp_path))
    HybridRetriever.clear_cache()
    yield
    HybridRetriever.clear_cache()


# ── API token gate ───────────────────────────────────────────────────────────

def test_non_ascii_app_token_is_rejected_with_401_not_500(monkeypatch):
    monkeypatch.setattr(main_module, "APP_API_TOKEN", "secret")
    client = TestClient(app, raise_server_exceptions=False)
    response = client.get(
        "/documents", params={"session_id": SESSION},
        headers={"X-App-Token": "café".encode("latin-1")},
    )
    assert response.status_code == 401


# ── Upload ───────────────────────────────────────────────────────────────────

def test_upload_processing_does_not_block_the_event_loop(monkeypatch):
    def slow_process(*args, **kwargs):
        time.sleep(1.0)
        return [{"text": "Hemoglobin 14 g/dL", "page": 1, "document_name": "x.pdf"}]

    monkeypatch.setattr(main_module, "process_pdf", slow_process)
    monkeypatch.setattr(main_module, "add_documents", lambda *a, **k: None)
    monkeypatch.setattr(main_module, "find_upload_by_hash", lambda *a, **k: None)

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            upload = asyncio.create_task(client.post(
                "/upload",
                files={"file": ("x.pdf", b"%PDF-1.4 body", "application/pdf")},
                data={"session_id": SESSION},
            ))
            await asyncio.sleep(0)
            started = time.perf_counter()
            await asyncio.sleep(0.05)
            timer_delay = time.perf_counter() - started
            response = await upload
            return timer_delay, response

    timer_delay, response = asyncio.run(scenario())
    assert response.status_code == 200, response.text
    # A 50 ms timer firing late means the loop was stuck inside process_pdf.
    assert timer_delay < 0.5


def test_failed_store_removes_the_index_entry(monkeypatch, tmp_path):
    removed = []
    monkeypatch.setattr(main_module, "process_pdf", lambda *a, **k: [{"text": "t", "page": 1, "document_name": "x.pdf"}])
    monkeypatch.setattr(main_module, "chunk_text", lambda pages: [{"text": "t", "metadata": {"document_name": "x.pdf", "page": 1}}])
    monkeypatch.setattr(main_module, "add_documents", lambda *a, **k: None)
    monkeypatch.setattr(main_module, "find_upload_by_hash", lambda *a, **k: None)
    monkeypatch.setattr(main_module, "delete_document_by_id", lambda session, doc: removed.append((session, doc)))

    def broken_replace(src, dst):
        raise PermissionError("disk is read-only")

    monkeypatch.setattr(main_module.os, "replace", broken_replace)
    client = TestClient(app, raise_server_exceptions=False)
    response = client.post(
        "/upload",
        files={"file": ("x.pdf", b"%PDF-1.4 body", "application/pdf")},
        data={"session_id": SESSION},
    )
    assert response.status_code == 500
    assert len(removed) == 1 and removed[0][0] == SESSION
    assert list(tmp_path.iterdir()) == []  # temp file cleaned up too


def test_ask_history_messages_are_length_bounded():
    request = main_module.AskRequest(
        question="hello", session_id=SESSION,
        conversation_history=[{"role": "user", "content": "x" * 100_000}],
    )
    assert len(request.conversation_history[0]["content"]) == main_module.MAX_HISTORY_MESSAGE_CHARS


# ── PDF extraction ───────────────────────────────────────────────────────────

def _pdf(path, text, **save_kwargs):
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), text)
    doc.save(str(path), **save_kwargs)
    doc.close()


def test_failed_ocr_keeps_short_native_text(monkeypatch, tmp_path):
    path = tmp_path / "short.pdf"
    _pdf(path, "Hb 14.2 g/dL")  # under the 50-character OCR threshold
    monkeypatch.setattr(pdf_processor, "OCR_ENABLED", True)
    monkeypatch.setattr(pdf_processor, "extract_text_from_image", lambda image: "")
    pages = pdf_processor.process_pdf(str(path), "short.pdf")
    assert [p["text"] for p in pages] == ["Hb 14.2 g/dL"]


def test_longer_ocr_text_still_replaces_a_tiny_text_layer(monkeypatch, tmp_path):
    path = tmp_path / "scan.pdf"
    _pdf(path, "p.1")
    monkeypatch.setattr(pdf_processor, "OCR_ENABLED", True)
    monkeypatch.setattr(pdf_processor, "extract_text_from_image", lambda image: "Hemoglobin 14.2 g/dL (scanned)")
    pages = pdf_processor.process_pdf(str(path), "scan.pdf")
    assert pages[0]["text"] == "Hemoglobin 14.2 g/dL (scanned)"


def test_password_protected_pdf_gets_a_clear_message(tmp_path):
    path = tmp_path / "locked.pdf"
    _pdf(path, "Hemoglobin 14 g/dL " * 5, encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="o", user_pw="u")
    with pytest.raises(ValueError, match="password-protected"):
        pdf_processor.process_pdf(str(path), "locked.pdf")


# ── Follow-up resolution ─────────────────────────────────────────────────────

def test_scope_reply_is_resolved_only_once():
    history = [
        {"role": "user", "content": "What is the level"},
        {"role": "assistant", "content": "Which patient's or report's level would you like to know?"},
    ]
    once = _resolve_contextual_followup("patient a", history)
    assert once == "What is the level for patient a"
    # The API resolves, then answer_question resolves the result again.
    assert _resolve_contextual_followup(once, history) == once


# ── LLM handling ─────────────────────────────────────────────────────────────

def test_message_text_handles_block_lists():
    assert message_text("plain") == "plain"
    assert message_text(None) == ""
    assert message_text([{"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": "A"}, "B"]) == "AB"


def _chunk(doc_id="d1", text="Hemoglobin 14 g/dL", **meta):
    metadata = {"document_name": "r.pdf", "document_id": doc_id, "page": 1, "patient_label": "Patient A"}
    metadata.update(meta)
    return {"id": f"{doc_id}-{metadata['page']}", "text": text, "metadata": metadata}


def _patch_rag(monkeypatch, chat, chunks):
    monkeypatch.setattr("app.rag.get_llm", lambda p, k: chat)
    monkeypatch.setattr("app.rag.QueryRouter.classify", lambda q, m: "FACTOID")
    monkeypatch.setattr("app.rag.HybridRetriever.search", lambda *a, **k: chunks)
    monkeypatch.setattr("app.rag.HybridRetriever.get_all_chunks", lambda *a, **k: chunks)


class _AuthError(Exception):
    status_code = 401


def test_auth_error_is_not_retried_with_a_second_llm_call(monkeypatch):
    chat = MagicMock()
    chat.with_structured_output.return_value.invoke.side_effect = _AuthError("bad key")
    _patch_rag(monkeypatch, chat, [_chunk()])
    with pytest.raises(_AuthError):
        answer_question("What is the hemoglobin?", "openai", "k", None, SESSION,
                        document_ids=["d1"], patient_label="Patient A")
    chat.invoke.assert_not_called()


def test_list_shaped_plain_response_is_handled(monkeypatch):
    chat = MagicMock()
    chat.with_structured_output.return_value.invoke.side_effect = RuntimeError("no structured output")
    chat.invoke.return_value = AIMessage(content=[{"type": "text", "text": "Hemoglobin is 14 g/dL."}])
    _patch_rag(monkeypatch, chat, [_chunk()])
    result = answer_question("What is the hemoglobin?", "gemini", "k", None, SESSION,
                             document_ids=["d1"], patient_label="Patient A")
    assert result["answer"] == "Hemoglobin is 14 g/dL."


def test_first_person_question_is_refused_outside_the_api_too(monkeypatch):
    chat = MagicMock()
    _patch_rag(monkeypatch, chat, [_chunk()])
    result = answer_question("What is my hemoglobin?", "openai", "k", None, SESSION,
                             document_ids=["d1"], patient_label="Patient A")
    assert result["clarification_required"] is True
    assert result["route"] == "CLARIFICATION"
    chat.with_structured_output.assert_not_called()


def test_latest_query_does_not_keep_older_reports_undated_pages(monkeypatch):
    old_undated = _chunk("old", "Older report. Hemoglobin 11.0 g/dL", report_date="")
    new_dated = _chunk("new", "Collected 2026-05-15 Hemoglobin 14.2 g/dL", report_date="2026-05-15")
    new_undated = _chunk("new", "Continued results. Hemoglobin 14.2 g/dL", page=2, report_date="")
    old_dated = _chunk("old", "Collected 2026-01-10 Hemoglobin 11.0 g/dL", page=2, report_date="2026-01-10")

    seen = {}

    def capture(messages):
        seen["context"] = messages[-1].content
        return MagicMock(answer="14.2", confidence="high", medical_entities=[], requires_doctor_review=False)

    chat = MagicMock()
    chat.with_structured_output.return_value.invoke = capture
    _patch_rag(monkeypatch, chat, [old_undated, new_dated, new_undated, old_dated])
    result = answer_question("What is Patient A's latest hemoglobin?", "openai", "k", None, SESSION,
                             document_ids=["old", "new"])
    assert "Hemoglobin 11.0" not in seen["context"]
    assert "Continued results" in seen["context"]
    assert {s["document_id"] for s in result["sources"]} == {"new"}


# ── Retrieval filters ────────────────────────────────────────────────────────

def test_dense_filter_uses_the_stored_spelling_of_the_label():
    chunks = [_chunk(patient_label="Patient A", report_id="R-1")]
    assert _stored_values(chunks, "patient_label") == ["Patient A"]
    assert _where_clause(None, SESSION, None, ["Patient A"], ["R-1"]) == {
        "$and": [
            {"session_id": SESSION},
            {"patient_label": "Patient A"},
            {"report_id": "R-1"},
        ]
    }
    assert _where_clause(None, SESSION, None, ["Patient A", "patient a"]) == {
        "$and": [{"session_id": SESSION}, {"patient_label": {"$in": ["Patient A", "patient a"]}}]
    }
    # Plain strings keep their original behaviour.
    assert _where_clause(None, SESSION, None, "Patient A") == {
        "$and": [{"session_id": SESSION}, {"patient_label": "Patient A"}]
    }


def test_lowercase_patient_in_question_still_uses_dense_retrieval(monkeypatch):
    """Question says "patient a"; the stored label is "Patient A"."""
    chunks = [_chunk("d1", "Hemoglobin 14 g/dL", patient_label="Patient A")]
    monkeypatch.setattr(HybridRetriever, "get_all_chunks", staticmethod(lambda *a, **k: chunks))
    embeddings = MagicMock()
    embeddings.embed_query.return_value = [0.1] * 384
    monkeypatch.setattr("app.hybrid_retriever.get_embeddings_model", lambda: embeddings)
    captured = {}

    class FakeCollection:
        def query(self, **kwargs):
            captured.update(kwargs)
            return {"ids": [[chunks[0]["id"]]]}

    monkeypatch.setattr("app.hybrid_retriever.collection", FakeCollection())
    found = HybridRetriever.search(
        "hemoglobin", top_k=2, session_id=SESSION, document_ids=["d1"], patient_query="Patient a",
    )
    assert found == chunks
    assert {"patient_label": "Patient A"} in captured["where"]["$and"]
