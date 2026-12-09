"""Patient scope with real report layouts, answers to "Which patient?", duplicate uploads."""
import uuid
from unittest.mock import MagicMock

import chromadb
import pytest
from fastapi.testclient import TestClient

import app.hybrid_retriever as hybrid_retriever
import app.main as main_module
import app.vector_store as vector_store
from app.hybrid_retriever import filter_patient_chunks, patient_mentions
from app.rag import _resolve_contextual_followup, answer_question
from app.schemas import MedicalAnswer

client = TestClient(main_module.app)


def _report(patient, report_id, hemoglobin):
    # Same layout as the synthetic test PDFs: a "Patient label:" form field
    # followed by the label itself.
    return (
        "SYNTHETIC TEST DATA - NOT A REAL PATIENT RECORD\nPage 1\n"
        f"Synthetic Laboratory Report - Patient {patient}\n"
        f"Patient label: Patient {patient} Report ID: {report_id}\n"
        f"Laboratory Results\nHemoglobin\n{hemoglobin}\ng/dL\n12.0-16.0\n"
        f"Test questions\nWhat is Patient {patient}'s hemoglobin?"
    )


# ── reading patient names from text ─────────────────────────────────────────

def test_form_field_words_are_not_patients():
    assert patient_mentions("Patient label: Patient A Report ID: SYN-A-001") == ["Patient A"]
    assert patient_mentions("Patient name: Patient 12. Patient ID 55. The patient was admitted.") == ["Patient 12"]
    assert patient_mentions("NOT A REAL PATIENT RECORD") == []


def test_patient_filter_keeps_a_page_with_a_patient_label_field():
    chunk = {"id": "c1", "text": _report("A", "SYN-A-001", "13.4"),
             "metadata": {"document_id": "d1", "document_name": "01_patient_a_routine_labs.pdf", "patient_label": "Patient A"}}
    assert filter_patient_chunks([chunk], "patient a") == [chunk]
    assert filter_patient_chunks([chunk], "Patient B") == []


def test_a_page_naming_two_patients_is_still_excluded():
    chunk = {"id": "c1", "text": "Patient A hemoglobin 13.4; Patient B hemoglobin 9.1",
             "metadata": {"document_id": "d1", "document_name": "mixed.pdf"}}
    assert filter_patient_chunks([chunk], "Patient A") == []


# ── answering "Which patient's or report's ... ?" ───────────────────────────

ASKED = [
    {"role": "user", "content": "what is the hemoglobin level"},
    {"role": "assistant", "content": "Which patient's or report's hemoglobin level would you like to know?"},
]


@pytest.mark.parametrize("reply, expected", [
    ("patient a", "what is the hemoglobin level for patient a"),
    ("Patient B.", "what is the hemoglobin level for Patient B"),
    ("report SYN-B-002", "what is the hemoglobin level for report SYN-B-002"),
])
def test_a_reply_naming_a_patient_or_report_completes_the_question(reply, expected):
    assert _resolve_contextual_followup(reply, ASKED) == expected


@pytest.mark.parametrize("reply", [
    "thanks",                               # names no patient or report
    "what is patient a's platelet count",   # a new question of its own
])
def test_other_replies_are_left_alone(reply):
    assert _resolve_contextual_followup(reply, ASKED) == reply


def test_only_a_reply_to_the_scope_question_is_joined():
    answered = ASKED[:1] + [{"role": "assistant", "content": "Hemoglobin is 13.4 g/dL."}]
    assert _resolve_contextual_followup("patient a", answered) == "patient a"


# ── end to end on a real Chroma collection ──────────────────────────────────

class _FakeEmbeddings:
    def embed_documents(self, texts):
        return [[float(len(t) % 7), 1.0, 0.5] for t in texts]

    def embed_query(self, text):
        return [1.0, 1.0, 0.5]


@pytest.fixture
def real_collection(monkeypatch):
    chroma = chromadb.EphemeralClient()
    collection = chroma.get_or_create_collection(name=f"test_{uuid.uuid4().hex}")
    monkeypatch.setattr(vector_store, "collection", collection)
    monkeypatch.setattr(hybrid_retriever, "collection", collection)
    monkeypatch.setattr(vector_store, "get_embeddings_model", lambda: _FakeEmbeddings())
    monkeypatch.setattr(hybrid_retriever, "get_embeddings_model", lambda: _FakeEmbeddings())
    hybrid_retriever.HybridRetriever.clear_cache()
    yield collection
    hybrid_retriever.HybridRetriever.clear_cache()
    chroma.delete_collection(collection.name)


@pytest.fixture
def three_patients(real_collection):
    session = uuid.uuid4().hex
    ids = []
    for name, patient, report_id, hb in [
        ("01_patient_a_routine_labs.pdf", "A", "SYN-A-001", "13.4"),
        ("02_patient_b_low_hemoglobin.pdf", "B", "SYN-B-002", "9.1"),
        ("03_patient_c_metabolic_panel.pdf", "C", "SYN-C-003", "14.2"),
    ]:
        doc_id = uuid.uuid4().hex
        chunks = [{"text": _report(patient, report_id, hb),
                   "metadata": {"document_name": name, "page": 1, "report_id": report_id}}]
        vector_store.add_documents(chunks, session, document_id=doc_id)
        ids.append(doc_id)
    return session, ids


def _stub_llm(monkeypatch):
    prompts = []
    chat = MagicMock()

    def invoke(messages):
        prompts.append("\n".join(str(getattr(m, "content", m)) for m in messages))
        return MedicalAnswer(answer="Hemoglobin is 13.4 g/dL.", confidence="high",
                             medical_entities=["hemoglobin"], requires_doctor_review=False)

    chat.with_structured_output.return_value.invoke = invoke
    monkeypatch.setattr("app.rag.get_llm", lambda provider, key: chat)
    monkeypatch.setattr("app.rag.QueryRouter.classify", lambda question, model: "FACTOID")
    return prompts


def _ask(question, session, ids, history=None, **scope):
    history = list(history or []) + [{"role": "user", "content": question}]
    result = answer_question(question, "groq", "key", session_id=session, document_ids=ids,
                             conversation_history=history, **scope)
    return result, history + [{"role": "assistant", "content": result["answer"]}]


def test_the_reported_conversation_answers_from_patient_a_only(three_patients, monkeypatch):
    session, ids = three_patients
    prompts = _stub_llm(monkeypatch)

    first, history = _ask("what is the hemoglobin level", session, ids)
    assert first["route"] == "CLARIFICATION"
    assert prompts == []  # nothing was sent to the model before the patient was known

    second, _ = _ask("patient a", session, ids, history)
    assert second["route"] == "FACTOID"
    assert [s["document"] for s in second["sources"]] == ["01_patient_a_routine_labs.pdf"]
    evidence = prompts[-1]
    assert "13.4" in evidence and "9.1" not in evidence and "14.2" not in evidence


@pytest.mark.parametrize("question, scope", [
    ("What is Patient A's hemoglobin?", {}),
    ("what is the hemoglobin level", {"patient_label": "Patient A"}),
])
def test_naming_the_patient_or_picking_it_in_the_sidebar_works(three_patients, monkeypatch, question, scope):
    session, ids = three_patients
    _stub_llm(monkeypatch)
    result, _ = _ask(question, session, ids, **scope)
    assert [s["document"] for s in result["sources"]] == ["01_patient_a_routine_labs.pdf"]


# ── duplicate uploads ───────────────────────────────────────────────────────

def test_the_same_file_twice_in_one_session_is_indexed_once(real_collection, tmp_path, monkeypatch):
    monkeypatch.setattr(main_module, "APP_API_TOKEN", "")
    monkeypatch.setattr(main_module, "UPLOAD_DIR", str(tmp_path))
    monkeypatch.setattr(main_module, "process_pdf", lambda path, filename, max_pages: [{"text": "Hemoglobin 13.4 g/dL", "page": 1, "document_name": filename}])
    monkeypatch.setattr(main_module, "chunk_text", lambda pages: [{"text": pages[0]["text"], "metadata": {"document_name": pages[0]["document_name"], "page": 1}}])
    owner, other = str(uuid.uuid4()), str(uuid.uuid4())

    def upload(session, name, body):
        return client.post("/upload", files={"file": (name, body, "application/pdf")},
                           data={"session_id": session}).json()

    first = upload(owner, "labs.pdf", b"%PDF-1.4 same bytes")
    again = upload(owner, "renamed.pdf", b"%PDF-1.4 same bytes")
    changed = upload(owner, "labs.pdf", b"%PDF-1.4 different bytes")
    elsewhere = upload(other, "labs.pdf", b"%PDF-1.4 same bytes")

    assert first["duplicate"] is False
    assert again["duplicate"] is True and again["document_id"] == first["document_id"]
    assert changed["duplicate"] is False
    # Another session's identical file is not reported or reused.
    assert elsewhere["duplicate"] is False and elsewhere["document_id"] != first["document_id"]
    assert len(vector_store.list_document_records(owner)) == 2
    assert len(list(tmp_path.iterdir())) == 3
