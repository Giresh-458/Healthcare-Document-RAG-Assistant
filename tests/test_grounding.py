from app.grounding import ungrounded_numbers, warning_for

EVIDENCE = (
    "Source: report.pdf (Document ID: 9f3a2c71; Page 1)\n"
    "HEMOGLOBIN\n14\ng/dl\n13 - 17\nReported on: 28/10/2024 06:04 PM\n"
    "Macrocytic anemia (vitamin B 12 deficiency)\nPlatelets 1,50,000 /cumm"
)


def test_numbers_from_the_evidence_pass():
    answer = "Hemoglobin is 14.0 g/dl (reference 13 - 17), reported 28/10/2024 (Page 1)."
    assert ungrounded_numbers(answer, EVIDENCE) == []


def test_invented_or_converted_values_are_flagged():
    answer = "Hemoglobin is 140 g/L, slightly above 12.5."
    assert ungrounded_numbers(answer, EVIDENCE) == ["140", "12.5"]


def test_numbers_from_the_question_are_allowed():
    assert ungrounded_numbers("Values above 15 g/dl are high; this one is 14.", EVIDENCE, "Is it above 15?") == []


def test_list_markers_and_numbers_inside_words_are_ignored():
    answer = "1. Vitamin B12 deficiency\n2) Hemoglobin 14 g/dl\nDocument 9f3a2c71"
    assert ungrounded_numbers(answer, EVIDENCE) == []


def test_an_inline_number_that_is_not_a_list_marker_is_still_checked():
    assert ungrounded_numbers("Repeat the test in 3 months.", EVIDENCE) == ["3"]


def test_each_missing_number_is_reported_once():
    assert ungrounded_numbers("Value 99, again 99.0", EVIDENCE) == ["99"]


def test_warning_names_the_numbers():
    text = warning_for(["140", "12.5"])
    assert "140, 12.5" in text and "do not appear in the cited documents" in text


# ── wired into answer generation ────────────────────────────────────────────

from unittest.mock import MagicMock

import pytest

from app.rag import answer_question
from app.schemas import MedicalAnswer


def _chunk(text):
    return {
        "id": "c1",
        "text": text,
        "metadata": {"document_id": "doc-1", "document_name": "lab.pdf", "page": 1, "patient_label": "unspecified"},
    }


def _run(monkeypatch, model_answer, history=None):
    seen = {}
    chat = MagicMock()

    def invoke(messages):
        seen["messages"] = messages
        return MedicalAnswer(answer=model_answer, confidence="high", medical_entities=[], requires_doctor_review=False)

    chat.with_structured_output.return_value.invoke = invoke
    monkeypatch.setattr("app.rag.get_llm", lambda p, k: chat)
    monkeypatch.setattr("app.rag.QueryRouter.classify", lambda q, m: "FACTOID")
    monkeypatch.setattr("app.rag.HybridRetriever.search", lambda *a, **k: [_chunk("Hemoglobin 14 g/dl (13 - 17)")])
    logged = {}
    monkeypatch.setattr("app.rag.RagMetrics.log_metrics", lambda q, a, c, l: logged.setdefault("answer", a) and {} or {})
    result = answer_question(
        question="What is the hemoglobin?", provider="groq", api_key="k",
        document_ids=["doc-1"], conversation_history=history,
    )
    return result, seen, logged


def test_grounded_answer_is_returned_unchanged(monkeypatch):
    result, _, _ = _run(monkeypatch, "Hemoglobin is 14 g/dl, within 13 - 17 (Page 1).")
    assert result["answer"] == "Hemoglobin is 14 g/dl, within 13 - 17 (Page 1)."
    assert "ungrounded_numbers" not in result["structured_data"]
    assert result["structured_data"]["confidence"] == "high"


def test_invented_number_is_flagged_and_downgraded(monkeypatch):
    result, _, logged = _run(monkeypatch, "Hemoglobin is 140 g/L (Page 1).")
    assert result["structured_data"]["ungrounded_numbers"] == ["140"]
    assert result["structured_data"]["confidence"] == "low"
    assert result["structured_data"]["requires_doctor_review"] is True
    assert "do not appear in the cited documents: 140" in result["answer"]
    # Metrics score the model's own text, not the appended warning.
    assert logged["answer"] == "Hemoglobin is 140 g/L (Page 1)."


def test_model_sees_three_previous_exchanges(monkeypatch):
    history = []
    for i in range(1, 5):
        history += [{"role": "user", "content": f"question {i}"}, {"role": "assistant", "content": f"answer {i}"}]
    _, seen, _ = _run(monkeypatch, "Hemoglobin is 14 g/dl.", history=history)
    contents = [m.content for m in seen["messages"][1:-1]]
    assert contents == ["question 2", "answer 2", "question 3", "answer 3", "question 4", "answer 4"]
