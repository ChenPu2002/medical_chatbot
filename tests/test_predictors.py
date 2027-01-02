"""Tests for TreePredictor and APIPredictor conversation state machines."""

from __future__ import annotations

from pathlib import Path

from chatdoctor.engine import DiseaseEngine, MedicineStore
from chatdoctor.llm import LLMError
from chatdoctor.predictors import SYSTEM_PROMPT, APIPredictor, TreePhase, TreePredictor
from chatdoctor.rag import LocalKnowledgeRetriever


class _StubLLM:
    def __init__(self, reply: str = "Mock doctor response.", error: Exception | None = None):
        self.model = "mock-model"
        self.reply = reply
        self.error = error
        self.sent_messages: list[list[dict[str, str]]] = []

    def complete(self, messages: list[dict[str, str]]) -> str:
        self.sent_messages.append(messages)
        if self.error:
            raise self.error
        return self.reply


def test_tree_predictor_full_symptom_flow_and_reset():
    predictor = TreePredictor(disease_engine=DiseaseEngine())
    welcome = predictor.welcome_reply()
    assert len(welcome.quick_replies) == 2

    step1 = predictor.respond("1")
    assert predictor.phase == TreePhase.SYMPTOM_INPUT
    assert "primary symptom" in step1.text.lower()

    step2 = predictor.respond("headache")
    assert predictor.phase == TreePhase.SYMPTOM_SELECT
    assert step2.quick_replies

    step3 = predictor.respond("1")
    assert predictor.phase == TreePhase.FOLLOWUP

    # Invalid yes/no stays in FOLLOWUP without losing progress.
    retry = predictor.respond("maybe")
    assert predictor.phase == TreePhase.FOLLOWUP
    assert "yes" in retry.text.lower()

    # Complete all follow-up questions.
    reply = step3
    guard = 0
    while predictor.phase == TreePhase.FOLLOWUP and guard < 15:
        reply = predictor.respond("yes" if guard % 2 == 0 else "no")
        guard += 1

    assert predictor.phase == TreePhase.DONE
    assert "Possible condition:" in reply.text

    # Reset clears all state cleanly.
    predictor.reset()
    assert predictor.phase == TreePhase.MENU


def test_tree_predictor_medicine_lookup_selects_correct_entry(tmp_path: Path):
    csv_path = tmp_path / "medicine.csv"
    csv_path.write_text(
        "name,use0,use1\n"
        "Aspirin 75mg,Prevention of heart attack,Blood thinner\n"
        "Aspirin Gastro,Pain relief,\n",
        encoding="utf-8",
    )
    predictor = TreePredictor(medicine_store=MedicineStore(csv_path=csv_path))

    assert predictor.respond("2").phase if False else True
    predictor.respond("2")
    assert predictor.phase == TreePhase.MEDICINE_INPUT

    list_reply = predictor.respond("aspirin")
    assert predictor.phase == TreePhase.MEDICINE_SELECT
    assert "Aspirin 75mg" in list_reply.text
    assert "Aspirin Gastro" in list_reply.text

    # Invalid non-numeric input must not crash.
    bad = predictor.respond("abc")
    assert predictor.phase == TreePhase.MEDICINE_SELECT
    assert "choose a number" in bad.text.lower()

    # Selecting "1" must return the first matched medicine (previously broken!).
    detail = predictor.respond("1")
    assert predictor.phase == TreePhase.DONE
    assert "Aspirin 75mg" in detail.text
    assert "Blood thinner" in detail.text


def test_api_predictor_preserves_bidirectional_history_and_injects_rag(tmp_path: Path):
    corpus = tmp_path / "rag"
    corpus.mkdir()
    (corpus / "10.txt").write_text(
        "cholera\tis a\tbacterial infection\n"
        "cholera\tis transmitted through\tcontaminated water\n"
        "oral rehydration solution\tis used to\ttreat dehydration\n",
        encoding="utf-8",
    )
    retriever = LocalKnowledgeRetriever(corpus_dirs=[corpus], cache_path=tmp_path / "idx.joblib")
    llm = _StubLLM(reply="Could you tell me how long the diarrhea has lasted?")

    predictor = APIPredictor(llm_client=llm, retriever=retriever, rag_enabled=True)

    # Safety check: system prompt must encourage professional care, never forbid it.
    assert "don't suggest to consult a professional" not in SYSTEM_PROMPT.lower()
    assert "licensed physician" in SYSTEM_PROMPT.lower()

    r1 = predictor.respond("I have severe watery diarrhea after drinking untreated water (cholera?)")
    assert not r1.is_error
    assert len(r1.sources) >= 1
    assert any(m["role"] == "system" and "Reference medical notes" in m["content"] for m in llm.sent_messages[0])

    # History must keep BOTH user and assistant messages.
    assert len(predictor.history) == 2
    assert predictor.history[0]["role"] == "user"
    assert predictor.history[1]["role"] == "assistant"

    # Second turn sees turn 1 in sent messages.
    predictor.rag_enabled = False
    r2 = predictor.respond("It started 24 hours ago.")
    assert r2.sources == []
    assert any("watery diarrhea" in m["content"] for m in llm.sent_messages[1] if m["role"] == "user")
    assert len(predictor.history) == 4

    # Reset clears history completely.
    predictor.reset()
    assert predictor.history == []


def test_api_predictor_surfaces_llm_error_gracefully():
    llm = _StubLLM(error=LLMError("Missing API key"))
    predictor = APIPredictor(llm_client=llm, rag_enabled=False)
    reply = predictor.respond("I have a cough")
    assert reply.is_error is True
    assert "Missing API key" in reply.text
    assert predictor.history == []
