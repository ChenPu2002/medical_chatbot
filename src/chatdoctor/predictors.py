"""Conversation state machines for Local ML (Tree) and LLM + RAG consultation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from chatdoctor.engine import DiseaseEngine, MedicineEntry, MedicineStore
from chatdoctor.llm import LLMClient, LLMError
from chatdoctor.rag import LocalKnowledgeRetriever, RetrievedChunk


@dataclass(frozen=True)
class QuickReply:
    """Interactive quick-action chip rendered below an assistant message."""

    label: str
    value: str
    variant: str = "default"  # "default" | "primary" | "subtle"


@dataclass(frozen=True)
class SourceCitation:
    """A RAG reference attached to an assistant response."""

    source: str
    title: str
    snippet: str
    score: float


@dataclass(frozen=True)
class PredictorReply:
    """Unified reply payload returned by both local and API predictors."""

    text: str
    quick_replies: list[QuickReply] = field(default_factory=list)
    sources: list[SourceCitation] = field(default_factory=list)
    should_reset: bool = False
    is_error: bool = False


class TreePhase(StrEnum):
    """Explicit state machine phases for the offline local assistant."""

    MENU = "menu"
    SYMPTOM_INPUT = "symptom_input"
    SYMPTOM_SELECT = "symptom_select"
    FOLLOWUP = "followup"
    MEDICINE_INPUT = "medicine_input"
    MEDICINE_SELECT = "medicine_select"
    DONE = "done"


class TreePredictor:
    """Offline symptom checker and medicine lookup state machine."""

    def __init__(
        self,
        disease_engine: DiseaseEngine | None = None,
        medicine_store: MedicineStore | None = None,
    ) -> None:
        self._engine = disease_engine or DiseaseEngine()
        self._medicines = medicine_store or MedicineStore()
        self.phase: TreePhase = TreePhase.MENU
        self._symptom_candidates: list[str] = []
        self._followup_queue: list[str] = []
        self._current_followup: str | None = None
        self._reported_symptoms: list[str] = []
        self._medicine_candidates: list[MedicineEntry] = []

    def reset(self) -> None:
        """Reset all conversational state for a fresh session."""
        self.phase = TreePhase.MENU
        self._symptom_candidates = []
        self._followup_queue = []
        self._current_followup = None
        self._reported_symptoms = []
        self._medicine_candidates = []

    def welcome_reply(self) -> PredictorReply:
        """Return the opening prompt for offline Local Check mode."""
        return PredictorReply(
            text=(
                "Welcome to **ChatDoctor** (Offline Local Check).\n\n"
                "Choose how you would like to start:\n"
                "1. **Symptom checker** — describe a symptom and answer a few follow-up questions\n"
                "2. **Medicine lookup** — search documented uses for a medication"
            ),
            quick_replies=[
                QuickReply(label="1. Symptom checker", value="1", variant="primary"),
                QuickReply(label="2. Medicine lookup", value="2", variant="default"),
            ],
        )

    def placeholder(self) -> str:
        """Return context-sensitive input placeholder text."""
        mapping = {
            TreePhase.MENU: "Choose 1 (Symptom checker) or 2 (Medicine lookup)…",
            TreePhase.SYMPTOM_INPUT: "Describe a main symptom (e.g. headache, skin rash, cough)…",
            TreePhase.SYMPTOM_SELECT: "Enter a number to confirm, or 0 to search again…",
            TreePhase.FOLLOWUP: "Type yes or no…",
            TreePhase.MEDICINE_INPUT: "Enter a medicine name (e.g. Augmentin, Aspirin)…",
            TreePhase.MEDICINE_SELECT: "Enter a medicine number, or 0 to search again…",
            TreePhase.DONE: "Type 1 for symptom check, 2 for medicine lookup, or 'exit'…",
        }
        return mapping[self.phase]

    def respond(self, user_input: str) -> PredictorReply:
        """Advance the state machine with ``user_input`` and return a reply."""
        text = user_input.strip()
        if not text:
            return PredictorReply(text="Please enter a message to continue.")

        if text.lower() == "exit":
            self.reset()
            return PredictorReply(
                text="Session cleared. Starting fresh.",
                should_reset=True,
            )

        handlers = {
            TreePhase.MENU: self._handle_menu,
            TreePhase.SYMPTOM_INPUT: self._handle_symptom_input,
            TreePhase.SYMPTOM_SELECT: self._handle_symptom_select,
            TreePhase.FOLLOWUP: self._handle_followup,
            TreePhase.MEDICINE_INPUT: self._handle_medicine_input,
            TreePhase.MEDICINE_SELECT: self._handle_medicine_select,
            TreePhase.DONE: self._handle_done,
        }
        return handlers[self.phase](text)

    def _handle_menu(self, text: str) -> PredictorReply:
        normalized = text.lower()
        if normalized in {"1", "symptom", "symptoms", "symptom checker", "illness"}:
            self.phase = TreePhase.SYMPTOM_INPUT
            self._reported_symptoms = []
            return PredictorReply(
                text="Please describe your primary symptom (for example: *headache*, *skin rash*, or *high fever*).",
                quick_replies=[
                    QuickReply("Headache", "headache", "subtle"),
                    QuickReply("High fever", "high fever", "subtle"),
                    QuickReply("Cough", "cough", "subtle"),
                    QuickReply("Skin rash", "skin rash", "subtle"),
                ],
            )
        if normalized in {"2", "medicine", "meds", "medicine lookup", "drug"}:
            self.phase = TreePhase.MEDICINE_INPUT
            self._medicine_candidates = []
            return PredictorReply(
                text="Enter the name (or partial name) of the medicine you want to look up.",
                quick_replies=[
                    QuickReply("Augmentin", "augmentin", "subtle"),
                    QuickReply("Paracetamol", "paracetamol", "subtle"),
                    QuickReply("Ibuprofen", "ibuprofen", "subtle"),
                ],
            )
        return PredictorReply(
            text="Please choose **1** for Symptom checker or **2** for Medicine lookup.",
            quick_replies=[
                QuickReply("1. Symptom checker", "1", "primary"),
                QuickReply("2. Medicine lookup", "2", "default"),
            ],
        )

    def _handle_symptom_input(self, text: str) -> PredictorReply:
        prompt_text, found, matches = self._engine.search_symptoms(text)
        if not found:
            return PredictorReply(
                text=(
                    f"No known symptom matched **{text}**. "
                    "Try a simpler term like *headache*, *itching*, *vomiting*, or *fatigue*."
                ),
                quick_replies=[
                    QuickReply("Headache", "headache", "subtle"),
                    QuickReply("Fatigue", "fatigue", "subtle"),
                    QuickReply("Back to menu", "exit", "subtle"),
                ],
            )

        self._symptom_candidates = matches
        self.phase = TreePhase.SYMPTOM_SELECT
        chips = [
            QuickReply(
                label=f"{idx}. {item.replace('_', ' ')}",
                value=str(idx),
                variant="primary" if idx == 1 else "default",
            )
            for idx, item in enumerate(matches[:8], start=1)
        ]
        chips.append(QuickReply(label="Search again", value="0", variant="subtle"))
        return PredictorReply(text=prompt_text, quick_replies=chips)

    def _handle_symptom_select(self, text: str) -> PredictorReply:
        if text == "0":
            self._symptom_candidates = []
            self.phase = TreePhase.SYMPTOM_INPUT
            return PredictorReply(text="Okay, please describe your symptom again.")

        if not text.isdigit():
            return PredictorReply(
                text=f"Please enter a number between **1** and **{len(self._symptom_candidates)}**, or **0** to search again."
            )

        idx = int(text) - 1
        if idx < 0 or idx >= len(self._symptom_candidates):
            return PredictorReply(
                text=f"Selection out of range. Choose **1–{len(self._symptom_candidates)}**, or **0** to search again."
            )

        chosen = self._symptom_candidates[idx]
        self._reported_symptoms = [chosen]
        followups = self._engine.select_followup_symptoms(chosen)

        if not followups:
            return self._finish_diagnosis()

        self._current_followup = followups[0]
        self._followup_queue = followups[1:]
        self.phase = TreePhase.FOLLOWUP
        return self._followup_prompt(self._current_followup, remaining=len(self._followup_queue) + 1)

    def _handle_followup(self, text: str) -> PredictorReply:
        normalized = text.lower()
        if normalized in {"y", "yes"}:
            if self._current_followup:
                self._reported_symptoms.append(self._current_followup)
        elif normalized in {"n", "no"}:
            pass
        else:
            return PredictorReply(
                text=f"Please answer **yes** or **no**: are you experiencing **{self._current_followup}**?",
                quick_replies=[
                    QuickReply("Yes", "yes", "primary"),
                    QuickReply("No", "no", "default"),
                ],
            )

        if not self._followup_queue:
            return self._finish_diagnosis()

        self._current_followup = self._followup_queue.pop(0)
        return self._followup_prompt(self._current_followup, remaining=len(self._followup_queue) + 1)

    def _followup_prompt(self, symptom: str, remaining: int) -> PredictorReply:
        return PredictorReply(
            text=f"Are you also experiencing **{symptom}**? *(questions remaining: {remaining})*",
            quick_replies=[
                QuickReply("Yes", "yes", "primary"),
                QuickReply("No", "no", "default"),
            ],
        )

    def _finish_diagnosis(self) -> PredictorReply:
        diagnosis = self._engine.diagnose(self._reported_symptoms)
        self.phase = TreePhase.DONE
        return PredictorReply(
            text=diagnosis.format_markdown(),
            quick_replies=[
                QuickReply("Check another symptom", "1", "primary"),
                QuickReply("Look up medicine", "2", "default"),
                QuickReply("Reset session", "exit", "subtle"),
            ],
        )

    def _handle_medicine_input(self, text: str) -> PredictorReply:
        matches = self._medicines.search(text, limit=15)
        if not matches:
            return PredictorReply(
                text=f"No medicine found matching **{text}**. Try a shorter or generic name.",
                quick_replies=[QuickReply("Back to menu", "exit", "subtle")],
            )

        self._medicine_candidates = matches
        if len(matches) == 1:
            return self._format_medicine_detail(matches[0])

        self.phase = TreePhase.MEDICINE_SELECT
        lines = [f"Found **{len(matches)}** matching medicines (showing top results):"]
        for idx, entry in enumerate(matches, start=1):
            lines.append(f"{idx}. {entry.name}")
        lines.append("\nSelect a number to view documented uses, or type **0** to search again.")

        chips = [
            QuickReply(label=f"{idx}. {entry.name}", value=str(idx), variant="default")
            for idx, entry in enumerate(matches[:6], start=1)
        ]
        chips.append(QuickReply(label="Search again", value="0", variant="subtle"))
        return PredictorReply(text="\n".join(lines), quick_replies=chips)

    def _handle_medicine_select(self, text: str) -> PredictorReply:
        if text == "0":
            self._medicine_candidates = []
            self.phase = TreePhase.MEDICINE_INPUT
            return PredictorReply(text="Enter another medicine name to search.")

        if not text.isdigit():
            return PredictorReply(
                text=f"Please choose a number between **1** and **{len(self._medicine_candidates)}**, or **0** to search again."
            )

        idx = int(text) - 1
        if idx < 0 or idx >= len(self._medicine_candidates):
            return PredictorReply(
                text=f"Invalid number. Please pick **1–{len(self._medicine_candidates)}**, or **0** to search again."
            )

        return self._format_medicine_detail(self._medicine_candidates[idx])

    def _format_medicine_detail(self, entry: MedicineEntry) -> PredictorReply:
        lines = [f"### {entry.name}", ""]
        if entry.uses:
            lines.append("**Documented uses:**")
            for idx, use in enumerate(entry.uses, start=1):
                lines.append(f"{idx}. {use}")
        else:
            lines.append("No usage notes were recorded for this entry.")

        lines.extend(
            [
                "",
                "---",
                "*Always follow your prescribing doctor or pharmacist's dosage instructions.*",
            ]
        )
        self.phase = TreePhase.DONE
        return PredictorReply(
            text="\n".join(lines),
            quick_replies=[
                QuickReply("Search another medicine", "2", "primary"),
                QuickReply("Symptom checker", "1", "default"),
                QuickReply("Reset session", "exit", "subtle"),
            ],
        )

    def _handle_done(self, text: str) -> PredictorReply:
        if text in {"1", "2"}:
            self.phase = TreePhase.MENU
            return self._handle_menu(text)
        # Treat any free-text input after completion as a fresh symptom query.
        self.phase = TreePhase.SYMPTOM_INPUT
        self._reported_symptoms = []
        return self._handle_symptom_input(text)


SYSTEM_PROMPT = (
    "You are ChatDoctor, a calm, clear, evidence-informed health information assistant. "
    "Help users organize their symptoms, ask clarifying questions (onset, duration, severity, "
    "associated symptoms, relevant history), and explain possible considerations and general "
    "self-care in plain, structured Markdown. "
    "Important safety rules: "
    "(1) Never present yourself as a substitute for a licensed physician or issue a definitive "
    "clinical diagnosis or prescription. "
    "(2) Highlight red-flag symptoms (such as chest pain, difficulty breathing, sudden weakness, "
    "severe allergic reaction, or persistent high fever) and advise seeking prompt professional "
    "medical care whenever appropriate. "
    "(3) If retrieved reference notes are supplied, ground factual claims in them when relevant."
)


class APIPredictor:
    """Multi-turn LLM consultation assistant with optional integrated local RAG."""

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        retriever: LocalKnowledgeRetriever | None = None,
        rag_enabled: bool = True,
        max_history_turns: int = 10,
        min_turns_before_summary: int = 2,
    ) -> None:
        self._llm = llm_client or LLMClient()
        self._retriever = retriever
        self.rag_enabled = rag_enabled
        self.max_history_turns = max_history_turns
        self.min_turns_before_summary = min_turns_before_summary
        self.history: list[dict[str, str]] = []

    @property
    def llm_client(self) -> LLMClient:
        """Expose the underlying LLMClient for runtime provider configuration."""
        return self._llm

    def reset(self) -> None:
        """Clear conversation history."""
        self.history = []

    def welcome_reply(self) -> PredictorReply:
        """Return opening greeting for AI Consult mode."""
        rag_note = (
            " Local medical knowledge retrieval (**RAG**) is enabled."
            if self.rag_enabled and self._retriever and self._retriever.has_corpus()
            else ""
        )
        provider_label = getattr(self._llm, "provider_label", "LLM")
        return PredictorReply(
            text=(
                f"Welcome to **AI Consult** ({provider_label} · `{self._llm.model}`).{rag_note}\n\n"
                "Describe your symptoms, how long they have lasted, or ask a general health question."
            ),
            quick_replies=[
                QuickReply("I've had a headache for 2 days", "I have had a headache and mild nausea for 2 days.", "subtle"),
                QuickReply("Explain cholera prevention", "How is cholera transmitted and prevented?", "subtle"),
            ],
        )

    def placeholder(self) -> str:
        """Return input placeholder text for AI Consult mode."""
        if self.rag_enabled and self._retriever and self._retriever.has_corpus():
            return "Ask about symptoms, conditions, or treatments (RAG enabled)…"
        return "Ask about symptoms, conditions, or treatments…"

    def _build_stage_instruction(self) -> str:
        completed_turns = len(self.history) // 2
        if completed_turns < self.min_turns_before_summary:
            return (
                "Focus on gathering key clinical context first (onset, duration, severity, "
                "triggers, and accompanying symptoms) while offering concise initial orientation."
            )
        return (
            "You now have multi-turn context. Summarize the most likely possibilities to discuss "
            "with a clinician, practical safe self-care steps, and clear warning signs that warrant "
            "prompt medical evaluation."
        )

    def _retrieve(self, user_input: str) -> list[RetrievedChunk]:
        if not self.rag_enabled or self._retriever is None:
            return []
        recent_user_msgs = [
            m["content"] for m in self.history[-4:] if m.get("role") == "user"
        ]
        query = " ".join(recent_user_msgs + [user_input])
        return self._retriever.search(query, top_k=4)

    def respond(self, user_input: str) -> PredictorReply:
        """Send ``user_input`` to the LLM (with optional RAG) and update history."""
        text = user_input.strip()
        if not text:
            return PredictorReply(text="Please enter a question to continue.")

        if text.lower() == "exit":
            self.reset()
            return PredictorReply(text="Conversation reset.", should_reset=True)

        chunks = self._retrieve(text)
        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.append({"role": "system", "content": self._build_stage_instruction()})
        if chunks and self._retriever is not None:
            rag_context = self._retriever.format_context(chunks)
            if rag_context:
                messages.append({"role": "system", "content": rag_context})

        messages.extend(self.history)
        messages.append({"role": "user", "content": text})

        try:
            answer = self._llm.complete(messages)
        except LLMError as exc:
            return PredictorReply(
                text=f"**Unable to complete API request**\n\n{exc}",
                is_error=True,
            )

        # Persist BOTH user and assistant turns and trim symmetrically.
        self.history.append({"role": "user", "content": text})
        self.history.append({"role": "assistant", "content": answer})
        max_messages = self.max_history_turns * 2
        if len(self.history) > max_messages:
            self.history = self.history[-max_messages:]

        citations = [
            SourceCitation(
                source=chunk.source,
                title=chunk.title,
                snippet=chunk.text[:240].strip(),
                score=chunk.score,
            )
            for chunk in chunks
        ]
        return PredictorReply(text=answer, sources=citations)
