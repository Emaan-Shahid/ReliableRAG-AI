from __future__ import annotations

import hashlib
from typing import Any, Dict

from agents.base_agent import BaseAgent
from agents.citation_generator import CitationGenerator
from agents.state import AgentState

HEDGE_INSTRUCTION = (
    "Confidence in the retrieved documentation is LOW. Answer only what the "
    "documents directly support, clearly state what is uncertain or missing, "
    "and recommend the user verify against the official docs."
)

REFUSAL_TEXT = (
    "I couldn't find reliable documentation to answer this question, so I'd "
    "rather not guess. Try rephrasing, or name the technology and version."
)


class ResponseAgent(BaseAgent):
    name = "ResponseAgent"

    # Shared for the life of the process: repeated questions skip Gemini.
    _cache: Dict[str, str] = {}

    def __init__(self, generator: Any, citations: CitationGenerator | None = None) -> None:
        self.generator = generator            # your AnswerGenerator instance
        self.citations = citations or CitationGenerator()

    def run(self, state: AgentState) -> AgentState:
        state.citations = self.citations.build(state.documents)

        if state.mode == "refuse":
            state.answer = REFUSAL_TEXT
            state.log(self.name, "refused", "reliability too low, Gemini not called")
            return state

        warning = state.verification.get("version_warning") or ""
        if state.mode == "hedge":
            warning = f"{warning} {HEDGE_INSTRUCTION}".strip()

        context = self.citations.build_context(state.documents)
        context += "\n\nCite sources inline using their [n] labels."

        key = hashlib.md5(
            (state.query + context + warning).encode("utf-8")
        ).hexdigest()

        if key in ResponseAgent._cache:
            state.answer = ResponseAgent._cache[key]
            state.log(self.name, "cache_hit", "answer reused, no Gemini call")
            return state

        try:
            state.answer = self.generator.generate(
                state.query, context, warning=warning or None
            )
        except Exception as exc:  # noqa: BLE001 - keep the demo alive on API errors
            quota = "429" in str(exc) or "quota" in str(exc).lower()
            reason = "Gemini quota exceeded" if quota else "Gemini call failed"
            state.answer = (
                f"**The language model is unavailable ({reason}).** "
                "The retrieval and verification steps above still ran: "
                "see the sources, version warnings and reliability score. "
                "Please try again later."
            )
            state.log(self.name, "llm_unavailable", f"{reason}: {str(exc)[:120]}")
            return state

        ResponseAgent._cache[key] = state.answer
        state.log(self.name, "generated", f"mode={state.mode}")
        return state