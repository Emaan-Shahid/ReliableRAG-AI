import sys

from agents import build_supervisor
from agents.citation_generator import CitationGenerator
from rag.generation.answer_generator import AnswerGenerator
from rag.retrieval.version_aware_retriever import VersionAwareRetriever


def main(query: str) -> None:
    supervisor = build_supervisor(VersionAwareRetriever(), AnswerGenerator())
    state = supervisor.run(query)

    print("\n=== AGENT TRACE ===")
    for t in state.trace:
        print(f"[{t.agent:<16}] {t.action:<14} {t.detail}  ({t.duration_ms} ms)")

    print("\n=== ANSWER ===")
    print(state.answer or f"FAILED: {state.error}")

    print("\n" + CitationGenerator.report(state))


if __name__ == "__main__":
    main(" ".join(sys.argv[1:]) or "How do I define a path operation in FastAPI?")