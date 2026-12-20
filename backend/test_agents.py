from agents import build_supervisor
from rag.generation.answer_generator import AnswerGenerator
from rag.retrieval.version_aware_retriever import VersionAwareRetriever

supervisor = build_supervisor(VersionAwareRetriever(), AnswerGenerator())

QUERIES = {
    "normal":        "How do I define a path operation in FastAPI?",
    "dependency":    "How do I configure dependency injection?",
    "file-upload":   "How do I handle file uploads?",
    "pydantic-v2":   "How do I use Pydantic v2 with FastAPI?",
    "out-of-scope":  "What is the best pizza recipe?",
    "near-domain":   "How do I train a neural network in PyTorch?",
}

REFUSE_EXPECTED = ("out-of-scope", "near-domain")

for label, q in QUERIES.items():
    s = supervisor.run(q)
    assert s.error is None, f"{label}: {s.error}"
    assert s.answer, f"{label}: empty answer"

    print(
        f"{label:<14} score={s.reliability_score} mode={s.mode} "
        f"retries={s.retries} conflict={s.conflict.get('conflict')} "
        f"relevance={s.verification.get('relevance')} "
        f"collapsed={s.duplicates_collapsed}"
    )

    if label in REFUSE_EXPECTED:
        assert s.mode in ("refuse", "hedge"), f"{label} must not get a confident answer"
    else:
        assert s.mode == "answer", f"{label} should be answerable, got {s.mode}"

print("All smoke tests passed")