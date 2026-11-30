from rag.retrieval.version_aware_retriever import VersionAwareRetriever
from rag.retrieval.version_filter import VersionFilter
from rag.generation.context_builder import ContextBuilder
from rag.generation.answer_generator import AnswerGenerator



query = "How does FastAPI dependency injection work?"



retriever = VersionAwareRetriever()


docs = retriever.search(
    query,
    k=5
)



filter = VersionFilter()


latest_docs = filter.filter_latest(
    docs
)


warnings = filter.detect_outdated(
    docs
)



builder = ContextBuilder()


context = builder.build_context(
    latest_docs
)



generator = AnswerGenerator()



answer = generator.generate(
    question=query,
    context=context,
    warning=str(warnings)
)



print("\n================")
print("FINAL ANSWER")
print("================")

print(answer)