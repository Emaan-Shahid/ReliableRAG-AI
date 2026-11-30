from rag.retrieval.version_aware_retriever import VersionAwareRetriever
from rag.generation.context_builder import ContextBuilder


retriever = VersionAwareRetriever()


docs = retriever.search(
    "How does FastAPI dependency injection work?"
)


builder = ContextBuilder()


context = builder.build_context(
    docs
)


print(context[:2000])