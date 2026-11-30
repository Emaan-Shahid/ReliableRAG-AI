from rag.retrieval.version_aware_retriever import VersionAwareRetriever
from rag.retrieval.version_filter import VersionFilter
from rag.generation.context_builder import ContextBuilder



query = "How does FastAPI dependency injection work?"


# 1. Retrieve

retriever = VersionAwareRetriever()

documents = retriever.search(
    query,
    k=5
)



# 2. Version analysis

version_filter = VersionFilter()


warnings = version_filter.detect_outdated(
    documents
)


latest_documents = version_filter.filter_latest(
    documents
)



# 3. Build context

builder = ContextBuilder()


context = builder.build_context(
    latest_documents
)



print("\n====================")
print("CONTEXT")
print("====================")

print(context[:3000])


print("\n====================")
print("VERSION WARNINGS")
print("====================")


for warning in warnings:
    print(warning)