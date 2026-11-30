from rag.retrieval.version_aware_retriever import VersionAwareRetriever
from rag.retrieval.version_filter import VersionFilter

retriever = VersionAwareRetriever()

results = retriever.search(
    "FastAPI dependency injection"
)

vf = VersionFilter()

latest = vf.filter_latest(results)

warnings = vf.detect_outdated(results)

print("\nLATEST DOCUMENT\n")

for doc in latest:
    print(doc["metadata"])

print("\nWARNINGS\n")

for w in warnings:
    print(w)