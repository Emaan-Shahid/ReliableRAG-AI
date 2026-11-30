from rag.retrieval.version_aware_retriever import VersionAwareRetriever
from rag.retrieval.conflict_detector import ConflictDetector

retriever = VersionAwareRetriever()

detector = ConflictDetector()

results = retriever.search(
    "How does dependency injection work?"
)

report = detector.detect(results)

print(report)