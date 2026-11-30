from rag.retrieval.version_aware_retriever import VersionAwareRetriever
from rag.retrieval.reliability_scorer import ReliabilityScorer

retriever = VersionAwareRetriever()

results = retriever.search(
    "How does dependency injection work?"
)

scorer = ReliabilityScorer()

results = scorer.score(results)

for doc in results:

    print("----------------------------")

    print(doc["metadata"]["version"])

    print(doc["reliability_score"])