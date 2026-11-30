from rag.retrieval.version_aware_retriever import VersionAwareRetriever
from rag.retrieval.version_filter import VersionFilter
from rag.generation.citation_formatter import CitationFormatter

query = "How does FastAPI dependency injection work?"

retriever = VersionAwareRetriever()
docs = retriever.search(query)

vf = VersionFilter()

latest_docs = vf.filter_latest(docs)
warnings = vf.detect_outdated(docs)

formatter = CitationFormatter()

print(formatter.format(latest_docs, warnings))