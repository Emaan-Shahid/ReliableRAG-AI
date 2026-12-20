from agents.retrieval_agent import RetrievalAgent
from agents.state import AgentState
from rag.retrieval.version_aware_retriever import VersionAwareRetriever

QUERIES = [
    "How do I add example data to a Pydantic model schema?",
    "How do I declare schema extra examples in FastAPI?",
    "How do dependencies with yield work?",
    "How do I use yield in a dependency for cleanup?",
    "How do I use Jinja2 templates in FastAPI?",
    "How do I define a path operation in FastAPI?",
]

agent = RetrievalAgent(VersionAwareRetriever())
for q in QUERIES:
    s = agent(AgentState(query=q))
    sim = max((d.similarity for d in s.documents), default=0)
    print(f"\nsim={sim:.2f}  pages_changed={len(s.changes)}  {q}")
    for c in s.changes:
        print(
            f"    CHANGED {c['source'][-55:]}  "
            f"{c['compared_with']} -> {c['latest']}  unchanged={c['unchanged_pct']}%"
        )