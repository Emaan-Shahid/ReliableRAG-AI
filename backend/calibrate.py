from rag.retrieval.version_aware_retriever import VersionAwareRetriever

QUERIES = [
    # in-scope
    "How do I define a path operation in FastAPI?",
    "How do I configure dependency injection?",
    "How do I validate request body with Pydantic?",
    "How do I add CORS middleware?",
    # out-of-scope
    "What is the best pizza recipe?",
    "Who won the football world cup?",
    "How do I train a neural network in PyTorch?",
]

r = VersionAwareRetriever()
for q in QUERIES:
    docs = r.retrieve(q, top_k=5).documents
    sims = [d["similarity"] for d in docs]
    print(f"max={max(sims):.3f}  mean={sum(sims)/len(sims):.3f}  {q}")