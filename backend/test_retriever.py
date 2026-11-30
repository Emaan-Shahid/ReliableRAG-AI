from rag.retrieval.version_retriever import VersionAwareRetriever


retriever = VersionAwareRetriever()


results = retriever.retrieve(
    query="How does FastAPI dependency injection work?",
    top_k=3,
    technology="Fastapi",
    version="0.100.0"
)


print("\nResults:\n")


for r in results:

    print("--------------------------------")
    
    print(r["metadata"])

    print("\nText:")
    print(
        r["text"][:300]
    )