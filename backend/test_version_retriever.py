from rag.retrieval.version_aware_retriever import VersionAwareRetriever



retriever = VersionAwareRetriever()


results = retriever.search(
    "How does FastAPI dependency injection work?"
)



for r in results:

    print("\n----------------")
    print(r["metadata"])
    print()
    print(
        r["text"][:300]
    )