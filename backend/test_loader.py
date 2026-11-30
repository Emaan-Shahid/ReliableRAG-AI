from rag.document_loader import DocumentLoader


loader = DocumentLoader(
    "../datasets/software_docs"
)


documents = loader.load_documents()


print("Documents loaded:", len(documents))


for doc in documents[:3]:
    print("\n---")
    print(doc["metadata"])
    print(doc["text"][:200])