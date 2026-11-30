from rag.loaders.document_loader import DocumentLoader
from rag.processing.chunker import DocumentChunker


loader = DocumentLoader(
    "../datasets/software_docs"
)


documents = loader.load_documents()


chunker = DocumentChunker()


chunks = chunker.chunk_documents(
    documents
)


print("Documents:", len(documents))

print("Chunks:", len(chunks))


print("\nExample chunk:")
print(chunks[0]["text"][:300])


print("\nMetadata:")
print(chunks[0]["metadata"])