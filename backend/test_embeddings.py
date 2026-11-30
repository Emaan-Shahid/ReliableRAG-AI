from rag.loaders.document_loader import DocumentLoader
from rag.processing.chunker import DocumentChunker
from rag.vectorstore.embeddings import EmbeddingModel
from rag.vectorstore.faiss_store import FAISSStore


print("=" * 60)
print("ReliableRAG Quick Embedding Pipeline")
print("=" * 60)


# ----------------------------
# Load documents
# ----------------------------

loader = DocumentLoader(
    "../datasets/software_docs"
)

documents = loader.load_documents()

print(
    "Loaded documents:",
    len(documents)
)


# ----------------------------
# Create chunks
# ----------------------------

chunker = DocumentChunker()

chunks = chunker.chunk_documents(
    documents
)

print(
    "Total chunks:",
    len(chunks)
)


# ----------------------------
# QUICK TRAINING MODE
# ----------------------------

chunks = chunks[:5000]

print(
    "Training chunks used:",
    len(chunks)
)


texts = [
    chunk["text"]
    for chunk in chunks
]


# ----------------------------
# Create embeddings
# ----------------------------

embedding_model = EmbeddingModel()

vectors = embedding_model.encode(
    texts
)


print(
    "Embedding shape:",
    vectors.shape
)


# ----------------------------
# Create FAISS database
# ----------------------------

store = FAISSStore()

store.build(
    vectors,
    chunks
)


store.save(
    "vector_db"
)


print("\nFAISS database created successfully!")