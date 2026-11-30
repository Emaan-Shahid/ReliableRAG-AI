from rag.metadata import DocumentMetadata


metadata = DocumentMetadata(
    technology="Python",
    version="3.10",
    source="tutorial/venv.html"
)


print(metadata)