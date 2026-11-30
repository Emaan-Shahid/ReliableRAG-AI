import faiss
import pickle


VECTOR_PATH = "vector_db"


index = faiss.read_index(
    f"{VECTOR_PATH}/index.faiss"
)


print(
    "Total vectors:",
    index.ntotal
)


with open(
    f"{VECTOR_PATH}/metadata.pkl",
    "rb"
) as f:

    metadata = pickle.load(f)


print(
    "Metadata entries:",
    len(metadata)
)