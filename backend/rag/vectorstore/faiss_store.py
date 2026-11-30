import faiss
import pickle
from pathlib import Path



class FAISSStore:


    def __init__(self):

        self.index = None

        self.metadata = []



    def build(
        self,
        embeddings,
        chunks
    ):


        dimension = embeddings.shape[1]


        self.index = faiss.IndexFlatIP(
            dimension
        )


        self.index.add(
            embeddings
        )


        self.metadata = chunks



    def save(
        self,
        path="vector_db"
    ):

        path = Path(path)

        path.mkdir(
            exist_ok=True
        )


        faiss.write_index(
            self.index,
            str(path / "index.faiss")
        )


        with open(
            path / "metadata.pkl",
            "wb"
        ) as file:

            pickle.dump(
                self.metadata,
                file
            )



    def load(
        self,
        path="vector_db"
    ):

        path = Path(path)


        self.index = faiss.read_index(
            str(path / "index.faiss")
        )


        with open(
            path / "metadata.pkl",
            "rb"
        ) as file:

            self.metadata = pickle.load(
                file
            )