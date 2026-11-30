import faiss
import pickle

from rag.vectorstore.embeddings import EmbeddingModel


class VersionAwareRetriever:

    def __init__(self, vector_path="vector_db"):

        print("Loading FAISS database...")

        self.index = faiss.read_index(
            f"{vector_path}/index.faiss"
        )

        with open(
            f"{vector_path}/metadata.pkl",
            "rb"
        ) as f:
            self.metadata = pickle.load(f)


        self.embedding_model = EmbeddingModel()


        print("Retriever ready!")


    def retrieve(
        self,
        query,
        top_k=5,
        technology=None,
        version=None
    ):

        query_vector = self.embedding_model.encode_query(
            query
        )


        query_vector = query_vector.reshape(
            1,
            -1
        )


        # Search more because filtering removes results

        distances, ids = self.index.search(
            query_vector,
            100
        )


        results = []


        for idx in ids[0]:

            item = self.metadata[idx]

            meta = item["metadata"]


            # Case-insensitive matching

            if technology:

                if meta["technology"].lower() != technology.lower():
                    continue


            if version:

                if meta["version"] != version:
                    continue


            results.append(item)


            if len(results) >= top_k:
                break


        return results