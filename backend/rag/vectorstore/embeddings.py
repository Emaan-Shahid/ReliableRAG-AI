from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    """
    Embedding model for ReliableRAG
    """

    def __init__(self, model_name="BAAI/bge-small-en-v1.5"):

        print(f"Loading embedding model: {model_name}")

        self.model = SentenceTransformer(
            model_name,
            device="cpu"
        )


    def encode(self, texts):

        embeddings = self.model.encode(
            texts,
            batch_size=128,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        return embeddings


    def encode_query(self, query):

        embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        return embedding[0]