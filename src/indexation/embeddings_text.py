
import torch
from sentence_transformers import SentenceTransformer


class TextEmbedder:

    def __init__(self):

        self.model_name = "BAAI/bge-m3"

        self.device = (
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        self.model = SentenceTransformer(
            self.model_name,
            device=self.device
        )

        self.dimension = (
            self.model.get_embedding_dimension()
        )

    def encode(self, texts):

        return self.model.encode(
            texts,
            batch_size=8,
            normalize_embeddings=True,
            show_progress_bar=False
        )

    def encode_query(self, query):

        return self.encode([query])[0]
