
import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingModel:

    def __init__(self, model_name="BAAI/bge-m3"):

        self.model = SentenceTransformer(model_name)

    def generate_embeddings(self, texts, batch_size=16):

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True
        )

        return np.asarray(embeddings, dtype="float32")
