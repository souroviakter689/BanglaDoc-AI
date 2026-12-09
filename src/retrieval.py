
import faiss
import numpy as np
import re

from rank_bm25 import BM25Okapi


def tokenize(text):
    text = text.lower()
    return re.findall(r'\w+', text)


class HybridRetriever:

    def __init__(self, embeddings, chunks_df):

        self.chunks_df = chunks_df.reset_index(drop=True)

        # FAISS Vector Index
        dimension = embeddings.shape[1]

        self.faiss_index = faiss.IndexFlatIP(dimension)

        self.faiss_index.add(
            embeddings.astype("float32")
        )

        # BM25 Keyword Index
        corpus = self.chunks_df["chunk_text"].tolist()

        tokenized_corpus = [
            tokenize(text) for text in corpus
        ]

        self.bm25 = BM25Okapi(tokenized_corpus)

    def search(self, query, embedding_model, top_k=5,
               candidate_k=20, rrf_k=60):

        # Semantic Search
        query_embedding = embedding_model.model.encode(
            [query],
            normalize_embeddings=True
        ).astype("float32")

        faiss_scores, faiss_indices = self.faiss_index.search(
            query_embedding,
            min(candidate_k, len(self.chunks_df))
        )

        # Keyword Search
        tokenized_query = tokenize(query)

        bm25_scores = self.bm25.get_scores(tokenized_query)

        bm25_indices = bm25_scores.argsort()[::-1][
            :min(candidate_k, len(self.chunks_df))
        ]

        # Reciprocal Rank Fusion
        rrf_scores = {}

        for rank, idx in enumerate(faiss_indices[0]):

            if idx == -1:
                continue

            rrf_scores[idx] = rrf_scores.get(idx, 0) + (
                1 / (rrf_k + rank + 1)
            )

        for rank, idx in enumerate(bm25_indices):

            rrf_scores[idx] = rrf_scores.get(idx, 0) + (
                1 / (rrf_k + rank + 1)
            )

        ranked_results = sorted(
            rrf_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )

        results = []

        for idx, score in ranked_results[:top_k]:

            result = self.chunks_df.iloc[idx].to_dict()

            result["rrf_score"] = float(score)

            results.append(result)

        return results
