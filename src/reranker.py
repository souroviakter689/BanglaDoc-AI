
from FlagEmbedding import FlagReranker


class DocumentReranker:

    def __init__(
        self,
        model_name="BAAI/bge-reranker-v2-m3",
        use_fp16=True
    ):

        self.model = FlagReranker(
            model_name,
            use_fp16=use_fp16
        )

    def rerank(self, query, candidate_results, top_k=5):

        if not candidate_results:
            return []

        sentence_pairs = [
            [query, result["chunk_text"]]
            for result in candidate_results
        ]

        scores = self.model.compute_score(
            sentence_pairs,
            batch_size=8
        )

        if not isinstance(scores, list):
            scores = [scores]

        reranked_results = []

        for result, score in zip(candidate_results, scores):

            result_copy = result.copy()

            result_copy["rerank_score"] = float(score)

            reranked_results.append(result_copy)

        reranked_results.sort(
            key=lambda x: x["rerank_score"],
            reverse=True
        )

        return reranked_results[:top_k]
