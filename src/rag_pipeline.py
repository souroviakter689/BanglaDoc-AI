
from google import genai


class BanglaDocRAG:

    def __init__(
        self,
        retriever,
        reranker,
        embedding_model,
        api_key,
        model_name="gemini-3.5-flash-lite",
        relevance_threshold=0.0
    ):

        self.retriever = retriever
        self.reranker = reranker
        self.embedding_model = embedding_model

        self.client = genai.Client(api_key=api_key)

        self.model_name = model_name
        self.relevance_threshold = relevance_threshold


    def retrieve_context(self, question, top_k=5):

        candidates = self.retriever.search(
            question,
            self.embedding_model,
            top_k=20,
            candidate_k=20
        )

        reranked_results = self.reranker.rerank(
            question,
            candidates,
            top_k=top_k
        )

        if not reranked_results:
            return []

        top_score = reranked_results[0]["rerank_score"]

        if top_score < self.relevance_threshold:
            return []

        return reranked_results


    def build_context(self, results):

        context = ""

        for i, result in enumerate(results, start=1):

            context += f"""
Context {i}:
Document: {result['document_id']}
Page: {result['page_number']}
Content:
{result['chunk_text']}
----------------------------
"""

        return context


    def generate_answer(self, question, context):

        prompt = f"""
You are BanglaDoc AI, a bilingual document question-answering assistant.

Answer using ONLY the provided document context.

Rules:
1. Never use external knowledge.
2. Answer in Bengali if the question is in Bengali.
3. Answer in English if the question is in English.
4. If the context does not contain sufficient information,
   say that the information was not found in the provided documents.
5. Never invent facts, dates, amounts, or eligibility requirements.
6. Mention the source document and page number for important claims.
7. Do not guess unclear OCR text.

USER QUESTION:
{question}

DOCUMENT CONTEXT:
{context}

Provide a clear and accurate answer.
"""

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt
        )

        return response.text


    def ask(self, question):

        sources = self.retrieve_context(question)

        if not sources:

            return {
                "question": question,
                "answer": "The information was not found in the provided documents.",
                "sources": []
            }

        context = self.build_context(sources)

        answer = self.generate_answer(question, context)

        return {
            "question": question,
            "answer": answer,
            "sources": sources
        }
