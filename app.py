import os
import tempfile

import streamlit as st
import pandas as pd

from src.document_processor import process_pdf
from src.chunking import process_documents
from src.embeddings import EmbeddingModel
from src.retrieval import HybridRetriever
from src.reranker import DocumentReranker
from src.rag_pipeline import BanglaDocRAG


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="BanglaDoc AI",
    page_icon="📚",
    layout="wide"
)

st.title("📚 BanglaDoc AI")
st.subheader("Bilingual RAG-Based Document Intelligence System")

st.write(
    "Upload PDF documents and ask questions in "
    "Bangla or English. Answers are generated using "
    "the provided documents."
)


# --------------------------------------------------
# API CONFIGURATION
# --------------------------------------------------

api_key = st.secrets.get("GEMINI_API_KEY", None)

model_name = st.secrets.get(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

if not api_key:
    st.error(
        "Gemini API key is missing. "
        "Please configure GEMINI_API_KEY in Streamlit Secrets."
    )
    st.stop()


# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------

@st.cache_resource
def load_embedding_model():
    return EmbeddingModel("BAAI/bge-m3")


@st.cache_resource
def load_reranker():
    return DocumentReranker(
        "BAAI/bge-reranker-v2-m3",
        use_fp16=False
    )


# --------------------------------------------------
# LOAD BASE DOCUMENTS
# --------------------------------------------------

@st.cache_data
def load_base_chunks():
    return pd.read_csv("data/chunks.csv")


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "uploaded_chunks" not in st.session_state:
    st.session_state.uploaded_chunks = pd.DataFrame()

if "processed_files" not in st.session_state:
    st.session_state.processed_files = []


# --------------------------------------------------
# PDF UPLOAD
# --------------------------------------------------

st.sidebar.header("📄 Document Upload")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:

    for uploaded_file in uploaded_files:

        if uploaded_file.name in st.session_state.processed_files:
            continue

        with st.spinner(f"Processing {uploaded_file.name}..."):

            try:

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                ) as temp_file:

                    temp_file.write(uploaded_file.getvalue())
                    temp_path = temp_file.name

                extracted_df = process_pdf(temp_path)

                os.remove(temp_path)

                new_chunks = process_documents(extracted_df)

                if not new_chunks.empty:

                    st.session_state.uploaded_chunks = pd.concat(
                        [
                            st.session_state.uploaded_chunks,
                            new_chunks
                        ],
                        ignore_index=True
                    )

                st.session_state.processed_files.append(
                    uploaded_file.name
                )

                st.sidebar.success(
                    f"{uploaded_file.name} processed successfully!"
                )

            except Exception as e:

                st.sidebar.error(
                    f"Error processing {uploaded_file.name}: {e}"
                )


# --------------------------------------------------
# BUILD DOCUMENT CORPUS
# --------------------------------------------------

try:

    base_chunks = load_base_chunks()

    all_chunks = pd.concat(
        [
            base_chunks,
            st.session_state.uploaded_chunks
        ],
        ignore_index=True
    )

    all_chunks = all_chunks.drop_duplicates(
        subset=["chunk_id"]
    ).reset_index(drop=True)

except Exception as e:

    st.error(f"Could not load document data: {e}")
    st.stop()


# --------------------------------------------------
# INITIALIZE RAG PIPELINE
# --------------------------------------------------

@st.cache_resource
def build_rag_pipeline(_chunks_df, _api_key, _model_name):

    embedding_model = load_embedding_model()

    reranker = load_reranker()

    texts = _chunks_df["chunk_text"].fillna("").tolist()

    embeddings = embedding_model.generate_embeddings(texts)

    retriever = HybridRetriever(
        embeddings,
        _chunks_df
    )

    rag = BanglaDocRAG(
        retriever=retriever,
        reranker=reranker,
        embedding_model=embedding_model,
        api_key=_api_key,
        model_name=_model_name
    )

    return rag


try:

    rag = build_rag_pipeline(
        all_chunks,
        api_key,
        model_name
    )

except Exception as e:

    st.error(f"Error initializing RAG pipeline: {e}")
    st.stop()


# --------------------------------------------------
# DOCUMENT INFORMATION
# --------------------------------------------------

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Available Documents",
        all_chunks["document_id"].nunique()
    )

with col2:
    st.metric(
        "Total Chunks",
        len(all_chunks)
    )


# --------------------------------------------------
# QUESTION ANSWERING
# --------------------------------------------------

st.divider()

st.header("💬 Ask Your Question")

question = st.text_area(
    "Enter your question in Bangla or English:",
    placeholder="Example: What is the eligibility for UGC scholarship?"
)

if st.button("Generate Answer", type="primary"):

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        with st.spinner("Searching documents and generating answer..."):

            try:

                result = rag.ask(question)

                st.subheader("Answer")

                st.write(result["answer"])

                st.divider()

                st.subheader("📌 Retrieved Sources")

                if result["sources"]:

                    for index, source in enumerate(
                        result["sources"],
                        start=1
                    ):

                        with st.expander(
                            f"Source {index}: "
                            f"{source['document_id']} "
                            f"(Page {source['page_number']})"
                        ):

                            st.write(source["chunk_text"])

                            st.write(
                                f"Rerank Score: "
                                f"{source['rerank_score']:.4f}"
                            )

                else:

                    st.info(
                        "No relevant source was retrieved."
                    )

            except Exception as e:

                st.error(f"Error generating answer: {e}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "BanglaDoc AI | Bilingual Document Intelligence "
    "using Hybrid Retrieval and Reranking"
)
