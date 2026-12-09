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


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="BanglaDoc AI",
    page_icon="📚",
    layout="wide"
)

st.title("📚 BanglaDoc AI")

st.subheader(
    "Bilingual RAG-Based Document Intelligence System"
)

st.write(
    "Upload PDF documents and ask questions in Bangla "
    "or English. Answers are generated using the "
    "provided documents."
)


# ==================================================
# 2. API CONFIGURATION
# ==================================================

try:
    api_key = st.secrets["GEMINI_API_KEY"]

    model_name = st.secrets.get(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite"
    )

except Exception:
    api_key = None
    model_name = "gemini-3.5-flash-lite"


if not api_key:

    st.error(
        "Gemini API key is missing. "
        "Please configure GEMINI_API_KEY "
        "in Streamlit Cloud Secrets."
    )

    st.stop()


# ==================================================
# 3. LOAD MODELS
# ==================================================

@st.cache_resource(show_spinner=False)
def load_embedding_model():

    return EmbeddingModel(
        "BAAI/bge-m3"
    )


@st.cache_resource(show_spinner=False)
def load_reranker():

    return DocumentReranker(
        "BAAI/bge-reranker-v2-m3",
        use_fp16=False
    )


# ==================================================
# 4. LOAD BASE DOCUMENT CHUNKS
# ==================================================

@st.cache_data
def load_base_chunks():

    return pd.read_csv(
        "data/chunks.csv"
    )


# ==================================================
# 5. SESSION STATE
# ==================================================

if "uploaded_chunks" not in st.session_state:

    st.session_state.uploaded_chunks = pd.DataFrame()


if "processed_files" not in st.session_state:

    st.session_state.processed_files = []


# ==================================================
# 6. PDF UPLOAD
# ==================================================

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

        st.sidebar.info(
            f"Processing {uploaded_file.name}..."
        )

        temp_path = None

        try:

            # Save uploaded PDF temporarily

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as temp_file:

                temp_file.write(
                    uploaded_file.getvalue()
                )

                temp_path = temp_file.name


            # Extract PDF text

            with st.spinner(
                f"Extracting text from {uploaded_file.name}..."
            ):

                extracted_df = process_pdf(
                    temp_path
                )


            # Preserve original document name

            extracted_df["document_id"] = uploaded_file.name


            # Generate chunks

            with st.spinner(
                f"Creating chunks for {uploaded_file.name}..."
            ):

                new_chunks = process_documents(
                    extracted_df
                )


            if new_chunks.empty:

                st.sidebar.warning(
                    f"No text could be extracted from "
                    f"{uploaded_file.name}."
                )

                continue


            # Make uploaded chunk IDs unique

            new_chunks["chunk_id"] = (
                uploaded_file.name
                + "::"
                + new_chunks["chunk_id"].astype(str)
            )


            # Add uploaded chunks to session state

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


        finally:

            if temp_path and os.path.exists(temp_path):

                os.remove(temp_path)


# ==================================================
# 7. BUILD DOCUMENT CORPUS
# ==================================================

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

    st.error(
        f"Could not load document data: {e}"
    )

    st.stop()


# ==================================================
# 8. BUILD RAG PIPELINE
# ==================================================

@st.cache_resource(show_spinner="Initializing AI models and retrieval system...")
def build_rag_pipeline(
    chunks_df,
    api_key,
    model_name
):

    # Load embedding model

    embedding_model = load_embedding_model()


    # Load reranker

    reranker = load_reranker()


    # Generate embeddings

    texts = (
        chunks_df["chunk_text"]
        .fillna("")
        .astype(str)
        .tolist()
    )

    embeddings = embedding_model.generate_embeddings(
        texts
    )


    # Initialize hybrid retriever

    retriever = HybridRetriever(
        embeddings,
        chunks_df
    )


    # Initialize RAG pipeline

    rag = BanglaDocRAG(
        retriever=retriever,
        reranker=reranker,
        embedding_model=embedding_model,
        api_key=api_key,
        model_name=model_name
    )

    return rag


try:

    rag = build_rag_pipeline(
        all_chunks,
        api_key,
        model_name
    )


except Exception as e:

    st.error(
        f"Error initializing RAG pipeline: {e}"
    )

    st.stop()


# ==================================================
# 9. DOCUMENT INFORMATION
# ==================================================

st.divider()

st.header("📊 Document Overview")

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


# Show uploaded files

if st.session_state.processed_files:

    st.sidebar.divider()

    st.sidebar.subheader(
        "Uploaded Documents"
    )

    for filename in st.session_state.processed_files:

        st.sidebar.write(
            f"📄 {filename}"
        )


# ==================================================
# 10. QUESTION ANSWERING
# ==================================================

st.divider()

st.header("💬 Ask Your Question")

question = st.text_area(
    "Enter your question in Bangla or English:",
    placeholder=(
        "Example: What is the eligibility "
        "for UGC scholarship?"
    ),
    height=100
)


if st.button(
    "Generate Answer",
    type="primary"
):

    if not question.strip():

        st.warning(
            "Please enter a question."
        )

    else:

        with st.spinner(
            "Searching documents and generating answer..."
        ):

            try:

                result = rag.ask(
                    question
                )


                # Display answer

                st.subheader(
                    "📝 Answer"
                )

                st.write(
                    result["answer"]
                )


                # Display sources

                st.divider()

                st.subheader(
                    "📌 Retrieved Sources"
                )


                if result["sources"]:

                    for index, source in enumerate(
                        result["sources"],
                        start=1
                    ):

                        document_name = source.get(
                            "document_id",
                            "Unknown document"
                        )

                        page_number = source.get(
                            "page_number",
                            "Unknown"
                        )

                        with st.expander(
                            f"Source {index}: "
                            f"{document_name} "
                            f"(Page {page_number})"
                        ):

                            st.write(
                                source["chunk_text"]
                            )

                            st.write(
                                "Rerank Score: "
                                f"{source['rerank_score']:.4f}"
                            )


                else:

                    st.info(
                        "No relevant source was retrieved."
                    )


            except Exception as e:

                st.error(
                    f"Error generating answer: {e}"
                )


# ==================================================
# 11. FOOTER
# ==================================================

st.divider()

st.caption(
    "BanglaDoc AI | Bilingual Document Intelligence "
    "using Hybrid Retrieval and Reranking"
)
