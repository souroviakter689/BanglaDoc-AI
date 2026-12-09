import os
import hashlib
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
st.markdown(
    """
    ### Bilingual RAG-Based Document Intelligence System

    Ask questions in Bangla or English and get answers grounded
    in the selected PDF documents, with source citations.
    """
)


# ==================================================
# 2. GEMINI API CONFIGURATION
# ==================================================

try:
    api_key = st.secrets["GEMINI_API_KEY"]
    model_name = st.secrets.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
except Exception:
    api_key = None
    model_name = "gemini-3.5-flash-lite"

if not api_key:
    st.error(
        "Gemini API key is missing. Add GEMINI_API_KEY "
        "to Streamlit Cloud Secrets."
    )
    st.stop()


# ==================================================
# 3. CACHED MODEL LOADERS
# ==================================================

@st.cache_resource(show_spinner=False)
def load_embedding_model():
    return EmbeddingModel("BAAI/bge-m3")


@st.cache_resource(show_spinner=False)
def load_reranker():
    return DocumentReranker(
        "BAAI/bge-reranker-v2-m3",
        use_fp16=False
    )


@st.cache_data(show_spinner=False)
def load_demo_chunks():
    return pd.read_csv("data/chunks.csv")


# ==================================================
# 4. SESSION STATE
# ==================================================

if "uploaded_chunks" not in st.session_state:
    st.session_state.uploaded_chunks = pd.DataFrame()

if "processed_files" not in st.session_state:
    st.session_state.processed_files = {}

if "rag" not in st.session_state:
    st.session_state.rag = None

if "rag_fingerprint" not in st.session_state:
    st.session_state.rag_fingerprint = None


# ==================================================
# 5. SIDEBAR: MODE SELECTION
# ==================================================

st.sidebar.title("⚙️ BanglaDoc AI")
st.sidebar.header("Document Mode")

mode = st.sidebar.radio(
    "Choose your mode:",
    [
        "Explore Demo Documents",
        "Upload Your Own Documents"
    ]
)

st.sidebar.divider()


# ==================================================
# 6. SELECT DOCUMENT CORPUS
# ==================================================

if mode == "Explore Demo Documents":
    st.header("📚 Explore Demo Documents")
    st.info(
        "Ask questions using the six preloaded demo PDFs. "
        "Answers are generated from the indexed document chunks."
    )

    try:
        corpus = load_demo_chunks().copy()
    except Exception as e:
        st.error(f"Could not load demo chunks from data/chunks.csv: {e}")
        st.stop()

else:
    st.header("📂 Upload Your Own Documents")
    st.info(
        "Upload PDF files to create a private, session-only knowledge base. "
        "Your uploaded documents are not added to the public demo corpus."
    )

    uploaded_files = st.file_uploader(
        "Choose PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        key="personal_pdf_uploader"
    )

    if uploaded_files:
        for uploaded_file in uploaded_files:
            file_bytes = uploaded_file.getvalue()
            file_hash = hashlib.sha256(file_bytes).hexdigest()

            if file_hash in st.session_state.processed_files:
                continue

            temp_path = None

            try:
                with st.spinner(f"Processing {uploaded_file.name}..."):
                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".pdf"
                    ) as temp_file:
                        temp_file.write(file_bytes)
                        temp_path = temp_file.name

                    extracted_df = process_pdf(temp_path)

                    if extracted_df is None or extracted_df.empty:
                        st.warning(
                            f"No readable text was extracted from "
                            f"{uploaded_file.name}."
                        )
                        continue

                    unique_document_id = (
                        uploaded_file.name + "_" + file_hash[:12]
                    )
                    extracted_df["document_id"] = unique_document_id

                    new_chunks = process_documents(extracted_df)

                    if new_chunks is None or new_chunks.empty:
                        st.warning(
                            f"No text chunks were created from "
                            f"{uploaded_file.name}."
                        )
                        continue

                    new_chunks["chunk_id"] = (
                        unique_document_id
                        + "::"
                        + new_chunks["chunk_id"].astype(str)
                    )

                    st.session_state.uploaded_chunks = pd.concat(
                        [
                            st.session_state.uploaded_chunks,
                            new_chunks
                        ],
                        ignore_index=True
                    )

                    st.session_state.processed_files[file_hash] = (
                        uploaded_file.name
                    )

                    # Rebuild retrieval index after adding a new PDF.
                    st.session_state.rag = None
                    st.session_state.rag_fingerprint = None

                    st.success(
                        f"Successfully processed: {uploaded_file.name}"
                    )

            except Exception as e:
                st.error(
                    f"Could not process {uploaded_file.name}: {e}"
                )

            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

    corpus = st.session_state.uploaded_chunks.copy()

    if st.session_state.processed_files:
        st.subheader("📄 Uploaded Documents")
        for filename in st.session_state.processed_files.values():
            st.write(f"• {filename}")

    if corpus.empty:
        st.warning(
            "No documents have been uploaded in this session. "
            "Upload at least one PDF to continue."
        )
        st.stop()


# ==================================================
# 7. VALIDATE CORPUS
# ==================================================

required_columns = [
    "document_id",
    "page_number",
    "chunk_id",
    "chunk_text"
]

missing_columns = [
    column for column in required_columns
    if column not in corpus.columns
]

if missing_columns:
    st.error(
        "The document chunk data is missing required columns: "
        + ", ".join(missing_columns)
    )
    st.stop()

corpus = corpus.drop_duplicates(
    subset=["chunk_id"]
).reset_index(drop=True)

corpus["chunk_text"] = (
    corpus["chunk_text"].fillna("").astype(str)
)

corpus = corpus[
    corpus["chunk_text"].str.strip() != ""
].reset_index(drop=True)

if corpus.empty:
    st.warning("No usable text chunks are available.")
    st.stop()


# ==================================================
# 8. DOCUMENT STATISTICS
# ==================================================

st.divider()
st.subheader("📊 Document Overview")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Available Documents",
        corpus["document_id"].nunique()
    )

with col2:
    st.metric(
        "Total Chunks",
        len(corpus)
    )


# ==================================================
# 9. CORPUS FINGERPRINT
# ==================================================

fingerprint_columns = [
    "document_id",
    "page_number",
    "chunk_text"
]

corpus_hash = hashlib.sha256(
    pd.util.hash_pandas_object(
        corpus[fingerprint_columns],
        index=False
    ).values.tobytes()
).hexdigest()


# ==================================================
# 10. INITIALIZE RAG PIPELINE
# ==================================================

if (
    st.session_state.rag is None
    or st.session_state.rag_fingerprint != corpus_hash
):
    try:
        with st.spinner(
            "Loading AI models and preparing document search..."
        ):
            embedding_model = load_embedding_model()
            reranker = load_reranker()

            texts = corpus["chunk_text"].tolist()
            embeddings = embedding_model.generate_embeddings(texts)

            retriever = HybridRetriever(
                embeddings,
                corpus
            )

            st.session_state.rag = BanglaDocRAG(
                retriever=retriever,
                reranker=reranker,
                embedding_model=embedding_model,
                api_key=api_key,
                model_name=model_name
            )

            st.session_state.rag_fingerprint = corpus_hash

    except Exception as e:
        st.error(f"Could not initialize the RAG pipeline: {e}")
        st.stop()

rag = st.session_state.rag


# ==================================================
# 11. QUESTION ANSWERING
# ==================================================

st.divider()
st.header("💬 Ask Your Question")

if mode == "Explore Demo Documents":
    question_placeholder = (
        "Example: What is the eligibility for UGC scholarship?"
    )
else:
    question_placeholder = (
        "Ask a question about the PDF documents you uploaded..."
    )

question = st.text_area(
    "Enter your question in Bangla or English:",
    placeholder=question_placeholder,
    height=110
)

if st.button(
    "Generate Answer",
    type="primary",
    use_container_width=True
):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner(
            "Searching documents and generating an answer..."
        ):
            try:
                result = rag.ask(question)

                st.subheader("📝 Generated Answer")
                st.write(result.get("answer", "No answer was generated."))

                st.divider()
                st.subheader("📌 Retrieved Sources")

                sources = result.get("sources", [])

                if sources:
                    for index, source in enumerate(sources, start=1):
                        document_name = source.get(
                            "document_id",
                            "Unknown document"
                        )
                        page_number = source.get(
                            "page_number",
                            "Unknown"
                        )

                        with st.expander(
                            f"Source {index}: {document_name} "
                            f"(Page {page_number})"
                        ):
                            st.write(source.get("chunk_text", ""))

                            if "rerank_score" in source:
                                st.caption(
                                    "Rerank Score: "
                                    f"{source['rerank_score']:.4f}"
                                )
                else:
                    st.info("No relevant sources were retrieved.")

            except Exception as e:
                st.error(f"Error while generating the answer: {e}")


# ==================================================
# 12. FOOTER
# ==================================================

st.divider()
st.markdown(
    """
    <div style="text-align:center; padding: 10px;">
        <h4>📚 BanglaDoc AI</h4>
        Bilingual Document Intelligence System<br>
        Hybrid Retrieval | Reranking | Retrieval-Augmented Generation
    </div>
    """,
    unsafe_allow_html=True
)
