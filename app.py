import os
import hashlib
import tempfile
from pathlib import Path

import streamlit as st
import pandas as pd

from src.document_processor import process_pdf
from src.chunking import process_documents
from src.embeddings import EmbeddingModel
from src.retrieval import HybridRetriever
from src.reranker import DocumentReranker
from src.rag_pipeline import BanglaDocRAG


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="BanglaDoc AI",
    page_icon="📚",
    layout="wide"
)

st.title("📚 BanglaDoc AI")
st.caption(
    "Bilingual RAG-Based Document Intelligence System"
)

st.markdown(
    """
    Ask questions from PDF documents in Bangla or English.
    Answers are generated using the information retrieved
    from your selected documents.
    """
)


# =========================================================
# API CONFIGURATION
# =========================================================

try:
    API_KEY = st.secrets["GEMINI_API_KEY"]
    MODEL_NAME = st.secrets.get(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite"
    )
except Exception:
    st.error(
        "Gemini API key is missing. "
        "Please configure GEMINI_API_KEY in Streamlit Secrets."
    )
    st.stop()


# =========================================================
# PATH CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
PDF_DIR = DATA_DIR / "pdfs"
CHUNKS_FILE = DATA_DIR / "chunks.csv"

PDF_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# SESSION STATE
# =========================================================

if "uploaded_chunks" not in st.session_state:
    st.session_state.uploaded_chunks = pd.DataFrame()

if "processed_files" not in st.session_state:
    st.session_state.processed_files = set()

if "rag" not in st.session_state:
    st.session_state.rag = None

if "rag_fingerprint" not in st.session_state:
    st.session_state.rag_fingerprint = None


# =========================================================
# LOAD MODELS
# =========================================================

@st.cache_resource(show_spinner=False)
def load_embedding_model():

    return EmbeddingModel(
        model_name="BAAI/bge-m3"
    )


@st.cache_resource(show_spinner=False)
def load_reranker():

    return DocumentReranker(
        model_name="BAAI/bge-reranker-v2-m3",
        use_fp16=False
    )


# =========================================================
# LOAD DEMO DATA
# =========================================================

@st.cache_data(show_spinner=False)
def load_demo_chunks():

    if not CHUNKS_FILE.exists():
        return pd.DataFrame()

    return pd.read_csv(CHUNKS_FILE)


# =========================================================
# HELPER: BUILD DOCUMENT RAG
# =========================================================

def build_rag(corpus):

    if corpus.empty:
        return None

    required_columns = [
        "document_id",
        "page_number",
        "chunk_text"
    ]

    for column in required_columns:
        if column not in corpus.columns:
            raise ValueError(
                f"Required column missing: {column}"
            )

    corpus = corpus.dropna(
        subset=["chunk_text"]
    ).copy()

    corpus["chunk_text"] = (
        corpus["chunk_text"].astype(str)
    )

    corpus = corpus[
        corpus["chunk_text"].str.strip() != ""
    ]

    if corpus.empty:
        return None

    # Create fingerprint for the current document collection
    fingerprint_data = (
        corpus["document_id"].astype(str)
        + corpus["page_number"].astype(str)
        + corpus["chunk_text"].astype(str)
    ).tolist()

    fingerprint = hashlib.sha256(
        " ".join(fingerprint_data).encode("utf-8")
    ).hexdigest()

    # Reuse existing RAG if corpus has not changed
    if (
        st.session_state.rag is not None
        and st.session_state.rag_fingerprint == fingerprint
    ):
        return st.session_state.rag

    with st.spinner(
        "Loading AI models and preparing documents..."
    ):

        embedding_model = load_embedding_model()

        reranker = load_reranker()

        texts = corpus["chunk_text"].tolist()

        embeddings = embedding_model.generate_embeddings(
            texts
        )

        retriever = HybridRetriever(
            embeddings,
            corpus
        )

        rag = BanglaDocRAG(
            retriever=retriever,
            reranker=reranker,
            embedding_model=embedding_model,
            api_key=API_KEY,
            model_name=MODEL_NAME
        )

        st.session_state.rag = rag

        st.session_state.rag_fingerprint = fingerprint

        return rag


# =========================================================
# SIDEBAR: MODE SELECTION
# =========================================================

st.sidebar.title("⚙️ Settings")

mode = st.sidebar.radio(
    "Select Document Mode",
    [
        "Explore Demo Documents",
        "Upload Your Own Documents"
    ]
)


# =========================================================
# MODE 1: DEMO DOCUMENTS
# =========================================================

if mode == "Explore Demo Documents":

    st.header("📚 Explore Demo Documents")

    st.info(
        "Ask questions using the preloaded demo documents."
    )

    demo_chunks = load_demo_chunks()

    if demo_chunks.empty:

        st.error(
            "Demo document data was not found. "
            "Please check data/chunks.csv in your GitHub repository."
        )

        st.stop()

    st.success(
        f"Demo knowledge base loaded: "
        f"{demo_chunks['document_id'].nunique()} documents, "
        f"{len(demo_chunks)} chunks."
    )

    # -----------------------------------------------------
    # PDF DOWNLOAD SECTION
    # -----------------------------------------------------

    st.subheader("📄 Available Demo PDFs")

    pdf_files = sorted(
        [
            p for p in PDF_DIR.iterdir()
            if p.is_file() and p.suffix.lower() == ".pdf"
        ],
        key=lambda p: p.name.lower()
    )

    if pdf_files:

        selected_pdf = st.selectbox(
            "Select a PDF document",
            pdf_files,
            format_func=lambda p: p.name
        )

        if selected_pdf:

            try:

                pdf_bytes = selected_pdf.read_bytes()

                st.write(
                    f"Selected document: **{selected_pdf.name}**"
                )

                st.download_button(
                    label="⬇️ Download PDF",
                    data=pdf_bytes,
                    file_name=selected_pdf.name,
                    mime="application/pdf",
                    key="demo_pdf_download"
                )

                st.caption(
                    "Download the PDF and open it using "
                    "your device's PDF reader or Chrome."
                )

            except Exception as e:

                st.error(
                    f"Unable to download this PDF: {str(e)}"
                )

    else:

        st.warning(
            "No PDF files were found inside data/pdfs/. "
            "Please upload your PDF files to that GitHub folder."
        )

    corpus = demo_chunks.copy()


# =========================================================
# MODE 2: PERSONAL DOCUMENTS
# =========================================================

else:

    st.header("📤 Upload Your Own Documents")

    st.info(
        """
        Upload your own PDF files and ask questions
        based only on the documents uploaded in this session.

        Your uploaded document chunks are kept in the
        current Streamlit session and are not added to
        the public demo knowledge base.
        """
    )

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        key="personal_pdf_uploader"
    )

    if uploaded_files:

        for uploaded_file in uploaded_files:

            try:

                file_bytes = uploaded_file.getvalue()

                file_hash = hashlib.sha256(
                    file_bytes
                ).hexdigest()

                if file_hash in st.session_state.processed_files:
                    continue

                with st.spinner(
                    f"Processing {uploaded_file.name}..."
                ):

                    # Save uploaded PDF temporarily
                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".pdf"
                    ) as temp_file:

                        temp_file.write(file_bytes)

                        temp_path = temp_file.name

                    try:

                        # Extract PDF text
                        extracted_df = process_pdf(
                            temp_path
                        )

                    finally:

                        if os.path.exists(temp_path):
                            os.remove(temp_path)

                    if extracted_df is None or extracted_df.empty:

                        st.warning(
                            f"No readable text found in "
                            f"{uploaded_file.name}."
                        )

                        continue

                    # Give every uploaded document a unique ID
                    document_id = (
                        Path(uploaded_file.name).stem
                        + "_"
                        + file_hash[:12]
                    )

                    extracted_df = extracted_df.copy()

                    extracted_df["document_id"] = document_id

                    # Convert extracted pages into chunks
                    new_chunks = process_documents(
                        extracted_df
                    )

                    if new_chunks is None or new_chunks.empty:

                        st.warning(
                            f"No chunks generated from "
                            f"{uploaded_file.name}."
                        )

                        continue

                    new_chunks = new_chunks.copy()

                    new_chunks["document_id"] = document_id

                    # Make chunk IDs unique
                    if "chunk_id" in new_chunks.columns:

                        new_chunks["chunk_id"] = (
                            document_id
                            + "_"
                            + new_chunks["chunk_id"].astype(str)
                        )

                    # Add to current session only
                    if st.session_state.uploaded_chunks.empty:

                        st.session_state.uploaded_chunks = (
                            new_chunks.copy()
                        )

                    else:

                        st.session_state.uploaded_chunks = (
                            pd.concat(
                                [
                                    st.session_state.uploaded_chunks,
                                    new_chunks
                                ],
                                ignore_index=True
                            )
                        )

                    st.session_state.processed_files.add(
                        file_hash
                    )

                    # Reset RAG because corpus changed
                    st.session_state.rag = None

                    st.session_state.rag_fingerprint = None

                    st.success(
                        f"Successfully processed: "
                        f"{uploaded_file.name}"
                    )

            except Exception as e:

                st.error(
                    f"Error processing {uploaded_file.name}: {str(e)}"
                )

    # -----------------------------------------------------
    # PERSONAL DOCUMENT SUMMARY
    # -----------------------------------------------------

    if not st.session_state.uploaded_chunks.empty:

        personal_chunks = st.session_state.uploaded_chunks

        st.success(
            f"Your knowledge base contains "
            f"{personal_chunks['document_id'].nunique()} documents "
            f"and {len(personal_chunks)} chunks."
        )

        st.subheader("📑 Uploaded Documents")

        document_names = (
            personal_chunks["document_id"]
            .dropna()
            .unique()
        )

        for doc in document_names:

            st.write("📄", doc)

        corpus = personal_chunks.copy()

    else:

        st.warning(
            "Please upload at least one PDF document "
            "to start asking questions."
        )

        st.stop()


# =========================================================
# QUESTION ANSWERING
# =========================================================

st.divider()

st.header("💬 Ask Questions")

question = st.text_input(
    "Enter your question in Bangla or English:",
    placeholder="Example: What is the minimum CGPA required?"
)

ask_button = st.button(
    "🔍 Get Answer",
    type="primary"
)


if ask_button:

    if not question.strip():

        st.warning(
            "Please enter a question first."
        )

    else:

        try:

            rag = build_rag(corpus)

            if rag is None:

                st.error(
                    "Unable to prepare the document knowledge base."
                )

            else:

                with st.spinner(
                    "Searching documents and generating answer..."
                ):

                    result = rag.ask(
                        question.strip()
                    )

                # -------------------------------------------------
                # ANSWER
                # -------------------------------------------------

                st.subheader("📝 Generated Answer")

                answer = result.get(
                    "answer",
                    "The information was not found in the provided documents."
                )

                st.markdown(answer)

                # -------------------------------------------------
                # SOURCES
                # -------------------------------------------------

                sources = result.get(
                    "sources",
                    []
                )

                st.subheader("📚 Retrieved Sources")

                if sources:

                    for index, source in enumerate(
                        sources,
                        start=1
                    ):

                        document_name = source.get(
                            "document_id",
                            "Unknown document"
                        )

                        page_number = source.get(
                            "page_number",
                            "Unknown page"
                        )

                        score = source.get(
                            "rerank_score",
                            None
                        )

                        with st.expander(
                            f"Source {index}: {document_name} | "
                            f"Page {page_number}"
                        ):

                            if score is not None:

                                st.caption(
                                    f"Rerank Score: {score:.4f}"
                                )

                            chunk_text = source.get(
                                "chunk_text",
                                ""
                            )

                            st.write(chunk_text)

                else:

                    st.info(
                        "No relevant source documents were retrieved."
                    )

        except Exception as e:

            st.error(
                "An error occurred while generating the answer."
            )

            st.exception(e)


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "BanglaDoc AI | Bilingual RAG-Based Document Intelligence System"
)

st.caption(
    "Developed as an AI/ML portfolio project."
)
