import os
import base64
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

    Ask questions in Bangla or English and get
    document-grounded answers with source citations.
    """
)


# ==================================================
# 2. GEMINI API CONFIGURATION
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
# 3. LOAD AI MODELS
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
# 4. LOAD DEMO DOCUMENT CHUNKS
# ==================================================

@st.cache_data
def load_demo_chunks():

    return pd.read_csv(
        "data/chunks.csv"
    )


# ==================================================
# 5. SESSION STATE INITIALIZATION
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
# 6. SIDEBAR - DOCUMENT MODE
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
# 7. DEMO DOCUMENT MODE
# ==================================================

if mode == "Explore Demo Documents":

    st.header("📚 Explore Demo Documents")

    st.info(
        "Explore the preloaded knowledge base "
        "and ask questions using the available documents."
    )

    # ----------------------------------------------
    # LOAD DEMO CHUNKS
    # ----------------------------------------------

    try:

        demo_chunks = load_demo_chunks()

        corpus = demo_chunks.copy()

    except Exception as e:

        st.error(
            f"Could not load demo documents: {e}"
        )

        st.stop()


    # ----------------------------------------------
    # DISPLAY DEMO PDF FILES
    # ----------------------------------------------

    st.subheader("📄 Available Demo Documents")

    pdf_folder = Path("data/pdfs")

    pdf_files = sorted(
        pdf_folder.glob("*.pdf")
    )

    if pdf_files:

        st.caption(
            f"{len(pdf_files)} PDF documents available"
        )

        selected_pdf = st.selectbox(
            "Select a PDF document:",
            pdf_files,
            format_func=lambda x: x.name
        )

        if selected_pdf:

            try:

                pdf_bytes = selected_pdf.read_bytes()

                col1, col2 = st.columns([2, 1])

                with col1:

                    st.write(
                        f"**Selected Document:** {selected_pdf.name}"
                    )

                              with col2:

                    st.download_button(
                        label="⬇️ Download PDF",
                        data=pdf_bytes,
                        file_name=selected_pdf.name,
                        mime="application/pdf",
                        use_container_width=True
                    )

                # PDF VIEWER

                with st.expander(
                    "📖 View PDF Document",
                    expanded=True
                ):

                    pdf_base64 = base64.b64encode(
                        pdf_bytes
                    ).decode("utf-8")

                    pdf_data_uri = f"data:application/pdf;base64,{pdf_base64}"

                    st.markdown(
                        f"""
                        <a href="{pdf_data_uri}" target="_blank"
                           style="
                           display:inline-block;
                           padding:10px 18px;
                           background-color:#2563eb;
                           color:white;
                           text-decoration:none;
                           border-radius:8px;
                           font-weight:bold;">
                           📖 Open PDF in New Tab
                        </a>
                        """,
                        unsafe_allow_html=True
                    )

            except Exception as e:

                st.error(
                    f"Could not display PDF: {e}"
                )
    else:

        st.warning(
            "No PDF files found in data/pdfs/."
        )


# ==================================================
# 8. PERSONAL DOCUMENT MODE
# ==================================================

else:

    st.header("📂 Upload Your Own Documents")

    st.info(
        "Upload your own PDF documents and ask questions "
        "based only on your uploaded documents."
    )


    # ----------------------------------------------
    # PDF UPLOADER
    # ----------------------------------------------

    uploaded_files = st.file_uploader(
        "Choose PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        key="personal_pdf_uploader"
    )


    # ----------------------------------------------
    # PROCESS UPLOADED FILES
    # ----------------------------------------------

    if uploaded_files:

        for uploaded_file in uploaded_files:

            file_bytes = uploaded_file.getvalue()

            file_hash = hashlib.sha256(
                file_bytes
            ).hexdigest()


            # Avoid processing the same file repeatedly

            if file_hash in st.session_state.processed_files:

                continue


            temp_path = None

            try:

                with st.spinner(
                    f"Processing {uploaded_file.name}..."
                ):

                    # Save PDF temporarily

                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".pdf"
                    ) as temp_file:

                        temp_file.write(file_bytes)

                        temp_path = temp_file.name


                    # Extract PDF text

                    extracted_df = process_pdf(
                        temp_path
                    )


                    if extracted_df.empty:

                        st.warning(
                            f"No text extracted from "
                            f"{uploaded_file.name}."
                        )

                        continue


                    # Assign unique document ID

                    unique_document_id = (
                        uploaded_file.name
                        + "_"
                        + file_hash[:12]
                    )

                    extracted_df["document_id"] = (
                        unique_document_id
                    )


                    # Generate chunks

                    new_chunks = process_documents(
                        extracted_df
                    )


                    if new_chunks.empty:

                        st.warning(
                            f"No chunks generated from "
                            f"{uploaded_file.name}."
                        )

                        continue


                    # Make chunk IDs unique

                    new_chunks["chunk_id"] = (
                        unique_document_id
                        + "::"
                        + new_chunks["chunk_id"].astype(str)
                    )


                    # Add chunks to current session

                    st.session_state.uploaded_chunks = pd.concat(
                        [
                            st.session_state.uploaded_chunks,
                            new_chunks
                        ],
                        ignore_index=True
                    )


                    # Save processed file information

                    st.session_state.processed_files[
                        file_hash
                    ] = uploaded_file.name


                    st.success(
                        f"Successfully processed "
                        f"{uploaded_file.name}"
                    )


            except Exception as e:

                st.error(
                    f"Error processing {uploaded_file.name}: {e}"
                )


            finally:

                if temp_path and os.path.exists(temp_path):

                    os.remove(temp_path)


    # ----------------------------------------------
    # PERSONAL DOCUMENT CORPUS
    # ----------------------------------------------

    corpus = st.session_state.uploaded_chunks.copy()


    # ----------------------------------------------
    # DISPLAY UPLOADED DOCUMENTS
    # ----------------------------------------------

    if st.session_state.processed_files:

        st.subheader("📄 Your Uploaded Documents")

        for filename in st.session_state.processed_files.values():

            st.write(
                f"📄 {filename}"
            )


    # ----------------------------------------------
    # EMPTY CORPUS CHECK
    # ----------------------------------------------

    if corpus.empty:

        st.warning(
            "No documents uploaded yet. "
            "Please upload at least one PDF."
        )

        st.stop()


# ==================================================
# 9. PREPARE DOCUMENT CORPUS
# ==================================================

corpus = corpus.drop_duplicates(
    subset=["chunk_id"]
).reset_index(drop=True)


if corpus.empty:

    st.warning(
        "No document chunks available."
    )

    st.stop()


# ==================================================
# 10. DOCUMENT STATISTICS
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
# 11. GENERATE CORPUS FINGERPRINT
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
# 12. INITIALIZE SESSION-SPECIFIC RAG PIPELINE
# ==================================================

if (
    st.session_state.rag is None
    or st.session_state.rag_fingerprint != corpus_hash
):

    try:

        with st.spinner(
            "Initializing AI models and retrieval system..."
        ):

            # Load embedding model

            embedding_model = load_embedding_model()


            # Load reranker

            reranker = load_reranker()


            # Generate document embeddings

            texts = (
                corpus["chunk_text"]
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
                corpus
            )


            # Initialize RAG pipeline

            rag = BanglaDocRAG(
                retriever=retriever,
                reranker=reranker,
                embedding_model=embedding_model,
                api_key=api_key,
                model_name=model_name
            )


            # Save pipeline in current session

            st.session_state.rag = rag

            st.session_state.rag_fingerprint = corpus_hash


    except Exception as e:

        st.error(
            f"Error initializing RAG pipeline: {e}"
        )

        st.stop()


rag = st.session_state.rag


# ==================================================
# 13. QUESTION ANSWERING
# ==================================================

st.divider()

st.header("💬 Ask Your Question")


if mode == "Explore Demo Documents":

    placeholder_text = (
        "Example: What is the eligibility for UGC scholarship?"
    )

else:

    placeholder_text = (
        "Ask a question about your uploaded PDF documents..."
    )


question = st.text_area(
    "Enter your question in Bangla or English:",
    placeholder=placeholder_text,
    height=110
)


if st.button(
    "Generate Answer",
    type="primary",
    use_container_width=True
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


                # ----------------------------------
                # GENERATED ANSWER
                # ----------------------------------

                st.subheader("📝 Generated Answer")

                st.write(
                    result["answer"]
                )


                # ----------------------------------
                # SOURCE DOCUMENTS
                # ----------------------------------

                st.divider()

                st.subheader("📌 Retrieved Sources")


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


                            if "rerank_score" in source:

                                st.caption(
                                    "Rerank Score: "
                                    f"{source['rerank_score']:.4f}"
                                )


                else:

                    st.info(
                        "No relevant sources were retrieved."
                    )


            except Exception as e:

                st.error(
                    f"Error generating answer: {e}"
                )


# ==================================================
# 14. FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding: 10px;">

    <h4>📚 BanglaDoc AI</h4>

    Bilingual Document Intelligence System

    Hybrid Retrieval | Reranking | Retrieval-Augmented Generation

    </div>
    """,
    unsafe_allow_html=True
)
