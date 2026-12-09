import os
import hashlib
import tempfile

import streamlit as st
import pandas as pd
import base64
from pathlib import Path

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
        "Please configure GEMINI_API_KEY in Streamlit Secrets."
    )
    st.stop()


# ==================================================
# 3. LOAD AI MODELS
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


# ==================================================
# 4. LOAD DEMO DOCUMENTS
# ==================================================

@st.cache_data
def load_demo_chunks():

    return pd.read_csv("data/chunks.csv")


# ==================================================
# 5. SESSION STATE INITIALIZATION
# ==================================================

if "uploaded_chunks" not in st.session_state:

    st.session_state.uploaded_chunks = pd.DataFrame()


if "processed_files" not in st.session_state:

    st.session_state.processed_files = []


if "rag" not in st.session_state:

    st.session_state.rag = None


if "rag_fingerprint" not in st.session_state:

    st.session_state.rag_fingerprint = None


# ==================================================
# 6. SELECT DOCUMENT MODE
# ==================================================

st.sidebar.header("⚙️ Document Mode")

mode = st.sidebar.radio(
    "Choose how you want to use BanglaDoc AI:",
    [
        "Explore Demo Documents",
        "Upload Your Own Documents"
    ]
)


# ==================================================
# 7. DEMO MODE
# ==================================================

if mode == "Explore Demo Documents":

    st.header("📚 Explore Demo Documents")

    st.info(
        "Explore the preloaded knowledge base. "
        "Ask questions using the available demo documents."
    )

    try:

        demo_chunks = load_demo_chunks()

        corpus = demo_chunks.copy()
            # ----------------------------------------------
    # DISPLAY AVAILABLE DEMO PDF DOCUMENTS
    # ----------------------------------------------

    st.subheader("📚 Available Demo Documents")

    pdf_folder = Path("data/pdfs")

    pdf_files = sorted(pdf_folder.glob("*.pdf"))

    if pdf_files:

        selected_pdf = st.selectbox(
            "Select a document to view:",
            pdf_files,
            format_func=lambda x: x.name
        )

        if selected_pdf:

            pdf_bytes = selected_pdf.read_bytes()

            col1, col2 = st.columns([1, 1])

            with col1:

                st.write(f"📄 **{selected_pdf.name}**")

                st.download_button(
                    label="⬇️ Download PDF",
                    data=pdf_bytes,
                    file_name=selected_pdf.name,
                    mime="application/pdf"
                )

            with col2:

                st.success("PDF available for viewing.")

            # PDF Viewer

            pdf_base64 = base64.b64encode(
                pdf_bytes
            ).decode("utf-8")

            pdf_display = f"""
                <iframe
                    src="data:application/pdf;base64,{pdf_base64}"
                    width="100%"
                    height="700"
                    type="application/pdf">
                </iframe>
            """

            st.components.v1.html(
                pdf_display,
                height=720,
                scrolling=True
            )

    else:

        st.warning(
            "No PDF documents found in data/pdfs/."
        )

    except Exception as e:

        st.error(f"Could not load demo documents: {e}")
        st.stop()


# ==================================================
# 8. PERSONAL DOCUMENT MODE
# ==================================================

else:

    st.header("📄 Upload Your Own Documents")

    st.info(
        "Upload your PDF files and ask questions "
        "based only on your uploaded documents."
    )

    uploaded_files = st.file_uploader(
        "Choose PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        key="personal_pdf_uploader"
    )


    # ----------------------------------------------
    # PROCESS UPLOADED PDF FILES
    # ----------------------------------------------

    if uploaded_files:

        for uploaded_file in uploaded_files:

            if uploaded_file.name in st.session_state.processed_files:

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

                        temp_file.write(
                            uploaded_file.getvalue()
                        )

                        temp_path = temp_file.name


                    # Extract PDF text

                    extracted_df = process_pdf(temp_path)

                    if extracted_df.empty:

                        st.warning(
                            f"No text extracted from {uploaded_file.name}."
                        )

                        continue


                    # Assign document name

                    extracted_df["document_id"] = uploaded_file.name


                    # Generate chunks

                    new_chunks = process_documents(
                        extracted_df
                    )


                    if new_chunks.empty:

                        st.warning(
                            f"No chunks generated from {uploaded_file.name}."
                        )

                        continue


                    # Make chunk IDs unique

                    new_chunks["chunk_id"] = (
                        "personal::"
                        + uploaded_file.name
                        + "::"
                        + new_chunks["chunk_id"].astype(str)
                    )


                    # Add chunks to session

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


                    st.success(
                        f"{uploaded_file.name} processed successfully!"
                    )


            except Exception as e:

                st.error(
                    f"Error processing {uploaded_file.name}: {e}"
                )


            finally:

                if temp_path and os.path.exists(temp_path):

                    os.remove(temp_path)


    # ----------------------------------------------
    # PERSONAL CORPUS
    # ----------------------------------------------

    corpus = st.session_state.uploaded_chunks.copy()


    # Show uploaded documents

    if st.session_state.processed_files:

        st.subheader("Your Uploaded Documents")

        for filename in st.session_state.processed_files:

            st.write(f"📄 {filename}")


    if corpus.empty:

        st.warning(
            "No documents uploaded yet. "
            "Please upload at least one PDF to continue."
        )

        st.stop()


# ==================================================
# 9. PREPARE DOCUMENT CORPUS
# ==================================================

corpus = corpus.drop_duplicates(
    subset=["chunk_id"]
).reset_index(drop=True)


if corpus.empty:

    st.warning("No document chunks are available.")
    st.stop()


# ==================================================
# 10. DOCUMENT INFORMATION
# ==================================================

st.divider()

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
# 11. CREATE CORPUS FINGERPRINT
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
# 12. BUILD SESSION-SPECIFIC RAG PIPELINE
# ==================================================

if (
    st.session_state.rag is None
    or st.session_state.rag_fingerprint != corpus_hash
):

    try:

        with st.spinner(
            "Initializing AI models and retrieval system..."
        ):

            embedding_model = load_embedding_model()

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


            # Store in current user session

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

    placeholder = (
        "Example: What is the eligibility "
        "for UGC scholarship?"
    )

else:

    placeholder = (
        "Ask a question about your uploaded PDF documents..."
    )


question = st.text_area(
    "Enter your question in Bangla or English:",
    placeholder=placeholder,
    height=100
)


if st.button(
    "Generate Answer",
    type="primary"
):

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        with st.spinner(
            "Searching documents and generating answer..."
        ):

            try:

                result = rag.ask(question)


                # ----------------------------------
                # DISPLAY ANSWER
                # ----------------------------------

                st.subheader("📝 Generated Answer")

                st.write(result["answer"])


                # ----------------------------------
                # DISPLAY SOURCES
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
    <div style="text-align:center;">

    **BanglaDoc AI**

    Bilingual Document Intelligence System

    Built using Hybrid Retrieval, Reranking and RAG.

    </div>
    """,
    unsafe_allow_html=True
)
