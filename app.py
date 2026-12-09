import os
import hashlib
import tempfile
from pathlib import Path
from urllib.parse import quote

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
        "Gemini API key is missing. Please configure "
        "GEMINI_API_KEY in Streamlit Cloud Secrets."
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
# 4. LOAD DEMO DOCUMENT CHUNKS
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
    st.session_state.processed_files = {}
