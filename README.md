# BanglaDoc AI 🇧🇩

### Bilingual AI-Powered Document Intelligence System using Retrieval-Augmented Generation (RAG)

BanglaDoc AI is a bilingual (Bangla and English) document question-answering system that enables users to extract information and ask natural language questions from PDF documents.

It combines hybrid information retrieval, semantic search, reranking, and Large Language Models (LLMs) to generate context-aware answers grounded in the provided documents, with document and page-level source references.

🔗 **Live Demo:** https://bangladoc-ai-krykrjqpvhacxdcxjsf3no.streamlit.app/

💻 **GitHub Repository:** https://github.com/souroviakter689/BanglaDoc-AI

---
## 🖥️ Application Screenshots

### Home Page
![BanglaDoc AI Home Page](screenshots/Home.png)

### Demo Question Answering
![Demo Question Answering](screenshots/demo-qa.png)

### Custom PDF Upload
![Custom PDF Upload](screenshots/custom-upload.png)

## 🚀 Key Features

- **Bilingual Question Answering:** Ask questions in Bangla or English.
- **PDF Document Processing:** Extract text from PDF documents using PyMuPDF.
- **Bengali OCR Support:** Uses Tesseract OCR as a fallback for scanned PDFs.
- **Intelligent Text Chunking:** Sentence-aware chunking with overlapping context.
- **Semantic Search:** Uses BAAI/bge-m3 embeddings to understand document meaning.
- **Hybrid Retrieval:** Combines FAISS vector search and BM25 keyword search.
- **Reciprocal Rank Fusion (RRF):** Combines results from multiple retrieval methods.
- **Neural Reranking:** Uses BAAI/bge-reranker-v2-m3 to improve retrieval relevance.
- **Grounded Answer Generation:** Uses Google's Gemini API to generate answers based on retrieved document context.
- **Source Attribution:** Provides document names and page references for generated answers.
- **Hallucination Control:** Returns a not-found response when the requested information is not available in the provided documents.
- **Custom PDF Upload:** Users can upload their own PDF documents and ask questions about them.

---

## 🏗️ System Architecture

The system follows a Retrieval-Augmented Generation (RAG) pipeline.

```text
                  USER
                    |
                    v
             Streamlit Interface
                    |
                    v
             PDF Document Input
                    |
                    v
          Text Extraction (PyMuPDF)
                    |
             OCR Fallback
          (Tesseract: ben + eng)
                    |
                    v
             Text Chunking
                    |
                    v
          Embedding Generation
              (BGE-M3)
                    |
                    v
             Hybrid Retrieval
              /          \
             /            \
       FAISS Search      BM25 Search
             \            /
              \          /
                    |
                    v
          Reciprocal Rank Fusion
                    |
                    v
             Neural Reranking
          (BGE Reranker v2-m3)
                    |
                    v
           Relevant Context
                    |
                    v
          Gemini Answer Generation
                    |
                    v
       Answer + Document/Page Sources
```

---

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| PDF Text Extraction | PyMuPDF |
| OCR | Tesseract OCR |
| Text Processing | Custom Sentence-Aware Chunking |
| Embedding Model | BAAI/bge-m3 |
| Vector Database | FAISS |
| Keyword Retrieval | BM25 |
| Ranking Fusion | Reciprocal Rank Fusion (RRF) |
| Reranking Model | BAAI/bge-reranker-v2-m3 |
| LLM | Google Gemini API |
| Data Processing | Pandas, NumPy |
| Deployment | Streamlit Community Cloud |

---

## 📂 Project Structure

```text
BanglaDoc-AI/
│
├── app.py
├── requirements.txt
├── packages.txt
├── .env.example
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── document_processor.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── retrieval.py
│   ├── reranker.py
│   └── rag_pipeline.py
│
├── data/
│   ├── pdfs/
│   ├── chunks.csv
│   └── extracted_documents.json
│
└── evaluation/
    ├── evaluation_dataset_v1.csv
    ├── corrected_relevance_labels.csv
    ├── final_answer_evaluation.csv
    ├── answer_generation_evaluation.csv
    ├── corrected_reranking_evaluation.csv
    └── corrected_average_metrics.csv
```

---

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/souroviakter689/BanglaDoc-AI.git

cd BanglaDoc-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux/macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Tesseract OCR must also be installed on your system, with Bengali and English language data available.

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

Replace the placeholder with your own Gemini API key.

**Important:** Never upload your actual API key or `.env` file to GitHub.

### 5. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 📊 Evaluation

The retrieval pipeline was evaluated using a manually prepared and corrected evaluation dataset.

### Retrieval Performance

Preliminary evaluation results from 15 questions:

| Metric | Hybrid Retrieval | Hybrid + Reranking |
|---|---:|---:|
| Hit@1 | 80.00% | 93.33% |
| Hit@3 | 86.67% | 100.00% |
| Hit@5 | 86.67% | 100.00% |
| Precision@5 | 18.67% | 22.67% |
| Recall@5 | 86.67% | 100.00% |
| MRR | 82.22% | 96.67% |

### Answer Generation Evaluation

Initial manual evaluation:

- Correct: 10
- Partially Correct: 4
- Pending Verification: 1
- Incorrect: 0

These are preliminary results from a small evaluation dataset, not a large-scale benchmark. Further evaluation is needed to establish generalization and reliability.

---

## 🔒 Privacy and Data Handling

- Demo documents are included in the public repository.
- Uploaded documents are processed within the user's Streamlit session.
- Uploaded document chunks are maintained in session state and are not designed as permanent storage.
- The application does not currently implement user authentication or persistent private document storage.

Users should avoid uploading confidential or sensitive documents.

---

## 🔮 Future Improvements

- Expand the Bangla document evaluation dataset.
- Improve OCR performance for complex Bengali documents.
- Evaluate retrieval and answer quality on larger datasets.
- Add document-level access control and authentication.
- Improve answer faithfulness and citation accuracy.
- Support additional document formats.
- Optimize inference speed and deployment efficiency.

---

## 👩‍💻 Author

**Sourovi Akter Purnima**

Computer Science and Engineering Student  
AI/ML | Natural Language Processing | Computer Vision | Data Analytics

- **GitHub:** https://github.com/souroviakter689

---

## ⭐ Acknowledgements

This project uses open-source tools and pretrained models, including:

- [BAAI BGE-M3](https://huggingface.co/BAAI/bge-m3)
- [BAAI BGE Reranker v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)
- [FAISS](https://github.com/facebookresearch/faiss)
- [Streamlit](https://streamlit.io/)
- [Google Gemini API](https://ai.google.dev/)

---

**BanglaDoc AI — Making Bangla and English document intelligence more accessible through AI.**
