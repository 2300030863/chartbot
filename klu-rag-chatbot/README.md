# KL University (KLEF) Grounded RAG Chatbot

A strictly grounded Retrieval-Augmented Generation (RAG) assistant for **KL University (KLEF)** built with **FAISS (`IndexFlatIP`)**, **SentenceTransformers (`all-MiniLM-L6-v2`)**, **Groq LLM**, and **Streamlit**.

---

## Architecture

```mermaid
flowchart LR
    U["User Query / CSV Upload"] --> UI["Streamlit UI (app.py)"]
    UI --> E["SentenceTransformer (all-MiniLM-L6-v2, L2-Normalized)"]
    E --> F["FAISS IndexFlatIP (Exact Cosine Similarity)"]
    F --> G1{"Gate 1: Top-1 Score >= Threshold (0.50)?"}
    G1 -- No --> A["Abstain: I could not find this information in the provided dataset."]
    G1 -- Yes --> G2["Gate 2: Groq LLM (temperature=0.0, Strict Context Prompt)"]
    G2 --> R["Grounded Answer + Source Citations & Scores"]
```

---

## Key Features

1. **Clean Preprocessing (`rag_engine.py`)**:
   - Loads `klu_canonical_63.csv` with Pandas, handles missing values and duplicates, and builds/uses `searchable_chunk`.
   - Supports custom `.csv` and `.json` uploads from the UI.
2. **Exact Cosine Similarity (`FAISS IndexFlatIP`)**:
   - Encodes documents and queries using `all-MiniLM-L6-v2` with `normalize_embeddings=True` and caches the FAISS index by dataset signature.
3. **Two-Stage Abstention Guardrail**:
   - **Stage 1 (Similarity Gate)**: Bypasses the LLM if Top-1 cosine similarity `< similarity_threshold` (default `0.50`).
   - **Stage 2 (Strict System Prompt)**: Calls Groq at `temperature=0.0` with strict instructions to cite only retrieved context, respect Programme Applicability, Verification Status, and Notes, and abstain if unsupported.
4. **Multi-Tab Streamlit App (`app.py`)**:
   - **Tab 1 — Chat Assistant**: Chat history, sidebar API key & model selector (`openai/gpt-oss-120b`, `llama-3.3-70b-versatile`, `llama-3.1-8b-instant`), `top_k` and threshold sliders, Category & Programme metadata filters, and expandable source citations with clickable URLs.
   - **Tab 2 — Evaluation Benchmark**: Evaluates `eval_set_cleaned.csv` (or built-in benchmark) for Top-1 Retrieval Accuracy and Trap Abstention Rate.

---

## Setup & Running

### 1. Create Virtual Environment & Install Dependencies

```bash
cd klu-rag-chatbot
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure `GROQ_API_KEY`

Set `GROQ_API_KEY` as an environment variable (or enter it in the Streamlit sidebar):

```powershell
$env:GROQ_API_KEY="your_groq_api_key_here"
```

### 3. Launch the Streamlit App

```bash
streamlit run app.py
```

### 4. Run Verification Tests

```bash
python run_tests.py
python -m py_compile rag_engine.py app.py run_tests.py
```
