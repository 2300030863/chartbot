# SimplyFI AI/ML Intelligence Dashboard

An interactive, full-stack AI/ML learning and experimentation platform built as an internship submission project for **SimplyFI Softech India Pvt. Ltd.** (Role: **AI/ML Trainee**, Location: **Whitefield, Bangalore**).

It demonstrates practical engineering with **Python, NumPy, Pandas, Scikit-learn, FastAPI, SQLite, React, TypeScript, Tailwind CSS, and Recharts**.

---

## Architecture Diagram

```mermaid
flowchart LR
    U["User Browser (React + Vite + TS + Tailwind + Recharts)"] -->|REST JSON / Multipart CSV| F["FastAPI Backend"]
    F --> D["Pandas & Preprocessing Engine"]
    F --> M["Scikit-learn & Joblib ML Pipeline"]
    F --> S["SQLite Database (Datasets & Experiments)"]
    F -->|Optional Server-Side API Key| G["Groq LLM API"]
    D --> ST["Local CSV Storage"]
    M --> MD["Saved .joblib Models"]
```

---

## Key Features

1. **Overview Dashboard**: Live KPIs (datasets processed, experiments run, best classifier accuracy, average training duration), activity & model comparison charts, and recent experiments from SQLite.
2. **Dataset Explorer**: CSV upload with type/size validation, KLU dataset loaders, missing value & duplicate detection, **1.5×IQR outlier detection**, **Pearson correlation matrix**, column schema, `df.describe(include="all")` summary, preview table, and CSV download.
3. **Data Preprocessing**: Missing value handling (drop, mean, median, mode), duplicate removal, `StandardScaler` / `MinMaxScaler`, `LabelEncoder` / One-Hot Encoding, train/test split verification, and before-and-after comparison.
4. **ML Model Lab**: Train real Scikit-learn models (**Linear Regression, Logistic Regression, Decision Tree, Random Forest, KNN, SVM, K-Means**) with leak-free `ColumnTransformer` pipelines (fitted strictly on `X_train`), **K-Fold Cross-Validation**, optional **`GridSearchCV` hyperparameter tuning**, and **`SelectKBest` feature selection**.
5. **Model Evaluation**: Classification (Accuracy, Precision, Recall, F1-score, **ROC-AUC**, **CV Score**, Confusion Matrix, Classification Report), Regression (MAE, MSE, RMSE, R², Actual vs Predicted chart), Clustering (Silhouette Score, Inertia, Cluster Distribution, 2D PCA Scatter), and Feature Importances.
6. **Data Visualization**: Interactive histograms, 2D scatter plots, and categorical frequency bar charts.
7. **Dataset-Grounded RAG & AI/ML Chat Assistant**:
   - **Dataset RAG Chat (FAISS + SentenceTransformers + Groq)**: Upload CSV/JSON datasets, embed records with `all-MiniLM-L6-v2` (`normalize_embeddings=True`), index in `FAISS IndexFlatIP`, filter by Category/Programme, and enforce a two-stage abstention guardrail (Similarity Gate + Strict System Prompt) returning `"I could not find this information in the provided dataset."` when unsupported.
   - **General AI/ML Chat**: Optional Groq-powered assistant with syntax-highlighted Python code blocks and active experiment context injection.
8. **Experiment History**: Persistent SQLite history with search/filtering and cross-model comparison charts.
9. **Documentation & Settings**: Built-in algorithm reference, dark/light theme toggle, and backend health diagnostics.

---

## Project Structure

```text
simplyfi-aiml-dashboard/
├── frontend/                   # React + Vite + TypeScript + Tailwind + Recharts
├── backend/
│   ├── app/
│   │   ├── ml/                 # Scikit-learn training & evaluation engine
│   │   ├── models/             # SQLAlchemy SQLite models
│   │   ├── routes/             # FastAPI REST endpoints
│   │   ├── schemas/            # Pydantic request/response schemas
│   │   ├── services/           # Dataset, preprocessing, experiment & Groq services
│   │   ├── config.py           # Environment configuration
│   │   ├── database.py         # SQLite engine & session management
│   │   └── main.py             # FastAPI application entrypoint
│   ├── tests/                  # Pytest integration & validation tests
│   └── requirements.txt
├── sample_datasets/            # Clearly labelled synthetic demo CSV datasets
├── screenshots/
├── .env.example
├── .gitignore
└── README.md
```

---

## Local Installation & Running

### 1. Environment Setup

Copy `.env.example` to `.env` in `simplyfi-aiml-dashboard/`:

```bash
cp .env.example .env
```

Optionally set `GROQ_API_KEY` in `.env` to enable the AI Chat Assistant.

### 2. Backend (FastAPI)

```bash
cd simplyfi-aiml-dashboard/backend
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

API docs will be available at `http://127.0.0.1:8000/docs`.

### 3. Frontend (React + Vite)

```bash
cd simplyfi-aiml-dashboard/frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

---

## Running Tests

### Backend (`pytest`)

```bash
cd simplyfi-aiml-dashboard/backend
python -m pytest -v
```

### Frontend (`tsc` + Vite production build)

```bash
cd simplyfi-aiml-dashboard/frontend
npm run build
```

---

## REST API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Backend health & Groq configuration status |
| `GET` | `/api/overview` | Aggregated KPIs, activity, and model comparison |
| `POST` | `/api/datasets/upload` | Upload & validate a CSV dataset |
| `POST` | `/api/datasets/sample/{filename}` | Load a synthetic demo CSV dataset |
| `GET` | `/api/datasets` | List uploaded & preprocessed datasets |
| `GET` | `/api/datasets/{id}/preview` | Preview rows, column types, and `describe()` stats |
| `GET` | `/api/datasets/{id}/download` | Download dataset CSV |
| `POST` | `/api/datasets/{id}/preprocess` | Run imputation, encoding, scaling, and split |
| `POST` | `/api/models/train` | Train & save a Scikit-learn model |
| `GET` | `/api/models/{id}/evaluate` | Retrieve evaluation metrics & charts data |
| `GET` | `/api/experiments` | List all saved experiments |
| `GET` | `/api/experiments/{id}` | Get full experiment details |
| `POST` | `/api/chat` | Send a prompt to the optional Groq AI assistant |
| `POST` | `/api/rag/upload` | Upload CSV/JSON dataset and build FAISS vector index |
| `POST` | `/api/rag/index/{id}` | Build/rebuild FAISS index for an existing dataset |
| `POST` | `/api/rag/query` | Run semantic search + two-stage grounded RAG query |

---

## GitHub Upload Instructions

```bash
cd simplyfi-aiml-dashboard
git init
git add .
git commit -m "Initial commit: SimplyFI AI/ML Intelligence Dashboard"
git branch -M main
git remote add origin <your-github-repo-url>
git push -u origin main
```

> **Security Note:** `.env`, `*.db`, and uploaded datasets/models are excluded via `.gitignore`. Never commit API keys or confidential data.

---

## Deployment Guide

- **Backend (Render / Railway / Fly.io):**
  - Root directory: `backend`
  - Build command: `pip install -r requirements.txt`
  - Start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
  - Set `CORS_ORIGINS` to your deployed frontend URL and optionally set `GROQ_API_KEY`.
- **Frontend (Vercel / Netlify):**
  - Root directory: `frontend`
  - Build command: `npm run build`
  - Output directory: `dist`
  - Set environment variable `VITE_API_BASE_URL=https://<your-backend-domain>/api`.
