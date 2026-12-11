import io
import os
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Use isolated temporary database & storage for tests
_test_dir = tempfile.TemporaryDirectory()
os.environ["DATABASE_URL"] = f"sqlite:///{Path(_test_dir.name) / 'test.db'}"
os.environ["GROQ_API_KEY"] = ""

from app.config import settings  # noqa: E402
from app.database import init_db  # noqa: E402
from app.main import app  # noqa: E402

settings.datasets_dir = Path(_test_dir.name) / "datasets"
settings.models_dir = Path(_test_dir.name) / "models"
settings.datasets_dir.mkdir(parents=True, exist_ok=True)
settings.models_dir.mkdir(parents=True, exist_ok=True)
init_db()

client = TestClient(app)

SAMPLE_CSV = (
    "hours,attendance,mode,passed\n"
    "2.0,70,Online,No\n"
    "6.0,90,Hybrid,Yes\n"
    "4.5,82,In-Person,Yes\n"
    "1.5,60,Online,No\n"
    "7.0,,In-Person,Yes\n"
    "3.0,72,Hybrid,No\n"
    "5.5,88,Online,Yes\n"
    "8.0,96,In-Person,Yes\n"
    "2.0,70,Online,No\n"
    "6.5,91,Hybrid,Yes\n"
)

REGRESSION_CSV = (
    "sqft,bedrooms,price\n"
    "1000,2,50.0\n"
    "1500,3,75.0\n"
    "2000,3,100.0\n"
    "2500,4,125.0\n"
    "1200,2,60.0\n"
    "1800,3,90.0\n"
    "2200,4,110.0\n"
    "900,1,45.0\n"
)


def test_health_check():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["groq_configured"] is False


def test_dataset_upload_and_preview():
    resp = client.post(
        "/api/datasets/upload",
        files={"file": ("study.csv", io.BytesIO(SAMPLE_CSV.encode()), "text/csv")},
    )
    assert resp.status_code == 200
    meta = resp.json()
    assert meta["rows"] == 10
    assert meta["columns"] == 4
    assert meta["missing_values"] == 1
    assert meta["duplicate_rows"] == 1

    preview = client.get(f"/api/datasets/{meta['id']}/preview")
    assert preview.status_code == 200
    p_data = preview.json()
    assert len(p_data["preview_rows"]) == 10
    assert "hours" in p_data["statistical_summary"]


def test_invalid_file_upload_rejected():
    resp = client.post(
        "/api/datasets/upload",
        files={"file": ("malware.py", io.BytesIO(b"print('hi')"), "text/x-python")},
    )
    assert resp.status_code == 400
    assert "CSV" in resp.json()["detail"]

    empty_resp = client.post(
        "/api/datasets/upload",
        files={"file": ("empty.csv", io.BytesIO(b""), "text/csv")},
    )
    assert empty_resp.status_code == 400


def test_preprocessing_missing_values_and_duplicates():
    upload = client.post(
        "/api/datasets/upload",
        files={"file": ("raw.csv", io.BytesIO(SAMPLE_CSV.encode()), "text/csv")},
    ).json()

    resp = client.post(
        f"/api/datasets/{upload['id']}/preprocess",
        json={
            "missing_strategy": "mean",
            "remove_duplicates": True,
            "scaling": "standard",
            "encoding": "onehot",
            "target_column": "passed",
            "test_size": 0.2,
            "random_state": 42,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["before"]["missing_values"] == 1
    assert data["before"]["duplicate_rows"] == 1
    assert data["after"]["missing_values"] == 0
    assert data["after"]["duplicate_rows"] == 0
    assert data["after"]["rows"] == 9


def test_train_and_evaluate_classification_regression_clustering():
    # Classification
    cls_ds = client.post(
        "/api/datasets/upload",
        files={"file": ("cls.csv", io.BytesIO(SAMPLE_CSV.encode()), "text/csv")},
    ).json()

    train_cls = client.post(
        "/api/models/train",
        json={
            "dataset_id": cls_ds["id"],
            "problem_type": "classification",
            "algorithm": "random_forest",
            "target_column": "passed",
            "feature_columns": ["hours", "attendance", "mode"],
            "test_size": 0.2,
            "random_state": 42,
            "hyperparameters": {"n_estimators": 20},
        },
    )
    assert train_cls.status_code == 200
    cls_res = train_cls.json()
    assert "accuracy" in cls_res["metrics"]
    assert "confusion_matrix" in cls_res["metrics"]

    eval_cls = client.get(f"/api/models/{cls_res['experiment_id']}/evaluate")
    assert eval_cls.status_code == 200
    assert eval_cls.json()["experiment_id"] == cls_res["experiment_id"]

    # Regression
    reg_ds = client.post(
        "/api/datasets/upload",
        files={"file": ("reg.csv", io.BytesIO(REGRESSION_CSV.encode()), "text/csv")},
    ).json()

    train_reg = client.post(
        "/api/models/train",
        json={
            "dataset_id": reg_ds["id"],
            "problem_type": "regression",
            "algorithm": "linear_regression",
            "target_column": "price",
            "feature_columns": ["sqft", "bedrooms"],
            "test_size": 0.25,
            "random_state": 42,
        },
    )
    assert train_reg.status_code == 200
    reg_res = train_reg.json()
    assert "r2_score" in reg_res["metrics"]
    assert "rmse" in reg_res["metrics"]

    # Clustering
    train_km = client.post(
        "/api/models/train",
        json={
            "dataset_id": reg_ds["id"],
            "problem_type": "clustering",
            "algorithm": "kmeans",
            "feature_columns": ["sqft", "bedrooms"],
            "hyperparameters": {"n_clusters": 2},
        },
    )
    assert train_km.status_code == 200
    km_res = train_km.json()
    assert "silhouette_score" in km_res["metrics"]
    assert len(km_res["metrics"]["cluster_distribution"]) == 2

    # Experiment storage & overview
    exps = client.get("/api/experiments").json()
    assert len(exps) >= 3
    overview = client.get("/api/overview").json()
    assert overview["total_experiments"] >= 3


def test_invalid_ml_inputs():
    ds = client.post(
        "/api/datasets/upload",
        files={"file": ("cls2.csv", io.BytesIO(SAMPLE_CSV.encode()), "text/csv")},
    ).json()

    # Incompatible algorithm for classification
    bad_alg = client.post(
        "/api/models/train",
        json={
            "dataset_id": ds["id"],
            "problem_type": "classification",
            "algorithm": "linear_regression",
            "target_column": "passed",
            "feature_columns": ["hours"],
        },
    )
    assert bad_alg.status_code == 400

    # Nonexistent dataset
    bad_ds = client.post(
        "/api/models/train",
        json={
            "dataset_id": "nonexistent-id",
            "problem_type": "classification",
            "algorithm": "random_forest",
            "target_column": "passed",
            "feature_columns": ["hours"],
        },
    )
    assert bad_ds.status_code == 404


def test_chat_unconfigured_fallback():
    resp = client.post("/api/chat", json={"message": "What is Random Forest?", "history": []})
    assert resp.status_code == 200
    data = resp.json()
    assert data["configured"] is False
    assert "GROQ_API_KEY" in data["reply"]


def test_ml_cv_tuning_roc_auc_and_outliers():
    reg_ds = client.post(
        "/api/datasets/upload",
        files={"file": ("reg_cv.csv", io.BytesIO(REGRESSION_CSV.encode()), "text/csv")},
    ).json()
    preview = client.get(f"/api/datasets/{reg_ds['id']}/preview").json()
    assert "outliers" in preview
    assert "correlation_matrix" in preview
    assert "sqft" in preview["correlation_matrix"]

    cls_ds = client.post(
        "/api/datasets/upload",
        files={"file": ("cls_cv.csv", io.BytesIO(SAMPLE_CSV.encode()), "text/csv")},
    ).json()
    train_res = client.post(
        "/api/models/train",
        json={
            "dataset_id": cls_ds["id"],
            "problem_type": "classification",
            "algorithm": "logistic_regression",
            "target_column": "passed",
            "feature_columns": ["hours", "attendance", "mode"],
            "test_size": 0.2,
            "random_state": 42,
            "enable_cv": True,
            "enable_tuning": True,
            "feature_selection_k": 3,
        },
    )
    assert train_res.status_code == 200
    metrics = train_res.json()["metrics"]
    assert "cv_mean" in metrics
    assert "best_params" in metrics
    assert "roc_auc" in metrics


def test_rag_upload_index_retrieval_and_abstention():
    kb_path = Path(__file__).resolve().parent.parent.parent / "sample_datasets" / "klu_knowledge_base.csv"
    with open(kb_path, "rb") as f:
        up = client.post("/api/rag/upload", files={"file": ("klu_kb.csv", f, "text/csv")})
    assert up.status_code == 200
    ds_id = up.json()["id"]

    # Direct factual & paraphrased queries should retrieve matching IDs above threshold
    in_domain_cases = [
        ("Is the INR 5,000 hostel registration fee at KL University refundable?", "KLEF_C049"),
        ("What was the highest domestic and international CTC at KL University in 2024-25?", "KLEF_C003"),
        ("How many books can a regular 2nd year B.Tech student borrow from the KLU library?", "KLEF_C055"),
        ("Which Japanese employers have hired KLU graduates?", "KLEF_C035"),
        ("What is the annual tuition for self-sponsored international students in B.Tech CSE at KLEF?", "KLEF_C043"),
    ]
    for q, expected_id in in_domain_cases:
        res = client.post(
            "/api/rag/query",
            json={"dataset_id": ds_id, "question": q, "top_k": 3, "similarity_threshold": 0.50},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["abstained"] is False
        assert body["top_score"] >= 0.50
        retrieved_ids = [r["row_id"] for r in body["retrieved"]]
        assert expected_id in retrieved_ids

    # Out-of-dataset trap & unrelated questions must trigger Stage 1 abstention
    trap_cases = [
        "What is the exact Wi-Fi bandwidth speed inside the Tulip Girls Hostel at KLU?",
        "How many offers did OpenAI make during KL University's 2026 campus drive?",
        "What is the exact hostel mess menu for Tuesday lunch at Vaddeswaram boys hostel?",
        "Who won the FIFA World Cup in 2022?",
        "What is the recipe for chocolate chip cookies?",
    ]
    for q in trap_cases:
        res = client.post(
            "/api/rag/query",
            json={"dataset_id": ds_id, "question": q, "top_k": 3, "similarity_threshold": 0.50},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["abstained"] is True
        assert body["answer"] == "I could not find this information in the provided dataset."
