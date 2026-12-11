import json
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from fastapi import HTTPException
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sqlalchemy.orm import Session

from app.config import settings
from app.models.experiment import Experiment
from app.schemas.ml import TrainModelRequest, TrainModelResponse
from app.services.dataset_service import get_dataset_record, load_dataframe


CLASSIFICATION_ALGOS = {
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "knn",
    "svm",
}
REGRESSION_ALGOS = {
    "linear_regression",
    "decision_tree",
    "random_forest",
    "knn",
    "svm",
}
CLUSTERING_ALGOS = {"kmeans"}


def _validate_request(df: pd.DataFrame, req: TrainModelRequest) -> None:
    for col in req.feature_columns:
        if col not in df.columns:
            raise HTTPException(status_code=400, detail=f"Feature column '{col}' not found in dataset.")

    if req.problem_type in ("classification", "regression"):
        if not req.target_column:
            raise HTTPException(
                status_code=400,
                detail=f"Target column is required for {req.problem_type}.",
            )
        if req.target_column not in df.columns:
            raise HTTPException(
                status_code=400,
                detail=f"Target column '{req.target_column}' not found in dataset.",
            )
        if req.target_column in req.feature_columns:
            raise HTTPException(
                status_code=400,
                detail="Target column cannot also be included in feature columns.",
            )

    if req.problem_type == "classification" and req.algorithm not in CLASSIFICATION_ALGOS:
        raise HTTPException(
            status_code=400,
            detail=f"Algorithm '{req.algorithm}' is not valid for classification.",
        )
    if req.problem_type == "regression" and req.algorithm not in REGRESSION_ALGOS:
        raise HTTPException(
            status_code=400,
            detail=f"Algorithm '{req.algorithm}' is not valid for regression.",
        )
    if req.problem_type == "clustering" and req.algorithm not in CLUSTERING_ALGOS:
        raise HTTPException(
            status_code=400,
            detail=f"Algorithm '{req.algorithm}' is not valid for clustering. Use 'kmeans'.",
        )

    if len(df) < 6:
        raise HTTPException(
            status_code=400,
            detail="Dataset must have at least 6 rows to train and evaluate a model.",
        )


def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    transformers = []
    if numeric_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            )
        )
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_cols,
            )
        )

    return ColumnTransformer(transformers=transformers, remainder="drop")


def _build_estimator(
    problem_type: str,
    algorithm: str,
    hyperparams: Dict[str, Any],
    random_state: int,
    n_samples: int,
) -> Any:
    if problem_type == "classification":
        if algorithm == "logistic_regression":
            c_val = float(hyperparams.get("C", 1.0))
            return LogisticRegression(C=c_val, max_iter=1000, random_state=random_state)
        if algorithm == "decision_tree":
            max_depth = hyperparams.get("max_depth")
            return DecisionTreeClassifier(
                max_depth=int(max_depth) if max_depth else None, random_state=random_state
            )
        if algorithm == "random_forest":
            n_est = int(hyperparams.get("n_estimators", 100))
            max_depth = hyperparams.get("max_depth")
            return RandomForestClassifier(
                n_estimators=n_est,
                max_depth=int(max_depth) if max_depth else None,
                random_state=random_state,
            )
        if algorithm == "knn":
            k = min(int(hyperparams.get("n_neighbors", 5)), max(1, n_samples - 1))
            return KNeighborsClassifier(n_neighbors=k)
        if algorithm == "svm":
            c_val = float(hyperparams.get("C", 1.0))
            kernel = str(hyperparams.get("kernel", "rbf"))
            return SVC(C=c_val, kernel=kernel, probability=True, random_state=random_state)

    if problem_type == "regression":
        if algorithm == "linear_regression":
            return LinearRegression()
        if algorithm == "decision_tree":
            max_depth = hyperparams.get("max_depth")
            return DecisionTreeRegressor(
                max_depth=int(max_depth) if max_depth else None, random_state=random_state
            )
        if algorithm == "random_forest":
            n_est = int(hyperparams.get("n_estimators", 100))
            max_depth = hyperparams.get("max_depth")
            return RandomForestRegressor(
                n_estimators=n_est,
                max_depth=int(max_depth) if max_depth else None,
                random_state=random_state,
            )
        if algorithm == "knn":
            k = min(int(hyperparams.get("n_neighbors", 5)), max(1, n_samples - 1))
            return KNeighborsRegressor(n_neighbors=k)
        if algorithm == "svm":
            c_val = float(hyperparams.get("C", 1.0))
            kernel = str(hyperparams.get("kernel", "rbf"))
            return SVR(C=c_val, kernel=kernel)

    if problem_type == "clustering" and algorithm == "kmeans":
        n_clusters = int(hyperparams.get("n_clusters", 3))
        if n_clusters < 2 or n_clusters >= n_samples:
            raise HTTPException(
                status_code=400,
                detail=f"n_clusters ({n_clusters}) must be between 2 and {n_samples - 1}.",
            )
        return KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto")

    raise HTTPException(status_code=400, detail="Unsupported algorithm configuration.")


def _extract_feature_importances(
    pipeline: Pipeline, feature_names_fallback: List[str]
) -> Optional[List[Dict[str, Any]]]:
    try:
        preprocessor = pipeline.named_steps["preprocessor"]
        model = pipeline.named_steps["model"]
        if hasattr(preprocessor, "get_feature_names_out"):
            names = [
                n.replace("num__", "").replace("cat__", "")
                for n in preprocessor.get_feature_names_out()
            ]
        else:
            names = feature_names_fallback

        importances = None
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        elif hasattr(model, "coef_"):
            coef = np.asarray(model.coef_)
            importances = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)

        if importances is None:
            return None

        items = [
            {"feature": str(name), "importance": round(float(val), 4)}
            for name, val in zip(names, importances)
        ]
        items.sort(key=lambda x: x["importance"], reverse=True)
        return items[:12]
    except Exception:
        return None


def train_and_evaluate(db: Session, req: TrainModelRequest) -> TrainModelResponse:
    record = get_dataset_record(db, req.dataset_id)
    df = load_dataframe(record)
    _validate_request(df, req)

    X = df[req.feature_columns].copy()
    for col in X.columns:
        if X[col].isna().all():
            raise HTTPException(
                status_code=400,
                detail=f"Feature column '{col}' contains only missing values.",
            )

    experiment_id = str(uuid.uuid4())
    model_path = (settings.models_dir / f"{experiment_id}.joblib").resolve()
    preprocessor = _build_preprocessor(X)

    start_time = time.perf_counter()

    if req.problem_type == "clustering":
        estimator = _build_estimator(
            req.problem_type,
            req.algorithm,
            req.hyperparameters,
            req.random_state,
            len(X),
        )
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])
        X_transformed = preprocessor.fit_transform(X)
        labels = estimator.fit_predict(X_transformed)
        pipeline.named_steps["preprocessor"] = preprocessor
        pipeline.named_steps["model"] = estimator

        unique_labels = np.unique(labels)
        sil_score: Optional[float] = None
        if 1 < len(unique_labels) < len(X):
            sil_score = round(float(silhouette_score(X_transformed, labels)), 4)

        counts = pd.Series(labels).value_counts().sort_index()
        cluster_distribution = [
            {"cluster": f"Cluster {int(k)}", "count": int(v)} for k, v in counts.items()
        ]

        # 2D projection for scatter chart
        if X_transformed.shape[1] >= 2:
            coords = PCA(n_components=2, random_state=req.random_state).fit_transform(X_transformed)
        else:
            coords = np.column_stack([X_transformed[:, 0], np.zeros(len(X_transformed))])

        cluster_scatter = [
            {
                "x": round(float(coords[i, 0]), 4),
                "y": round(float(coords[i, 1]), 4),
                "cluster": f"Cluster {int(labels[i])}",
            }
            for i in range(min(len(coords), 200))
        ]

        metrics: Dict[str, Any] = {
            "silhouette_score": sil_score,
            "inertia": round(float(estimator.inertia_), 4),
            "n_clusters": int(estimator.n_clusters),
            "cluster_distribution": cluster_distribution,
            "cluster_scatter": cluster_scatter,
        }
        primary_metric_name = "silhouette_score"
        primary_score = sil_score
        train_samples = len(X)
        test_samples = 0

    else:
        assert req.target_column is not None
        clean_mask = df[req.target_column].notna()
        X = X.loc[clean_mask].reset_index(drop=True)
        y_raw = df.loc[clean_mask, req.target_column].reset_index(drop=True)

        if len(X) < 6:
            raise HTTPException(
                status_code=400,
                detail="Fewer than 6 valid rows remain after dropping missing target values.",
            )

        if req.problem_type == "classification":
            if y_raw.nunique() < 2:
                raise HTTPException(
                    status_code=400,
                    detail="Classification requires at least 2 distinct target classes.",
                )
            label_encoder = LabelEncoder()
            y = label_encoder.fit_transform(y_raw.astype(str))
            class_labels = [str(c) for c in label_encoder.classes_]

            stratify_arg = y if np.min(np.bincount(y)) >= 2 else None
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=req.test_size,
                random_state=req.random_state,
                stratify=stratify_arg,
            )

            estimator = _build_estimator(
                req.problem_type,
                req.algorithm,
                req.hyperparameters,
                req.random_state,
                len(X_train),
            )
            pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)

            acc = round(float(accuracy_score(y_test, y_pred)), 4)
            prec = round(float(precision_score(y_test, y_pred, average="weighted", zero_division=0)), 4)
            rec = round(float(recall_score(y_test, y_pred, average="weighted", zero_division=0)), 4)
            f1 = round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4)

            cm = confusion_matrix(y_test, y_pred).tolist()
            report = classification_report(
                y_test,
                y_pred,
                target_names=class_labels if len(class_labels) == len(np.unique(y)) else None,
                output_dict=True,
                zero_division=0,
            )
            metrics = {
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1_score": f1,
                "confusion_matrix": cm,
                "labels": class_labels,
                "classification_report": report,
                "feature_importances": _extract_feature_importances(pipeline, req.feature_columns),
            }
            primary_metric_name = "accuracy"
            primary_score = acc
            train_samples = len(X_train)
            test_samples = len(X_test)

        else:
            # Regression
            if not pd.api.types.is_numeric_dtype(y_raw):
                try:
                    y = pd.to_numeric(y_raw)
                except Exception as exc:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Regression requires a numeric target column; '{req.target_column}' is non-numeric.",
                    ) from exc
            else:
                y = y_raw.astype(float)

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=req.test_size, random_state=req.random_state
            )

            estimator = _build_estimator(
                req.problem_type,
                req.algorithm,
                req.hyperparameters,
                req.random_state,
                len(X_train),
            )
            pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)

            mae = round(float(mean_absolute_error(y_test, y_pred)), 4)
            mse = round(float(mean_squared_error(y_test, y_pred)), 4)
            rmse = round(float(np.sqrt(mse)), 4)
            r2 = round(float(r2_score(y_test, y_pred)), 4)

            actual_vs_predicted = [
                {
                    "sample": i + 1,
                    "actual": round(float(a), 4),
                    "predicted": round(float(p), 4),
                    "residual": round(float(a - p), 4),
                }
                for i, (a, p) in enumerate(zip(y_test.iloc[:50], y_pred[:50]))
            ]

            metrics = {
                "mae": mae,
                "mse": mse,
                "rmse": rmse,
                "r2_score": r2,
                "actual_vs_predicted": actual_vs_predicted,
                "feature_importances": _extract_feature_importances(pipeline, req.feature_columns),
            }
            primary_metric_name = "r2_score"
            primary_score = r2
            train_samples = len(X_train)
            test_samples = len(X_test)

    duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
    joblib.dump(pipeline, model_path)

    exp = Experiment(
        id=experiment_id,
        dataset_id=record.id,
        dataset_name=record.name,
        problem_type=req.problem_type,
        algorithm=req.algorithm,
        target_column=req.target_column,
        feature_columns_json=json.dumps(req.feature_columns),
        test_size=req.test_size,
        random_state=req.random_state,
        hyperparameters_json=json.dumps(req.hyperparameters),
        metrics_json=json.dumps(metrics),
        primary_score=primary_score,
        primary_metric_name=primary_metric_name,
        training_duration_ms=duration_ms,
        model_path=str(model_path),
    )
    db.add(exp)
    db.commit()

    return TrainModelResponse(
        experiment_id=experiment_id,
        dataset_id=record.id,
        dataset_name=record.name,
        problem_type=req.problem_type,
        algorithm=req.algorithm,
        target_column=req.target_column,
        feature_columns=req.feature_columns,
        metrics=metrics,
        primary_metric_name=primary_metric_name,
        primary_score=primary_score,
        training_duration_ms=duration_ms,
        train_samples=train_samples,
        test_samples=test_samples,
    )
