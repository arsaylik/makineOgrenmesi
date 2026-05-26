from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import RANDOM_STATE


@dataclass
class TaskResult:
    """Tek bir hedef degisken icin egitim ve degerlendirme sonucunu tutar."""

    pipeline: Pipeline
    metrics: dict[str, float]
    cv_metrics: dict[str, dict[str, float]]
    classification_report: dict[str, dict[str, float]]
    y_test: pd.Series
    y_pred: np.ndarray
    y_proba: np.ndarray
    class_names: list[str]


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Sayisal ve kategorik sutunlar icin ortak on isleme hatti kurar."""

    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = [column for column in X.columns if column not in numeric_features]

    numeric_pipeline = Pipeline(
        steps=[
            # Sayisal alanlarda eksik veri olsa bile model akisi kirilmasin.
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            # Dense cikti kullaniliyor cunku Gradient Boosting gibi modeller sparse veri istemiyor.
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )


def build_classifier() -> RandomForestClassifier:
    """Ana model olarak kullanilan Random Forest siniflandiricisini dondurur."""

    return RandomForestClassifier(
        n_estimators=350,
        max_depth=14,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def build_gradient_boosting_classifier() -> GradientBoostingClassifier:
    """Tree tabanli alternatif model: Gradient Boosting."""

    return GradientBoostingClassifier(random_state=RANDOM_STATE)


def build_logistic_classifier(y: pd.Series) -> LogisticRegression:
    """
    Lojistik regresyonu goreve gore kurar.

    Binary problemde sigmoid, cok sinifli problemde multinomial + softmax mantigi kullanilir.
    """

    if y.nunique() == 2:
        return LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )

    return LogisticRegression(
        max_iter=2500,
        class_weight="balanced",
        solver="lbfgs",
        random_state=RANDOM_STATE,
    )


def get_candidate_estimators(y: pd.Series) -> dict[str, object]:
    """Model karsilastirmasinda kullanilacak aday tahmincileri dondurur."""

    return {
        "RandomForest": build_classifier(),
        "GradientBoosting": build_gradient_boosting_classifier(),
        "LogisticRegression": build_logistic_classifier(y),
    }


def build_pipeline(X: pd.DataFrame, estimator=None) -> Pipeline:
    """On isleme ve modeli tek bir pipeline icinde birlestirir."""

    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(X)),
            ("classifier", build_classifier() if estimator is None else estimator),
        ]
    )


def _metric_average(y: pd.Series) -> str:
    """Ikili ve cok sinifli metriklerde hangi ortalamanin kullanilacagini belirler."""

    return "binary" if y.nunique() == 2 else "macro"


def _get_scoring(y: pd.Series) -> dict[str, object]:
    """Cross-validation sirasinda kullanilacak skor nesnelerini uretir."""

    average = _metric_average(y)
    if average == "binary":
        positive_label = sorted(y.astype(str).unique().tolist())[-1]
        return {
            "accuracy": "accuracy",
            "precision": make_scorer(precision_score, pos_label=positive_label),
            "recall": make_scorer(recall_score, pos_label=positive_label),
            "f1": make_scorer(f1_score, pos_label=positive_label),
            "roc_auc": "roc_auc",
        }

    return {
        "accuracy": "accuracy",
        "precision": "precision_macro",
        "recall": "recall_macro",
        "f1": "f1_macro",
        "roc_auc": "roc_auc_ovr_weighted",
    }


def cross_validate_task(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    n_splits: int = 5,
    estimator=None,
) -> dict[str, dict[str, float]]:
    """Stratified K-Fold ile metriklerin ortalama ve standart sapmasini hesaplar."""

    pipeline = build_pipeline(X, estimator=estimator)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_validate(pipeline, X, y, cv=splitter, scoring=_get_scoring(y), n_jobs=1)

    summary: dict[str, dict[str, float]] = {}
    for metric_name, values in scores.items():
        if not metric_name.startswith("test_"):
            continue
        clean_name = metric_name.replace("test_", "")
        summary[clean_name] = {
            "mean": round(float(np.mean(values)), 4),
            "std": round(float(np.std(values)), 4),
        }
    return summary


def train_and_evaluate(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    *,
    n_splits: int = 5,
    estimator=None,
) -> TaskResult:
    """Verilen hedef icin modeli egitir, test eder ve cross-validation ozeti uretir."""

    pipeline = build_pipeline(X_train, estimator=estimator)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)
    class_names = list(pipeline.named_steps["classifier"].classes_)
    average = _metric_average(y_train)

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
    }

    if average == "binary":
        positive_class = class_names[1]
        metrics["precision"] = round(
            float(precision_score(y_test, y_pred, pos_label=positive_class, zero_division=0)),
            4,
        )
        metrics["recall"] = round(
            float(recall_score(y_test, y_pred, pos_label=positive_class, zero_division=0)),
            4,
        )
        metrics["f1"] = round(
            float(f1_score(y_test, y_pred, pos_label=positive_class, zero_division=0)),
            4,
        )
        y_binary = (y_test == positive_class).astype(int)
        metrics["roc_auc"] = round(float(roc_auc_score(y_binary, y_proba[:, 1])), 4)
    else:
        metrics["precision"] = round(
            float(precision_score(y_test, y_pred, average=average, zero_division=0)),
            4,
        )
        metrics["recall"] = round(
            float(recall_score(y_test, y_pred, average=average, zero_division=0)),
            4,
        )
        metrics["f1"] = round(float(f1_score(y_test, y_pred, average=average, zero_division=0)), 4)
        metrics["roc_auc"] = round(
            float(roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted")),
            4,
        )

    return TaskResult(
        pipeline=pipeline,
        metrics=metrics,
        cv_metrics=cross_validate_task(
            pd.concat([X_train, X_test]),
            pd.concat([y_train, y_test]),
            n_splits=n_splits,
            estimator=estimator,
        ),
        classification_report=classification_report(y_test, y_pred, output_dict=True, zero_division=0),
        y_test=y_test,
        y_pred=y_pred,
        y_proba=y_proba,
        class_names=class_names,
    )


def compare_candidate_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    *,
    n_splits: int = 5,
) -> list[dict[str, float | str]]:
    """
    Farkli modelleri ayni veri uzerinde karsilastirir.

    LazyClassifier yerine daha kontrollu bir karsilastirma yapiliyor:
    hangi modelin neden eklendigi daha net anlatilabiliyor.
    """

    candidate_estimators = get_candidate_estimators(y_train)

    comparison_rows: list[dict[str, float | str]] = []
    for model_name, estimator in candidate_estimators.items():
        result = train_and_evaluate(
            X_train,
            X_test,
            y_train,
            y_test,
            n_splits=n_splits,
            estimator=estimator,
        )
        comparison_rows.append(
            {
                "model": model_name,
                "test_accuracy": result.metrics["accuracy"],
                "test_precision": result.metrics["precision"],
                "test_recall": result.metrics["recall"],
                "test_f1": result.metrics["f1"],
                "test_roc_auc": result.metrics["roc_auc"],
                "cv_accuracy_mean": result.cv_metrics["accuracy"]["mean"],
                "cv_f1_mean": result.cv_metrics["f1"]["mean"],
                "cv_roc_auc_mean": result.cv_metrics["roc_auc"]["mean"],
            }
        )

    return sorted(
        comparison_rows,
        key=lambda row: (float(row["cv_f1_mean"]), float(row["cv_roc_auc_mean"])),
        reverse=True,
    )


def save_model(pipeline: Pipeline, path: Path) -> None:
    """Egitilen modeli tekrar kullanmak uzere diske yazar."""

    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
