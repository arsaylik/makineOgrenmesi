from __future__ import annotations

import json
import sys
from pathlib import Path

from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from fossil_ml.auxiliary_analysis import run_apriori_analysis, run_clustering_analysis, run_regression_analysis
from fossil_ml.config import ARTIFACTS_DIR, METRICS_DIR, MODELS_DIR, PLOTS_DIR, PROCESSED_DATA_PATH, REPORTS_DIR
from fossil_ml.data import describe_preprocessing, get_feature_frame, load_dataset, prepare_dataset
from fossil_ml.explainability import create_lime_explanation, create_shap_summary
from fossil_ml.modeling import compare_candidate_models, get_candidate_estimators, save_model, train_and_evaluate
from fossil_ml.reporting import (
    build_project_report,
    create_eda_plots,
    ensure_dir,
    save_confusion_matrix_plot,
    save_json,
    save_model_comparison_plot,
    save_roc_curve_plot,
)


def run_pipeline() -> dict:
    """
    Projedeki butun analizleri ve artefaktlari ureten ana fonksiyon.

    Buradan hem komut satiri hem Streamlit ayni sonucu kullanir.
    """

    ensure_dir(ARTIFACTS_DIR)
    ensure_dir(METRICS_DIR)
    ensure_dir(MODELS_DIR)
    ensure_dir(PLOTS_DIR)
    ensure_dir(REPORTS_DIR)

    analysis_dir = ARTIFACTS_DIR / "analysis"
    ensure_dir(analysis_dir)

    raw_df = load_dataset()
    dataset = prepare_dataset(raw_df)
    dataset.to_csv(PROCESSED_DATA_PATH, index=False)

    feature_frame = get_feature_frame(dataset)

    # Iki hedef birlikte dengeli dagilsin diye train/test ayriminda ortak bir stratify etiketi kullaniliyor.
    stratify_label = dataset["age_group"].astype(str) + "__" + dataset["gender"].astype(str)
    train_index, test_index = train_test_split(
        dataset.index,
        test_size=0.2,
        random_state=42,
        stratify=stratify_label,
    )

    X_train = feature_frame.loc[train_index]
    X_test = feature_frame.loc[test_index]

    age_train = dataset.loc[train_index, "age_group"]
    age_test = dataset.loc[test_index, "age_group"]
    gender_train = dataset.loc[train_index, "gender"]
    gender_test = dataset.loc[test_index, "gender"]

    plot_paths = create_eda_plots(dataset, PLOTS_DIR)

    age_benchmark = compare_candidate_models(X_train, X_test, age_train, age_test)
    gender_benchmark = compare_candidate_models(X_train, X_test, gender_train, gender_test)

    age_selected_model = age_benchmark[0]["model"]
    gender_selected_model = gender_benchmark[0]["model"]
    age_estimator = get_candidate_estimators(age_train)[age_selected_model]
    gender_estimator = get_candidate_estimators(gender_train)[gender_selected_model]

    # Final model olarak benchmark'ta en iyi cross-validation F1 veren model secilir.
    age_result = train_and_evaluate(X_train, X_test, age_train, age_test, estimator=age_estimator)
    gender_result = train_and_evaluate(X_train, X_test, gender_train, gender_test, estimator=gender_estimator)

    save_model(age_result.pipeline, MODELS_DIR / "age_group_model.joblib")
    save_model(gender_result.pipeline, MODELS_DIR / "gender_model.joblib")

    save_model_comparison_plot(
        age_benchmark,
        PLOTS_DIR / "age_group_model_comparison.png",
        title="Age Group Model Comparison",
    )
    save_model_comparison_plot(
        gender_benchmark,
        PLOTS_DIR / "gender_model_comparison.png",
        title="Gender Model Comparison",
    )

    save_confusion_matrix_plot(
        age_result.y_test,
        age_result.y_pred,
        age_result.class_names,
        PLOTS_DIR / "age_group_confusion_matrix.png",
        title="Age Group Confusion Matrix",
    )
    save_confusion_matrix_plot(
        gender_result.y_test,
        gender_result.y_pred,
        gender_result.class_names,
        PLOTS_DIR / "gender_confusion_matrix.png",
        title="Gender Confusion Matrix",
    )
    save_roc_curve_plot(
        age_result.y_test,
        age_result.y_proba,
        age_result.class_names,
        PLOTS_DIR / "age_group_roc.png",
        title="Age Group ROC Curves",
    )
    save_roc_curve_plot(
        gender_result.y_test,
        gender_result.y_proba,
        gender_result.class_names,
        PLOTS_DIR / "gender_roc.png",
        title="Gender ROC Curve",
    )

    top_shap_features = create_shap_summary(
        gender_result.pipeline,
        X_train,
        PLOTS_DIR / "gender_shap_summary.png",
        class_name="Male",
    )
    lime_explanation = create_lime_explanation(
        gender_result.pipeline,
        X_train,
        PLOTS_DIR / "gender_lime_explanation.png",
        REPORTS_DIR / "gender_lime_explanation.html",
    )

    clustering_summary = run_clustering_analysis(dataset, analysis_dir)
    apriori_summary = run_apriori_analysis(dataset, analysis_dir)
    regression_summary = run_regression_analysis(
        X_train,
        X_test,
        dataset.loc[train_index, "age"],
        dataset.loc[test_index, "age"],
        analysis_dir,
    )

    summary = {
        "dataset": {
            "rows": int(dataset.shape[0]),
            "columns": int(dataset.shape[1]),
            "age_group_distribution": dataset["age_group"].value_counts().to_dict(),
            "gender_distribution": dataset["gender"].value_counts().to_dict(),
        },
        "preprocessing_steps": describe_preprocessing(),
        "plots": plot_paths,
        "method_notes": {
            "cross_validation": "Her iki hedef icin de StratifiedKFold (5-fold) kullanildi.",
            "sigmoid_softmax": (
                "Binary Logistic Regression olasiligi sigmoid ile, multinomial Logistic Regression ise softmax ile modeller."
            ),
            "lazyclassifier": (
                "LazyClassifier yerine RandomForest, GradientBoosting ve LogisticRegression kontrollu sekilde kiyaslandi."
            ),
        },
        "age_group": {
            "selected_model": age_selected_model,
            "test_metrics": age_result.metrics,
            "cv_metrics": age_result.cv_metrics,
            "classification_report": age_result.classification_report,
            "benchmark": age_benchmark,
        },
        "gender": {
            "selected_model": gender_selected_model,
            "test_metrics": gender_result.metrics,
            "cv_metrics": gender_result.cv_metrics,
            "classification_report": gender_result.classification_report,
            "benchmark": gender_benchmark,
            "top_shap_features": top_shap_features,
            "lime_explanation": lime_explanation,
            "xai_difference": {
                "shap": "Global ve tutarli ozellik etkilerini toplu olarak verir.",
                "lime": "Tek bir gozlemin tahminini yerel olarak aciklar.",
            },
        },
        "regression": regression_summary,
        "clustering": clustering_summary,
        "apriori": apriori_summary,
    }

    save_json(summary, METRICS_DIR / "project_summary.json")
    save_json(age_result.metrics, METRICS_DIR / "age_group_test_metrics.json")
    save_json(gender_result.metrics, METRICS_DIR / "gender_test_metrics.json")
    save_json({"rows": age_benchmark}, METRICS_DIR / "age_group_benchmark.json")
    save_json({"rows": gender_benchmark}, METRICS_DIR / "gender_benchmark.json")
    build_project_report(summary, REPORTS_DIR / "project_summary.md")

    return summary


def main() -> None:
    """Komut satirindan pipeline calistirmak icin giris noktasi."""

    summary = run_pipeline()
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
