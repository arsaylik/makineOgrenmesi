from sklearn.model_selection import train_test_split

from fossil_ml.auxiliary_analysis import run_apriori_analysis, run_clustering_analysis, run_regression_analysis
from fossil_ml.data import get_feature_frame, load_dataset, prepare_dataset
from fossil_ml.modeling import compare_candidate_models, train_and_evaluate


def test_prepare_dataset_adds_required_targets():
    """Veri hazirlama adimlari hedef sutunlarini ve turetilmis alanlari eklemeli."""

    dataset = prepare_dataset(load_dataset())

    assert "age_group" in dataset.columns
    assert "gender" in dataset.columns
    assert dataset["age_group"].nunique() == 3
    assert dataset["gender"].nunique() == 2
    assert dataset.isna().sum().sum() == 0


def test_training_pipeline_returns_metrics_in_valid_range():
    """Ana siniflandirma hatti metrikleri 0 ile 1 arasinda olusturmali."""

    dataset = prepare_dataset(load_dataset()).sample(n=240, random_state=42)
    features = get_feature_frame(dataset)
    stratify_label = dataset["age_group"].astype(str) + "__" + dataset["gender"].astype(str)

    train_index, test_index = train_test_split(
        dataset.index,
        test_size=0.2,
        random_state=42,
        stratify=stratify_label,
    )

    result = train_and_evaluate(
        features.loc[train_index],
        features.loc[test_index],
        dataset.loc[train_index, "age_group"],
        dataset.loc[test_index, "age_group"],
        n_splits=3,
    )

    for metric_name, metric_value in result.metrics.items():
        assert 0.0 <= metric_value <= 1.0, f"{metric_name} metric out of range"

    assert len(result.class_names) == 3


def test_model_benchmark_returns_expected_models():
    """Kontrollu model karsilastirmasi uc temel modeli donmeli."""

    dataset = prepare_dataset(load_dataset()).sample(n=240, random_state=42)
    features = get_feature_frame(dataset)
    stratify_label = dataset["age_group"].astype(str) + "__" + dataset["gender"].astype(str)

    train_index, test_index = train_test_split(
        dataset.index,
        test_size=0.2,
        random_state=42,
        stratify=stratify_label,
    )

    rows = compare_candidate_models(
        features.loc[train_index],
        features.loc[test_index],
        dataset.loc[train_index, "gender"],
        dataset.loc[test_index, "gender"],
        n_splits=3,
    )

    model_names = {row["model"] for row in rows}
    assert model_names == {"RandomForest", "GradientBoosting", "LogisticRegression"}


def test_auxiliary_analyses_return_summary(tmp_path):
    """Apriori ve kumeleme analizleri beklenen ozet alanlarini uretmeli."""

    dataset = prepare_dataset(load_dataset()).sample(n=180, random_state=42)

    clustering = run_clustering_analysis(dataset, tmp_path / "clustering")
    apriori = run_apriori_analysis(dataset, tmp_path / "apriori")

    assert "best_k" in clustering
    assert "best_silhouette_score" in clustering
    assert "top_rules" in apriori


def test_regression_analysis_returns_expected_summary(tmp_path):
    """Yardimci regresyon analizi benchmark ve secilen model bilgisini dondurmeli."""

    dataset = prepare_dataset(load_dataset()).sample(n=240, random_state=42)
    features = get_feature_frame(dataset)
    stratify_label = dataset["age_group"].astype(str) + "__" + dataset["gender"].astype(str)

    train_index, test_index = train_test_split(
        dataset.index,
        test_size=0.2,
        random_state=42,
        stratify=stratify_label,
    )

    regression = run_regression_analysis(
        features.loc[train_index],
        features.loc[test_index],
        dataset.loc[train_index, "age"],
        dataset.loc[test_index, "age"],
        tmp_path / "regression",
    )

    assert regression["selected_model"] in {"LinearRegression", "GradientBoostingRegressor"}
    assert len(regression["benchmark"]) == 2
