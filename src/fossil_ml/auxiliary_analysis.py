from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import RANDOM_STATE


def _apply_black_axes(ax) -> None:
    """Baslik, eksen ve tik etiketlerini siyaha sabitler."""

    ax.title.set_color("black")
    ax.xaxis.label.set_color("black")
    ax.yaxis.label.set_color("black")
    ax.tick_params(axis="x", colors="black")
    ax.tick_params(axis="y", colors="black")
    legend = ax.get_legend()
    if legend is not None:
        plt.setp(legend.get_texts(), color="black")
        plt.setp(legend.get_title(), color="black")


def run_clustering_analysis(df: pd.DataFrame, output_dir: Path) -> dict[str, object]:
    """
    K-Means ile yardimci bir kumeleme analizi yapar.

    Bu kisim tahmin modelinin yerine gecmez; veri icindeki dogal gruplari gozlemlemek icin eklenir.
    """

    output_dir.mkdir(parents=True, exist_ok=True)
    numeric_df = df.select_dtypes(include=["number"]).copy()
    scaled = StandardScaler().fit_transform(numeric_df)

    silhouette_rows: list[dict[str, float | int]] = []
    best_score = -1.0
    best_k = 2
    best_labels = None

    for k in range(2, 7):
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init="auto")
        labels = model.fit_predict(scaled)
        score = silhouette_score(scaled, labels)
        silhouette_rows.append({"k": k, "silhouette_score": round(float(score), 4)})
        if score > best_score:
            best_score = float(score)
            best_k = k
            best_labels = labels

    assert best_labels is not None

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.lineplot(data=pd.DataFrame(silhouette_rows), x="k", y="silhouette_score", marker="o", ax=ax)
    ax.set_title("K-Means Silhouette Scores")
    ax.set_xlabel("Cluster Count (k)")
    ax.set_ylabel("Silhouette Score")
    _apply_black_axes(ax)
    fig.tight_layout()
    silhouette_plot_path = output_dir / "clustering_silhouette.png"
    fig.savefig(silhouette_plot_path, dpi=160)
    plt.close(fig)

    projected = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(scaled)
    cluster_df = pd.DataFrame(
        {
            "pc1": projected[:, 0],
            "pc2": projected[:, 1],
            "cluster": best_labels.astype(str),
            "age_group": df["age_group"].astype(str),
        }
    )

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(
        data=cluster_df,
        x="pc1",
        y="pc2",
        hue="cluster",
        style="age_group",
        palette="tab10",
        alpha=0.8,
        ax=ax,
    )
    ax.set_title("K-Means Clusters on PCA Projection")
    _apply_black_axes(ax)
    fig.tight_layout()
    cluster_plot_path = output_dir / "clustering_projection.png"
    fig.savefig(cluster_plot_path, dpi=160)
    plt.close(fig)

    cluster_counts = (
        pd.Series(best_labels, name="cluster")
        .astype(str)
        .value_counts()
        .sort_index()
        .to_dict()
    )

    return {
        "best_k": best_k,
        "best_silhouette_score": round(best_score, 4),
        "silhouette_scores": silhouette_rows,
        "cluster_counts": cluster_counts,
        "silhouette_plot": str(silhouette_plot_path),
        "cluster_plot": str(cluster_plot_path),
    }


def run_apriori_analysis(df: pd.DataFrame, output_dir: Path) -> dict[str, object]:
    """
    Kategorik iliskileri gormek icin Apriori birliktelik analizi yapar.

    Bu analiz siniflandirma modeli kurmaz; birlikte sik gorulen ozellik kombinasyonlarini bulur.
    """

    output_dir.mkdir(parents=True, exist_ok=True)

    analysis_frame = pd.DataFrame(
        {
            "geological_period": df["geological_period"].astype(str),
            "paleomagnetic_data": df["paleomagnetic_data"].astype(str),
            "inclusion_of_other_fossils": df["inclusion_of_other_fossils"].astype(str),
            "surrounding_rock_type": df["surrounding_rock_type"].astype(str),
            "stratigraphic_position": df["stratigraphic_position"].astype(str),
            "age_group": df["age_group"].astype(str),
            "gender": df["gender"].astype(str),
            "size_bin": pd.qcut(df["fossil_size"], q=3, labels=["Small", "Medium", "Large"]).astype(str),
            "depth_bin": pd.qcut(df["stratigraphic_layer_depth"], q=3, labels=["Shallow", "Mid", "Deep"]).astype(str),
        }
    )

    tokenized = pd.DataFrame(
        {
            column: analysis_frame[column].map(lambda value: f"{column}={value}")
            for column in analysis_frame.columns
        }
    )
    encoded = pd.get_dummies(tokenized, prefix="", prefix_sep="")

    frequent_itemsets = apriori(encoded, min_support=0.12, use_colnames=True)
    rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.55)
    rules = rules.sort_values(["lift", "confidence", "support"], ascending=False)

    top_rules = []
    for row in rules.head(10).itertuples():
        top_rules.append(
            {
                "antecedents": ", ".join(sorted(row.antecedents)),
                "consequents": ", ".join(sorted(row.consequents)),
                "support": round(float(row.support), 4),
                "confidence": round(float(row.confidence), 4),
                "lift": round(float(row.lift), 4),
            }
        )

    rules_df = pd.DataFrame(top_rules)
    csv_path = output_dir / "apriori_top_rules.csv"
    rules_df.to_csv(csv_path, index=False)

    plot_path = output_dir / "apriori_top_rules.png"
    if not rules_df.empty:
        fig, ax = plt.subplots(figsize=(12, 6))
        plot_df = rules_df.copy()
        plot_df["rule"] = plot_df["antecedents"] + " -> " + plot_df["consequents"]
        sns.barplot(
            data=plot_df.head(8),
            y="rule",
            x="lift",
            hue="rule",
            palette="mako",
            legend=False,
            ax=ax,
        )
        ax.set_title("Top Apriori Rules by Lift")
        ax.set_xlabel("Lift")
        ax.set_ylabel("Rule")
        _apply_black_axes(ax)
        fig.tight_layout()
        fig.savefig(plot_path, dpi=160)
        plt.close(fig)

    return {
        "rule_count": int(len(rules)),
        "top_rules": top_rules,
        "csv_path": str(csv_path),
        "plot_path": str(plot_path),
    }


def _build_regression_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Regresyon analizi icin sayisal ve kategorik on isleme hattini kurar."""

    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = [column for column in X.columns if column not in numeric_features]

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_features,
            ),
        ]
    )


def _build_regression_pipeline(X: pd.DataFrame, estimator) -> Pipeline:
    """Regresyon modeli icin pipeline dondurur."""

    return Pipeline(
        steps=[
            ("preprocessor", _build_regression_preprocessor(X)),
            ("regressor", estimator),
        ]
    )


def run_regression_analysis(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    output_dir: Path,
) -> dict[str, object]:
    """
    Sayisal yas tahmini icin yardimci regresyon analizi yapar.

    Final omurga siniflandirma olsa da, bu kisim sayisal age tahmini yapsaydik ne olurdu sorusunu gosterir.
    """

    output_dir.mkdir(parents=True, exist_ok=True)
    candidates = {
        "LinearRegression": LinearRegression(),
        "GradientBoostingRegressor": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }
    scorer = {
        "r2": "r2",
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
    }
    splitter = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    rows: list[dict[str, float | str]] = []
    best_model_name = ""
    best_rmse = float("inf")
    best_prediction_df = pd.DataFrame()

    for model_name, estimator in candidates.items():
        pipeline = _build_regression_pipeline(X_train, estimator)
        cv_scores = cross_validate(pipeline, X_train, y_train, cv=splitter, scoring=scorer, n_jobs=1)
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        rmse = float(mean_squared_error(y_test, predictions) ** 0.5)
        mae = float(mean_absolute_error(y_test, predictions))
        r2 = float(r2_score(y_test, predictions))

        row = {
            "model": model_name,
            "test_rmse": round(rmse, 4),
            "test_mae": round(mae, 4),
            "test_r2": round(r2, 4),
            "cv_rmse_mean": round(float(-cv_scores["test_rmse"].mean()), 4),
            "cv_mae_mean": round(float(-cv_scores["test_mae"].mean()), 4),
            "cv_r2_mean": round(float(cv_scores["test_r2"].mean()), 4),
        }
        rows.append(row)

        if row["cv_rmse_mean"] < best_rmse:
            best_rmse = float(row["cv_rmse_mean"])
            best_model_name = model_name
            best_prediction_df = pd.DataFrame(
                {
                    "actual_age": y_test.values,
                    "predicted_age": predictions,
                }
            )

    rows = sorted(rows, key=lambda item: float(item["cv_rmse_mean"]))

    comparison_path = output_dir / "regression_model_comparison.png"
    comparison_df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(
        data=comparison_df,
        x="model",
        y="cv_rmse_mean",
        hue="model",
        palette="crest",
        legend=False,
        ax=ax,
    )
    ax.set_title("Regression Benchmark by CV RMSE")
    ax.set_xlabel("Model")
    ax.set_ylabel("Cross-Validation RMSE")
    _apply_black_axes(ax)
    fig.tight_layout()
    fig.savefig(comparison_path, dpi=160)
    plt.close(fig)

    scatter_path = output_dir / "regression_actual_vs_predicted.png"
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.scatterplot(data=best_prediction_df, x="actual_age", y="predicted_age", s=85, color="#355070", ax=ax)
    lower = min(best_prediction_df["actual_age"].min(), best_prediction_df["predicted_age"].min())
    upper = max(best_prediction_df["actual_age"].max(), best_prediction_df["predicted_age"].max())
    ax.plot([lower, upper], [lower, upper], linestyle="--", color="#b56576", linewidth=2)
    ax.set_title(f"Regression Actual vs Predicted Age ({best_model_name})")
    ax.set_xlabel("Actual Age")
    ax.set_ylabel("Predicted Age")
    _apply_black_axes(ax)
    fig.tight_layout()
    fig.savefig(scatter_path, dpi=160)
    plt.close(fig)

    return {
        "selected_model": best_model_name,
        "benchmark": rows,
        "comparison_plot": str(comparison_path),
        "scatter_plot": str(scatter_path),
    }
