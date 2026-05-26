from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.pipeline import Pipeline


def _transform_reference_frame(
    pipeline: Pipeline,
    X_reference: pd.DataFrame,
    *,
    sample_size: int = 200,
) -> tuple[pd.DataFrame, list[str]]:
    """Aciklanabilirlik araclari icin on islenmis ve isimlendirilmis ozellik tablosu uretir."""

    preprocessor = pipeline.named_steps["preprocessor"]
    X_sample = X_reference.sample(n=min(sample_size, len(X_reference)), random_state=42)
    transformed = preprocessor.transform(X_sample)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    feature_names = preprocessor.get_feature_names_out().tolist()
    transformed_df = pd.DataFrame(transformed, columns=feature_names)
    return transformed_df, feature_names


def create_shap_summary(
    pipeline: Pipeline,
    X_reference: pd.DataFrame,
    output_path: Path,
    *,
    class_name: str | None = None,
) -> list[dict[str, float]]:
    """
    SHAP ozet grafigi uretir.

    SHAP, modelin genel davranisini anlamakta gucludur; tum ornekler uzerinden ozellik etkisini toplar.
    """

    classifier = pipeline.named_steps["classifier"]
    transformed_df, feature_names = _transform_reference_frame(pipeline, X_reference)

    explainer = shap.Explainer(classifier, transformed_df)
    explanation = explainer(transformed_df)
    values = explanation.values

    selected_values = values
    if values.ndim == 3:
        classes = list(classifier.classes_)
        class_index = 1 if class_name is None else classes.index(class_name)
        selected_values = values[:, :, class_index]

    plt.figure(figsize=(12, 7))
    shap.summary_plot(selected_values, transformed_df, show=False, plot_size=None, max_display=12)
    plt.title("SHAP Summary - Gender Model")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()

    importance = np.abs(selected_values).mean(axis=0)
    summary = (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": importance})
        .sort_values("mean_abs_shap", ascending=False)
        .head(10)
    )
    return [
        {"feature": row.feature, "mean_abs_shap": round(float(row.mean_abs_shap), 4)}
        for row in summary.itertuples()
    ]


def create_lime_explanation(
    pipeline: Pipeline,
    X_reference: pd.DataFrame,
    output_plot_path: Path,
    output_html_path: Path,
) -> dict[str, object]:
    """
    LIME ile tekil bir gozlem icin yerel aciklama uretir.

    SHAP genel model davranisini toplu gosterirken, LIME tek bir tahminin neden oyle verildigini anlatir.
    """

    classifier = pipeline.named_steps["classifier"]
    transformed_df, feature_names = _transform_reference_frame(pipeline, X_reference, sample_size=300)
    class_names = [str(label) for label in classifier.classes_]

    explainer = LimeTabularExplainer(
        training_data=transformed_df.values,
        feature_names=feature_names,
        class_names=class_names,
        mode="classification",
        random_state=42,
    )

    instance = transformed_df.iloc[0].values
    predicted_probabilities = classifier.predict_proba([instance])[0]
    predicted_label_index = int(np.argmax(predicted_probabilities))
    predicted_label = class_names[predicted_label_index]

    explanation = explainer.explain_instance(
        data_row=instance,
        predict_fn=classifier.predict_proba,
        num_features=10,
        top_labels=1,
    )
    explanation.save_to_file(str(output_html_path))

    feature_weights = explanation.as_list(label=predicted_label_index)
    lime_df = pd.DataFrame(feature_weights, columns=["feature", "weight"]).sort_values("weight")

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ["#b56576" if value < 0 else "#355070" for value in lime_df["weight"]]
    ax.barh(lime_df["feature"], lime_df["weight"], color=colors)
    ax.set_title(f"LIME Local Explanation - Predicted Class: {predicted_label}")
    ax.set_xlabel("Contribution Weight")
    fig.tight_layout()
    output_plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_plot_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    return {
        "predicted_label": predicted_label,
        "predicted_probabilities": {
            class_names[index]: round(float(probability), 4)
            for index, probability in enumerate(predicted_probabilities)
        },
        "top_features": [
            {
                "feature": row.feature,
                "weight": round(float(row.weight), 4),
            }
            for row in lime_df.sort_values("weight", ascending=False).head(10).itertuples()
        ],
        "html_path": str(output_html_path),
        "plot_path": str(output_plot_path),
    }
