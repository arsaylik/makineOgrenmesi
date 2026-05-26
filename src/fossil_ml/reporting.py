from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, auc, confusion_matrix, roc_curve
from sklearn.preprocessing import label_binarize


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


def ensure_dir(path: Path) -> None:
    """Verilen klasor yoksa olusturur."""

    path.mkdir(parents=True, exist_ok=True)


def _json_default(value):
    """NumPy tiplerini JSON'a yazilabilir hale getirir."""

    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"JSON serializable olmayan tip: {type(value)!r}")


def save_json(data: dict, path: Path) -> None:
    """Sozluk yapisini UTF-8 JSON dosyasi olarak kaydeder."""

    ensure_dir(path.parent)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )


def create_eda_plots(df: pd.DataFrame, output_dir: Path) -> dict[str, str]:
    """EDA kismina ait temel gorselleri uretir."""

    ensure_dir(output_dir)
    sns.set_theme(style="whitegrid", context="talk")
    plot_paths: dict[str, str] = {}

    fig, ax = plt.subplots(figsize=(14, 8))
    sns.histplot(df["age"], bins=30, kde=True, color="#355070", ax=ax)
    ax.set_title("Fossil Age Distribution")
    ax.set_xlabel("Age")
    _apply_black_axes(ax)
    plot_path = output_dir / "age_distribution.png"
    fig.tight_layout()
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)
    plot_paths["age_distribution"] = str(plot_path)

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    sns.countplot(data=df, x="age_group", hue="age_group", palette="crest", ax=axes[0], legend=False)
    axes[0].set_title("Age Group Balance")
    axes[0].set_xlabel("Age Group")
    _apply_black_axes(axes[0])
    sns.countplot(data=df, x="gender", hue="gender", palette="mako", ax=axes[1], legend=False)
    axes[1].set_title("Synthetic Gender Balance")
    axes[1].set_xlabel("Gender")
    _apply_black_axes(axes[1])
    plot_path = output_dir / "class_balance.png"
    fig.tight_layout()
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)
    plot_paths["class_balance"] = str(plot_path)

    numeric_columns = df.select_dtypes(include=["number"]).columns.tolist()
    fig, ax = plt.subplots(figsize=(16, 10))
    sns.heatmap(
        df[numeric_columns].corr(),
        cmap="vlag",
        center=0,
        annot=True,
        fmt=".2f",
        annot_kws={"color": "black", "size": 9},
        ax=ax,
    )
    ax.set_title("Numeric Feature Correlation Heatmap")
    _apply_black_axes(ax)
    plot_path = output_dir / "correlation_heatmap.png"
    fig.tight_layout()
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)
    plot_paths["correlation_heatmap"] = str(plot_path)

    period_order = (
        df.groupby("geological_period")["age"]
        .median()
        .sort_values()
        .index.tolist()
    )
    fig, ax = plt.subplots(figsize=(18, 8))
    sns.boxplot(
        data=df,
        x="geological_period",
        y="age",
        order=period_order,
        palette="Spectral",
        hue="geological_period",
        dodge=False,
        legend=False,
        ax=ax,
    )
    ax.set_title("Age by Geological Period")
    ax.set_xlabel("Geological Period")
    ax.tick_params(axis="x", rotation=30)
    _apply_black_axes(ax)
    plot_path = output_dir / "age_by_period.png"
    fig.tight_layout()
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)
    plot_paths["age_by_period"] = str(plot_path)

    fig, ax = plt.subplots(figsize=(14, 9))
    sns.scatterplot(
        data=df,
        x="fossil_size",
        y="fossil_weight",
        hue="age_group",
        style="gender",
        palette="viridis",
        alpha=0.75,
        ax=ax,
    )
    ax.set_title("Fossil Size vs Weight")
    _apply_black_axes(ax)
    plot_path = output_dir / "size_weight_scatter.png"
    fig.tight_layout()
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)
    plot_paths["size_weight_scatter"] = str(plot_path)

    return plot_paths


def save_model_comparison_plot(comparison_rows: list[dict[str, object]], output_path: Path, *, title: str) -> None:
    """Model karsilastirma tablosunu bar grafige donusturur."""

    ensure_dir(output_path.parent)
    comparison_df = pd.DataFrame(comparison_rows)
    fig, ax = plt.subplots(figsize=(14, 8))
    sns.barplot(
        data=comparison_df,
        x="model",
        y="cv_f1_mean",
        hue="model",
        palette="crest",
        legend=False,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Model")
    ax.set_ylabel("Cross-Validation F1 Mean")
    _apply_black_axes(ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_confusion_matrix_plot(
    y_true: pd.Series,
    y_pred,
    labels: list[str],
    output_path: Path,
    *,
    title: str,
) -> None:
    """Confusion matrix gorselini kaydeder."""

    ensure_dir(output_path.parent)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    for text in ax.texts:
        text.set_color("black")
    ax.set_title(title)
    _apply_black_axes(ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_roc_curve_plot(
    y_true: pd.Series,
    y_proba,
    labels: list[str],
    output_path: Path,
    *,
    title: str,
) -> None:
    """ROC egrilerini ikili veya coklu sinif durumuna gore cizer."""

    ensure_dir(output_path.parent)
    fig, ax = plt.subplots(figsize=(12, 9))

    if len(labels) == 2:
        positive_class = labels[1]
        y_binary = (y_true == positive_class).astype(int)
        fpr, tpr, _ = roc_curve(y_binary, y_proba[:, 1])
        curve_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{positive_class} AUC={curve_auc:.3f}", linewidth=2.5)
    else:
        y_bin = label_binarize(y_true, classes=labels)
        for index, label in enumerate(labels):
            fpr, tpr, _ = roc_curve(y_bin[:, index], y_proba[:, index])
            curve_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, label=f"{label} AUC={curve_auc:.3f}", linewidth=2)

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend()
    _apply_black_axes(ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def build_project_report(summary: dict, path: Path) -> None:
    """Teslim dosyasina koyulabilecek anlatimli markdown raporunu uretir."""

    ensure_dir(path.parent)
    report_lines = [
        "# Makine Ogrenmesi Final Projesi Ozeti",
        "",
        "## Problem Tanimi",
        "Bu proje, fosil olcumlerinden iki farkli hedefi tahmin eder:",
        "- `age_group`: sayisal yas bilgisinin uc sinifa ayrilmis hali",
        "- `gender`: veri setinde bulunmadigi icin tekrar uretilebilir sentetik etiket",
        "",
        "## Veri On Isleme",
    ]

    for item in summary["preprocessing_steps"]:
        report_lines.append(f"- {item}")

    report_lines.extend(
        [
            "",
            "## EDA Bulgulari",
            f"- Veri seti gozlem sayisi: {summary['dataset']['rows']}",
            f"- Ozellik sayisi: {summary['dataset']['columns']}",
            f"- Age gruplari: {summary['dataset']['age_group_distribution']}",
            f"- Gender dagilimi: {summary['dataset']['gender_distribution']}",
            "",
            "## Cross Validation ve Ana Sonuclar",
            f"- Age group test metrikleri: {summary['age_group']['test_metrics']}",
            f"- Age group cross-validation: {summary['age_group']['cv_metrics']}",
            f"- Gender test metrikleri: {summary['gender']['test_metrics']}",
            f"- Gender cross-validation: {summary['gender']['cv_metrics']}",
            "",
            "## Model Karsilastirmasi",
            f"- Age group benchmark: {summary['age_group']['benchmark']}",
            f"- Gender benchmark: {summary['gender']['benchmark']}",
            "- Logistic Regression binary problemde sigmoid, cok sinifli problemde softmax mantigini temsil eder.",
            "- Random Forest ve Gradient Boosting, dogrusal olmayan iliskileri daha guclu yakalayabilen alternatiflerdir.",
            "",
            "## Metrik Yorumlari",
            "- Accuracy genel dogrulugu gosterir ancak dengesiz siniflarda tek basina yeterli degildir.",
            "- Precision, modelin pozitif tahminlerinde ne kadar guvenilir oldugunu anlatir.",
            "- Recall, gercek pozitiflerin ne kadarinin yakalandigini gosterir.",
            "- F1 skoru precision ve recall dengesini toplu olarak yorumlamayi saglar.",
            "- ROC egri ve AUC, siniflarin ayristirilabilirligini karar esiginden bagimsiz olarak gosterdigi icin ozellikle onemlidir.",
            "",
            "## Aciklanabilir Yapay Zeka",
            "- SHAP genel model davranisini aciklar; tum veri uzerindeki ozellik etkilerini toplar.",
            "- LIME yerel aciklama uretir; tek bir tahminin neden o sekilde ciktigini gosterir.",
            f"- En etkili SHAP ozellikleri: {summary['gender']['top_shap_features']}",
            f"- LIME ornek aciklamasi: {summary['gender']['lime_explanation']['top_features']}",
            "",
            "## Yardimci Analizler",
            f"- Regresyon ozeti: {summary['regression']}",
            f"- Kumeleme ozeti: {summary['clustering']}",
            f"- Apriori ozeti: {summary['apriori']}",
            "- Apriori birliktelik analizi icin, K-Means ise gozetimsiz desen kesfi icin kullanilmistir.",
            "",
            "## Regresyonun Rolü",
            "- Regresyon, sayisal age tahmini icin yardimci bir analiz olarak eklendi.",
            "- Bu teslimin merkezi hedefi yine siniflandirmadir; rubrikte cross-validation ile ikili veya coklu siniflandirma acikca istenmektedir.",
            "- Bu nedenle regresyon ana model yerine karsilastirma ve yorumlama amacli sunuldu.",
        ]
    )

    path.write_text("\n".join(report_lines), encoding="utf-8")
