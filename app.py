from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from fossil_ml.config import ARTIFACTS_DIR, METRICS_DIR, MODELS_DIR, PLOTS_DIR, PROCESSED_DATA_PATH
from fossil_ml.data import get_default_input_row, get_feature_frame, load_dataset, validate_inference_columns
from run_pipeline import run_pipeline

st.set_page_config(page_title="Fossil ML Project", layout="wide", initial_sidebar_state="expanded")


def inject_styles() -> None:
    """Sayfayi sunum dostu, daha buyuk tipografili ve daha belirgin kartlarla stillendirir."""

    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(180deg, #f6f0e7 0%, #f8f5ef 48%, #fbfaf7 100%);
            color: #1f2d3d;
        }
        .block-container {
            max-width: 1280px;
            padding-top: 2rem;
            padding-bottom: 4rem;
        }
        h1, h2, h3, h4 {
            font-family: "Palatino Linotype", Georgia, serif !important;
            color: #22324a !important;
            letter-spacing: 0.01em;
        }
        h1 {
            font-size: 3.0rem !important;
            margin-bottom: 0.25rem;
        }
        h2 {
            font-size: 2.15rem !important;
            margin-top: 1.2rem !important;
        }
        h3 {
            font-size: 1.6rem !important;
        }
        p, li, label, .stMarkdown, .stCaption, .stText, .stRadio label {
            font-size: 1.1rem !important;
            line-height: 1.8 !important;
        }
        .stMetricValue {
            font-size: 2.1rem !important;
        }
        .stMetricLabel {
            font-size: 1rem !important;
        }
        .hero-box, .section-box, .method-box, .analysis-box {
            border-radius: 22px;
            padding: 1.35rem 1.5rem;
            margin-bottom: 1rem;
            box-shadow: 0 14px 40px rgba(74, 53, 27, 0.08);
        }
        .hero-box {
            background: linear-gradient(135deg, #20344a 0%, #355070 55%, #6d8aa8 100%);
            color: #f7f4ee;
            padding: 1.8rem 2rem;
        }
        .hero-box h1, .hero-box p {
            color: #f7f4ee !important;
        }
        .section-box {
            background: rgba(255, 255, 255, 0.75);
            border: 1px solid rgba(79, 102, 125, 0.12);
        }
        .method-box {
            background: linear-gradient(180deg, rgba(255,255,255,0.88), rgba(244,239,229,0.92));
            border-left: 6px solid #b56576;
        }
        .analysis-box {
            background: rgba(255, 255, 255, 0.88);
            border-left: 6px solid #355070;
        }
        .mini-title {
            text-transform: uppercase;
            letter-spacing: 0.16em;
            font-size: 0.82rem !important;
            color: #d9dfeb !important;
            margin-bottom: 0.45rem;
        }
        .stSidebar {
            background: linear-gradient(180deg, #21344a 0%, #2f4d69 100%);
        }
        .stSidebar * {
            color: #f5efe5 !important;
        }
        .stDataFrame {
            background: rgba(255,255,255,0.78);
            border-radius: 16px;
            padding: 0.35rem;
        }
        [data-baseweb="tab-list"] {
            gap: 0.5rem;
        }
        .stAlert {
            font-size: 1.05rem !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_summary() -> dict:
    """Pipeline daha once calistiysa ozet JSON'u kullanir, eksikse yeniden uretir."""

    summary_path = METRICS_DIR / "project_summary.json"
    if not summary_path.exists():
        run_pipeline()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    required_keys = {"age_group", "gender", "apriori", "clustering", "regression", "method_notes"}
    if not required_keys.issubset(summary):
        summary = run_pipeline()
    return summary


@st.cache_data
def load_processed_data() -> pd.DataFrame:
    """Islenmis veri setini yukler."""

    if not PROCESSED_DATA_PATH.exists():
        run_pipeline()
    return pd.read_csv(PROCESSED_DATA_PATH)


@st.cache_resource
def load_models():
    """Kaydedilen iki siniflandirma modelini yukler."""

    age_path = MODELS_DIR / "age_group_model.joblib"
    gender_path = MODELS_DIR / "gender_model.joblib"
    if not age_path.exists() or not gender_path.exists():
        run_pipeline()
    return joblib.load(age_path), joblib.load(gender_path)


def section_intro(title: str, body: str) -> None:
    """Bolum girisini sunum karti olarak yazar."""

    st.markdown(
        f"""
        <div class="section-box">
            <h2>{title}</h2>
            <p>{body}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def concept_explainer(title: str, paragraphs: list[str]) -> None:
    """Bir sayfanin basinda kavramsal aciklama kutusu gosterir."""

    inner = "".join(f"<p>{paragraph}</p>" for paragraph in paragraphs)
    st.markdown(
        f"""
        <div class="section-box">
            <h3>{title}</h3>
            {inner}
        </div>
        """,
        unsafe_allow_html=True,
    )


def method_note(title: str, body: str) -> None:
    """Yontemin neden ve nasil kullanildigini vurgular."""

    st.markdown(
        f"""
        <div class="method-box">
            <h3>{title}</h3>
            <p>{body}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def graph_analysis(title: str, what_it_shows: list[str], takeaway: list[str], interpretation: list[str]) -> None:
    """Her grafigin altinda kullanilacak analiz ve yorum kutusunu gosterir."""

    def build_list(items: list[str]) -> str:
        return "".join(f"<li>{item}</li>" for item in items)

    st.markdown(
        f"""
        <div class="analysis-box">
            <h4>{title}</h4>
            <p><strong>Ne gosteriyor?</strong></p>
            <ul>{build_list(what_it_shows)}</ul>
            <p><strong>Bu grafikten cikarilacak sonuc nedir?</strong></p>
            <ul>{build_list(takeaway)}</ul>
            <p><strong>Nasil yorumlamam gerekir?</strong></p>
            <ul>{build_list(interpretation)}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_big_image(path: str | Path, caption: str) -> None:
    """Grafikleri tek tek ve tam genislikte gosterir."""

    st.image(str(path), caption=caption, use_container_width=True)


def metric_cards(title: str, metric_dict: dict[str, float]) -> None:
    """Metrikleri buyuk kartlar halinde gosterir."""

    st.subheader(title)
    columns = st.columns(len(metric_dict))
    for column, (name, value) in zip(columns, metric_dict.items()):
        column.metric(name.upper(), f"{value:.4f}")


def safe_option_index(options: list[str], value: object) -> int:
    """Form varsayilan degeri seceneklerde bulunamazsa ilk secenege guvenli sekilde doner."""

    normalized = str(value).strip()
    if normalized in options:
        return options.index(normalized)

    lowered = {option.lower(): index for index, option in enumerate(options)}
    return lowered.get(normalized.lower(), 0)


def cv_dataframe(cv_metrics: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Cross-validation sozlugunu gorsellestirmeye uygun tabloya donusturur."""

    return (
        pd.DataFrame(
            [
                {
                    "metric": metric.upper(),
                    "mean": values["mean"],
                    "std": values["std"],
                }
                for metric, values in cv_metrics.items()
            ]
        )
        .sort_values("metric")
        .reset_index(drop=True)
    )


def benchmark_dataframe(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Model benchmark satirlarini tabloya cevirir."""

    return pd.DataFrame(rows)


def apply_black_plotly_axes(figure: go.Figure, *, xaxis_title: str | None = None, yaxis_title: str | None = None) -> go.Figure:
    """Plotly grafiginde baslik, eksen ve tik etiketlerini siyaha sabitler."""

    xaxis_kwargs = {
        "tickfont": {"color": "#111111"},
        "title_font": {"color": "#111111"},
    }
    yaxis_kwargs = {
        "tickfont": {"color": "#111111"},
        "title_font": {"color": "#111111"},
    }
    if xaxis_title is not None:
        xaxis_kwargs["title"] = xaxis_title
    if yaxis_title is not None:
        yaxis_kwargs["title"] = yaxis_title

    figure.update_layout(
        title_font={"color": "#111111"},
        legend_font={"color": "#111111"},
        xaxis=xaxis_kwargs,
        yaxis=yaxis_kwargs,
    )
    return figure


def plot_cv_chart(title: str, cv_metrics: dict[str, dict[str, float]]) -> go.Figure:
    """Cross-validation ortalama ve standart sapma degerlerini buyuk bar grafikte gosterir."""

    frame = cv_dataframe(cv_metrics)
    figure = go.Figure(
        data=[
            go.Bar(
                x=frame["metric"],
                y=frame["mean"],
                error_y={"type": "data", "array": frame["std"]},
                marker_color=["#355070", "#588157", "#b56576", "#e56b6f", "#6d597a"],
                text=[f"{value:.3f}" for value in frame["mean"]],
                textposition="outside",
            )
        ]
    )
    figure.update_layout(
        title=title,
        height=620,
        showlegend=False,
        font={"size": 20, "family": "Georgia, serif", "color": "#111111"},
        plot_bgcolor="rgba(255,255,255,0.92)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin={"l": 30, "r": 20, "t": 90, "b": 30},
    )
    apply_black_plotly_axes(figure, xaxis_title="Metric", yaxis_title="Mean Score")
    figure.update_traces(textfont={"color": "#111111", "size": 18})
    return figure


def plot_benchmark_chart(title: str, rows: list[dict[str, object]], y_field: str, y_title: str) -> go.Figure:
    """Model benchmark sonuclarini buyuk bir bar grafikte gosterir."""

    frame = benchmark_dataframe(rows)
    figure = px.bar(
        frame,
        x="model",
        y=y_field,
        color="model",
        text=y_field,
        color_discrete_sequence=["#355070", "#588157", "#b56576", "#6d597a"],
        title=title,
    )
    figure.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    figure.update_layout(
        height=620,
        showlegend=False,
        font={"size": 20, "family": "Georgia, serif", "color": "#111111"},
        plot_bgcolor="rgba(255,255,255,0.92)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin={"l": 30, "r": 20, "t": 90, "b": 30},
    )
    apply_black_plotly_axes(figure, xaxis_title="Model", yaxis_title=y_title)
    figure.update_traces(textfont={"color": "#111111", "size": 18})
    return figure


def plot_kfold_scheme() -> go.Figure:
    """5-fold cross-validation mantigini anlatan sematik bir isi haritasi cizer."""

    matrix = np.zeros((5, 5))
    for row in range(5):
        matrix[row, :] = 1
        matrix[row, row] = 2

    figure = px.imshow(
        matrix,
        x=[f"Parca {index}" for index in range(1, 6)],
        y=[f"Fold {index}" for index in range(1, 6)],
        color_continuous_scale=["#d8e2dc", "#d8e2dc", "#355070"],
        aspect="auto",
        text_auto=True,
    )
    figure.update_traces(text=[["Train" if cell == 1 else "Test" for cell in row] for row in matrix])
    figure.update_layout(
        title="5-Fold Cross-Validation Semasi",
        height=520,
        font={"size": 18, "family": "Georgia, serif", "color": "#111111"},
        coloraxis_showscale=False,
        plot_bgcolor="rgba(255,255,255,0.92)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin={"l": 20, "r": 20, "t": 80, "b": 20},
    )
    apply_black_plotly_axes(figure)
    figure.update_traces(textfont={"color": "#111111", "size": 16})
    return figure


def plot_sigmoid_curve() -> go.Figure:
    """Sigmoid fonksiyonunu gorsellestirir."""

    x_values = np.linspace(-8, 8, 400)
    y_values = 1.0 / (1.0 + np.exp(-x_values))
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=x_values,
            y=y_values,
            mode="lines",
            line={"color": "#355070", "width": 4},
            name="Sigmoid",
        )
    )
    figure.update_layout(
        title="Sigmoid Egri: Binary Olasilik Donusumu",
        height=560,
        font={"size": 20, "family": "Georgia, serif", "color": "#111111"},
        plot_bgcolor="rgba(255,255,255,0.92)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin={"l": 30, "r": 20, "t": 90, "b": 30},
    )
    apply_black_plotly_axes(figure, xaxis_title="Logit / Karar Skoru", yaxis_title="Probability")
    return figure


def plot_softmax_example() -> go.Figure:
    """Softmax mantigini ornek bir logit dizisi ile gosterir."""

    logits = np.array([-1.2, 0.4, 2.1])
    probabilities = np.exp(logits) / np.exp(logits).sum()
    frame = pd.DataFrame(
        {
            "class": ["Genc", "Orta", "Yasli"],
            "probability": probabilities,
        }
    )
    figure = px.bar(
        frame,
        x="class",
        y="probability",
        color="class",
        text="probability",
        color_discrete_sequence=["#6d597a", "#b56576", "#355070"],
        title="Softmax Ornegi: Uc Sinifin Olasilik Dagilimi",
    )
    figure.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    figure.update_layout(
        height=560,
        font={"size": 20, "family": "Georgia, serif", "color": "#111111"},
        showlegend=False,
        plot_bgcolor="rgba(255,255,255,0.92)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin={"l": 30, "r": 20, "t": 90, "b": 30},
    )
    apply_black_plotly_axes(figure, xaxis_title="Class", yaxis_title="Probability")
    figure.update_traces(textfont={"color": "#111111", "size": 18})
    return figure


def plot_probability_bars(labels: list[str], values: np.ndarray, title: str) -> go.Figure:
    """Modelin predict_proba ciktisini buyuk bir bar grafikte gosterir."""

    frame = pd.DataFrame({"label": labels, "probability": values})
    figure = px.bar(
        frame,
        x="label",
        y="probability",
        color="label",
        text="probability",
        title=title,
        color_discrete_sequence=["#355070", "#588157", "#b56576", "#6d597a"],
    )
    figure.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    figure.update_layout(
        height=560,
        showlegend=False,
        font={"size": 20, "family": "Georgia, serif", "color": "#111111"},
        plot_bgcolor="rgba(255,255,255,0.92)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin={"l": 30, "r": 20, "t": 90, "b": 30},
    )
    apply_black_plotly_axes(figure, xaxis_title="Class", yaxis_title="Probability")
    figure.update_traces(textfont={"color": "#111111", "size": 18})
    return figure


def plot_apriori_lift_chart(top_rules: list[dict[str, object]]) -> go.Figure:
    """Apriori kurallarini lift degerine gore gosterir."""

    frame = pd.DataFrame(top_rules).copy()
    frame["rule"] = frame["antecedents"] + " -> " + frame["consequents"]
    figure = px.bar(
        frame.head(8),
        x="lift",
        y="rule",
        orientation="h",
        color="lift",
        text="lift",
        title="Apriori: En Guclu Kurallar (Lift)",
        color_continuous_scale="Tealgrn",
    )
    figure.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    figure.update_layout(
        height=780,
        font={"size": 18, "family": "Georgia, serif", "color": "#111111"},
        plot_bgcolor="rgba(255,255,255,0.92)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin={"l": 30, "r": 30, "t": 90, "b": 30},
        coloraxis_showscale=False,
    )
    apply_black_plotly_axes(figure, xaxis_title="Lift", yaxis_title="Rule")
    figure.update_traces(textfont={"color": "#111111", "size": 16})
    return figure


def plot_feature_contributions(title: str, frame: pd.DataFrame, value_column: str) -> go.Figure:
    """SHAP ve LIME gibi ozellik katkilari icin yatay bar grafik uretir."""

    figure = px.bar(
        frame,
        x=value_column,
        y="feature",
        orientation="h",
        color=value_column,
        text=value_column,
        title=title,
        color_continuous_scale="balance",
    )
    figure.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    figure.update_layout(
        height=700,
        font={"size": 18, "family": "Georgia, serif", "color": "#111111"},
        plot_bgcolor="rgba(255,255,255,0.92)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin={"l": 30, "r": 30, "t": 90, "b": 30},
        coloraxis_showscale=False,
    )
    apply_black_plotly_axes(figure, yaxis_title="Feature")
    figure.update_traces(textfont={"color": "#111111", "size": 16})
    return figure


inject_styles()
summary = load_summary()
data = load_processed_data()
age_model, gender_model = load_models()
defaults = get_default_input_row(load_dataset())

st.markdown(
    """
    <div class="hero-box">
        <div class="mini-title">Makine Ogrenmesi Final Projesi</div>
        <h1>Fosillerden Yas ve Cinsiyet Tahmini</h1>
        <p>
            Bu arayuz, veri on isleme, EDA, cross-validation, kontrollu model karsilastirma,
            sigmoid-softmax mantigi, regresyon, kumeleme, Apriori, SHAP ve LIME analizlerini
            tek tek ve buyuk gorsellerle anlatmak icin yeniden duzenlendi.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## Sunum Navigasyonu")
    page = st.radio(
        "Bolum Sec",
        [
            "Proje Haritasi",
            "EDA",
            "Cross Validation",
            "Modeller ve Benchmark",
            "Sigmoid ve Softmax",
            "Regresyon",
            "Kumeleme ve Apriori",
            "XAI: SHAP ve LIME",
            "Tahmin Araci",
        ],
    )
    st.markdown("### Bu uygulamada yer alan basliklar")
    checklist = [
        "EDA",
        "Cross Validation",
        "Gradient Boosting",
        "LazyClassifier yerine kontrollu benchmark",
        "Sigmoid",
        "Softmax",
        "Regresyon",
        "K-Means Kumeleme",
        "Apriori Birliktelik Analizi",
        "SHAP",
        "LIME",
        "LIME ve SHAP farki",
    ]
    for item in checklist:
        st.write(f"• {item}")


if page == "Proje Haritasi":
    section_intro(
        "Projede Bastan Sona Ne Yapiyoruz?",
        "Bu proje, fosillere ait olcumlerden once siniflandirma problemi kuruyor, sonra veriyi hazirliyor, "
        "EDA ile deseni inceliyor, cross-validation ile modelleri kiyasliyor, final modeli seciyor, "
        "ardindan aciklanabilirlik ve yardimci analizlerle sonucu yorumluyor.",
    )
    concept_explainer(
        "Bu Sayfada Ne Anlatiliyor?",
        [
            "Bu sayfa tum projenin haritasidir. Burada amac, veri yuklendikten sonra hangi adimlarin hangi sirayla yapildigini gostermektir.",
            "Once ham veri okunur, sonra age sayisal bir degisken olmaktan cikarilip age_group siniflarina ayrilir. Gender bilgisi veri setinde olmadigi icin tekrar uretilebilir sentetik bir hedef olarak tanimlanir.",
            "Ardindan veri on isleme, EDA, siniflandirma, cross-validation, model karsilastirmasi, SHAP-LIME aciklamalari ve yardimci analizler tek bir akista birlestirilir.",
        ],
    )

    metric_cards(
        "Genel Ozet",
        {
            "gozlem": float(summary["dataset"]["rows"]),
            "sutun": float(summary["dataset"]["columns"]),
            "yas_grubu": float(len(summary["dataset"]["age_group_distribution"])),
            "gender_sinifi": float(len(summary["dataset"]["gender_distribution"])),
        },
    )

    method_note(
        "Adim 1: Veri Hazirlama",
        "Ham veri setinde sadece age hedefi bulundugu icin, age degiskeni uc dengeli sinifa ayrildi. "
        "Gender bilgisi veri setinde olmadigi icin tekrar uretilebilir sentetik bir etiket kuruldu.",
    )
    method_note(
        "Adim 2: EDA",
        "Model kurmadan once dagilimlar, sinif dengesi, korelasyonlar ve jeolojik donem farklari incelendi. "
        "Bu sayede hangi ozelliklerin ayirici olabilecegi anlasildi.",
    )
    method_note(
        "Adim 3: Siniflandirma + Cross Validation",
        "Age_group icin coklu siniflandirma, gender icin ikili siniflandirma yapildi. "
        "Her iki hedef icin de 5-fold StratifiedKFold cross-validation kullanildi.",
    )
    method_note(
        "Adim 4: Yontem Karsilastirmasi",
        "Random Forest, Gradient Boosting ve Logistic Regression ayni veri uzerinde benchmark edildi. "
        "LazyClassifier yerine kontrollu bir karsilastirma secildi.",
    )
    method_note(
        "Adim 5: Aciklanabilirlik ve Yardimci Analizler",
        "SHAP ve LIME ile model kararlari aciklandi. Ayrica regresyon, kumeleme ve Apriori yardimci analizleri ile veri baska acilardan yorumlandi.",
    )

    st.subheader("Yontemlerin Nerede Kullanildigi")
    method_frame = pd.DataFrame(
        [
            ["EDA", "Veri dagilimlarini ve iliskileri gormek icin", "Age distribution, class balance, correlation heatmap"],
            ["Cross Validation", "Modeli daha guvenilir degerlendirmek icin", "Age_group ve gender siniflandirmasi"],
            ["Gradient Boosting", "Benchmark model adaylarindan biri olarak", "Age_group ve gender benchmark tablosu"],
            ["Sigmoid", "Binary Logistic Regression mantigi olarak", "Gender tahmini"],
            ["Softmax", "Coklu sinif lojistik olasilik mantigi olarak", "Age_group tahmini"],
            ["Regresyon", "Sayisal age tahminini yardimci olarak incelemek icin", "Regression sayfasi"],
            ["Kumeleme", "Etiketsiz dogal gruplari gormek icin", "K-Means"],
            ["Apriori", "Birlikte sik gorulen kurallari bulmak icin", "Association analysis"],
            ["SHAP", "Global model davranisini aciklamak icin", "Gender modeli"],
            ["LIME", "Tek bir ornegin tahminini aciklamak icin", "Gender modeli"],
        ],
        columns=["Yontem", "Neden Kullandik?", "Projede Nerede?"],
    )
    st.dataframe(method_frame, use_container_width=True)

elif page == "EDA":
    section_intro(
        "EDA: Kesifsel Veri Analizi",
        "Bu bolumde modeli egitmeden once verinin nasil davrandigina bakiyoruz. "
        "Amaç; dagilimlari, sinif dengesini ve ozellikler arasi iliskileri gormek.",
    )
    concept_explainer(
        "EDA Nedir ve Neden Yapilir?",
        [
            "EDA yani Exploratory Data Analysis, modeli egitmeden once veriyi tanima asamasidir. Burada hedef, verinin nasil dagildigini, siniflarin dengeli olup olmadigini ve degiskenler arasinda gozle gorulur bir desen bulunup bulunmadigini anlamaktir.",
            "Makine ogrenmesi projesinde EDA yapmak onemlidir cunku modelin basarisi sadece algoritmaya bagli degildir; veri yapisini anlamak, ozellik secimi ve yorumlama kalitesini dogrudan etkiler.",
            "Bu projede EDA ile age dagilimini, age_group ve gender sinif dengesini, korelasyonlari, jeolojik doneme gore age farklarini ve fosil boyutu ile agirlik iliskisini inceledik.",
        ],
    )
    method_note(
        "Bu projede EDA'yi nerede kullandik?",
        "Model secmeden once fosil yasi, sinif dengesi, jeolojik donem etkisi ve fiziksel olcumlerin "
        "birbirleriyle olan iliskilerini incelemek icin kullandik.",
    )

    st.subheader("Etkilesimli Scatter")
    scatter = px.scatter(
        data,
        x="fossil_size",
        y="fossil_weight",
        color="age_group",
        symbol="gender",
        title="Fossil Size vs Fossil Weight",
        height=700,
        color_discrete_sequence=["#355070", "#588157", "#b56576"],
    )
    scatter.update_layout(
        font={"size": 18, "family": "Georgia, serif", "color": "#111111"},
        title_font={"color": "#111111"},
        legend_font={"color": "#111111"},
        xaxis_title_font={"color": "#111111"},
        yaxis_title_font={"color": "#111111"},
        xaxis_tickfont={"color": "#111111"},
        yaxis_tickfont={"color": "#111111"},
    )
    apply_black_plotly_axes(scatter, xaxis_title="fossil_size", yaxis_title="fossil_weight")
    st.plotly_chart(scatter, use_container_width=True)
    graph_analysis(
        "Scatter Grafigi Analizi",
        [
            "X ekseninde fosil boyutu, Y ekseninde fosil agirligi vardir.",
            "Renkler age_group siniflarini, semboller ise gender etiketini temsil eder.",
            "Boyut ve agirlik birlikte ele alindiginda siniflarin uzayda nasil dagildigi gorulur.",
        ],
        [
            "Belirli siniflarin belirli fiziksel alanlarda yogunlasmasi, modelin bu ozellikleri kullanarak ayrim yapabilecegini gosterir.",
            "Boyut ve agirlik arasinda anlamli bir iliski vardir; ozellikle buyuk fosiller daha yuksek agirlik bolgesinde toplanma egilimindedir.",
        ],
        [
            "Siniflar tamamen ust uste binmiyorsa, bu durum modelleme acisindan olumlu bir isarettir.",
            "Eger bazi siniflar bir bolgede daha cok gorunuyorsa, model bu bolgeyi karar siniri olarak kullanabilir.",
        ],
    )

    st.subheader("Yas Dagilimi")
    st.write("Bu grafik sayisal age degiskeninin merkezini ve yayilimini gosterir.")
    render_big_image(PLOTS_DIR / "age_distribution.png", "Age Distribution")
    graph_analysis(
        "Age Distribution Analizi",
        [
            "Sayisal age degerlerinin tum veri kumesi boyunca nasil dagildigini gosterir.",
            "Histogram cubuklari sikligi, egri ise genel yogunluk yapisini gosterir.",
        ],
        [
            "Age degiskeni tek bir dar aralikta sikismamis, belirli bir yayilima sahiptir.",
            "Bu durum age degiskenini siniflara ayirmayi ve age_group olusturmayi anlamli hale getirir.",
        ],
        [
            "Eger dagilim cok carpik olsaydi siniflama daha zor olabilirdi.",
            "Yayilimli bir dagilim, hem regresyon hem siniflandirma acisindan bilgi tasiyan bir hedef yapisi oldugunu dusundurur.",
        ],
    )

    st.subheader("Sinif Dengesi")
    st.write("Bu grafik, uretilen age_group ve gender hedeflerinin dengeli olup olmadigini gosterir.")
    render_big_image(PLOTS_DIR / "class_balance.png", "Class Balance")
    graph_analysis(
        "Class Balance Analizi",
        [
            "Age_group ve gender etiketlerinin kac ornekle temsil edildigini gosterir.",
            "Sinif dagilimlarinin dengeli olup olmadigi bu grafikten okunur.",
        ],
        [
            "Siniflar birbirine yakin sayida gozlem iceriyorsa modelin tek bir sinifa kaymasi daha az olasilidir.",
            "Bu projede sentetik gender ve qcut ile uretilen age_group dagilimlari dengeli tutulmustur.",
        ],
        [
            "Dengesiz siniflar olsaydi accuracy tek basina aldatıcı olabilirdi.",
            "Dengeli siniflar, cross-validation ve confusion matrix yorumlarini daha saglam hale getirir.",
        ],
    )

    st.subheader("Korelasyon Haritasi")
    st.write("Sayisal degiskenler arasindaki iliskilerin yonunu ve siddetini gosterir.")
    render_big_image(PLOTS_DIR / "correlation_heatmap.png", "Correlation Heatmap")
    graph_analysis(
        "Correlation Heatmap Analizi",
        [
            "Sayisal ozellikler arasindaki pozitif ve negatif iliskileri renk yogunlugu ile gosterir.",
            "Sicak renkler pozitif, soguk renkler negatif iliskiyi temsil eder.",
        ],
        [
            "Bazi ozellikler arasinda birlikte hareket etme egilimi vardir; bu durum modelin ayni bilgiyi birden fazla kaynaktan almasina neden olabilir.",
            "Ozellikle fiziksel ve izotop temelli olcumler arasinda anlamli iliskiler bulunmasi, ozellik muhendisligini destekler.",
        ],
        [
            "Yuksek korelasyon her zaman kotu degildir; fakat bazi modellerde bilgi tekrarina yol acabilir.",
            "Bu grafikten hangi ozelliklerin birlikte davrandigini gorup yorumlarinizi temellendirebilirsiniz.",
        ],
    )

    st.subheader("Jeolojik Doneme Gore Age")
    st.write("Jeolojik donemlere gore age dagilimlarinin farklilasip farklilasmadigini gosterir.")
    render_big_image(PLOTS_DIR / "age_by_period.png", "Age by Geological Period")
    graph_analysis(
        "Age by Geological Period Analizi",
        [
            "Her jeolojik donem icin age dagiliminin medyanini ve yayilimini kutu grafigi ile gosterir.",
            "Donemler arasindaki farklar, age tahmini icin geological_period ozelliginin onemini aciga cikarir.",
        ],
        [
            "Bazi donemlerde age degerleri sistematik olarak daha yuksek veya daha dusuk olabilir.",
            "Bu da jeolojik donemin hedef degiskenle dogrudan iliskili oldugunu gosterir.",
        ],
        [
            "Kutular arasinda belirgin ayrisım varsa bu ozellik modele anlamli bilgi tasiyor demektir.",
            "Aykiri gozlemler varsa bunlarin dogal varyasyon mu yoksa veri davranisi mi oldugu ayrica dusunulebilir.",
        ],
    )

    st.subheader("Boyut ve Agirlik Deseni")
    st.write("Boyut ve agirlik birlikte ele alindiginda siniflarin ayrisilma potansiyelini gosterir.")
    render_big_image(PLOTS_DIR / "size_weight_scatter.png", "Size vs Weight")
    graph_analysis(
        "Size vs Weight Analizi",
        [
            "Fosil boyutu ile fosil agirligi arasindaki ortak deseni gosterir.",
            "Renk ve stil yardimiyla age_group ve gender birlikte okunabilir.",
        ],
        [
            "Boyut ve agirlik birlikte kullanildiginda hedef siniflar icin ayirici bilgi olusturmaktadir.",
            "Bu da size_weight_ratio gibi turetilmis ozelliklerin neden eklendigini destekler.",
        ],
        [
            "Noktalar belirli yonlerde uzaniyorsa ozellikler arasi fiziksel bir iliski oldugu yorumlanir.",
            "Siniflarin bazi bolgelerde yogunlasmasi, modelin bu ozellikleri etkili kullandigina dair on bilgi verir.",
        ],
    )

elif page == "Cross Validation":
    section_intro(
        "Cross Validation: Modeli Guvenilir Bicimde Degerlendirme",
        "Bu projede cross-validation, tek bir train-test ayrimina bagimli kalmamak icin kullanildi. "
        "5 katli StratifiedKFold ile her katmanda sinif oranlari korunarak daha stabil performans olculdu.",
    )
    concept_explainer(
        "Cross Validation Nedir ve Amaci Nedir?",
        [
            "Cross-validation, veriyi tek seferde egitim ve test olarak ayirmak yerine birden fazla parcaya bolup modeli tekrar tekrar deneme yontemidir. Boylece modelin tek bir sansli veya sanssiz bolunmeye gore iyi gorunmesi engellenir.",
            "Bu projede 5-fold cross-validation kullandik. Yani veri 5 parcaya ayrildi; her turda 4 parca egitim icin, 1 parca test icin kullanildi ve bu islem 5 kez tekrarlandi.",
            "StratifiedKFold secmemizin nedeni, her parcada sinif oranlarini korumaktir. Bu, age_group ve gender gibi siniflandirma problemlerinde daha adil ve daha guvenilir bir olcum verir.",
            "Buradaki ana amac, modelin gercek hayatta benzer veri geldiginde ne kadar stabil performans gosterecegini anlamaktir.",
        ],
    )
    method_note(
        "Bu projede nerede kullandik?",
        "Hem age_group hem gender siniflandirmasinda 5-fold StratifiedKFold kullandik. "
        "Sonuclari accuracy, precision, recall, F1 ve ROC-AUC ortalamalari olarak raporladik.",
    )
    st.plotly_chart(plot_kfold_scheme(), use_container_width=True)
    graph_analysis(
        "5-Fold Semasi Analizi",
        [
            "Her satir bir fold'u, her sutun veri parcasini temsil eder.",
            "Her turda bir parca test, kalan parcalar train olarak kullanilir.",
        ],
        [
            "Model tek bir bolunmeye bagli kalmadan bes farkli denemede degerlendirilir.",
            "Bu yapi daha adil ve daha guvenilir performans olcumu saglar.",
        ],
        [
            "Tum satirlarda test parcasi bir kez degisiyorsa, butun veri dolayli olarak test edilmis olur.",
            "Bu grafigi anlatirken train ve test rollerinin fold bazinda donustugunu vurgulayin.",
        ],
    )

    st.subheader("Age Group Cross-Validation Sonuclari")
    st.plotly_chart(
        plot_cv_chart("Age Group: 5-Fold Cross-Validation Ozeti", summary["age_group"]["cv_metrics"]),
        use_container_width=True,
    )
    graph_analysis(
        "Age Group Cross-Validation Analizi",
        [
            "Her bar ilgili metrik icin 5 fold ortalamasini, hata cubuklari ise standart sapmayi gosterir.",
            "Accuracy, precision, recall, F1 ve ROC-AUC birlikte okunur.",
        ],
        [
            "Ortalamalar yuksek ve standart sapmalar dusukse model farkli fold'larda tutarli calisiyor demektir.",
            "Age_group modeli bu projede stabil ve guclu bir siniflandirma performansi sergilemektedir.",
        ],
        [
            "Sadece ortalamaya degil, hata cubuklarina da bakin; kucuk hata cubugu modelin daha guvenilir oldugunu gosterir.",
            "F1 ve ROC-AUC yuksek oldugunda sinif ayirimi ve denge performansi birlikte guclu kabul edilir.",
        ],
    )
    st.dataframe(cv_dataframe(summary["age_group"]["cv_metrics"]), use_container_width=True)

    st.subheader("Gender Cross-Validation Sonuclari")
    st.plotly_chart(
        plot_cv_chart("Gender: 5-Fold Cross-Validation Ozeti", summary["gender"]["cv_metrics"]),
        use_container_width=True,
    )
    graph_analysis(
        "Gender Cross-Validation Analizi",
        [
            "Gender modeli icin de metrik ortalamalari ve fold bazli degiskenlik birlikte gosterilir.",
            "Bu kisim binary siniflandirma performansinin sadece tek bir test setine bagli olmadigini kanitlar.",
        ],
        [
            "Gender modelinin fold'lar arasi performansi yuksek ve tutarlidir.",
            "Bu durum modelin sentetik hedef uzerinde genellenebilir bir yapi kurdugunu gosterir.",
        ],
        [
            "Precision ve recall birlikte yuksekse model hem dogru pozitif uretiyor hem de gercek pozitifleri kacirmiyor demektir.",
            "ROC-AUC degerinin yuksek olmasi, karar esigi degisse bile ayrim gucunun iyi oldugunu gosterir.",
        ],
    )
    st.dataframe(cv_dataframe(summary["gender"]["cv_metrics"]), use_container_width=True)

elif page == "Modeller ve Benchmark":
    section_intro(
        "Modeller: Logistic Regression, Random Forest, Gradient Boosting",
        "Bu bolumde farkli modelleri kontrollu bicimde kiyasliyoruz. "
        "LazyClassifier kullanmak yerine, neyi neden denedigimizi acik anlatabilmek icin secili modellerle benchmark kurduk.",
    )
    concept_explainer(
        "Model Karsilastirmasi Neden Yapilir?",
        [
            "Makine ogrenmesinde ilk secilen model her zaman en iyi model olmayabilir. Bu nedenle birden fazla model ayni veri uzerinde ayni metriklerle denenir.",
            "Burada Random Forest, Gradient Boosting ve Logistic Regression secildi. Boylece hem agac tabanli modelleri hem de daha dogrusal bir olasilik modelini ayni anda gorebiliyoruz.",
            "Bu bolumde sadece test sonucu degil, cross-validation sonuclari da dikkate alinarak final model seciliyor. Yani secim tek bir sayiya gore degil, daha stabil performansa gore yapiliyor.",
        ],
    )
    method_note(
        "LazyClassifier neden kullanilmadi?",
        "LazyClassifier hizli deneme icin yararlidir fakat sunum ve savunma asamasinda model seciminin mantigini "
        "yeterince gostermeyebilir. Bu nedenle Random Forest, Gradient Boosting ve Logistic Regression ayrica benchmark edildi.",
    )
    method_note(
        "Gradient Boosting burada nerede?",
        "Gradient Boosting final model olmayabilir ama benchmark'ta yer alir ve dogrusal olmayan iliskileri yakalamadaki "
        "performansini diger modellerle karsilastirmamizi saglar.",
    )

    st.subheader("Age Group Benchmark")
    st.write(f"Secilen final model: `{summary['age_group']['selected_model']}`")
    st.plotly_chart(
        plot_benchmark_chart(
            "Age Group Benchmark: CV F1 Karsilastirmasi",
            summary["age_group"]["benchmark"],
            "cv_f1_mean",
            "Cross-Validation F1 Mean",
        ),
        use_container_width=True,
    )
    graph_analysis(
        "Age Group Benchmark Analizi",
        [
            "Bu grafik farkli modellerin cross-validation F1 ortalamalarini karsilastirir.",
            "Bar yuksekligi ne kadar fazlaysa ilgili model o hedefte o kadar iyi performans gostermistir.",
        ],
        [
            "Final model secimi tek tahmine gore degil, benchmark karsilastirmasina gore yapilmistir.",
            "Bu projede age_group icin en ustte kalan model final secim olarak alinmistir.",
        ],
        [
            "Barlar arasinda buyuk fark varsa model secimi nettir.",
            "Yakın degerler varsa ikinci karar kriteri olarak ROC-AUC ve standart sapma da goz onune alinabilir.",
        ],
    )
    st.dataframe(benchmark_dataframe(summary["age_group"]["benchmark"]), use_container_width=True)

    st.subheader("Gender Benchmark")
    st.write(f"Secilen final model: `{summary['gender']['selected_model']}`")
    st.plotly_chart(
        plot_benchmark_chart(
            "Gender Benchmark: CV F1 Karsilastirmasi",
            summary["gender"]["benchmark"],
            "cv_f1_mean",
            "Cross-Validation F1 Mean",
        ),
        use_container_width=True,
    )
    graph_analysis(
        "Gender Benchmark Analizi",
        [
            "Gender hedefi icin Logistic Regression, Random Forest ve Gradient Boosting sonuclari ayni eksende gosterilir.",
            "Boylece hangi modelin daha tutarli oldugu acikca gorulur.",
        ],
        [
            "Final model olarak secilen yontem, binary tahminde en guclu cross-validation davranisini veren modeldir.",
            "Bu yaklasim model secimini rastgele degil, veriye dayali hale getirir.",
        ],
        [
            "Bir modelin sadece accuracy degeri iyi olabilir; F1 ve ROC-AUC ile birlikte okumak gerekir.",
            "Bu grafik, neden LazyClassifier yerine kontrollu benchmark yaptigimizi gostermek icin de kullanilabilir.",
        ],
    )
    st.dataframe(benchmark_dataframe(summary["gender"]["benchmark"]), use_container_width=True)

elif page == "Sigmoid ve Softmax":
    section_intro(
        "Sigmoid ve Softmax: Modelin Olasilik Mantigi",
        "Bu projede final secilen model iki hedefte de Logistic Regression oldu. "
        "Bu nedenle binary problemde sigmoid mantigi, cok sinifli problemde ise softmax mantigi aktif olarak kullanildi.",
    )
    concept_explainer(
        "Sigmoid ve Softmax Nedir?",
        [
            "Sigmoid, herhangi bir karar skorunu 0 ile 1 arasinda bir olasiliga donusturen fonksiyondur. Ikili siniflandirmada modelin bir sinifa ait olma olasiligini yorumlamak icin kullanilir.",
            "Softmax ise birden fazla sinif oldugunda her sinif icin olasilik uretir ve bu olasiliklarin toplami 1 olur. Coklu siniflandirma problemlerinde kullanilan mantik budur.",
            "Bu projede gender ikili oldugu icin sigmoid mantigi, age_group uc sinifli oldugu icin softmax mantigi anlatilmaktadir. Yani bu kavramlar teorik degil, dogrudan modelin olasilik ciktilariyla baglantili olarak gosterilmektedir.",
        ],
    )
    method_note(
        "Sigmoid'i nerede kullandik?",
        "Gender ikili siniflandirma oldugu icin model iki sinif arasindaki olasiligi sigmoid benzeri bir donusumle uretir.",
    )
    st.plotly_chart(plot_sigmoid_curve(), use_container_width=True)
    graph_analysis(
        "Sigmoid Grafigi Analizi",
        [
            "Sigmoid fonksiyonu, karar skorlarini 0 ile 1 arasina sıkıştırır.",
            "Boylece modelin bir sinifa ait olma olasiligi yorumlanabilir hale gelir.",
        ],
        [
            "Negatif skorlar 0'a, pozitif skorlar 1'e yaklasir; orta nokta karar esigini temsil eder.",
            "Bu nedenle binary siniflandirmada sigmoid mantigi olasilik yorumlamasi icin uygundur.",
        ],
        [
            "Egrinin ortasindaki bolge karar degisimine duyarli alandir.",
            "Uclardaki bolgeler modelin kendinden daha emin oldugu tahminleri temsil eder.",
        ],
    )

    gender_demo_features = get_feature_frame(data.iloc[[0]])
    gender_probabilities = gender_model.predict_proba(gender_demo_features)[0]
    gender_labels = [str(label) for label in gender_model.classes_]
    st.plotly_chart(
        plot_probability_bars(gender_labels, gender_probabilities, "Gender Modeli: Ornek Predict_Proba Ciktisi"),
        use_container_width=True,
    )
    graph_analysis(
        "Gender Predict_Proba Analizi",
        [
            "Bu grafik tek bir ornek icin modelin her sinifa verdigi olasiligi gosterir.",
            "En yuksek bar, modelin tahmin ettigi sinifi temsil eder.",
        ],
        [
            "Siniflar arasindaki fark ne kadar buyukse model o kadar emindir.",
            "Iki bar birbirine yakin olsaydi model kararsiz yorumlanabilirdi.",
        ],
        [
            "Bu tur bir grafik, tahmini sadece etiket olarak degil, guven seviyesiyle birlikte anlatmanizi saglar.",
            "Sunumda modelin ne kadar emin oldugunu gostermek icin cok kullanislidir.",
        ],
    )

    method_note(
        "Softmax'i nerede kullandik?",
        "Age_group uc sinifli oldugu icin model, Genc-Orta-Yasli siniflarina ait olasiliklari birlikte hesaplar. "
        "Bu mantik softmax tarafina karsilik gelir.",
    )
    st.plotly_chart(plot_softmax_example(), use_container_width=True)
    graph_analysis(
        "Softmax Grafigi Analizi",
        [
            "Softmax, birden fazla sinifin olasiligini ayni anda uretir ve toplamlari 1 olur.",
            "Bu grafik uc sinifli bir problemde olasiligin nasil dagitildigini gosterir.",
        ],
        [
            "En yuksek olasiliga sahip sinif modelin secimi olur.",
            "Diger siniflarin da sifir olmamasi modelin alternatif siniflari da bir miktar dikkate aldigini gosterir.",
        ],
        [
            "Siniflarin olasiliklarini birlikte gormek, modelin kararlilik duzeyini anlamayi kolaylastirir.",
            "Tek bir etiket yerine tam olasilik dagilimini gormek yorumlamayi guclendirir.",
        ],
    )

    age_demo_features = get_feature_frame(data.iloc[[0]])
    age_probabilities = age_model.predict_proba(age_demo_features)[0]
    age_labels = [str(label) for label in age_model.classes_]
    st.plotly_chart(
        plot_probability_bars(age_labels, age_probabilities, "Age Group Modeli: Ornek Predict_Proba Ciktisi"),
        use_container_width=True,
    )
    graph_analysis(
        "Age Group Predict_Proba Analizi",
        [
            "Bu grafik tek bir ornek icin Genc, Orta ve Yasli siniflarina ait olasiliklari gosterir.",
            "Barlardan biri belirgin bicimde yuksekse model karari daha nettir.",
        ],
        [
            "Coklu siniflandirmada karar sadece etikete degil, sinif olasilik dagilimina gore de degerlendirilebilir.",
            "Bu da softmax mantiginin pratikte nasil kullanildigini gosterir.",
        ],
        [
            "Eger iki sinif birbirine yakin olasilik aliyorsa, ilgili ornek sinif sinirina yakin olabilir.",
            "Bu tip ornekler modelin zorlandigi bolgeleri anlamak icin yararlidir.",
        ],
    )

elif page == "Regresyon":
    section_intro(
        "Regresyon: Sayisal Age Tahminini Yardimci Olarak Inceleme",
        "Bu proje ana omurgada siniflandirma kullaniyor. Buna ragmen, sayisal age tahmini yapsaydik nasil bir tablo "
        "cikardi sorusunu gostermek icin yardimci regresyon analizi de eklendi.",
    )
    concept_explainer(
        "Regresyon Nedir ve Bu Projede Neden Yardimci Olarak Var?",
        [
            "Regresyon, sinif degil sayisal deger tahmini yapan makine ogrenmesi yaklasimidir. Eger hedefimiz age_group degil de dogrudan age sayisini tahmin etmek olsaydi, temel problem turumuz regresyon olurdu.",
            "Bu proje rubrik geregi siniflandirma merkezli kuruldu. Ancak sayisal age tahmininin de gosterilmesi istendigi icin regresyon yardimci analiz olarak eklendi.",
            "Burada amac, siniflandirma omurgasini bozmadan, numeric age tahmininin ne kadar iyi yapilabildigini gostermek ve projeyi daha kapsamli hale getirmektir.",
        ],
    )
    method_note(
        "Regresyonu bu projede nasil kullandik?",
        "Final hedefi degistirmeden, numeric age tahminini bir yardimci analiz olarak kurduk. "
        "Burada amac siniflandirma omurgasini bozmak degil, sayisal tahmin tarafini da gostermekti.",
    )
    st.write(f"Secilen regresyon modeli: `{summary['regression']['selected_model']}`")
    st.plotly_chart(
        plot_benchmark_chart(
            "Regresyon Benchmark: CV RMSE Karsilastirmasi",
            summary["regression"]["benchmark"],
            "cv_rmse_mean",
            "Cross-Validation RMSE",
        ),
        use_container_width=True,
    )
    graph_analysis(
        "Regresyon Benchmark Analizi",
        [
            "Bu grafik farkli regresyon modellerinin cross-validation RMSE degerlerini karsilastirir.",
            "RMSE ne kadar dusukse modelin sayisal tahmin hatasi o kadar azdir.",
        ],
        [
            "Bu projede regresyon ana omurga degil, yardimci analizdir; yine de sayisal age tahmininde hangi modelin daha iyi oldugu gorulebilir.",
            "En dusuk RMSE veren model yardimci regresyon tarafinda daha uygun kabul edilir.",
        ],
        [
            "Siniflandirmadan farkli olarak burada yuksek deger degil dusuk hata aranir.",
            "Bu nedenle bu grafiği yorumlarken en kucuk barin daha iyi oldugunu vurgulayin.",
        ],
    )
    st.dataframe(pd.DataFrame(summary["regression"]["benchmark"]), use_container_width=True)

    st.subheader("Actual vs Predicted Age")
    st.write("Bu grafik, en iyi regresyon modelinin gercek age ile tahmin edilen age arasindaki uyumunu gosterir.")
    render_big_image(summary["regression"]["scatter_plot"], "Regression: Actual vs Predicted Age")
    graph_analysis(
        "Actual vs Predicted Age Analizi",
        [
            "X ekseni gercek age, Y ekseni modelin tahmin ettigi age degerlerini gosterir.",
            "Kesikli diagonal dogru, mukemmel tahmin hattidir.",
        ],
        [
            "Noktalar diagonal cizgiye yakin oldukca modelin tahmini gercege daha yakindir.",
            "Genis sapmalar varsa model belirli araliklarda daha fazla hata yapiyor olabilir.",
        ],
        [
            "Bu grafigi yorumlarken noktalarin genel olarak diagonal etrafinda toplanip toplanmadigina bakilir.",
            "Eger sistematik olarak bir yonde kayma varsa model age'i fazla ya da eksik tahmin ediyor olabilir.",
        ],
    )

elif page == "Kumeleme ve Apriori":
    section_intro(
        "Kumeleme ve Birliktelik Analizi",
        "Bu bolum gozetimsiz ve iliski kesfi odakli iki yontemi gosterir: K-Means kumeleme ve Apriori birliktelik analizi. "
        "Bu yontemler ana tahmin modelinin yerine gecmez; veriyi farkli acilardan yorumlamamizi saglar.",
    )
    concept_explainer(
        "Kumeleme ve Apriori Nedir?",
        [
            "Kumeleme, etiket olmadan benzer gozlemleri ayni grup altinda toplamaya calisan gozetimsiz ogrenme yontemidir. Bu projede K-Means kullanildi.",
            "Apriori ise veri icinde birlikte sik gorulen kaliplari bulur. Yani hangi ozelliklerin beraber ortaya cikma egiliminde oldugunu support, confidence ve lift ile anlatir.",
            "Bu iki yontem ana tahmin modelini degistirmez. Buradaki amac, veriye sadece tahmin gozuyle degil, desen ve kural kesfi gozuyle de bakmaktir.",
        ],
    )
    method_note(
        "Kumeleme nerede kullanildi?",
        "K-Means ile verinin etiket kullanmadan kendi icinde dogal gruplar olusturup olusturmadigina bakildi.",
    )
    st.write(
        f"En iyi k degeri: `{summary['clustering']['best_k']}` | "
        f"silhouette score: `{summary['clustering']['best_silhouette_score']}`"
    )
    st.dataframe(pd.DataFrame(summary["clustering"]["silhouette_scores"]), use_container_width=True)
    render_big_image(summary["clustering"]["silhouette_plot"], "K-Means Silhouette Scores")
    graph_analysis(
        "Silhouette Scores Analizi",
        [
            "Bu grafik farkli kume sayilari icin silhouette score degerlerini gosterir.",
            "Silhouette score, bir noktanin kendi kumesine ne kadar iyi uydugunu ve diger kumelerden ne kadar ayrildigini olcer.",
        ],
        [
            "En yuksek score hangi k degerindeyse, o kume sayisi daha mantikli kabul edilir.",
            "Bu projede secilen best_k degeri bu grafikten elde edilmistir.",
        ],
        [
            "Skor ne kadar yuksekse kumeleme o kadar anlamli yorumlanir.",
            "Tum skorlar dusukse veri kumeleme icin cok net ayrismiyor olabilir.",
        ],
    )
    render_big_image(summary["clustering"]["cluster_plot"], "K-Means Cluster Projection")
    graph_analysis(
        "Cluster Projection Analizi",
        [
            "Bu grafik, boyut indirgeme sonrasi verinin iki eksende nasil kumelendiginin gorunur halidir.",
            "Renkler kume etiketlerini, isaretler ise age_group bilgisini yansitir.",
        ],
        [
            "Kumeler uzayda ayrisiyorsa gozetimsiz ogrenme ile dogal gruplar bulunabildigi anlasilir.",
            "Age_group isaretleriyle kume yapisi arasinda benzerlik varsa etiketli ve etiketsiz desenler bir miktar ortusebilir.",
        ],
        [
            "Kumeler tamamen ust uste binmiyorsa kumeleme anlamli olabilir.",
            "Bu grafik siniflandirma disinda, verinin kendi dogal yapisini anlatmak icin kullanilir.",
        ],
    )

    method_note(
        "Apriori nerede kullanildi?",
        "Apriori ile birlikte sik gorulen ozellik kombinasyonlari bulundu. Buradaki amac tahmin yapmak degil, "
        "veri icindeki birliktelik kurallarini support, confidence ve lift ile gostermekti.",
    )
    st.plotly_chart(plot_apriori_lift_chart(summary["apriori"]["top_rules"]), use_container_width=True)
    graph_analysis(
        "Apriori Lift Grafigi Analizi",
        [
            "Bu grafik en guclu birliktelik kurallarini lift degerine gore siralar.",
            "Lift, iki olayin birlikte gorulmesinin tesadufi beklentiden ne kadar daha guclu oldugunu gosterir.",
        ],
        [
            "Lift degeri yuksek olan kurallar veri icinde anlamli birliktelik tasir.",
            "Bu sayede hangi ozellik kombinasyonlarinin birlikte ortaya cikma egiliminde oldugu gorulur.",
        ],
        [
            "Support ve confidence ile birlikte okumak gerekir; tek basina lift yeterli degildir.",
            "Bu grafik tahmin degil, veri icindeki kural yapisini anlatmak icin yorumlanir.",
        ],
    )
    st.dataframe(pd.DataFrame(summary["apriori"]["top_rules"]), use_container_width=True)
    render_big_image(summary["apriori"]["plot_path"], "Apriori Top Rules by Lift")
    graph_analysis(
        "Apriori Statik Grafigi Analizi",
        [
            "Bu PNG grafik Plotly ciziminin kaydedilmis ve buyutulmus sunum versiyonudur.",
            "En ustteki kurallar en yuksek lift degerine sahiptir.",
        ],
        [
            "Birliktelik yapisinin hangi kuralda daha guclu oldugu gorsel olarak kolayca fark edilir.",
            "Bu da Apriori'nin veri icindeki baskin kural desenlerini sundugunu gosterir.",
        ],
        [
            "Kurallari okurken once antecedent ve consequent taraflarini ayirmak gerekir.",
            "Yuksek lift, support ve confidence bir aradaysa kural daha anlamli kabul edilir.",
        ],
    )

elif page == "XAI: SHAP ve LIME":
    section_intro(
        "Aciklanabilir Yapay Zeka: SHAP ve LIME",
        "Bu bolumde modelin sadece ne sonuc verdigini degil, o sonuca neden gittigini de gosteriyoruz. "
        "SHAP genel model davranisini, LIME ise tek bir ornegin yerel karar mantigini aciklar.",
    )
    concept_explainer(
        "Aciklanabilir Yapay Zeka Neden Gereklidir?",
        [
            "Bir modelin yuksek basari vermesi tek basina yeterli olmayabilir. Ozellikle sunum ve savunma asamasinda, modelin kararini hangi ozelliklerin nasil etkiledigini gostermek gerekir.",
            "SHAP daha global bir yaklasim sunar; modelin tum veri boyunca hangi ozellikleri ne kadar kullandigini aciklar. LIME ise tek bir tahminin neden o sekilde ciktigini yerel olarak anlatir.",
            "Bu projede her iki yontem de eklendi cunku sadece basariyi degil, karar mantigini da gostermek istedik.",
        ],
    )
    method_note(
        "LIME ile SHAP arasindaki fark",
        "SHAP global bir bakis sunar; tum veri uzerindeki ozellik etkilerini toplar. "
        "LIME ise secilen tek bir gozlem icin hangi ozelliklerin karari nasil itip cektigini gosterir.",
    )

    st.subheader("SHAP: Global Ozellik Etkisi")
    st.write("Bu grafik gender modeli icin en etkili ozelliklerin tum veri boyunca ortalama etkisini gosterir.")
    render_big_image(PLOTS_DIR / "gender_shap_summary.png", "SHAP Summary")
    graph_analysis(
        "SHAP Summary Analizi",
        [
            "SHAP summary, modelin tum veri boyunca hangi ozellikleri ne kadar kullandigini gosterir.",
            "Ust siralarda yer alan ozellikler model kararinda daha baskin rol oynar.",
        ],
        [
            "Bu projede fosil boyutu ve fosil agirligi gibi ozellikler model icin en belirgin belirleyiciler arasindadir.",
            "Yani model karar verirken fiziksel olculeri guclu sekilde dikkate almaktadir.",
        ],
        [
            "Ust siralarda yer alan ozellikler sunumda modelin en onemli girdileri olarak anlatilabilir.",
            "SHAP global yorum sagladigi icin tek bir ornek degil, genel davranis icin okunur.",
        ],
    )
    shap_frame = pd.DataFrame(summary["gender"]["top_shap_features"]).sort_values("mean_abs_shap")
    st.plotly_chart(
        plot_feature_contributions("SHAP Top Features", shap_frame, "mean_abs_shap"),
        use_container_width=True,
    )
    graph_analysis(
        "SHAP Top Features Bar Grafigi Analizi",
        [
            "Bu grafik SHAP ozetinin sayisal bar versiyonudur.",
            "Mean absolute SHAP degeri, ilgili ozelligin model kararini ortalama ne kadar etkiledigini gosterir.",
        ],
        [
            "Bar ne kadar uzunsa ozelligin modeldeki etkisi o kadar yuksektir.",
            "Boylece ozellik onemlerini nicel olarak siralayabiliriz.",
        ],
        [
            "Bu grafiği yorumlarken en yuksek katkili ozelliklere odaklanin.",
            "En alttaki ozellikler daha az etkili olsa da tamamen onemsiz demek degildir.",
        ],
    )
    st.dataframe(shap_frame.sort_values("mean_abs_shap", ascending=False), use_container_width=True)

    st.subheader("LIME: Yerel Tahmin Aciklamasi")
    st.write(
        "Bu kisim tek bir ornegin neden belirli bir gender sinifina atandigini gosterir. "
        "Pozitif agirliklar secilen sinifi destekler, negatif agirliklar ise ters yonde etki eder."
    )
    render_big_image(PLOTS_DIR / "gender_lime_explanation.png", "LIME Local Explanation")
    graph_analysis(
        "LIME Local Explanation Analizi",
        [
            "Bu grafik secilen tek bir ornegin tahmini icin hangi ozelliklerin pozitif veya negatif etki yaptigini gosterir.",
            "Pozitif katkilar secilen sinifi iter, negatif katkilar ise ters yonde baski yapar.",
        ],
        [
            "Modelin neden o tekil tahmini verdigini ornek bazinda anlayabiliriz.",
            "Bu, SHAP'in genel yorumundan farkli olarak daha yerel ve spesifik bir aciklama saglar.",
        ],
        [
            "Bu grafigi tek bir gozlemi savunmak icin kullanin; genel model davranisini anlatmak icin degil.",
            "Ozellik agirliklarinin isaretine ve buyuklugune birlikte bakmak gerekir.",
        ],
    )
    lime_frame = pd.DataFrame(summary["gender"]["lime_explanation"]["top_features"]).sort_values("weight")
    st.plotly_chart(
        plot_feature_contributions("LIME Feature Contributions", lime_frame, "weight"),
        use_container_width=True,
    )
    graph_analysis(
        "LIME Feature Contributions Bar Grafigi Analizi",
        [
            "Bu grafik LIME aciklamasini bar seklinde daha okunur hale getirir.",
            "Pozitif ve negatif agirliklar, ozelligin ilgili tahmine hangi yonde etki ettigini gosterir.",
        ],
        [
            "Buyuk pozitif barlar modelin secilen sinifa yonelmesini destekler.",
            "Buyuk negatif barlar ise ayni ornekte alternatif sinifa cekme etkisi yaratir.",
        ],
        [
            "Bu tur grafikler model kararini insan diline yaklastirmak icin idealdir.",
            "Yorum yaparken sadece en buyuk 2-3 ozellige odaklanmak sunumda daha etkili olur.",
        ],
    )
    st.write(f"Tahmin edilen sinif: `{summary['gender']['lime_explanation']['predicted_label']}`")
    st.json(summary["gender"]["lime_explanation"]["predicted_probabilities"])
    st.dataframe(lime_frame.sort_values("weight", ascending=False), use_container_width=True)

elif page == "Tahmin Araci":
    section_intro(
        "Tahmin Araci",
        "Bu sayfa projenin kullanilabilir tarafidir. Burada tekli girisle anlik tahmin alinabilir veya uygun sutunlara sahip bir CSV dosyasi ile toplu tahmin yapilabilir.",
    )
    concept_explainer(
        "Bu Sayfa Ne Ise Yariyor?",
        [
            "Sunumun onceki sayfalari modeli anlatir, bu sayfa ise modeli kullandirir. Yani proje burada teorik bir analiz olmaktan cikarak bir karar destek araci gibi davranmaya baslar.",
            "Tekli tahmin kismina kullanici ham olcumleri girer. Sistem gerekli turetilmis ozellikleri otomatik olusturur ve age_group ile gender tahminlerini olasiliklarla birlikte verir.",
            "Toplu tahmin kisminda ise bir CSV dosyasi yuklenerek birden fazla gozlem icin ayni anda tahmin uretilebilir. Bu kisim projenin test edilebilir ve kullanilabilir tarafini guclendirir.",
        ],
    )

    st.subheader("Tekli Tahmin")
    st.write(
        "Asagidaki formda ham ozellikler girilir. Model once gerekli turetilmis ozellikleri olusturur, "
        "ardindan age_group ve gender tahminlerini olasiliklarla birlikte dondurur."
    )

    with st.form("single_prediction_form"):
        period_options = sorted(data["geological_period"].astype(str).unique().tolist())
        polarity_options = sorted(data["paleomagnetic_data"].astype(str).unique().tolist())
        inclusion_options = ["True", "False"]
        rock_options = sorted(data["surrounding_rock_type"].astype(str).unique().tolist())
        position_options = sorted(data["stratigraphic_position"].astype(str).unique().tolist())

        col1, col2, col3 = st.columns(3)
        uranium = col1.number_input("uranium_lead_ratio", value=float(defaults["uranium_lead_ratio"]))
        carbon = col2.number_input("carbon_14_ratio", value=float(defaults["carbon_14_ratio"]))
        decay = col3.number_input("radioactive_decay_series", value=float(defaults["radioactive_decay_series"]))
        depth = col1.number_input("stratigraphic_layer_depth", value=float(defaults["stratigraphic_layer_depth"]))
        period = col2.selectbox(
            "geological_period",
            period_options,
            index=safe_option_index(period_options, defaults["geological_period"]),
        )
        polarity = col3.selectbox(
            "paleomagnetic_data",
            polarity_options,
            index=safe_option_index(polarity_options, defaults["paleomagnetic_data"]),
        )
        inclusion = col1.selectbox(
            "inclusion_of_other_fossils",
            inclusion_options,
            index=safe_option_index(inclusion_options, defaults["inclusion_of_other_fossils"]),
        )
        isotope = col2.number_input("isotopic_composition", value=float(defaults["isotopic_composition"]))
        rock = col3.selectbox(
            "surrounding_rock_type",
            rock_options,
            index=safe_option_index(rock_options, defaults["surrounding_rock_type"]),
        )
        position = col1.selectbox(
            "stratigraphic_position",
            position_options,
            index=safe_option_index(position_options, defaults["stratigraphic_position"]),
        )
        size = col2.number_input("fossil_size", value=float(defaults["fossil_size"]))
        weight = col3.number_input("fossil_weight", value=float(defaults["fossil_weight"]))
        submitted = st.form_submit_button("Tahmin Et")

    if submitted:
        input_df = pd.DataFrame(
            [
                {
                    "uranium_lead_ratio": uranium,
                    "carbon_14_ratio": carbon,
                    "radioactive_decay_series": decay,
                    "stratigraphic_layer_depth": depth,
                    "geological_period": period,
                    "paleomagnetic_data": polarity,
                    "inclusion_of_other_fossils": inclusion,
                    "isotopic_composition": isotope,
                    "surrounding_rock_type": rock,
                    "stratigraphic_position": position,
                    "fossil_size": size,
                    "fossil_weight": weight,
                }
            ]
        )
        features = get_feature_frame(input_df)
        age_prediction = age_model.predict(features)[0]
        gender_prediction = gender_model.predict(features)[0]
        age_probability = age_model.predict_proba(features).max()
        gender_probability = gender_model.predict_proba(features).max()
        st.success(
            f"Yas grubu tahmini: {age_prediction} | guven: {age_probability:.3f} | "
            f"gender tahmini: {gender_prediction} | guven: {gender_probability:.3f}"
        )

    st.subheader("Toplu Tahmin")
    st.write(
        "CSV dosyasi gerekli ham sutunlari iceriyorsa, model tum satirlara tek seferde tahmin ekler ve sonucu indirilebilir hale getirir."
    )
    uploaded_file = st.file_uploader("Ham ozellikleri iceren CSV yukle", type=["csv"])
    if uploaded_file is not None:
        uploaded_df = pd.read_csv(uploaded_file)
        missing_columns = validate_inference_columns(uploaded_df)
        if missing_columns:
            st.error(f"Eksik sutunlar: {missing_columns}")
        else:
            batch_features = get_feature_frame(uploaded_df)
            batch_result = uploaded_df.copy()
            batch_result["predicted_age_group"] = age_model.predict(batch_features)
            batch_result["predicted_gender"] = gender_model.predict(batch_features)
            st.dataframe(batch_result.head(20), use_container_width=True)
            st.download_button(
                "Tahmin Sonuclarini Indir",
                batch_result.to_csv(index=False).encode("utf-8"),
                file_name="fossil_predictions.csv",
                mime="text/csv",
            )
