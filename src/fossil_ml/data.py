from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import AGE_LABELS, DATA_PATH, DERIVED_COLUMNS, RANDOM_STATE, RAW_COLUMNS


PERIOD_BIAS = {
    "Cambrian": -0.15,
    "Ordovician": -0.05,
    "Silurian": 0.0,
    "Devonian": 0.08,
    "Carboniferous": 0.12,
    "Permian": 0.05,
    "Triassic": 0.02,
    "Jurassic": 0.06,
    "Cretaceous": 0.10,
    "Paleogene": -0.08,
    "Neogene": -0.12,
}

ROCK_BIAS = {
    "Limestone": 0.10,
    "Sandstone": -0.08,
    "Shale": 0.06,
    "Conglomerate": -0.02,
}

ROCK_DENSITY_SIGNAL = {
    "Limestone": 2.71,
    "Sandstone": 2.32,
    "Shale": 2.48,
    "Conglomerate": 2.65,
}


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Ham veri setini yukler ve beklenen sutunlari dogrular."""

    df = pd.read_csv(path)
    expected = set(RAW_COLUMNS)
    missing = expected.difference(df.columns)
    if missing:
        raise ValueError(f"Eksik sutunlar: {sorted(missing)}")
    return df


def _normalize_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Bool alanlari tutarli string forma cevirir."""

    data = df.copy()
    data["inclusion_of_other_fossils"] = (
        data["inclusion_of_other_fossils"].astype(str).replace({"True": "True", "False": "False"})
    )
    return data


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ham olcumlerden yeni ozellikler turetir.

    Bu turetilmis alanlar, dogrudan ham sutunlarda gorunmeyen iliskileri modele tasimak icin eklenir.
    """

    data = _normalize_flags(df)

    if "size_weight_ratio" not in data.columns:
        # Oran bilgisi, ayni buyuklukte ama farkli agirlikta fosilleri ayirt etmeye yardimci olur.
        ratio = data["fossil_size"] / data["fossil_weight"].replace(0, np.nan)
        data["size_weight_ratio"] = ratio.replace([np.inf, -np.inf], np.nan)
        data["size_weight_ratio"] = data["size_weight_ratio"].fillna(data["size_weight_ratio"].median())

    if "decay_depth_interaction" not in data.columns:
        # Derinlik ve bozunma etkisini birlikte modellemek icin carpim ozelligi olusturulur.
        data["decay_depth_interaction"] = (
            data["radioactive_decay_series"] * data["stratigraphic_layer_depth"]
        )

    if "isotope_balance" not in data.columns:
        # Izotop verilerini tek bir dengeli sinyal haline getirir.
        data["isotope_balance"] = (
            data["uranium_lead_ratio"] + data["isotopic_composition"] - data["carbon_14_ratio"]
        )

    if "rock_density_signal" not in data.columns:
        # Kaya tipini tamamen kategorik bir alan olmaktan cikarip fiziksel bir sinyale baglar.
        data["rock_density_signal"] = data["surrounding_rock_type"].map(ROCK_DENSITY_SIGNAL).astype(float)

    return data


def create_age_group(df: pd.DataFrame) -> pd.DataFrame:
    """Sayisal yasi dengeli uc sinifli bir yas grubuna donusturur."""

    data = df.copy()
    data["age_group"] = pd.qcut(data["age"], q=3, labels=AGE_LABELS)
    data["age_group"] = data["age_group"].astype(str)
    return data


def _zscore(series: pd.Series) -> pd.Series:
    """Seriyi standartlastirir; sentetik skor uretiminde kullanilir."""

    return (series - series.mean()) / series.std(ddof=0)


def create_synthetic_gender(df: pd.DataFrame, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """
    Veri setinde olmayan gender etiketini tekrar uretilebilir sekilde olusturur.

    Gercek bir biyolojik cinsiyet verisi olmadigi icin bu alan sadece proje amacli sentetik etikettir.
    """

    data = df.copy()
    rng = np.random.default_rng(random_state)

    # Farkli olcumler ortak bir latent skora katkida bulunur.
    size_signal = _zscore(data["fossil_size"])
    weight_signal = _zscore(data["fossil_weight"])
    depth_signal = _zscore(data["stratigraphic_layer_depth"])
    isotope_signal = _zscore(data["isotope_balance"])
    inclusion_signal = data["inclusion_of_other_fossils"].map({"True": 1.0, "False": 0.0})
    period_signal = data["geological_period"].map(PERIOD_BIAS).fillna(0.0)
    rock_signal = data["surrounding_rock_type"].map(ROCK_BIAS).fillna(0.0)
    position_signal = data["stratigraphic_position"].map({"Top": -0.18, "Middle": 0.0, "Bottom": 0.18})
    polarity_signal = data["paleomagnetic_data"].map(
        {"Normal polarity": 0.08, "Reversed polarity": -0.08}
    )
    noise = rng.normal(0.0, 0.18, size=len(data))

    latent_score = (
        0.55 * size_signal
        + 0.45 * weight_signal
        + 0.18 * depth_signal
        + 0.15 * isotope_signal
        + 0.16 * inclusion_signal
        + 0.12 * period_signal
        + 0.08 * rock_signal
        + 0.10 * position_signal
        + 0.08 * polarity_signal
        + noise
    )
    probability = 1.0 / (1.0 + np.exp(-latent_score))
    threshold = float(np.median(probability))
    data["gender"] = np.where(probability >= threshold, "Male", "Female")
    return data


def prepare_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Butun veri hazirlama adimlarini tek noktadan calistirir."""

    data = add_engineered_features(df)
    data = create_age_group(data)
    data = create_synthetic_gender(data)
    return data


def get_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Model girdisi olacak ozellik matrisini dondurur."""

    data = add_engineered_features(df)
    return data.drop(columns=["age", "age_group", "gender"], errors="ignore")


def get_default_input_row(df: pd.DataFrame) -> dict[str, object]:
    """Streamlit formu icin makul varsayilan degerler uretir."""

    base = load_dataset() if df.empty else df
    defaults: dict[str, object] = {}
    for column in RAW_COLUMNS:
        if column == "age":
            continue
        if pd.api.types.is_bool_dtype(base[column]):
            defaults[column] = "True" if bool(base[column].mode().iloc[0]) else "False"
            continue
        if pd.api.types.is_numeric_dtype(base[column]):
            defaults[column] = float(base[column].median())
        else:
            defaults[column] = base[column].astype(str).mode().iloc[0]
    return defaults


def validate_inference_columns(df: pd.DataFrame) -> list[str]:
    """Toplu tahmin icin gerekli giris sutunlarini kontrol eder."""

    expected = [column for column in RAW_COLUMNS if column != "age"]
    return [column for column in expected if column not in df.columns]


def describe_preprocessing() -> list[str]:
    """Rapor ve arayuzde gosterilecek veri on isleme ozetini dondurur."""

    return [
        "Sayisal degiskenler median ile doldurulup StandardScaler ile olceklendirildi.",
        "Kategorik degiskenler en sik gozlem ile doldurulup One-Hot Encoding ile sayisallastirildi.",
        "Age degiskeni qcut ile uc dengeli sinifa ayrildi: Genc, Orta, Yasli.",
        "Size/weight ratio, decay-depth interaction, isotope balance ve rock density signal turetilmis ozellikler olarak eklendi.",
        "Gender etiketi veri setinde olmadigi icin sabit tohumlu, tekrar uretilebilir bir sentetik skor fonksiyonuyla uretildi.",
    ]


def get_derived_columns() -> list[str]:
    """Turetilen ozelliklerin isimlerini listeler."""

    return list(DERIVED_COLUMNS)
