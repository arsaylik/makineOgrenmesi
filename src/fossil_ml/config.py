from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "test_data.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
MODELS_DIR = ARTIFACTS_DIR / "models"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
PROCESSED_DATA_PATH = ARTIFACTS_DIR / "processed_dataset.csv"

RANDOM_STATE = 42
AGE_LABELS = ["Genc", "Orta", "Yasli"]

RAW_COLUMNS = [
    "uranium_lead_ratio",
    "carbon_14_ratio",
    "radioactive_decay_series",
    "stratigraphic_layer_depth",
    "geological_period",
    "paleomagnetic_data",
    "inclusion_of_other_fossils",
    "isotopic_composition",
    "surrounding_rock_type",
    "stratigraphic_position",
    "fossil_size",
    "fossil_weight",
    "age",
]

DERIVED_COLUMNS = [
    "size_weight_ratio",
    "decay_depth_interaction",
    "isotope_balance",
    "rock_density_signal",
]
