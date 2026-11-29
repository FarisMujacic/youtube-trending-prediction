"""Central, machine-independent project configuration."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
DATASET_MANIFEST_PATH = DATA_DIR / "dataset_manifest.json"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"
MODELS_DIR = RESULTS_DIR / "models"

US_VIDEOS_FILENAME = "USvideos.csv"
US_CATEGORIES_FILENAME = "US_category_id.json"
US_VIDEOS_PATH = RAW_DATA_DIR / US_VIDEOS_FILENAME
US_CATEGORIES_PATH = RAW_DATA_DIR / US_CATEGORIES_FILENAME

RANDOM_SEED = 42
PREDICTION_WINDOW_DAYS = 7
POSITIVE_TARGET_MIN_DAYS = 5
TEMPORAL_PURGE_DAYS = PREDICTION_WINDOW_DAYS - 1
TARGET_COLUMN = "stays_trending_5_of_7"
DEFAULT_CLASSIFICATION_THRESHOLD = 0.5

ORIGINAL_COLUMNS = (
    "video_id",
    "trending_date",
    "title",
    "channel_title",
    "category_id",
    "publish_time",
    "tags",
    "views",
    "likes",
    "dislikes",
    "comment_count",
    "thumbnail_link",
    "comments_disabled",
    "ratings_disabled",
    "video_error_or_removed",
    "description",
)

METADATA_FEATURES = (
    "category_id",
    "title_length",
    "title_word_count",
    "title_uppercase_ratio",
    "title_exclamation_count",
    "title_question_count",
    "description_length",
    "tag_count",
    "publication_hour",
    "publication_weekday",
    "publication_is_weekend",
    "publication_lag_days",
)

ENGAGEMENT_FEATURES = (
    "views",
    "likes",
    "dislikes",
    "comment_count",
    "like_to_view_ratio",
    "dislike_to_view_ratio",
    "comment_to_view_ratio",
    "engagement_rate",
    "approval_ratio",
    "ratings_disabled",
    "comments_disabled",
)

EXPERIMENT_FEATURES = {
    "A": METADATA_FEATURES,
    "B": METADATA_FEATURES + ENGAGEMENT_FEATURES,
}

PRIMARY_METRICS = ("f1", "average_precision")
SECONDARY_METRICS = (
    "accuracy", "precision", "recall", "pr_auc", "roc_auc",
    "balanced_accuracy", "specificity",
)

