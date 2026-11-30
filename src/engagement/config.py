"""Project-wide constants: seed, columns, allowed values and generation parameters."""

from pathlib import Path

SEED = 42
N_POSTS = 1500

CLASS_ORDER = ["Low", "Medium", "High"]

# Fixed business thresholds on the weighted engagement rate (%), see calibrate_thresholds().
LOW_MEDIUM_THRESHOLD = 5.4
MEDIUM_HIGH_THRESHOLD = 9.0
CALIBRATION_ROWS = 100_000
CALIBRATION_SEED = 2026
CALIBRATION_PERCENTILES = (40, 75)

COMMENT_WEIGHT = 2
SHARE_WEIGHT = 3

ID_COLUMN = "post_id"
GIVEN_FEATURES = ["content_type", "time_posted", "follower_count"]
EXTRA_FEATURES = ["day_of_week", "hashtag_count", "caption_length", "account_category"]
OUTCOME_COLUMNS = ["likes", "comments", "shares", "engagement_rate"]
LABEL_COLUMN = "engagement_level"
COLUMNS = [ID_COLUMN, *GIVEN_FEATURES, *EXTRA_FEATURES, *OUTCOME_COLUMNS, LABEL_COLUMN]

ALLOWED_VALUES = {
    "content_type": ["Image", "Video", "Carousel", "Text"],
    "day_of_week": [
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    ],
    "account_category": ["Fashion", "Food", "Tech", "Travel", "Fitness", "Entertainment"],
}
MAX_HASHTAGS = 30
MAX_CAPTION_LENGTH = 2200
MIN_FOLLOWERS = 1
HOURS_PER_DAY = 24

# Accepted spellings (lower case, trimmed) of every categorical value.
CATEGORY_ALIASES = {
    "content_type": {"reel": "Video", "photo": "Image"},
    "day_of_week": {day[:3].lower(): day for day in ALLOWED_VALUES["day_of_week"]},
    "account_category": {},
}
CATEGORY_MAPPINGS = {
    column: {value.lower(): value for value in values} | CATEGORY_ALIASES[column]
    for column, values in ALLOWED_VALUES.items()
}
TIME_PATTERN = r"(\d{1,2})[:.](\d{2})"

# Model inputs after cleaning ("post_hour" is parsed from "time_posted").
NUMERIC_COLUMNS = ["follower_count", "hashtag_count", "caption_length"]
FEATURE_SETS = {
    "full": [
        "content_type", "post_hour", "follower_count", "day_of_week",
        "hashtag_count", "caption_length", "account_category",
    ],
    "base": ["content_type", "post_hour", "follower_count"],
}
CLEAN_COLUMNS = [*FEATURE_SETS["full"], LABEL_COLUMN]

TEST_SIZE = 0.30
SCALER_NAMES = ["standard", "minmax"]
SCALER_PARAM = "preprocess__numeric__scaler"

BASELINE_MODEL = "Dummy"
MODEL_NAMES = [BASELINE_MODEL, "Logistic Regression", "KNN", "SVM", "Random Forest"]
CV_FOLDS = 5
CV_SCORING = "f1_macro"
LOGISTIC_MAX_ITER = 2000

# Hyperparameter grids; "scaler" values are names that make_scaler() understands.
MODEL_GRIDS = {
    "Dummy": {},
    "Logistic Regression": {
        "C": [0.01, 0.1, 1, 10, 100],
        "class_weight": [None, "balanced"],
        "scaler": SCALER_NAMES,
    },
    "KNN": {
        "n_neighbors": [3, 5, 7, 11, 15, 21, 31],
        "weights": ["uniform", "distance"],
        "p": [1, 2],
        "scaler": SCALER_NAMES,
    },
    "SVM": {
        "C": [0.1, 1, 10, 100],
        "gamma": ["scale", 0.01, 0.1, 1],
        "class_weight": [None, "balanced"],
        "scaler": SCALER_NAMES,
    },
    "Random Forest": {
        "n_estimators": [100, 300],
        "max_depth": [None, 8, 16],
        "min_samples_leaf": [1, 3, 5],
        "max_features": ["sqrt", 0.5],
    },
}
# Reduced grids for quick runs and tests.
FAST_MODEL_GRIDS = {
    "Dummy": {},
    "Logistic Regression": {"C": [0.1, 1, 10], "scaler": ["standard"]},
    "KNN": {"n_neighbors": [7, 15], "weights": ["distance"], "scaler": ["standard"]},
    "SVM": {"C": [1, 10], "gamma": ["scale", 0.01], "scaler": ["standard"]},
    "Random Forest": {"n_estimators": [100], "max_depth": [None, 8], "min_samples_leaf": [3]},
}

# Feature analysis.
PERMUTATION_REPEATS = 10
FOREST_MODEL = "Random Forest"
FEATURE_LABELS = {
    "content_type": "Content type",
    "post_hour": "Posting hour",
    "follower_count": "Follower count",
    "day_of_week": "Day of week",
    "hashtag_count": "Hashtag count",
    "caption_length": "Caption length",
    "account_category": "Account category",
}

# Posts used to demonstrate prediction.
DEMO_POSTS = [
    {
        "content_type": "Video", "time_posted": "20:15", "follower_count": 1200,
        "day_of_week": "Saturday", "hashtag_count": 9, "caption_length": 140,
        "account_category": "Entertainment",
    },
    {
        "content_type": "Image", "time_posted": "12:30", "follower_count": 8500,
        "day_of_week": "Sunday", "hashtag_count": 8, "caption_length": 220,
        "account_category": "Food",
    },
    {
        "content_type": "Carousel", "time_posted": "18:45", "follower_count": 45000,
        "day_of_week": "Friday", "hashtag_count": 12, "caption_length": 480,
        "account_category": "Travel",
    },
    {
        "content_type": "Text", "time_posted": "09:00", "follower_count": 3000,
        "day_of_week": "Wednesday", "hashtag_count": 2, "caption_length": 650,
        "account_category": "Tech",
    },
    {
        "content_type": "Text", "time_posted": "03:20", "follower_count": 250000,
        "day_of_week": "Monday", "hashtag_count": 25, "caption_length": 1500,
        "account_category": "Fashion",
    },
]
# Inputs that must be refused: (what is wrong, post).
INVALID_DEMO_POSTS = [
    (
        "missing follower count",
        {key: value for key, value in DEMO_POSTS[0].items() if key != "follower_count"},
    ),
    ("unknown content type", DEMO_POSTS[0] | {"content_type": "Hologram"}),
    ("impossible time", DEMO_POSTS[0] | {"time_posted": "25:70"}),
    ("negative hashtag count", DEMO_POSTS[0] | {"hashtag_count": -3}),
]

# Time and space measurements and the scaling experiment.
MEASUREMENT_REPEATS = 5
SCALING_SIZES = [500, 1000, 2000, 4000, 8000, 16000]
FAST_SCALING_SIZES = [500, 1000, 2000]
SCALING_TEST_SIZE = 1000
SCALING_FIT_REPEATS = 3
SCALING_FIT_BUDGET_S = 60.0
SCALING_TRAIN_SEED = 7
SCALING_TEST_SEED = 11

DEFAULT_DATA_PATH = Path("data") / "social_media_engagement_dataset.xlsx"
RAW_SHEET = "dataset_raw"
MAX_COLUMN_WIDTH = 60
EMPTY_APP_PROPERTIES = (
    '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/'
    'extended-properties"/>'
)

# Output layout; the figure, table and results names are relative to the output directory.
OUTPUT_DIR = Path("outputs")
FIGURES_SUBDIR = "figures"
TABLES_SUBDIR = "tables"
RESULTS_FILE = "results.json"
FIGURES_DIR = OUTPUT_DIR / FIGURES_SUBDIR
RESULT_KEYS = [
    "meta", "cleaning", "cv", "test", "best_model", "ablation", "feature_importance",
    "complexity", "scaling", "demo_predictions",
]

# Properties verified by the sanity checks.
N_TRANSFORMED_FEATURES = 22
STRATIFICATION_TOLERANCE = 0.01
BEST_F1_RANGE = (0.72, 0.88)

FIGURE_DPI = 200
# One blue ramp, light to dark, because the classes are ordered.
CLASS_COLORS = {"Low": "#84b9f3", "Medium": "#257de0", "High": "#0e3d7e"}
PRIMARY_COLOR = "#257de0"
SEQUENTIAL_COLORS = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
SURFACE_COLOR = "#ffffff"
GRID_COLOR = "#e7e7e7"
# Two categorical colors for side-by-side comparisons.
COMPARISON_COLORS = ["#257de0", "#f47230"]

# Style of every model in line charts; the baseline stays gray.
MODEL_COLORS = {
    "Dummy": "#9c9c9c",
    "Logistic Regression": "#257de0",
    "KNN": "#f47230",
    "SVM": "#00b894",
    "Random Forest": "#f2a600",
}
MODEL_MARKERS = {
    "Dummy": "x",
    "Logistic Regression": "o",
    "KNN": "s",
    "SVM": "^",
    "Random Forest": "D",
}

# n samples, d features, k classes, K neighbors, T trees, m features per split,
# n_sv support vectors, I optimizer iterations.
THEORY_COLUMNS = ["model", "training_time", "prediction_time", "model_space", "data_structures"]
THEORETICAL_COMPLEXITY = [
    ("Dummy", "O(n)", "O(1)", "O(k)", "Class count array"),
    ("Logistic Regression", "O(I n d k)", "O(d k)", "O(d k)",
     "Dense d x k weight matrix and bias vector"),
    ("KNN", "O(1), keeps the O(n d) data", "O(n d) + O(n) selection", "O(n d)",
     "Stored training matrix and distance vector"),
    ("SVM", "O(n^2 d) to O(n^3 d)", "O(n_sv d)", "O(n_sv d)",
     "Support vector matrix, dual coefficients, kernel cache"),
    ("Random Forest", "O(T m n log n)", "O(T depth), about O(T log n)",
     "O(T nodes), at most O(T n)", "Node arrays of binary decision trees"),
    ("Preprocessing", "O(n d)", "O(d)", "O(d)",
     "Imputer and scaler statistics, one-hot category lists"),
    ("GridSearchCV", "(combinations x folds) fits", "that of the best model",
     "that of the best model", "Parameter grid and table of fold scores"),
]

GENERATION_PARAMS = {
    "account_category_probs": {
        "Fashion": 0.20, "Food": 0.18, "Tech": 0.15, "Travel": 0.15,
        "Fitness": 0.14, "Entertainment": 0.18,
    },
    "content_type_probs": {"Image": 0.35, "Video": 0.30, "Carousel": 0.20, "Text": 0.15},
    "log10_followers": {"mean": 3.8, "std": 0.75, "clip": [2.0, 6.7]},
    "posting_hour": {"peak_share": 0.70, "mean": 15.0, "std": 4.5},
    "hashtag_poisson_mean": {"text": 2.0, "other": 7.0},
    "caption_text": {"mean": 600.0, "std": 250.0, "min": 80},
    "caption_other": {"median": 150.0, "sigma": 0.8},
    "base_like_rate": 0.03,
    "follower_slope": -0.35,
    "content_effect": {"Video": 0.40, "Carousel": 0.25, "Image": 0.0, "Text": -0.45},
    "hour_peaks": {
        "midday": {"hour": 12.5, "width": 1.5, "height": 0.30},
        "evening": {"hour": 20.0, "width": 2.0, "height": 0.45},
    },
    "night": {"start": 1.0, "end": 5.0, "effect": -0.35},
    "day_effect": {
        "Monday": -0.08, "Tuesday": 0.0, "Wednesday": 0.0, "Thursday": 0.0,
        "Friday": 0.05, "Saturday": 0.12, "Sunday": 0.10,
    },
    "hashtag_effect": {"peak": 0.25, "curvature": 0.006, "optimum": 9, "floor": -0.35},
    "caption_effect": {
        "long_threshold": 1000, "long_penalty": -0.20,
        "ideal_min": 50, "ideal_max": 300, "ideal_bonus": 0.05,
    },
    "interactions": {
        "Entertainment x Video": 0.60, "Food x Image": 0.40, "Travel x Carousel": 0.50,
        "Fashion x Carousel": 0.40, "Tech x Text": 0.60, "Fitness x Video": 0.40,
    },
    "sigma": 0.10,
    "comment_ratio": {"Image": 0.025, "Video": 0.030, "Carousel": 0.040, "Text": 0.060},
    "share_ratio": {"Image": 0.010, "Video": 0.040, "Carousel": 0.025, "Text": 0.020},
    "outcome_noise_sigma": 0.3,
    "noise": {
        "missing": {
            "content_type": 0.03, "time_posted": 0.03, "follower_count": 0.03,
            "day_of_week": 0.02, "hashtag_count": 0.04, "caption_length": 0.04,
            "account_category": 0.03,
        },
        "category_variants": {
            "content_type": 0.05, "account_category": 0.04, "day_of_week": 0.04,
        },
        "time_short_hour": 0.02,
        "time_dotted": 0.01,
        "time_invalid": 0.005,
        "invalid_times": ["25:70", "abc"],
        "invalid_hashtag": 0.005,
        "invalid_hashtag_values": [-1, 45],
        "invalid_caption": 0.003,
        "invalid_caption_value": 2500,
        "outlier_rows": 0.005,
        "outlier_log10_followers": [6.7, 7.3],
        "missing_labels": 5,
        "duplicate_rows": 0.01,
    },
}

# Raw spellings of content types used for the "inconsistent category" noise, per true value.
CONTENT_TYPE_VARIANTS = {
    "Video": ["video", "VIDEO", " Video ", "Reel"],
    "Image": ["Photo", "image"],
    "Carousel": ["carousel"],
    "Text": ["TEXT"],
}

PARAMETER_DESCRIPTIONS = {
    "account_category_probs": "Sampling probability of each account niche",
    "content_type_probs": "Sampling probability of each content type",
    "log10_followers": "Normal distribution of log10(followers), clipped",
    "posting_hour": "Share of posts drawn around the afternoon peak; the rest are uniform",
    "hashtag_poisson_mean": "Poisson mean of the hashtag count for text and other posts",
    "caption_text": "Caption length of text posts (normal distribution)",
    "caption_other": "Caption length of other posts (log-normal distribution)",
    "base_like_rate": "Like rate before any effect is applied",
    "follower_slope": "Log like rate change per unit of log10(followers)",
    "content_effect": "Additive log like rate effect of the content type",
    "hour_peaks": "Gaussian bumps of the log like rate around the busy hours",
    "night": "Penalty for posting during the night",
    "day_effect": "Additive effect of the posting day",
    "hashtag_effect": "Inverted-U effect of the hashtag count",
    "caption_effect": "Caption length effect for non-text posts",
    "interactions": "Extra effect of specific niche and content type pairs",
    "sigma": "Standard deviation of the unexplained noise in the log like rate",
    "comment_ratio": "Expected comments per like",
    "share_ratio": "Expected shares per like",
    "outcome_noise_sigma": "Log-normal noise applied to the comment and share ratios",
    "noise": "Data quality problems injected after the labels are computed",
}

# One row per column: name, type, role, description, allowed values.
DATA_DICTIONARY = [
    ("post_id", "text", "ID", "Unique post identifier", "P00001, P00002, ..."),
    ("content_type", "category", "given feature", "Format of the post",
     "Image, Video, Carousel, Text"),
    ("time_posted", "text", "given feature", "Local time of posting", "00:00 - 23:59 (HH:MM)"),
    ("follower_count", "integer", "given feature", "Followers of the account", ">= 1"),
    ("day_of_week", "category", "extra feature", "Day of posting", "Monday - Sunday"),
    ("hashtag_count", "integer", "extra feature", "Number of hashtags", "0 - 30"),
    ("caption_length", "integer", "extra feature", "Caption length in characters", "0 - 2200"),
    ("account_category", "category", "extra feature", "Niche of the account",
     "Fashion, Food, Tech, Travel, Fitness, Entertainment"),
    ("likes", "integer", "outcome (excluded)", "Likes received", ">= 0"),
    ("comments", "integer", "outcome (excluded)", "Comments received", ">= 0"),
    ("shares", "integer", "outcome (excluded)", "Shares received", ">= 0"),
    ("engagement_rate", "decimal", "outcome (excluded)",
     "100 * (likes + 2*comments + 3*shares) / follower_count", ">= 0 (percent)"),
    ("engagement_level", "category", "label", "Engagement level derived from the rate",
     "Low, Medium, High"),
]
