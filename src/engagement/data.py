"""Synthetic dataset: generation, noise injection and Excel persistence."""

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

from engagement.config import (
    ALLOWED_VALUES,
    CALIBRATION_PERCENTILES,
    CALIBRATION_ROWS,
    CALIBRATION_SEED,
    CLASS_ORDER,
    COLUMNS,
    COMMENT_WEIGHT,
    CONTENT_TYPE_VARIANTS,
    DATA_DICTIONARY,
    DEFAULT_DATA_PATH,
    EMPTY_APP_PROPERTIES,
    GENERATION_PARAMS,
    ID_COLUMN,
    LABEL_COLUMN,
    LOW_MEDIUM_THRESHOLD,
    MAX_CAPTION_LENGTH,
    MAX_COLUMN_WIDTH,
    MAX_HASHTAGS,
    MEDIUM_HIGH_THRESHOLD,
    N_POSTS,
    PARAMETER_DESCRIPTIONS,
    RAW_SHEET,
    SEED,
    SHARE_WEIGHT,
)

# ---------------------------------------------------------------- generation


def _sample_categorical(rng: np.random.Generator, probs: dict, n: int) -> np.ndarray:
    return rng.choice(np.array(list(probs), dtype=object), size=n, p=list(probs.values()))


def _sample_times(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return "HH:MM" strings and the matching fractional hours."""
    params = GENERATION_PARAMS["posting_hour"]
    peaked = np.floor(rng.normal(params["mean"], params["std"], n)) % 24
    uniform = rng.integers(0, 24, n)
    hours = np.where(rng.random(n) < params["peak_share"], peaked, uniform).astype(int)
    minutes = rng.integers(0, 60, n)
    text = np.array([f"{h:02d}:{m:02d}" for h, m in zip(hours, minutes, strict=True)], dtype=object)
    return text, hours + minutes / 60


def _sample_counts(rng: np.random.Generator, is_text: np.ndarray) -> dict[str, np.ndarray]:
    """Sample hashtag counts and caption lengths, which depend on the content type."""
    n = len(is_text)
    means = GENERATION_PARAMS["hashtag_poisson_mean"]
    hashtags = rng.poisson(np.where(is_text, means["text"], means["other"]))
    text = GENERATION_PARAMS["caption_text"]
    other = GENERATION_PARAMS["caption_other"]
    long_form = np.clip(rng.normal(text["mean"], text["std"], n), text["min"], MAX_CAPTION_LENGTH)
    short_form = rng.lognormal(np.log(other["median"]), other["sigma"], n)
    captions = np.where(is_text, long_form, np.clip(short_form, 0, MAX_CAPTION_LENGTH))
    return {
        "hashtag_count": np.clip(hashtags, 0, MAX_HASHTAGS),
        "caption_length": captions.astype(int),
    }


def _sample_inputs(
    rng: np.random.Generator, n: int, log10_range: tuple[float, float] | None
) -> tuple[pd.DataFrame, np.ndarray]:
    """Sample the feature columns; also return the fractional posting hours."""
    category = _sample_categorical(rng, GENERATION_PARAMS["account_category_probs"], n)
    content = _sample_categorical(rng, GENERATION_PARAMS["content_type_probs"], n)
    followers = GENERATION_PARAMS["log10_followers"]
    if log10_range is None:
        log10 = np.clip(rng.normal(followers["mean"], followers["std"], n), *followers["clip"])
    else:
        log10 = rng.uniform(*log10_range, n)
    times, hours = _sample_times(rng, n)
    days = rng.choice(np.array(ALLOWED_VALUES["day_of_week"], dtype=object), size=n)
    frame = pd.DataFrame(
        {
            "content_type": content,
            "time_posted": times,
            "follower_count": np.round(10**log10).astype(int),
            "day_of_week": days,
            **_sample_counts(rng, content == "Text"),
            "account_category": category,
        }
    )
    return frame, hours


def _hour_effect(hours: np.ndarray) -> np.ndarray:
    """Busy-hour bumps (on the circular clock) and the night penalty."""
    effect = np.zeros(len(hours))
    for peak in GENERATION_PARAMS["hour_peaks"].values():
        gap = np.abs(hours - peak["hour"])
        distance = np.minimum(gap, 24 - gap)
        effect += peak["height"] * np.exp(-(distance**2) / (2 * peak["width"] ** 2))
    night = GENERATION_PARAMS["night"]
    at_night = (hours >= night["start"]) & (hours <= night["end"])
    return effect + night["effect"] * at_night


def _text_effects(frame: pd.DataFrame) -> np.ndarray:
    """Inverted-U hashtag effect plus the caption length effect of non-text posts."""
    tags = GENERATION_PARAMS["hashtag_effect"]
    distance = frame["hashtag_count"].to_numpy() - tags["optimum"]
    hashtag = np.maximum(tags["peak"] - tags["curvature"] * distance**2, tags["floor"])
    rule = GENERATION_PARAMS["caption_effect"]
    length = frame["caption_length"]
    caption = rule["long_penalty"] * (length > rule["long_threshold"]) + rule[
        "ideal_bonus"
    ] * length.between(rule["ideal_min"], rule["ideal_max"])
    return hashtag + np.where(frame["content_type"] == "Text", 0.0, caption)


def _like_rate(rng: np.random.Generator, frame: pd.DataFrame, hours: np.ndarray) -> np.ndarray:
    """Latent like rate: additive effects on the log scale plus unexplained noise."""
    params = GENERATION_PARAMS
    log10 = np.log10(frame["follower_count"].to_numpy())
    pairs = frame["account_category"] + " x " + frame["content_type"]
    log_rate = (
        np.log(params["base_like_rate"])
        + params["follower_slope"] * (log10 - params["log10_followers"]["mean"])
        + frame["content_type"].map(params["content_effect"]).to_numpy()
        + _hour_effect(hours)
        + frame["day_of_week"].map(params["day_effect"]).to_numpy()
        + _text_effects(frame)
        + pairs.map(params["interactions"]).fillna(0.0).to_numpy()
        + rng.normal(0.0, params["sigma"], len(frame))
    )
    return np.exp(log_rate)


def assign_engagement_level(rates: pd.Series) -> pd.Series:
    """Map engagement rates (%) to Low / Medium / High using the fixed thresholds."""
    bins = np.digitize(rates, [LOW_MEDIUM_THRESHOLD, MEDIUM_HIGH_THRESHOLD])
    return pd.Series(np.array(CLASS_ORDER, dtype=object)[bins], index=rates.index)


def _add_outcomes(rng: np.random.Generator, frame: pd.DataFrame, hours: np.ndarray) -> None:
    """Add likes, comments, shares, the engagement rate and the label in place."""
    followers = frame["follower_count"].to_numpy()
    likes = rng.poisson(_like_rate(rng, frame, hours) * followers)
    frame["likes"] = likes
    for column, key in (("comments", "comment_ratio"), ("shares", "share_ratio")):
        ratio = frame["content_type"].map(GENERATION_PARAMS[key]).to_numpy()
        spread = rng.lognormal(0.0, GENERATION_PARAMS["outcome_noise_sigma"], len(frame))
        frame[column] = rng.poisson(likes * ratio * spread)
    weighted = likes + COMMENT_WEIGHT * frame["comments"] + SHARE_WEIGHT * frame["shares"]
    frame["engagement_rate"] = 100 * weighted / followers
    frame[LABEL_COLUMN] = assign_engagement_level(frame["engagement_rate"])


def _generate_rows(
    rng: np.random.Generator,
    n: int,
    first_id: int = 1,
    log10_range: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Run the full generation process for n posts."""
    frame, hours = _sample_inputs(rng, n, log10_range)
    _add_outcomes(rng, frame, hours)
    frame[ID_COLUMN] = [f"P{number:05d}" for number in range(first_id, first_id + n)]
    return frame[COLUMNS]


# ---------------------------------------------------------------- noise


def _pick(rng: np.random.Generator, candidates: pd.Index, fraction: float, total: int) -> pd.Index:
    """Choose round(fraction * total) of the candidate rows without replacement."""
    size = min(round(fraction * total), len(candidates))
    return pd.Index(rng.choice(candidates.to_numpy(), size=size, replace=False))


def _spellings(column: str, value: str) -> list[str]:
    if column == "content_type":
        return CONTENT_TYPE_VARIANTS[value]
    variants = [value.lower(), f" {value} "]
    if column == "day_of_week":
        variants.append(value[:3])
    return variants


def _corrupt_categories(rng: np.random.Generator, frame: pd.DataFrame) -> None:
    for column, fraction in GENERATION_PARAMS["noise"]["category_variants"].items():
        present = frame.index[frame[column].notna()]
        for row in _pick(rng, present, fraction, len(present)):
            frame.loc[row, column] = str(rng.choice(_spellings(column, frame.loc[row, column])))


def _corrupt_times(rng: np.random.Generator, frame: pd.DataFrame) -> None:
    """Introduce "H:MM", "HH.MM" and invalid time strings on disjoint rows."""
    noise = GENERATION_PARAMS["noise"]
    times = frame["time_posted"].dropna()
    total = len(times)
    short = _pick(rng, times.index[times.str.startswith("0")], noise["time_short_hour"], total)
    dotted = _pick(rng, times.index.difference(short), noise["time_dotted"], total)
    remaining = times.index.difference(short.union(dotted))
    invalid = _pick(rng, remaining, noise["time_invalid"], total)
    frame.loc[short, "time_posted"] = times.loc[short].str[1:]
    frame.loc[dotted, "time_posted"] = times.loc[dotted].str.replace(":", ".", regex=False)
    frame.loc[invalid, "time_posted"] = rng.choice(noise["invalid_times"], size=len(invalid))


def _corrupt_numbers(rng: np.random.Generator, frame: pd.DataFrame) -> None:
    noise = GENERATION_PARAMS["noise"]
    tags = frame.index[frame["hashtag_count"].notna()]
    rows = _pick(rng, tags, noise["invalid_hashtag"], len(tags))
    frame.loc[rows, "hashtag_count"] = rng.choice(noise["invalid_hashtag_values"], size=len(rows))
    captions = frame.index[frame["caption_length"].notna()]
    rows = _pick(rng, captions, noise["invalid_caption"], len(captions))
    frame.loc[rows, "caption_length"] = noise["invalid_caption_value"]


def _corrupt_features(rng: np.random.Generator, frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with missing, inconsistent and invalid feature values."""
    noisy = frame.astype(
        {"follower_count": float, "hashtag_count": float, "caption_length": float}
    )
    for column, fraction in GENERATION_PARAMS["noise"]["missing"].items():
        noisy.loc[_pick(rng, noisy.index, fraction, len(noisy)), column] = np.nan
    _corrupt_categories(rng, noisy)
    _corrupt_times(rng, noisy)
    _corrupt_numbers(rng, noisy)
    return noisy


def inject_noise(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Make a clean dataset dirty: bad values, outlier rows, lost labels and duplicates.

    Labels are never recomputed from corrupted features. Outlier rows (very large
    accounts) are new, internally consistent posts. The result is shuffled.
    """
    noise = GENERATION_PARAMS["noise"]
    base_size = len(df)
    noisy = _corrupt_features(rng, df.reset_index(drop=True))
    unlabeled = rng.choice(base_size, size=min(noise["missing_labels"], base_size), replace=False)
    noisy.loc[unlabeled, LABEL_COLUMN] = np.nan
    n_outliers = round(noise["outlier_rows"] * base_size)
    if n_outliers:
        outliers = _generate_rows(
            rng, n_outliers, base_size + 1, tuple(noise["outlier_log10_followers"])
        )
        noisy = pd.concat([noisy, outliers], ignore_index=True)
    copies = rng.choice(len(noisy), size=round(noise["duplicate_rows"] * base_size), replace=False)
    noisy = pd.concat([noisy, noisy.iloc[copies]], ignore_index=True)
    return noisy.iloc[rng.permutation(len(noisy))].reset_index(drop=True)


def _add_noise_stream(clean: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Inject noise with a random stream that is independent of the data stream."""
    noise_seed = np.random.SeedSequence(seed).spawn(1)[0]
    return inject_noise(clean, np.random.default_rng(noise_seed))


def generate_dataset(n: int = N_POSTS, seed: int = SEED, inject_noise: bool = True) -> pd.DataFrame:
    """Generate n synthetic posts, optionally with injected data quality problems.

    Raises:
        ValueError: if n is not a positive integer.
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    clean = _generate_rows(np.random.default_rng(seed), int(n))
    return _add_noise_stream(clean, seed) if inject_noise else clean


def calibrate_thresholds(
    n: int = CALIBRATION_ROWS, seed: int = CALIBRATION_SEED
) -> tuple[float, float]:
    """Derive the two label thresholds from percentiles of a large clean sample."""
    rates = generate_dataset(n, seed, inject_noise=False)["engagement_rate"]
    low, high = np.percentile(rates, CALIBRATION_PERCENTILES)
    return round(float(low), 1), round(float(high), 1)


# ---------------------------------------------------------------- Excel


def _label_rule_rows(df: pd.DataFrame) -> list[tuple[str, object]]:
    labels = df.drop_duplicates()[LABEL_COLUMN].dropna()
    counts = labels.value_counts().reindex(CLASS_ORDER, fill_value=0)
    low, high = LOW_MEDIUM_THRESHOLD, MEDIUM_HIGH_THRESHOLD
    rows: list[tuple[str, object]] = [
        ("weighted_engagement", "likes + 2*comments + 3*shares"),
        ("engagement_rate (%)", "100 * weighted_engagement / follower_count"),
        ("likes weight", 1),
        ("comments weight", COMMENT_WEIGHT),
        ("shares weight", SHARE_WEIGHT),
        ("Low / Medium threshold (%)", low),
        ("Medium / High threshold (%)", high),
        ("Low rule", f"rate < {low}"),
        ("Medium rule", f"{low} <= rate < {high}"),
        ("High rule", f"rate >= {high}"),
        ("note", "Class counts exclude duplicate rows and rows without a label"),
    ]
    for label in CLASS_ORDER:
        share = 100 * counts[label] / max(len(labels), 1)
        rows += [(label, int(counts[label])), (f"{label} (%)", round(float(share), 1))]
    return rows


def _flatten_parameters(params: dict, prefix: str = "") -> list[tuple[str, object, str]]:
    """Turn nested parameters into (dotted name, value, explanation) rows."""
    rows = []
    for key, value in params.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            rows += _flatten_parameters(value, f"{name}.")
            continue
        shown = ", ".join(map(str, value)) if isinstance(value, list) else value
        rows.append((name, shown, PARAMETER_DESCRIPTIONS[name.split(".")[0]]))
    return rows


def _style_sheet(sheet: Worksheet) -> None:
    """Bold header, frozen first row and column widths that fit the content."""
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    sheet.freeze_panes = "A2"
    for index, cells in enumerate(sheet.iter_cols(values_only=True), start=1):
        longest = max(len(str(value)) for value in cells if value is not None)
        sheet.column_dimensions[get_column_letter(index)].width = min(
            longest + 2, MAX_COLUMN_WIDTH
        )


def _clear_application_properties(path: Path) -> None:
    """Empty the extended document properties, which only name the writing software."""
    with zipfile.ZipFile(path) as archive:
        members = [(info, archive.read(info.filename)) for info in archive.infolist()]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for info, content in members:
            if info.filename == "docProps/app.xml":
                content = EMPTY_APP_PROPERTIES.encode("utf-8")
            archive.writestr(info, content)


def save_dataset_to_excel(df: pd.DataFrame, path: Path | str, author: str = "") -> None:
    """Write the dataset and its documentation to a four-sheet Excel workbook."""
    validate_schema(df)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheets = {
        RAW_SHEET: df[COLUMNS],
        "data_dictionary": pd.DataFrame(
            DATA_DICTIONARY,
            columns=["column", "type", "role", "description", "allowed values"],
        ),
        "label_rules": pd.DataFrame(_label_rule_rows(df), columns=["item", "value"]),
        "generation_parameters": pd.DataFrame(
            _flatten_parameters(GENERATION_PARAMS),
            columns=["parameter", "value", "explanation"],
        ),
    }
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
            _style_sheet(writer.sheets[name])
        writer.book.properties.creator = author
        writer.book.properties.lastModifiedBy = author
    _clear_application_properties(path)


def validate_schema(df: pd.DataFrame) -> None:
    """Check that all expected columns exist and that there is at least one row.

    Raises:
        ValueError: if columns are missing or the frame is empty.
    """
    missing = [column for column in COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"dataset is missing columns: {', '.join(missing)}")
    if df.empty:
        raise ValueError("dataset has no rows")


def load_dataset(path: Path | str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Read the raw dataset sheet and validate it.

    Raises:
        FileNotFoundError: if the workbook does not exist.
        ValueError: if the file is not a valid workbook or the schema is wrong.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"dataset file '{path.name}' not found; create it with load_or_generate_dataset()"
        )
    try:
        df = pd.read_excel(path, sheet_name=RAW_SHEET, engine="openpyxl")
    except zipfile.BadZipFile as error:
        raise ValueError(f"'{path.name}' is not a valid Excel workbook") from error
    validate_schema(df)
    return df


def load_or_generate_dataset(
    path: Path | str = DEFAULT_DATA_PATH,
    regenerate: bool = False,
    n: int = N_POSTS,
    seed: int = SEED,
    author: str = "",
) -> pd.DataFrame:
    """Load the dataset, generating and saving it first if needed."""
    if regenerate or not Path(path).is_file():
        save_dataset_to_excel(generate_dataset(n, seed), path, author)
    return load_dataset(path)
