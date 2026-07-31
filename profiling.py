"""Deterministic data profiling. Pure pandas — no Streamlit, no AI.

This module is the analytical engine of the app. Every number the user
ever sees originates here (or in charts.py); the LLM only rephrases.
"""

from __future__ import annotations

from collections import Counter
import difflib
import re

import numpy as np
import pandas as pd

from config import (
    CONSISTENCY_ABS_TOLERANCE,
    CONSISTENCY_MAX_VIOLATION_SHARE,
    CONSISTENCY_REL_TOLERANCE,
    DATE_AMBIGUITY_MIN_EVIDENCE,
    FINAL_TYPES,
    HARD_RANGE_CLIP_MAX_RELATIVE_OVERSHOOT,
    HARD_RANGE_MAX_SHARE,
    MIN_ROWS_FOR_CLEANING,
    MIXED_TYPE_MIN_BUCKET_COUNT,
    MIXED_TYPE_MIN_BUCKET_SHARE,
    MIXED_TYPE_SAMPLE_SIZE,
    NON_NEGATIVE_NAME_HINTS,
    OUTLIER_MAX_SHARE,
    PERCENTAGE_NAME_HINTS,
    RANGE_VIOLATION_MAX_SHARE,
    RANGE_VIOLATION_DROP_ROWS_MAX_SHARE,
    RANGE_VIOLATION_MIN_MAJORITY_SHARE,
    RATING_NAME_HINTS,
    SAMPLE_ROWS,
    SCALE_INCONSISTENCY_MAX_SHARE,
    SEMANTIC_CATEGORY_MAX_UNIQUE_VALUES,
    SEMANTIC_GENERIC_TOKENS,
    SEMANTIC_CATEGORY_MIN_CANONICAL_COUNT,
    SEMANTIC_CATEGORY_SHORT_CODE_MAX_LEN,
    SEMANTIC_CATEGORY_TOKEN_OVERLAP,
    SENTINEL_MAX_SHARE,
    SENTINEL_TOKENS,
    SIGNED_MEASURE_HINTS,
    TYPO_MAX_UNIQUE_VALUES,
    TYPO_MAX_VARIANT_COUNT,
    TYPO_MAX_VARIANT_FREQUENCY_RATIO,
    TYPO_MIN_CANONICAL_COUNT,
    TYPO_SIMILARITY_THRESHOLD,
    UNIT_INTERVAL_NAME_HINTS,
)

CURRENCY_RE = re.compile(r"^\s*[\$€£]?\s*-?[\d.,]+\s*[\$€£]?\s*$")
CATEGORY_UNIQUE_LIMIT = 25  # object cols with <= this many uniques are categories
SEMANTIC_STOPWORDS = frozenset({"and", "of", "the"})
BOOLEAN_TEXT_VALUES = {"true", "false", "yes", "no", "y", "n", "0", "1"}

# A numeric column that is integer-valued and (near-)unique per row is a row
# identifier (PassengerId, user_id, order_no), not a measurable quantity. Such
# columns must never be summed or averaged — only counted.
ID_UNIQUE_RATIO = 0.95  # share of non-null values that must be distinct
ID_MIN_ROWS = 20        # below this, too few rows to judge uniqueness reliably


# --------------------------------------------------------------------------- #
# Type inference
# --------------------------------------------------------------------------- #
def infer_column_type(series: pd.Series) -> tuple[str, str]:
    """Return (inferred_type, note). inferred_type is one of FINAL_TYPES."""
    s = series.dropna()
    if s.empty:
        return "text", "Column is entirely empty."

    if pd.api.types.is_bool_dtype(series):
        return "boolean", ""
    if pd.api.types.is_numeric_dtype(series):
        if is_identifier_column(series):
            return "number", ("Looks like a row identifier (unique per row); "
                              "it will be counted, not summed.")
        return "number", ""
    if pd.api.types.is_datetime64_any_dtype(series):
        return "date", ""

    # Object columns: probe the values.
    sample = s.astype(str).head(500)

    # Boolean-ish text
    lowered = set(sample.str.strip().str.lower().unique())
    if lowered and lowered <= BOOLEAN_TEXT_VALUES:
        return "boolean", "Text values look boolean (yes/no, true/false)."

    # Currency-formatted numbers ("$1,234.50")
    currency_hits = sample.apply(lambda v: bool(CURRENCY_RE.match(v))).mean()
    if currency_hits >= 0.8:
        return "number", "Values look like currency; symbols will be stripped."

    # Dates stored as text
    try:
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        if parsed.notna().mean() >= 0.8:
            return "date", "Text values parse as dates."
    except (ValueError, TypeError):
        pass

    # Numbers stored as text
    numeric = _coerce_number_series(sample)
    if numeric.notna().mean() >= 0.8:
        unique_numeric = set(numeric.dropna().unique().tolist())
        if unique_numeric and unique_numeric <= {0.0, 1.0}:
            return "boolean", "Values look like binary 0/1 indicators."
        return "number", "Text values parse as numbers."

    if s.nunique() <= CATEGORY_UNIQUE_LIMIT:
        return "category", ""
    return "text", ""


def _is_integral(series: pd.Series) -> bool:
    """True for integer columns, or float columns whose non-null values are all
    whole numbers (an ID loaded as float because some cells were missing).
    Booleans are excluded."""
    s = series.dropna()
    if s.empty or pd.api.types.is_bool_dtype(s):
        return False
    if pd.api.types.is_integer_dtype(s):
        return True
    if pd.api.types.is_float_dtype(s):
        return bool(np.isfinite(s).all() and (s % 1 == 0).all())
    return False


def _coerce_number_series(series: pd.Series) -> pd.Series:
    """Best-effort numeric coercion that tolerates currency and whitespace."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    text = series.where(series.notna(), np.nan).astype(str)
    cleaned = text.str.replace(r"[\$€£,\s]", "", regex=True)
    cleaned = cleaned.where(series.notna(), np.nan)
    return pd.to_numeric(cleaned, errors="coerce")


def _numeric_series_for_column(series: pd.Series) -> pd.Series | None:
    """Return a numeric view for inferred-number columns, else None."""
    inferred, _ = infer_column_type(series)
    if inferred != "number":
        return None
    return _coerce_number_series(series)


def _inferred_type(df: pd.DataFrame, col: str) -> str:
    """Convenience wrapper for detectors working from a dataframe."""
    inferred, _ = infer_column_type(df[col])
    return inferred


def is_identifier_column(series: pd.Series) -> bool:
    """Heuristic: an integer-valued column that is (near-)unique per row is a
    row identifier (e.g. PassengerId, user_id), not a measurable quantity.

    Deliberately keyed on uniqueness rather than column names, so it won't
    misclassify legitimate integer measures — counts, ratings, years, prices —
    which repeat across rows and therefore fail the uniqueness test. The
    trade-off is that a genuinely near-unique integer measure (rare) would be
    treated as an identifier; such a column is summed to something meaningless
    anyway, so a count is the safer default.
    """
    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="coerce").dropna()
    else:
        numeric = _coerce_number_series(series).dropna()
        non_null = int(series.notna().sum())
        if non_null < ID_MIN_ROWS or numeric.notna().sum() / max(non_null, 1) < 0.8:
            return False

    n = len(numeric)
    if n < ID_MIN_ROWS or not _is_integral(numeric):
        return False
    return numeric.nunique() / n >= ID_UNIQUE_RATIO


def identifier_columns(
    df: pd.DataFrame, candidates: list[str] | None = None
) -> set[str]:
    """Names among `candidates` (default: every column) that look like row
    identifiers. Used to keep IDs out of the measures that get summed."""
    cols = list(df.columns) if candidates is None else candidates
    return {c for c in cols if c in df.columns and is_identifier_column(df[c])}


def _numeric_quality(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return (numeric_values, affected_mask) for inferred-number columns."""
    numeric = _numeric_series_for_column(series)
    if numeric is None:
        raise TypeError("Series is not inferred as numeric.")
    invalid_text = series.notna() & numeric.isna()
    affected = series.isna() | invalid_text
    return numeric, affected


# --------------------------------------------------------------------------- #
# Profiling
# --------------------------------------------------------------------------- #
def profile_dataframe(df: pd.DataFrame) -> dict:
    """Full deterministic profile: per-column facts plus dataset-level issues."""
    columns = []
    for col in df.columns:
        series = df[col]
        inferred, note = infer_column_type(series)
        missing = int(series.isna().sum())
        columns.append(
            {
                "name": str(col),
                "pandas_dtype": str(series.dtype),
                "inferred_type": inferred,
                "note": note,
                "missing_count": missing,
                "missing_pct": round(100 * missing / max(len(df), 1), 1),
                "unique_count": int(series.nunique(dropna=True)),
                "sample_values": [
                    str(v) for v in series.dropna().head(3).tolist()
                ],
            }
        )

    dup = int(df.duplicated().sum())
    cleaning_candidates = detect_cleaning_candidates(df)
    issues = _build_issue_narrative(df, columns, cleaning_candidates)

    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "duplicate_rows": dup,
        "columns": columns,
        "issues": issues,
        "cleaning_candidates": cleaning_candidates,
        "sample_rows": df.head(SAMPLE_ROWS).astype(str).to_dict(orient="records"),
    }


def _build_issue_narrative(
    df: pd.DataFrame, columns: list[dict], cleaning_candidates: list[dict]
) -> list[str]:
    """One combined bullet per column (not one per individual fact), so e.g.
    "missing values" and "has an outlier" on the same column read as a
    single line instead of several near-duplicate ones. Dataset-level facts
    (duplicate rows, a relationship spanning two columns) get their own line.
    """
    # Numeric columns with missing values already get a precise note from
    # detect_missing_numeric below — the generic "missing X%" check would
    # otherwise repeat the same fact in different words.
    numeric_missing_cols = {
        c["column"] for c in cleaning_candidates if c["kind"] == "missing_numeric"
    }

    column_notes: dict[str, list[str]] = {}
    for c in columns:
        if c["missing_pct"] >= 20 and c["name"] not in numeric_missing_cols:
            column_notes.setdefault(c["name"], []).append(
                f"missing {c['missing_pct']}% of its values"
            )
        if c["unique_count"] <= 1 and len(df) > 1:
            column_notes.setdefault(c["name"], []).append(
                "has a single constant value"
            )

    dataset_notes = []
    for cand in cleaning_candidates:
        col = cand["column"]
        # Dataset-wide facts, and relationships spanning two columns (their
        # "column" is a composite label like "clicks vs impressions", not a
        # real column to attach a note to) get their own line instead.
        if col is None or cand["kind"] == "logical_inconsistency":
            dataset_notes.append(cand["description"])
        else:
            column_notes.setdefault(col, []).append(cand["issue_note"])

    return dataset_notes + [
        f"Column '{col}': {'; '.join(notes)}."
        for col, notes in column_notes.items()
    ]


# --------------------------------------------------------------------------- #
# Cleaning candidates
# --------------------------------------------------------------------------- #
# Every candidate carries "allowed_actions" (always ending in "leave_as_is"),
# a "default_action" used when the AI is unavailable, and a mutable "action" +
# "reason" that ai.review_cleaning_fixes / the user can override. Every value
# a fix could possibly write (means, medians, IQR bounds, canonical strings)
# is precomputed here — the LLM only ever picks among options pandas already
# computed, never invents a number.
LEAVE_AS_IS = "leave_as_is"


def _normalize_key(value: str) -> str:
    """Collapse case/whitespace/punctuation so format variants collide.

    Stricter than the typo similarity check — this is exact after
    normalizing, so it's safe to auto-apply without a frequency-skew gate.
    """
    return re.sub(r"[^a-z0-9]", "", str(value).strip().lower())


def _classify_text_value(value: str) -> str:
    """Bucket one non-missing text value for mixed-type detection."""
    lowered = value.strip().lower()
    if lowered in {"true", "false", "yes", "no", "y", "n"}:
        return "boolean_like"

    if CURRENCY_RE.match(value):
        numeric = pd.to_numeric(
            value.strip().replace("$", "").replace("€", "").replace("£", "").replace(",", ""),
            errors="coerce",
        )
        if pd.notna(numeric):
            return "number_like"

    numeric = pd.to_numeric(value.replace(",", ""), errors="coerce")
    if pd.notna(numeric):
        return "number_like"

    try:
        parsed = pd.to_datetime(pd.Series([value]), errors="coerce", format="mixed")
        if parsed.notna().iloc[0]:
            return "date_like"
    except (ValueError, TypeError):
        pass

    return "text_like"


def _semantic_tokens(value: str) -> tuple[str, ...]:
    """Lowercase alphanumeric tokens with low-information glue words removed."""
    return tuple(
        token for token in re.findall(r"[a-z0-9]+", str(value).lower())
        if token and token not in SEMANTIC_STOPWORDS
    )


def _semantic_signals(a: str, b: str) -> dict | None:
    """Return deterministic reasons two category labels may mean the same thing."""
    compact_a, compact_b = _normalize_key(a), _normalize_key(b)
    if not compact_a or not compact_b or compact_a == compact_b:
        return None

    tokens_a = _semantic_tokens(a)
    tokens_b = _semantic_tokens(b)
    signals: dict[str, object] = {}

    set_a, set_b = set(tokens_a), set(tokens_b)
    if set_a and set_b:
        shared = set_a & set_b
        overlap = len(shared) / min(len(set_a), len(set_b))
        only_a = set_a - shared
        only_b = set_b - shared
        generic_only = bool(shared) and shared <= SEMANTIC_GENERIC_TOKENS
        subset_match = not only_a or not only_b
        strong_shared_core = len(shared - SEMANTIC_GENERIC_TOKENS) >= 2
        if (
            overlap >= SEMANTIC_CATEGORY_TOKEN_OVERLAP
            and not generic_only
            and (subset_match or strong_shared_core)
        ):
            signals["token_overlap"] = round(overlap, 2)

    short_compact, long_tokens = ("", ())
    if (
        compact_a.isalpha()
        and 2 <= len(compact_a) <= SEMANTIC_CATEGORY_SHORT_CODE_MAX_LEN
        and len(tokens_b) >= 2
    ):
        short_compact, long_tokens = compact_a, tokens_b
    elif (
        compact_b.isalpha()
        and 2 <= len(compact_b) <= SEMANTIC_CATEGORY_SHORT_CODE_MAX_LEN
        and len(tokens_a) >= 2
    ):
        short_compact, long_tokens = compact_b, tokens_a

    if short_compact and long_tokens:
        acronym = "".join(token[0] for token in long_tokens)
        if acronym and (
            short_compact == acronym
            or short_compact.startswith(acronym)
            or acronym.startswith(short_compact)
        ):
            signals["abbreviation_match"] = {
                "short_code": short_compact,
                "acronym": acronym,
            }

    return signals or None


def _semantic_canonical_value(values: list[str], counts: pd.Series) -> str:
    """Prefer descriptive labels over abbreviations, then frequency."""
    def score(value: str) -> tuple[int, int, int, str]:
        tokens = _semantic_tokens(value)
        compact = _normalize_key(value)
        descriptiveness = 2 if len(tokens) >= 2 else 1 if len(compact) >= 5 else 0
        return (descriptiveness, int(counts[value]), len(compact), value.lower())

    return max(values, key=score)


def _column_name_tokens(name: str) -> set[str]:
    """Normalized alphanumeric tokens from a column name."""
    return set(_semantic_tokens(name))


def _expected_hard_bounds(col: str, s: pd.Series) -> dict | None:
    """Infer strict business bounds from the column name and value scale."""
    tokens = _column_name_tokens(col)
    within_01 = float(((s >= 0) & (s <= 1)).mean()) if len(s) else 0.0
    within_05 = float(((s >= 0) & (s <= 5)).mean()) if len(s) else 0.0
    if any(hint in tokens for hint in ("percent", "percentage", "pct")):
        return {"rule": "percentage", "lower_bound": 0.0, "upper_bound": 100.0}
    if "age" in tokens and float(s.quantile(0.99)) <= 100:
        return {"rule": "age", "lower_bound": 0.0, "upper_bound": 120.0}
    if any(hint in tokens for hint in UNIT_INTERVAL_NAME_HINTS):
        if float(s.quantile(0.99)) <= 1.05 and within_01 >= 0.9:
            return {"rule": "rate", "lower_bound": 0.0, "upper_bound": 1.0}
    if any(hint in tokens for hint in RATING_NAME_HINTS):
        if float(s.quantile(0.99)) <= 5.25 and within_05 >= 0.9:
            return {"rule": "rating", "lower_bound": 0.0, "upper_bound": 5.0}
    if (tokens & NON_NEGATIVE_NAME_HINTS) and not (tokens & SIGNED_MEASURE_HINTS):
        return {
            "rule": "non_negative_measure",
            "lower_bound": 0.0,
            "upper_bound": None,
        }
    return None


def _infer_hard_range_rule(col: str, s: pd.Series) -> dict | None:
    """Hard-bound rule plus a recommended action when violations exist."""
    if s.empty:
        return None

    expected = _expected_hard_bounds(col, s)
    if expected is None:
        return None

    lower = expected["lower_bound"]
    upper = expected["upper_bound"]
    bad_mask = (
        ((s < lower) if lower is not None else False)
        | ((s > upper) if upper is not None else False)
    )
    bad = s[bad_mask]
    bad_count = int(len(bad))
    if not bad_count:
        return None

    share = bad_count / len(s)
    if share > HARD_RANGE_MAX_SHARE:
        return None

    valid = s[~bad_mask]
    median = round(float(valid.median()), 2) if not valid.empty else None

    max_undershoot = float((lower - bad[bad < lower]).max()) if lower is not None and (bad < lower).any() else 0.0
    max_overshoot = float((bad[bad > upper] - upper).max()) if upper is not None and (bad > upper).any() else 0.0
    span = None if upper is None or lower is None else upper - lower
    relative_overshoot = 0.0
    if span and span > 0:
        relative_overshoot = max(max_undershoot, max_overshoot) / span

    preferred_action = "treat_as_missing"
    reason = (
        "These values are not plausible for this measure, so marking them as "
        "missing is safer than pretending they are correct."
    )
    allowed_actions = ["drop_rows", "impute_invalid_with_median", "treat_as_missing", LEAVE_AS_IS]

    if upper is not None and relative_overshoot <= HARD_RANGE_CLIP_MAX_RELATIVE_OVERSHOOT:
        preferred_action = "clip_to_valid_range"
        reason = (
            "This column has a hard valid range and the violations are small, "
            "so clipping them to the nearest valid bound is the safest default."
        )
    elif share <= RANGE_VIOLATION_DROP_ROWS_MAX_SHARE:
        preferred_action = "drop_rows"
        reason = (
            "Only a tiny share of rows is affected, so dropping those rows is "
            "cleaner than inventing replacement values."
        )
    elif median is not None:
        preferred_action = "impute_invalid_with_median"
        reason = (
            f"The invalid share is too large to drop, so replacing the bad values "
            f"with the median of valid rows ({median}) is the safer default."
        )

    if upper is not None:
        allowed_actions = [
            "clip_to_valid_range",
            "drop_rows",
            "impute_invalid_with_median",
            "treat_as_missing",
            LEAVE_AS_IS,
        ]

    return {
        "rule": expected["rule"],
        "lower_bound": lower,
        "upper_bound": upper,
        "violation_count": bad_count,
        "affected_share": round(100 * share, 1),
        "sample_values": [round(float(v), 2) for v in bad.head(3)],
        "max_relative_overshoot": round(relative_overshoot, 3),
        "median": median,
        "allowed_actions": allowed_actions,
        "preferred_action": preferred_action,
        "reason": reason,
    }


def _infer_scale_rule(col: str, s: pd.Series) -> dict | None:
    """Detect minority values that look like a 100x unit mismatch."""
    tokens = _column_name_tokens(col)
    is_rate = any(hint in tokens for hint in UNIT_INTERVAL_NAME_HINTS)
    if is_rate:
        scaled = s[(s > 1) & (s <= 100)]
        majority = s[(s >= 0) & (s <= 1)]
        if (
            len(scaled)
            and len(majority)
            and len(scaled) / len(s) <= SCALE_INCONSISTENCY_MAX_SHARE
            and float(majority.quantile(0.99)) <= 1
        ):
            return {
                "rule": "scale_down_100",
                "factor": 100.0,
                "violation_count": int(len(scaled)),
                "affected_share": round(100 * len(scaled) / len(s), 1),
                "sample_values": [round(float(v), 2) for v in scaled.head(3)],
                "reason": (
                    "These values look like percentages in a 0-1 rate column, "
                    "so dividing them by 100 is the most likely fix."
                ),
            }
    return None


def _range_violation_mask(series: pd.Series, detail: dict) -> pd.Series:
    """Boolean mask for rows violating a range rule."""
    rule = detail.get("rule")
    if rule == "scale_up_100":
        return (series > 0) & (series < 1)
    if rule == "scale_down_100":
        return (series > 1) & (series <= 100)

    lower = detail.get("lower_bound")
    upper = detail.get("upper_bound")
    mask = pd.Series(False, index=series.index)
    if lower is not None:
        mask |= series < lower
    if upper is not None:
        mask |= series > upper
    return mask


def detect_sentinel_missing(df: pd.DataFrame) -> list[dict]:
    """Flag placeholder tokens ("N/A", "-", "unknown"...) hiding as real values.

    Pandas' isna() only sees real NaN; real uploads often encode "missing" as
    text instead. One candidate per affected column (not per token), since the
    fix is the same regardless of which token matched.
    """
    if len(df) < MIN_ROWS_FOR_CLEANING:
        return []

    candidates = []
    for col in df.select_dtypes(include=["object", "category"]).columns:
        if _inferred_type(df, str(col)) == "number" or is_identifier_column(df[col]):
            continue
        s = df[col].dropna()
        if s.empty:
            continue
        normalized = s.astype(str).str.strip().str.lower()

        tokens_found = {}
        for token in SENTINEL_TOKENS:
            count = int((normalized == token).sum())
            if count:
                tokens_found[token] = count
        if not tokens_found:
            continue

        total_hits = sum(tokens_found.values())
        # A token that's most of the column is presumably a real category
        # (e.g. an actual tier literally named "None"), not noise.
        if total_hits / len(s) > SENTINEL_MAX_SHARE:
            continue

        shown = ", ".join(
            f"'{t}' ({n})"
            for t, n in sorted(tokens_found.items(), key=lambda kv: -kv[1])
        )
        pct = round(100 * total_hits / len(s), 1)
        candidates.append(
            {
                "id": f"sentinel_missing::{col}",
                "kind": "sentinel_missing",
                "column": str(col),
                "description": (
                    f"Column '{col}' has {total_hits} value(s) ({pct}%) that "
                    f"look like placeholders for missing data: {shown}."
                ),
                "issue_note": (
                    f"{total_hits} value(s) ({pct}%) look like placeholders "
                    f"for missing data ({shown})"
                ),
                "affected_count": total_hits,
                "affected_pct": pct,
                "detail": {"tokens_found": tokens_found},
                "allowed_actions": ["treat_as_missing", LEAVE_AS_IS],
                "default_action": "treat_as_missing",
                "action": "treat_as_missing",
                "reason": "Safe, non-destructive: turns a placeholder into a real blank.",
            }
        )
    return candidates


def detect_typo_candidates(df: pd.DataFrame) -> list[dict]:
    """Flag rare categorical values that look like typos of a common one.

    Guarded on two independent gates so distinct-but-similar categories
    (e.g. "East"/"West") aren't flagged: a string-similarity threshold, and a
    frequency-skew check (the variant must be rare and the canonical common).
    """
    if len(df) < MIN_ROWS_FOR_CLEANING:
        return []

    sentinel_normalized = set(SENTINEL_TOKENS)
    candidates = []
    for col in df.select_dtypes(include=["object", "category"]).columns:
        if _inferred_type(df, str(col)) not in {"category", "text"}:
            continue
        s = df[col].dropna().astype(str)
        if s.empty:
            continue
        counts = s.value_counts()
        if len(counts) <= 1 or len(counts) > TYPO_MAX_UNIQUE_VALUES:
            continue
        if (counts == 1).all():
            continue  # every value unique -> no majority to correct toward

        canonical_pool = [
            v
            for v, n in counts.items()
            if n >= TYPO_MIN_CANONICAL_COUNT
            and v.strip().lower() not in sentinel_normalized
        ]
        if not canonical_pool:
            continue

        # Values that collide after normalization are formatting variants
        # (handled by detect_formatting_variants), not spelling typos.
        normalized_group_sizes: dict[str, int] = {}
        for v in counts.index:
            key = _normalize_key(v)
            normalized_group_sizes[key] = normalized_group_sizes.get(key, 0) + 1

        for variant, variant_count in counts.items():
            v_norm = variant.strip().lower()
            if v_norm in sentinel_normalized or variant_count > TYPO_MAX_VARIANT_COUNT:
                continue
            if normalized_group_sizes.get(_normalize_key(variant), 1) > 1:
                continue

            best_match, best_ratio = None, 0.0
            for canonical in canonical_pool:
                if canonical == variant:
                    continue
                canonical_count = counts[canonical]
                if variant_count / canonical_count > TYPO_MAX_VARIANT_FREQUENCY_RATIO:
                    continue
                ratio = difflib.SequenceMatcher(
                    None, v_norm, canonical.strip().lower()
                ).ratio()
                if ratio >= TYPO_SIMILARITY_THRESHOLD and ratio > best_ratio:
                    best_match, best_ratio = canonical, ratio
            if best_match is None:
                continue

            candidates.append(
                {
                    "id": f"typo::{col}::{v_norm}",
                    "kind": "typo",
                    "column": str(col),
                    "description": (
                        f"'{variant}' ({variant_count} row(s)) in '{col}' looks "
                        f"like a typo of '{best_match}' ({counts[best_match]} rows)."
                    ),
                    "issue_note": f"'{variant}' looks like a typo of '{best_match}'",
                    "affected_count": int(variant_count),
                    "affected_pct": round(100 * variant_count / len(s), 1),
                    "detail": {
                        "variant_value": variant,
                        "variant_count": int(variant_count),
                        "canonical_value": best_match,
                        "canonical_count": int(counts[best_match]),
                        "similarity": round(best_ratio, 2),
                    },
                    "allowed_actions": ["map_to_canonical", LEAVE_AS_IS],
                    "default_action": "map_to_canonical",
                    "action": "map_to_canonical",
                    "reason": (
                        f"'{variant}' is rare ({variant_count} row(s)) and "
                        f"{round(best_ratio * 100)}% similar to the common value."
                    ),
                }
            )
    return candidates


def detect_formatting_variants(df: pd.DataFrame) -> list[dict]:
    """Flag values that are identical once case/whitespace/punctuation is
    ignored (e.g. "USA" / "usa " / "U.S.A.") — formatting drift, not a typo.

    Unlike detect_typo_candidates, this needs no similarity threshold or
    frequency-skew gate: an exact match after normalizing is already a very
    strong, low-false-positive signal, so it's safe to auto-apply by default.
    """
    if len(df) < MIN_ROWS_FOR_CLEANING:
        return []

    candidates = []
    for col in df.select_dtypes(include=["object", "category"]).columns:
        if _inferred_type(df, str(col)) not in {"category", "text"}:
            continue
        s = df[col].dropna().astype(str)
        if s.empty:
            continue
        counts = s.value_counts()
        if len(counts) <= 1 or len(counts) > TYPO_MAX_UNIQUE_VALUES:
            continue

        groups: dict[str, list[str]] = {}
        for v in counts.index:
            key = _normalize_key(v)
            if key:
                groups.setdefault(key, []).append(v)

        for variants in groups.values():
            if len(variants) <= 1:
                continue
            canonical = max(variants, key=lambda v: counts[v])
            for variant in variants:
                if variant == canonical:
                    continue
                candidates.append(
                    {
                        "id": f"formatting_variant::{col}::{_normalize_key(variant)}::{variant}",
                        "kind": "formatting_variant",
                        "column": str(col),
                        "description": (
                            f"'{variant}' ({counts[variant]} row(s)) in '{col}' is "
                            f"the same value as '{canonical}' ({counts[canonical]} "
                            f"rows), just different casing/punctuation."
                        ),
                        "issue_note": f"'{variant}' is a formatting variant of '{canonical}'",
                        "affected_count": int(counts[variant]),
                        "affected_pct": round(100 * counts[variant] / len(s), 1),
                        "detail": {
                            "variant_value": variant,
                            "variant_count": int(counts[variant]),
                            "canonical_value": canonical,
                            "canonical_count": int(counts[canonical]),
                        },
                        "allowed_actions": ["normalize_to_canonical", LEAVE_AS_IS],
                        "default_action": "normalize_to_canonical",
                        "action": "normalize_to_canonical",
                        "reason": "Identical after ignoring case/punctuation — safe to merge.",
                    }
                )
    return candidates


def detect_duplicate_rows(df: pd.DataFrame) -> list[dict]:
    """Flag exact duplicate rows as a single dataset-level candidate."""
    dup_mask = df.duplicated(keep="first")
    dup = int(dup_mask.sum())
    if not dup:
        return []
    pct = round(100 * dup / max(len(df), 1), 1)
    return [
        {
            "id": "duplicate_rows::*",
            "kind": "duplicate_rows",
            "column": None,
            "description": (
                f"Found {dup} exact duplicate row(s). These rows are identical "
                "to another row in the file."
            ),
            "issue_note": f"contains {dup} exact duplicate row(s)",
            "affected_count": dup,
            "affected_pct": pct,
            "detail": {},
            "allowed_actions": ["drop_duplicates", LEAVE_AS_IS],
            "default_action": "drop_duplicates",
            "action": "drop_duplicates",
            "reason": "Exact duplicate rows add no information and can double-count in totals.",
        }
    ]


def detect_mixed_types(df: pd.DataFrame) -> list[dict]:
    """Flag text columns that contain a real mix of value types.

    This is intentionally review-only in v1: the detector can prove that a
    column mixes numeric/date/boolean/text-like values, but not which bucket
    is the authoritative one without domain context.
    """
    if len(df) < MIN_ROWS_FOR_CLEANING:
        return []

    candidates = []
    for col in df.select_dtypes(include=["object", "category"]).columns:
        s = df[col].dropna()
        if s.empty:
            continue

        sample = s.astype(str).head(MIXED_TYPE_SAMPLE_SIZE)
        normalized = sample.str.strip()
        non_blank = normalized[normalized != ""]
        if non_blank.empty:
            continue

        sentinel_mask = non_blank.str.lower().isin(SENTINEL_TOKENS)
        values = non_blank[~sentinel_mask]
        if len(values) < MIN_ROWS_FOR_CLEANING:
            continue

        buckets = values.apply(_classify_text_value)
        counts = buckets.value_counts()
        meaningful = {
            bucket: int(count)
            for bucket, count in counts.items()
            if count >= MIXED_TYPE_MIN_BUCKET_COUNT
            and count / len(values) >= MIXED_TYPE_MIN_BUCKET_SHARE
        }
        if len(meaningful) < 2:
            continue

        samples_by_bucket = {
            bucket: values[buckets == bucket].head(3).tolist()
            for bucket in meaningful
        }
        shown = ", ".join(
            f"{bucket.replace('_', ' ')} ({count}, {round(100 * count / len(values), 1)}%)"
            for bucket, count in meaningful.items()
        )
        candidates.append(
            {
                "id": f"mixed_type::{col}",
                "kind": "mixed_type",
                "column": str(col),
                "description": (
                    f"Column '{col}' mixes multiple value types: {shown}."
                ),
                "issue_note": f"mixes multiple value types ({shown})",
                "affected_count": int(sum(meaningful.values())),
                "affected_pct": round(100 * sum(meaningful.values()) / len(values), 1),
                "detail": {
                    "bucket_counts": meaningful,
                    "sample_values": samples_by_bucket,
                    "sample_size": int(len(values)),
                },
                "allowed_actions": [LEAVE_AS_IS],
                "default_action": LEAVE_AS_IS,
                "action": LEAVE_AS_IS,
                "reason": (
                    "The type mix is real, but deciding which values are wrong "
                    "needs domain context — flagged for review."
                ),
            }
        )
    return candidates


def detect_semantic_category_merges(df: pd.DataFrame) -> list[dict]:
    """Flag category aliases that may be semantically equivalent.

    Deterministic pre-clustering keeps this narrow: exact punctuation/casing
    variants are handled elsewhere, while this detector looks for token overlap
    and abbreviation-like relationships such as "US" / "United States".
    Every suggested merge is still review-only until the AI and user approve it.
    """
    if len(df) < MIN_ROWS_FOR_CLEANING:
        return []

    candidates = []
    for col in df.select_dtypes(include=["object", "category"]).columns:
        if _inferred_type(df, str(col)) not in {"category", "text"}:
            continue
        s = df[col].dropna().astype(str).str.strip()
        s = s[(s != "") & (~s.str.lower().isin(SENTINEL_TOKENS))]
        if s.empty:
            continue

        counts = s.value_counts()
        if len(counts) <= 1 or len(counts) > SEMANTIC_CATEGORY_MAX_UNIQUE_VALUES:
            continue

        values = list(counts.index)
        parent = {value: value for value in values}
        pair_signals: dict[frozenset[str], dict] = {}

        def find(value: str) -> str:
            while parent[value] != value:
                parent[value] = parent[parent[value]]
                value = parent[value]
            return value

        def union(left: str, right: str) -> None:
            root_left, root_right = find(left), find(right)
            if root_left != root_right:
                parent[root_right] = root_left

        for i, left in enumerate(values):
            for right in values[i + 1:]:
                signals = _semantic_signals(left, right)
                if not signals:
                    continue
                union(left, right)
                pair_signals[frozenset((left, right))] = signals

        components: dict[str, list[str]] = {}
        for value in values:
            components.setdefault(find(value), []).append(value)

        for component_values in components.values():
            if len(component_values) <= 1:
                continue

            canonical = _semantic_canonical_value(component_values, counts)
            if int(counts[canonical]) < SEMANTIC_CATEGORY_MIN_CANONICAL_COUNT:
                continue

            cluster_members = [
                {"value": value, "count": int(counts[value])}
                for value in sorted(component_values, key=lambda value: (-int(counts[value]), value.lower()))
            ]
            for variant in component_values:
                if variant == canonical:
                    continue
                signals = (
                    _semantic_signals(variant, canonical)
                    or {"clustered_via_related_values": True}
                )
                candidates.append(
                    {
                        "id": f"semantic_category_merge::{col}::{_normalize_key(variant)}::{_normalize_key(canonical)}",
                        "kind": "semantic_category_merge",
                        "column": str(col),
                        "description": (
                            f"'{variant}' ({counts[variant]} row(s)) in '{col}' may "
                            f"refer to the same category as '{canonical}' "
                            f"({counts[canonical]} rows)."
                        ),
                        "issue_note": (
                            f"'{variant}' may be a semantic alias of '{canonical}'"
                        ),
                        "affected_count": int(counts[variant]),
                        "affected_pct": round(100 * counts[variant] / len(s), 1),
                        "detail": {
                            "variant_value": variant,
                            "variant_count": int(counts[variant]),
                            "canonical_value": canonical,
                            "canonical_count": int(counts[canonical]),
                            "signals": signals,
                            "cluster_members": cluster_members,
                        },
                        "allowed_actions": ["map_to_canonical", LEAVE_AS_IS],
                        "default_action": LEAVE_AS_IS,
                        "action": LEAVE_AS_IS,
                        "reason": (
                            "This looks like a possible semantic alias, but it "
                            "should only be merged if the business meaning truly matches."
                        ),
                    }
                )
    return candidates


def detect_missing_numeric(df: pd.DataFrame) -> list[dict]:
    """Flag numeric columns with missing values and precompute fill options.

    Every fillable value (mean, median) is computed here so the LLM only ever
    picks which one to use — it never invents the replacement number.
    """
    if len(df) < MIN_ROWS_FOR_CLEANING:
        return []

    candidates = []
    for col in df.columns:
        numeric = _numeric_series_for_column(df[col])
        if numeric is None:
            continue

        s, affected_mask = _numeric_quality(df[col])
        affected = int(affected_mask.sum())
        if not affected:
            continue

        missing = int(df[col].isna().sum())
        invalid = affected - missing
        valid = s.dropna()
        if valid.empty:
            continue

        pct = round(100 * affected / len(df), 1)
        if is_identifier_column(df[col]):
            if invalid and missing:
                description = (
                    f"Column '{col}' looks like an identifier and has {missing} blank "
                    f"value(s) plus {invalid} invalid value(s) ({pct}%)."
                )
            elif invalid:
                description = (
                    f"Column '{col}' looks like an identifier and has {invalid} "
                    f"non-numeric value(s) ({pct}%)."
                )
            else:
                description = (
                    f"Column '{col}' looks like an identifier and is missing "
                    f"{missing} value(s) ({pct}%)."
                )
            candidates.append(
                {
                    "id": f"missing_numeric::{col}",
                    "kind": "missing_numeric",
                    "column": str(col),
                    "description": description,
                    "issue_note": f"missing or invalid in {affected} value(s) ({pct}%)",
                    "affected_count": affected,
                    "affected_pct": pct,
                    "detail": {
                        "missing_count": missing,
                        "invalid_count": invalid,
                        "is_identifier": True,
                    },
                    "allowed_actions": ["drop_rows", LEAVE_AS_IS],
                    "default_action": LEAVE_AS_IS,
                    "action": LEAVE_AS_IS,
                    "reason": (
                        "This is an identifier, so filling it would invent IDs. "
                        "Drop the affected rows or leave them for manual repair."
                    ),
                }
            )
            continue

        mean_val = round(float(valid.mean()), 2)
        median_val = round(float(valid.median()), 2)
        if invalid and missing:
            description = (
                f"Column '{col}' has {missing} blank value(s) and {invalid} "
                f"invalid numeric value(s) ({pct}% total)."
            )
        elif invalid:
            description = (
                f"Column '{col}' has {invalid} value(s) that should be numeric "
                f"but are not ({pct}%)."
            )
        else:
            description = f"Column '{col}' is missing {missing} value(s) ({pct}%)."

        candidates.append(
            {
                "id": f"missing_numeric::{col}",
                "kind": "missing_numeric",
                "column": str(col),
                "description": description,
                "issue_note": f"missing or invalid in {affected} value(s) ({pct}%)",
                "affected_count": affected,
                "affected_pct": pct,
                "detail": {
                    "missing_count": missing,
                    "invalid_count": invalid,
                    "mean": mean_val,
                    "median": median_val,
                },
                "allowed_actions": ["fill_mean", "fill_median", "drop_rows", LEAVE_AS_IS],
                "default_action": "fill_median",
                "action": "fill_median",
                "reason": (
                    f"Median ({median_val}) is a robust default that ignores skew "
                    "from any extreme values in this column."
                ),
            }
        )
    return candidates


def detect_missing_values(df: pd.DataFrame) -> list[dict]:
    """Flag missing values in non-numeric columns with simple safe actions."""
    if len(df) < MIN_ROWS_FOR_CLEANING:
        return []

    candidates = []
    for col in df.columns:
        inferred = _inferred_type(df, str(col))
        if inferred == "number":
            continue

        missing = int(df[col].isna().sum())
        if not missing:
            continue

        s = df[col].dropna()
        pct = round(100 * missing / len(df), 1)
        mode = (
            s.mode(dropna=True).iloc[0]
            if not s.empty and inferred in {"category", "boolean"}
            else None
        )
        actions = ["drop_rows", LEAVE_AS_IS]
        default = LEAVE_AS_IS
        reason = "Missing values are present; dropping those rows is the only deterministic fix."
        if mode is not None:
            actions = ["fill_mode", "drop_rows", LEAVE_AS_IS]
            default = "fill_mode"
            reason = (
                f"The most common value ('{mode}') is a reasonable default for "
                "filling a small number of missing categorical/boolean entries."
            )

        candidates.append(
            {
                "id": f"missing_value::{col}",
                "kind": "missing_value",
                "column": str(col),
                "description": f"Column '{col}' is missing {missing} value(s) ({pct}%).",
                "issue_note": f"missing {pct}% of its values",
                "affected_count": missing,
                "affected_pct": pct,
                "detail": {
                    "missing_count": missing,
                    "mode": mode,
                    "inferred_type": inferred,
                },
                "allowed_actions": actions,
                "default_action": default,
                "action": default,
                "reason": reason,
            }
        )
    return candidates


def detect_outliers(df: pd.DataFrame) -> list[dict]:
    """Flag numeric columns with IQR outliers and precompute the fence bounds.

    Bounds are computed here (not by the LLM) so a "cap" fix is deterministic.
    """
    if len(df) < MIN_ROWS_FOR_CLEANING:
        return []

    candidates = []
    for col in df.columns:
        s = _numeric_series_for_column(df[col])
        if s is None or is_identifier_column(df[col]):
            continue  # an "outlier" ID is meaningless — IDs aren't measured
        s = s.dropna()
        if len(s) < 10:
            continue
        if _expected_hard_bounds(str(col), s) is not None:
            continue  # hard business bounds are more meaningful than IQR here
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        lower, upper = float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)
        outlier_count = int(((s < lower) | (s > upper)).sum())
        if not outlier_count:
            continue
        pct = round(100 * outlier_count / len(s), 1)
        if outlier_count / len(s) > OUTLIER_MAX_SHARE:
            continue
        candidates.append(
            {
                "id": f"outlier::{col}",
                "kind": "outlier",
                "column": str(col),
                "description": (
                    f"Column '{col}' contains {outlier_count} statistical "
                    f"outlier(s) (IQR method)."
                ),
                "issue_note": f"contains {outlier_count} statistical outlier(s)",
                "affected_count": outlier_count,
                "affected_pct": pct,
                "detail": {
                    "outlier_count": outlier_count,
                    "lower_bound": round(lower, 2),
                    "upper_bound": round(upper, 2),
                },
                "allowed_actions": ["cap_to_bounds", "drop_rows", LEAVE_AS_IS],
                "default_action": LEAVE_AS_IS,
                "action": LEAVE_AS_IS,
                "reason": (
                    "An outlier can be a data error or a real extreme value — "
                    "left as-is by default until reviewed."
                ),
            }
        )
    return candidates


_DATE_TRIPLE_RE = re.compile(r"^\s*(\d{1,4})[/\-.](\d{1,2})[/\-.](\d{1,4})\s*$")


def detect_mixed_date_format(df: pd.DataFrame) -> list[dict]:
    """Flag text date columns whose day/month order is inconsistent row-to-row.

    Looks for genuine contradiction: some rows only parse if the first
    number is the day (e.g. 25/03/2024), others only parse if the first
    number is the month (e.g. 03/25/2024) — that's provable ambiguity, not
    just an unusual-but-consistent format. There's no safe deterministic
    default here (it depends on the source locale), so this always starts
    "leave as-is"; the LLM can pick a side only if it has a real signal
    (e.g. a column name or sample hinting at the locale).
    """
    if len(df) < MIN_ROWS_FOR_CLEANING:
        return []

    candidates = []
    for col in df.select_dtypes(include=["object"]).columns:
        s = df[col].dropna().astype(str)
        if s.empty:
            continue

        day_first_evidence, month_first_evidence = 0, 0
        samples: list[str] = []
        for v in s:
            m = _DATE_TRIPLE_RE.match(v)
            if not m:
                continue
            a, b, c = m.groups()
            if len(a) == 4:
                continue  # year-first (ISO-style) is already unambiguous
            a_n, b_n = int(a), int(b)
            if a_n > 12 >= b_n:
                day_first_evidence += 1
                if len(samples) < 3:
                    samples.append(v)
            elif b_n > 12 >= a_n:
                month_first_evidence += 1
                if len(samples) < 3:
                    samples.append(v)

        if (
            day_first_evidence >= DATE_AMBIGUITY_MIN_EVIDENCE
            and month_first_evidence >= DATE_AMBIGUITY_MIN_EVIDENCE
        ):
            candidates.append(
                {
                    "id": f"mixed_date_format::{col}",
                    "kind": "mixed_date_format",
                    "column": str(col),
                    "description": (
                        f"Column '{col}' has dates in inconsistent order — "
                        f"{day_first_evidence} row(s) are unambiguously "
                        f"day-first and {month_first_evidence} row(s) are "
                        f"unambiguously month-first (e.g. {samples})."
                    ),
                    "issue_note": (
                        f"dates are in inconsistent order ({day_first_evidence} "
                        f"day-first, {month_first_evidence} month-first)"
                    ),
                    "affected_count": day_first_evidence + month_first_evidence,
                    "affected_pct": round(
                        100 * (day_first_evidence + month_first_evidence) / len(s), 1
                    ),
                    "detail": {
                        "day_first_evidence": day_first_evidence,
                        "month_first_evidence": month_first_evidence,
                        "sample_values": samples,
                    },
                    "allowed_actions": [
                        "parse_day_first",
                        "parse_month_first",
                        LEAVE_AS_IS,
                    ],
                    "default_action": LEAVE_AS_IS,
                    "action": LEAVE_AS_IS,
                    "reason": (
                        "Ambiguous without knowing the source locale — left "
                        "as-is until reviewed."
                    ),
                }
            )
    return candidates


def detect_range_violations(df: pd.DataFrame) -> list[dict]:
    """Flag numeric values outside a plausible range inferred from the data.

    Different from IQR outliers: a $50,000 order might not be statistically
    unusual in a large dataset, but a *negative* order amount is wrong
    regardless of distribution. Only flags a column where violators are a
    small minority against an overwhelmingly consistent pattern, so this
    doesn't fire on columns where negative/large values are normal.
    """
    if len(df) < MIN_ROWS_FOR_CLEANING:
        return []

    candidates = []
    for col in df.columns:
        s = _numeric_series_for_column(df[col])
        if s is None or is_identifier_column(df[col]):
            continue  # range rules (e.g. non-negative) don't apply to IDs
        s = s.dropna()
        if s.empty:
            continue

        scale_rule = _infer_scale_rule(str(col), s)
        if scale_rule is not None:
            candidates.append(
                {
                    "id": f"range_violation::{col}::{scale_rule['rule']}",
                    "kind": "range_violation",
                    "column": str(col),
                    "description": (
                        f"Column '{col}' appears to mix scales: "
                        f"{scale_rule['violation_count']} value(s) look like they "
                        f"use the wrong unit (e.g. {scale_rule['sample_values']})."
                    ),
                    "issue_note": (
                        f"{scale_rule['violation_count']} value(s) appear to use the wrong scale"
                    ),
                    "affected_count": scale_rule["violation_count"],
                    "affected_pct": scale_rule["affected_share"],
                    "detail": {
                        "rule": scale_rule["rule"],
                        "factor": scale_rule["factor"],
                        "violation_count": scale_rule["violation_count"],
                        "sample_values": scale_rule["sample_values"],
                    },
                    "allowed_actions": ["scale_values", "treat_as_missing", LEAVE_AS_IS],
                    "default_action": "scale_values",
                    "action": "scale_values",
                    "reason": scale_rule["reason"],
                }
            )

        hard_rule = _infer_hard_range_rule(str(col), s)
        if hard_rule is not None:
            lower = hard_rule["lower_bound"]
            upper = hard_rule["upper_bound"]
            if upper is None:
                description = (
                    f"Column '{col}' should not be negative, but "
                    f"{hard_rule['violation_count']} value(s) fall below 0 "
                    f"(e.g. {hard_rule['sample_values']})."
                )
                issue_note = (
                    f"{hard_rule['violation_count']} value(s) are below the valid minimum"
                )
            else:
                description = (
                    f"Column '{col}' should stay between {lower:g} and {upper:g}, "
                    f"but {hard_rule['violation_count']} value(s) fall outside that "
                    f"range (e.g. {hard_rule['sample_values']})."
                )
                issue_note = (
                    f"{hard_rule['violation_count']} value(s) fall outside the valid range"
                )

            candidates.append(
                {
                    "id": f"range_violation::{col}::{hard_rule['rule']}",
                    "kind": "range_violation",
                    "column": str(col),
                    "description": description,
                    "issue_note": issue_note,
                    "affected_count": hard_rule["violation_count"],
                    "affected_pct": hard_rule["affected_share"],
                    "detail": {
                        "rule": hard_rule["rule"],
                        "lower_bound": lower,
                        "upper_bound": upper,
                        "violation_count": hard_rule["violation_count"],
                        "sample_values": hard_rule["sample_values"],
                        "max_relative_overshoot": hard_rule["max_relative_overshoot"],
                        "median": hard_rule["median"],
                    },
                    "allowed_actions": hard_rule["allowed_actions"],
                    "default_action": hard_rule["preferred_action"],
                    "action": hard_rule["preferred_action"],
                    "reason": hard_rule["reason"],
                }
            )
            continue

        neg_count = int((s < 0).sum())
        nonneg_share = float((s >= 0).mean())
        if (
            neg_count
            and neg_count / len(s) <= RANGE_VIOLATION_MAX_SHARE
            and nonneg_share >= RANGE_VIOLATION_MIN_MAJORITY_SHARE
        ):
            samples = [round(float(v), 2) for v in s[s < 0].head(3)]
            candidates.append(
                {
                    "id": f"range_violation::{col}::non_negative",
                    "kind": "range_violation",
                    "column": str(col),
                    "description": (
                        f"Column '{col}' is almost always ≥ 0, but "
                        f"{neg_count} value(s) are negative (e.g. {samples})."
                    ),
                    "issue_note": f"{neg_count} value(s) are unexpectedly negative",
                    "affected_count": neg_count,
                    "affected_pct": round(100 * neg_count / len(s), 1),
                    "detail": {
                        "rule": "non_negative",
                        "lower_bound": 0.0,
                        "upper_bound": None,
                        "violation_count": neg_count,
                        "sample_values": samples,
                    },
                    "allowed_actions": ["treat_as_missing", LEAVE_AS_IS],
                    "default_action": LEAVE_AS_IS,
                    "action": LEAVE_AS_IS,
                    "reason": (
                        "Could be a real adjustment/refund, or a data error "
                        "— left as-is until reviewed."
                    ),
                }
            )
            continue  # one rule per column, to avoid double-counting rows

        looks_like_pct = any(
            hint in str(col).lower() for hint in PERCENTAGE_NAME_HINTS
        ) or (s.min() >= 0 and s.max() <= 100 and s.quantile(0.95) >= 1)
        if looks_like_pct:
            bad = s[(s < 0) | (s > 100)]
            bad_count = int(len(bad))
            if bad_count and bad_count / len(s) <= RANGE_VIOLATION_MAX_SHARE:
                samples = [round(float(v), 2) for v in bad.head(3)]
                candidates.append(
                    {
                        "id": f"range_violation::{col}::percentage_bounds",
                        "kind": "range_violation",
                        "column": str(col),
                        "description": (
                            f"Column '{col}' looks like a percentage (0-100), "
                            f"but {bad_count} value(s) fall outside that "
                            f"range (e.g. {samples})."
                        ),
                        "issue_note": (
                            f"{bad_count} value(s) fall outside the expected "
                            "0-100 range"
                        ),
                        "affected_count": bad_count,
                        "affected_pct": round(100 * bad_count / len(s), 1),
                        "detail": {
                            "rule": "percentage_bounds",
                            "lower_bound": 0.0,
                            "upper_bound": 100.0,
                            "violation_count": bad_count,
                            "sample_values": samples,
                        },
                        "allowed_actions": ["treat_as_missing", LEAVE_AS_IS],
                        "default_action": LEAVE_AS_IS,
                        "action": LEAVE_AS_IS,
                        "reason": (
                            "Could be a legitimate rate over 100% (e.g. "
                            "growth), or a data error — left as-is until "
                            "reviewed."
                        ),
                    }
                )
    return candidates


def detect_cleaning_candidates(df: pd.DataFrame) -> list[dict]:
    """All actionable data-cleaning candidates, across every pure-pandas
    detector. Cross-column consistency checks aren't included here — they
    need the LLM to propose which columns relate to each other first (see
    ai.propose_consistency_rules), so they're evaluated separately by the
    caller via evaluate_consistency_rules.
    """
    return (
        detect_duplicate_rows(df)
        + detect_sentinel_missing(df)
        + detect_formatting_variants(df)
        + detect_typo_candidates(df)
        + detect_semantic_category_merges(df)
        + detect_mixed_types(df)
        + detect_mixed_date_format(df)
        + detect_missing_numeric(df)
        + detect_missing_values(df)
        + detect_outliers(df)
        + detect_range_violations(df)
    )


def evaluate_consistency_rules(df: pd.DataFrame, rules: list[dict]) -> list[dict]:
    """Deterministically evaluate LLM-proposed cross-column rules.

    Rules were already validated (real column names, known type) by
    ai.propose_consistency_rules, which only proposes WHAT to check — this
    function computes the actual violation count. The LLM's claim about the
    data is never trusted; only this pandas computation is.
    """
    if len(df) < MIN_ROWS_FOR_CLEANING:
        return []

    candidates = []
    for rule in rules:
        rtype = rule.get("type")
        try:
            if rtype == "less_than_or_equal":
                a, b = rule["column_a"], rule["column_b"]
                if a not in df.columns or b not in df.columns:
                    continue
                sa = pd.to_numeric(df[a], errors="coerce")
                sb = pd.to_numeric(df[b], errors="coerce")
                mask = sa.notna() & sb.notna()
                violations = int((sa[mask] > sb[mask]).sum())
                total = int(mask.sum())
                desc = (
                    f"In {violations} row(s), '{a}' is larger than '{b}', "
                    "even though those two columns look like they should move in that order."
                )
                label = f"{a} vs {b}"
            elif rtype == "date_order":
                a, b = rule["start_column"], rule["end_column"]
                if a not in df.columns or b not in df.columns:
                    continue
                sa = pd.to_datetime(df[a], errors="coerce")
                sb = pd.to_datetime(df[b], errors="coerce")
                mask = sa.notna() & sb.notna()
                violations = int((sa[mask] > sb[mask]).sum())
                total = int(mask.sum())
                desc = (
                    f"In {violations} row(s), '{a}' comes after '{b}', which "
                    "looks backwards for those two date fields."
                )
                label = f"{a} vs {b}"
            elif rtype == "sum_equals":
                parts, total_col = rule.get("part_columns", []), rule.get("total_column")
                if (
                    not parts
                    or total_col not in df.columns
                    or any(p not in df.columns for p in parts)
                ):
                    continue
                part_sum = sum(pd.to_numeric(df[p], errors="coerce") for p in parts)
                total_s = pd.to_numeric(df[total_col], errors="coerce")
                mask = part_sum.notna() & total_s.notna()
                tol = np.maximum(
                    CONSISTENCY_ABS_TOLERANCE,
                    CONSISTENCY_REL_TOLERANCE * total_s[mask].abs(),
                )
                violations = int((abs(part_sum[mask] - total_s[mask]) > tol).sum())
                total = int(mask.sum())
                desc = (
                    f"In {violations} row(s), {' + '.join(parts)} does not add up "
                    f"to '{total_col}'."
                )
                label = f"{' + '.join(parts)} vs {total_col}"
            elif rtype == "product_equals":
                a, b, result_col = (
                    rule.get("factor_a"), rule.get("factor_b"), rule.get("result_column")
                )
                if a not in df.columns or b not in df.columns or result_col not in df.columns:
                    continue
                sa = pd.to_numeric(df[a], errors="coerce")
                sb = pd.to_numeric(df[b], errors="coerce")
                result_s = pd.to_numeric(df[result_col], errors="coerce")
                product = sa * sb
                mask = product.notna() & result_s.notna()
                tol = np.maximum(
                    CONSISTENCY_ABS_TOLERANCE,
                    CONSISTENCY_REL_TOLERANCE * result_s[mask].abs(),
                )
                violations = int((abs(product[mask] - result_s[mask]) > tol).sum())
                total = int(mask.sum())
                desc = (
                    f"In {violations} row(s), '{a}' times '{b}' does not match "
                    f"'{result_col}'."
                )
                label = f"{a} × {b} vs {result_col}"
            else:
                continue
        except (KeyError, TypeError):
            continue

        if not violations or not total:
            continue
        share = violations / total
        if share > CONSISTENCY_MAX_VIOLATION_SHARE:
            continue  # more likely a mismatched rule than real data errors

        pct = round(100 * share, 1)
        candidates.append(
            {
                "id": f"logical_inconsistency::{rtype}::{label}",
                "kind": "logical_inconsistency",
                "column": label,
                "description": f"{desc} This affects {pct}% of the comparable rows.",
                "affected_count": violations,
                "affected_pct": pct,
                "detail": {"rule": rule},
                "allowed_actions": [LEAVE_AS_IS],
                "default_action": LEAVE_AS_IS,
                "action": LEAVE_AS_IS,
                "reason": (
                    "This looks unusual, but the data alone does not show which "
                    "column should be changed, so it needs a manual check."
                ),
            }
        )
    return candidates


def apply_cleaning_fixes(df: pd.DataFrame, candidates: list[dict]) -> pd.DataFrame:
    """Apply accepted cleaning candidates on a copy, in a fixed safe order:
    duplicates first (so the shown count matches what's actually dropped),
    then per-column value fixes, then row-dropping fixes.

    Runs entirely off each candidate's 'action' field — needs no AI
    involvement, so approving fixes works identically whether or not the LLM
    is available.
    """
    out = df.copy()
    by_kind = {}
    for c in candidates:
        by_kind.setdefault(c["kind"], []).append(c)

    for c in by_kind.get("duplicate_rows", []):
        if c["action"] == "drop_duplicates":
            out = out.drop_duplicates(keep="first")

    for c in by_kind.get("sentinel_missing", []):
        col = c["column"]
        if c["action"] != "treat_as_missing" or col not in out.columns:
            continue
        tokens = set(c["detail"]["tokens_found"])
        normalized = out[col].astype(str).str.strip().str.lower()
        mask = out[col].notna() & normalized.isin(tokens)
        out.loc[mask, col] = np.nan

    for c in by_kind.get("typo", []):
        col = c["column"]
        if c["action"] != "map_to_canonical" or col not in out.columns:
            continue
        variant = c["detail"]["variant_value"]
        out.loc[out[col] == variant, col] = c["detail"]["canonical_value"]

    for c in by_kind.get("formatting_variant", []):
        col = c["column"]
        if c["action"] != "normalize_to_canonical" or col not in out.columns:
            continue
        variant = c["detail"]["variant_value"]
        out.loc[out[col] == variant, col] = c["detail"]["canonical_value"]

    for c in by_kind.get("semantic_category_merge", []):
        col = c["column"]
        if c["action"] != "map_to_canonical" or col not in out.columns:
            continue
        variant = c["detail"]["variant_value"]
        out.loc[out[col] == variant, col] = c["detail"]["canonical_value"]

    for c in by_kind.get("mixed_date_format", []):
        col = c["column"]
        if col not in out.columns or c["action"] not in (
            "parse_day_first", "parse_month_first",
        ):
            continue
        out[col] = pd.to_datetime(
            out[col], dayfirst=(c["action"] == "parse_day_first"), errors="coerce"
        )

    for c in by_kind.get("missing_numeric", []):
        col = c["column"]
        if col not in out.columns:
            continue
        parsed = _coerce_number_series(out[col])
        _, mask = _numeric_quality(df[col])
        mask = mask.reindex(out.index).fillna(False)
        if c["action"] == "fill_mean":
            out[col] = parsed.where(~mask, c["detail"]["mean"])
        elif c["action"] == "fill_median":
            out[col] = parsed.where(~mask, c["detail"]["median"])
        elif c["action"] == "drop_rows":
            out = out[~mask]

    for c in by_kind.get("missing_value", []):
        col = c["column"]
        if col not in out.columns:
            continue
        mask = df[col].isna().reindex(out.index).fillna(False)
        if c["action"] == "fill_mode":
            out.loc[mask, col] = c["detail"]["mode"]
        elif c["action"] == "drop_rows":
            out = out[~mask]

    # outlier and range_violation masks are computed against the original
    # `df`, not the currently-mutated `out` — otherwise, when both fire on
    # the same column, whichever runs first (outlier, here) overwrites the
    # exact values the other's mask (e.g. "still negative?") was looking
    # for, and the second approved fix silently becomes a no-op.
    for c in by_kind.get("outlier", []):
        col = c["column"]
        if col not in out.columns:
            continue
        lower, upper = c["detail"]["lower_bound"], c["detail"]["upper_bound"]
        base = _coerce_number_series(df[col])
        current = _coerce_number_series(out[col])
        mask = ((base < lower) | (base > upper)).reindex(out.index).fillna(False)
        if c["action"] == "cap_to_bounds":
            # Assign the whole column (not just out.loc[mask, col]) so pandas
            # can upcast an int64 column to float when the bounds aren't
            # whole numbers — a masked subset assignment raises instead.
            out[col] = current.where(~mask, current.clip(lower=lower, upper=upper))
        elif c["action"] == "drop_rows":
            out = out[~mask]

    for c in by_kind.get("range_violation", []):
        col = c["column"]
        if col not in out.columns:
            continue
        base = _coerce_number_series(df[col])
        current = _coerce_number_series(out[col])
        mask = _range_violation_mask(base, c["detail"]).reindex(out.index).fillna(False)
        if c["action"] == "clip_to_valid_range":
            lower = c["detail"].get("lower_bound")
            upper = c["detail"].get("upper_bound")
            out[col] = current.where(~mask, current.clip(lower=lower, upper=upper))
            continue
        if c["action"] == "scale_values":
            factor = c["detail"].get("factor", 1.0)
            rule = c["detail"].get("rule")
            if rule == "scale_up_100":
                current.loc[mask] = current.loc[mask] * factor
            elif rule == "scale_down_100":
                current.loc[mask] = current.loc[mask] / factor
            out[col] = current
            continue
        if c["action"] == "impute_invalid_with_median":
            median = c["detail"].get("median")
            if median is not None:
                out.loc[mask, col] = median
            continue
        if c["action"] == "drop_rows":
            out = out[~mask]
            continue
        if c["action"] != "treat_as_missing":
            continue
        mask = mask.reindex(out.index).fillna(False)
        out.loc[mask, col] = np.nan

    # logical_inconsistency candidates are always leave_as_is (see
    # evaluate_consistency_rules) — nothing to apply, review-only.

    return out


# --------------------------------------------------------------------------- #
# Schema application (user-approved types)
# --------------------------------------------------------------------------- #
def apply_schema(df: pd.DataFrame, schema: list[dict]) -> pd.DataFrame:
    """Coerce columns to their approved types and apply friendly labels.

    schema: [{"name", "final_type", "label"}, ...]
    Coercion is forgiving (errors -> NaN) so a stray bad value never crashes.
    """
    out = df.copy()
    rename = {}
    for spec in schema:
        col, ftype = spec["name"], spec.get("final_type", "text")
        if col not in out.columns or ftype not in FINAL_TYPES:
            continue
        s = out[col]
        if ftype == "number" and not pd.api.types.is_numeric_dtype(s):
            cleaned = s.astype(str).str.replace(r"[\$€£,\s]", "", regex=True)
            out[col] = pd.to_numeric(cleaned, errors="coerce")
        elif ftype == "date" and not pd.api.types.is_datetime64_any_dtype(s):
            out[col] = pd.to_datetime(s, errors="coerce", format="mixed")
        elif ftype == "boolean" and not pd.api.types.is_bool_dtype(s):
            out[col] = (
                s.astype(str).str.strip().str.lower()
                .map({"true": True, "yes": True, "y": True, "1": True,
                      "false": False, "no": False, "n": False, "0": False})
            )
        elif ftype == "category":
            out[col] = s.astype(str).where(s.notna())

        label = schema_label(spec)
        if label and label != col:
            rename[col] = label
    if rename:
        out = out.rename(columns=rename)
    return out


def schema_label(spec: dict) -> str:
    """User-visible label for a schema row, falling back to the real name."""
    label = str(spec.get("label") or "").strip()
    return label or str(spec["name"])


def duplicate_schema_labels(schema: list[dict]) -> list[str]:
    """Return duplicate effective labels, preserving first-seen order."""
    labels = [schema_label(spec) for spec in schema]
    counts = Counter(labels)
    seen = set()
    duplicates = []
    for label in labels:
        if counts[label] > 1 and label not in seen:
            duplicates.append(label)
            seen.add(label)
    return duplicates


def schema_types(schema: list[dict]) -> dict[str, str]:
    """Map final column label -> final type, for downstream chart logic."""
    return {
        schema_label(spec): spec.get("final_type", "text")
        for spec in schema
    }


# --------------------------------------------------------------------------- #
# Summary statistics (feed for the AI / templated summary)
# --------------------------------------------------------------------------- #
def compute_summary_stats(df: pd.DataFrame, types: dict[str, str]) -> dict:
    """Everything a summary needs, computed deterministically."""
    stats: dict = {"row_count": int(len(df)), "column_count": int(len(df.columns))}

    priority_hints = {
        "return": 24,
        "discount": 20,
        "rating": 18,
        "rate": 18,
        "price": 16,
        "purchase": 16,
        "delay": 14,
        "shipping": 14,
        "coupon": 12,
        "category": 12,
        "device": 8,
        "age": -10,
    }

    def summary_priority(name: str) -> int:
        tokens = set(re.findall(r"[a-z0-9]+", str(name).lower()))
        return sum(
            weight for token, weight in priority_hints.items() if token in tokens
        )

    def is_binary_indicator(series: pd.Series) -> bool:
        if pd.api.types.is_bool_dtype(series):
            return True
        numeric = pd.to_numeric(series, errors="coerce").dropna()
        if numeric.empty:
            return False
        unique = set(numeric.unique().tolist())
        return unique <= {0.0, 1.0}

    outcome_name_hints = {
        "return", "returned", "churn", "converted", "conversion", "default",
        "fraud", "cancel", "cancelled", "won", "lost", "retained", "outcome",
        "target", "label",
    }

    def looks_like_outcome_column(name: str) -> bool:
        tokens = set(re.findall(r"[a-z0-9]+", str(name).lower()))
        return any(token in outcome_name_hints for token in tokens)

    numeric_cols = [c for c, t in types.items() if t == "number" and c in df.columns]
    numeric_cols = [c for c in numeric_cols
                    if c not in identifier_columns(df, numeric_cols)]
    numeric_cols = sorted(numeric_cols, key=summary_priority, reverse=True)
    date_cols = [c for c, t in types.items() if t == "date" and c in df.columns]
    cat_cols = [c for c, t in types.items() if t == "category" and c in df.columns]
    cat_cols = sorted(cat_cols, key=summary_priority, reverse=True)

    stats["numeric"] = {}
    for col in numeric_cols[:5]:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            continue
        mean = float(s.mean())
        std = float(s.std()) if len(s) > 1 else 0.0
        spread_pct = round(100 * std / abs(mean), 1) if mean else None
        stats["numeric"][col] = {
            "sum": round(float(s.sum()), 2),
            "mean": round(mean, 2),
            "median": round(float(s.median()), 2),
            "min": round(float(s.min()), 2),
            "max": round(float(s.max()), 2),
            "std": round(std, 2),
            "spread_pct_of_mean": spread_pct,
        }

    stats["categories"] = {}
    stats["category_patterns"] = {}
    for col in cat_cols[:3]:
        vc_full = df[col].dropna().value_counts(normalize=True)
        vc = vc_full.head(3)
        if vc.empty:
            continue
        stats["categories"][col] = {
            str(k): f"{round(100 * v, 1)}%" for k, v in vc.items()
        }
        leader = vc_full.index[0]
        leader_share = round(100 * float(vc_full.iloc[0]), 1)
        runner_up = (str(vc_full.index[1]) if len(vc_full) > 1 else None)
        runner_up_share = (
            round(100 * float(vc_full.iloc[1]), 1) if len(vc_full) > 1 else None
        )
        gap = (
            round(leader_share - runner_up_share, 1)
            if runner_up_share is not None
            else leader_share
        )
        stats["category_patterns"][col] = {
            "leader": str(leader),
            "leader_share_pct": leader_share,
            "runner_up": runner_up,
            "runner_up_share_pct": runner_up_share,
            "leader_gap_pct_points": gap,
            "top_3_share_pct": round(100 * float(vc_full.head(3).sum()), 1),
        }

    stats["date_range"] = {}
    for col in date_cols[:2]:
        s = pd.to_datetime(df[col], errors="coerce").dropna()
        if s.empty:
            continue
        stats["date_range"][col] = {
            "from": str(s.min().date()),
            "to": str(s.max().date()),
        }

    # Simple trend: first half vs second half of the primary time series
    if date_cols and numeric_cols:
        d, n = date_cols[0], numeric_cols[0]
        ts = df[[d, n]].dropna().sort_values(d)
        if len(ts) >= 4:
            half = len(ts) // 2
            first, second = ts[n].iloc[:half].sum(), ts[n].iloc[half:].sum()
            if first != 0:
                change = round(100 * (second - first) / abs(first), 1)
                stats["trend"] = {
                    "metric": n,
                    "over": d,
                    "first_half_total": round(float(first), 2),
                    "second_half_total": round(float(second), 2),
                    "second_half_vs_first_half_pct": change,
                    "direction": ("up" if change > 3
                                   else "down" if change < -3
                                   else "flat"),
                }

    missing = {
        str(c): int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()
    }
    if missing:
        stats["missing_values"] = missing
        total_rows = max(len(df), 1)
        sorted_missing = sorted(
            missing.items(), key=lambda item: item[1], reverse=True
        )[:5]
        stats["missing_patterns"] = {
            col: {
                "count": count,
                "pct": round(100 * count / total_rows, 1),
            }
            for col, count in sorted_missing
        }

    target_col = None
    outcome_candidates = [
        c for c in df.columns
        if is_binary_indicator(df[c]) and looks_like_outcome_column(str(c))
    ]
    if outcome_candidates:
        target_col = sorted(outcome_candidates, key=summary_priority, reverse=True)[0]

    if target_col is not None:
        target_series = pd.to_numeric(df[target_col], errors="coerce")
        valid_target = target_series.dropna()
        if not valid_target.empty:
            overall_rate = round(100 * float(valid_target.mean()), 1)
            positive_count_total = int(valid_target.sum())
            stats["target_analysis"] = {
                "target_column": str(target_col),
                "positive_rate_pct": overall_rate,
                "positive_count_total": positive_count_total,
                "segment_signals": [],
                "volume_signals": [],
                "numeric_signals": [],
            }

            group_candidates = []
            volume_candidates = []
            grouping_cols = [
                c for c, t in types.items()
                if c in df.columns and c != target_col and t in {"category", "boolean"}
            ]
            grouping_cols += [
                c for c in df.columns
                if c != target_col
                and c not in grouping_cols
                and is_binary_indicator(df[c])
            ]
            grouping_cols = sorted(
                dict.fromkeys(grouping_cols),
                key=summary_priority,
                reverse=True,
            )
            min_group_rows = max(25, int(len(df) * 0.01))
            for col in grouping_cols[:8]:
                working = pd.DataFrame({
                    "group": df[col],
                    "target": target_series,
                }).dropna()
                if working.empty:
                    continue
                grouped = (
                    working.groupby("group")["target"]
                    .agg(["mean", "count"])
                    .sort_values(["mean", "count"], ascending=[False, False])
                )
                grouped = grouped[grouped["count"] >= min_group_rows]
                if grouped.empty:
                    continue
                best_group = grouped.iloc[0]
                best_name = str(grouped.index[0])
                rate_pct = round(100 * float(best_group["mean"]), 1)
                lift = round(rate_pct - overall_rate, 1)
                if lift <= 0:
                    best_positive_count = 0
                else:
                    share_pct = round(100 * float(best_group["count"]) / len(df), 1)
                    group_candidates.append(
                        {
                            "column": str(col),
                            "group": best_name,
                            "target_rate_pct": rate_pct,
                            "return_rate_pct": rate_pct,
                            "lift_pct_points": lift,
                            "group_share_pct": share_pct,
                            "rows": int(best_group["count"]),
                        }
                    )

                grouped_full = (
                    working.groupby("group")["target"]
                    .agg(["sum", "count", "mean"])
                    .sort_values(["sum", "mean", "count"], ascending=[False, False, False])
                )
                grouped_full = grouped_full[grouped_full["count"] >= min_group_rows]
                if grouped_full.empty:
                    continue
                top_volume = grouped_full.iloc[0]
                top_volume_name = str(grouped_full.index[0])
                best_positive_count = int(top_volume["sum"])
                if best_positive_count <= 0:
                    continue
                volume_candidates.append(
                    {
                        "column": str(col),
                        "group": top_volume_name,
                        "positive_count": best_positive_count,
                        "target_rate_pct": round(100 * float(top_volume["mean"]), 1),
                        "group_share_pct": round(
                            100 * float(top_volume["count"]) / len(df), 1
                        ),
                        "positive_share_pct": round(
                            100 * best_positive_count / max(positive_count_total, 1), 1
                        ),
                        "rows": int(top_volume["count"]),
                    }
                )
            stats["target_analysis"]["segment_signals"] = sorted(
                group_candidates,
                key=lambda item: (
                    summary_priority(item["column"]),
                    item["lift_pct_points"],
                    item["group_share_pct"],
                ),
                reverse=True,
            )[:4]
            stats["target_analysis"]["volume_signals"] = sorted(
                volume_candidates,
                key=lambda item: (
                    summary_priority(item["column"]),
                    item["positive_count"],
                    item["positive_share_pct"],
                ),
                reverse=True,
            )[:4]

            numeric_signals = []
            for col in numeric_cols[:6]:
                if col == target_col:
                    continue
                working = pd.DataFrame({
                    "value": pd.to_numeric(df[col], errors="coerce"),
                    "target": target_series,
                }).dropna()
                if len(working) < 100 or working["value"].nunique() < 8:
                    continue
                try:
                    bands = pd.qcut(
                        working["value"],
                        q=4,
                        labels=["lowest", "lower-middle", "upper-middle", "highest"],
                        duplicates="drop",
                    )
                except ValueError:
                    continue
                grouped = (
                    working.assign(band=bands)
                    .groupby("band", observed=False)["target"]
                    .agg(["mean", "count"])
                )
                grouped = grouped[grouped["count"] >= min_group_rows]
                if grouped.empty:
                    continue
                best_band = grouped["mean"].idxmax()
                best = grouped.loc[best_band]
                rate_pct = round(100 * float(best["mean"]), 1)
                lift = round(rate_pct - overall_rate, 1)
                if lift <= 0:
                    continue
                numeric_signals.append(
                    {
                        "column": str(col),
                        "band": str(best_band),
                        "target_rate_pct": rate_pct,
                        "return_rate_pct": rate_pct,
                        "lift_pct_points": lift,
                    }
                )
            stats["target_analysis"]["numeric_signals"] = sorted(
                numeric_signals,
                key=lambda item: (
                    summary_priority(item["column"]),
                    item["lift_pct_points"],
                ),
                reverse=True,
            )[:3]
    return stats
