"""Deterministic table-merge logic. Pure pandas — no Streamlit, no AI.

Mirrors profiling.py's contract: every number the user sees originates
here; nothing in this module renders UI or calls an LLM.
"""

from __future__ import annotations

import pandas as pd

from config import MAX_COMBINED_MB

MIN_OVERLAP_PCT = 0.2  # floor below which a candidate pair isn't suggested
MIN_KEY_CARDINALITY = 4  # below this, overlap is trivial (e.g. yes/no columns)


def _candidate_columns(df: pd.DataFrame, min_unique: int = 2) -> list[str]:
    """Columns worth considering as join keys: drop near-constant columns."""
    return [c for c in df.columns if df[c].nunique(dropna=True) >= min_unique]


def _overlap_pct(left: pd.Series, right: pd.Series) -> float:
    """|intersection| / min(|left uniques|, |right uniques|), on stringified
    stripped values — rewards a small lookup key matching fully inside a
    bigger fact table, the common merge shape."""
    l = set(left.dropna().astype(str).str.strip().unique())
    r = set(right.dropna().astype(str).str.strip().unique())
    if not l or not r:
        return 0.0
    return len(l & r) / min(len(l), len(r))


def suggest_join_keys(df_left: pd.DataFrame, df_right: pd.DataFrame,
                       max_candidates: int = 5) -> list[dict]:
    """Rank candidate (left_col, right_col) key pairs.

    Exact column-name matches (case-insensitive) always rank first, each
    scored by their own value overlap. Remaining pairs are scored by
    overlap % of distinct values and kept only above MIN_OVERLAP_PCT.
    Returns [{"left", "right", "overlap_pct", "exact_name_match"}, ...]
    sorted best-first, truncated to max_candidates.
    """
    name_match_cols_left = _candidate_columns(df_left, min_unique=2)
    name_match_cols_right = _candidate_columns(df_right, min_unique=2)
    right_lower = {c.lower(): c for c in name_match_cols_right}

    exact, seen_pairs = [], set()
    for lc in name_match_cols_left:
        rc = right_lower.get(lc.lower())
        if rc:
            overlap = _overlap_pct(df_left[lc], df_right[rc])
            exact.append({"left": lc, "right": rc, "overlap_pct": overlap,
                          "exact_name_match": True})
            seen_pairs.add((lc, rc))

    # Overlap-only suggestions need higher cardinality to avoid trivial
    # matches (e.g. two unrelated yes/no columns "overlapping" 100%).
    overlap_cols_left = _candidate_columns(df_left, min_unique=MIN_KEY_CARDINALITY)
    overlap_cols_right = _candidate_columns(df_right, min_unique=MIN_KEY_CARDINALITY)

    others = []
    for lc in overlap_cols_left:
        for rc in overlap_cols_right:
            if (lc, rc) in seen_pairs:
                continue
            overlap = _overlap_pct(df_left[lc], df_right[rc])
            if overlap >= MIN_OVERLAP_PCT:
                others.append({"left": lc, "right": rc, "overlap_pct": overlap,
                               "exact_name_match": False})

    exact.sort(key=lambda d: -d["overlap_pct"])
    others.sort(key=lambda d: -d["overlap_pct"])
    return (exact + others)[:max_candidates]


def _format_numeric_key(v: float) -> str:
    """Render a numeric join-key value losslessly: whole numbers as plain
    integers (no scientific notation, no truncated digits — order IDs like
    20250001234 must stay exactly that, not "2.025e+10"), fractional values
    via repr() to keep full precision."""
    if v == int(v):
        return str(int(v))
    return repr(v)


def _normalize_join_key(series: pd.Series) -> pd.Series:
    """Normalize a text-vs-numeric join key without changing real text IDs.

    Only values that truly parse as numbers are canonicalized, so textual
    identifiers like "v2.0" remain distinct from "v2" while "1001.0" still
    matches 1001 on the numeric side.
    """
    missing = series.isna()
    numeric = pd.to_numeric(series, errors="coerce")
    out = series.astype(str).str.strip()
    numeric_like = numeric.notna()
    out.loc[numeric_like] = numeric.loc[numeric_like].map(_format_numeric_key)
    return out.mask(missing)


def _normalize_text_key(series: pd.Series) -> pd.Series:
    """Stringify a join key for comparison while preserving missing values
    as real NaN (not the strings "None"/"nan"), so pd.merge's native
    null-never-matches-null behavior prevents blank keys from cross-matching.
    """
    missing = series.isna()
    out = series.astype(str).str.strip()
    return out.mask(missing)


def coerce_join_columns(left: pd.Series, right: pd.Series
                         ) -> tuple[pd.Series, pd.Series, bool]:
    """Align dtypes so pd.merge doesn't silently drop matches (e.g. an
    int64 key vs an object "007" key). Returns (left, right, coerced)."""
    if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
        return left, right, False
    both_object = left.dtype == object and right.dtype == object
    if both_object:
        return _normalize_text_key(left), _normalize_text_key(right), False
    return _normalize_join_key(left), _normalize_join_key(right), True


def _pick_merge_suffix(left_columns: list[str], right_columns: list[str],
                        key_col: str, base: str = "_right") -> str:
    """Return a right-side suffix for `.merge(..., suffixes=("", suffix))`
    that produces zero duplicate column names in the final merged frame —
    even across chained merges where an earlier merge's suffix (e.g.
    "name_right") could collide with this merge's freshly-suffixed column.
    Probes base, base2, base3, ... deterministically."""
    overlap = (set(left_columns) & set(right_columns)) - {key_col}
    suffix, i = base, 1
    while True:
        right_final = [c + suffix if c in overlap else c
                       for c in right_columns if c != key_col]
        final_cols = list(left_columns) + right_final
        if len(final_cols) == len(set(final_cols)):
            return suffix
        i += 1
        suffix = f"{base}{i}"


def _pick_temp_key_name(left_columns: list[str], right_columns: list[str],
                         base: str = "_merge_key") -> str:
    """Return a temp join-key column name guaranteed absent from both
    frames' real columns, probing base, base_1, base_2, ... deterministically."""
    existing = set(left_columns) | set(right_columns)
    name, i = base, 1
    while name in existing:
        name = f"{base}_{i}"
        i += 1
    return name


def merge_frames(df_left: pd.DataFrame, df_right: pd.DataFrame,
                  left_on: str, right_on: str,
                  how: str = "inner") -> tuple[pd.DataFrame, dict]:
    """Join the two frames and compute match stats in one pass.

    how: "inner" | "left" (v1 scope only).
    """
    if how not in ("inner", "left"):
        raise ValueError(f"Unsupported join type: {how!r}. Use 'inner' or 'left'.")

    left_key, right_key, coerced = coerce_join_columns(
        df_left[left_on], df_right[right_on]
    )

    key_col = _pick_temp_key_name(list(df_left.columns), list(df_right.columns))

    left_work = df_left.copy()
    right_work = df_right.copy()
    left_work[key_col] = left_key.values
    right_work[key_col] = right_key.values
    if right_on != key_col:
        right_work = right_work.drop(columns=[right_on])

    # pandas' merge treats NaN == NaN as a match by default (unlike SQL),
    # so a missing key on both sides would otherwise cross-join. Missing
    # keys can never legitimately match anything, so exclude them from the
    # merge itself rather than relying on pd.merge to skip them.
    left_has_key = left_work[left_work[key_col].notna()]
    left_missing_key = left_work[left_work[key_col].isna()]

    right_values = set(right_work[key_col].dropna().unique())
    rows_matched = int(left_has_key[key_col].isin(right_values).sum())

    suffix = _pick_merge_suffix(list(left_work.columns), list(right_work.columns), key_col)
    merged_matched = left_has_key.merge(right_work, on=key_col, how=how, suffixes=("", suffix))
    if how == "left" and not left_missing_key.empty:
        merged = pd.concat([merged_matched, left_missing_key], ignore_index=True)
    else:
        merged = merged_matched
    merged = merged.drop(columns=[key_col])

    rows_left = len(df_left)
    stats = {
        "rows_left": rows_left,
        "rows_right": len(df_right),
        "rows_result": len(merged),
        "rows_matched": rows_matched,
        "rows_unmatched": rows_left - rows_matched,
        "grew": len(merged) > rows_left,
        "dtype_coerced": coerced,
        "left_key": left_on,
        "right_key": right_on,
        "how": how,
    }
    return merged, stats


def check_combined_size(size_left_bytes: int, size_right_bytes: int) -> bool:
    """True if the two uploads together fit under MAX_COMBINED_MB."""
    return (size_left_bytes + size_right_bytes) / (1024 * 1024) <= MAX_COMBINED_MB
