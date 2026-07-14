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


def coerce_join_columns(left: pd.Series, right: pd.Series
                         ) -> tuple[pd.Series, pd.Series, bool]:
    """Align dtypes so pd.merge doesn't silently drop matches (e.g. an
    int64 key vs an object "007" key). Returns (left, right, coerced)."""
    if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
        return left, right, False
    if left.dtype == object and right.dtype == object:
        return left.astype(str).str.strip(), right.astype(str).str.strip(), False

    def _to_str(s: pd.Series) -> pd.Series:
        s = s.astype(str).str.strip()
        return s.str.replace(r"\.0$", "", regex=True)

    return _to_str(left), _to_str(right), True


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

    left_work = df_left.copy()
    right_work = df_right.copy()
    left_work["_merge_key"] = left_key.values
    right_work["_merge_key"] = right_key.values
    if right_on != "_merge_key":
        right_work = right_work.drop(columns=[right_on])

    right_values = set(right_work["_merge_key"].dropna().unique())
    rows_matched = int(left_work["_merge_key"].isin(right_values).sum())

    merged = (
        left_work.merge(right_work, on="_merge_key", how=how, suffixes=("", "_right"))
        .drop(columns=["_merge_key"])
    )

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
