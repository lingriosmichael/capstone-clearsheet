"""Filtered views and whitelisted queries. Pure pandas — no Streamlit, no AI.

This module is the deterministic engine behind the assistant's filter and
answer_question intents. The LLM only produces specs; everything here
computes. Specs are validated before execution and invalid specs simply
produce None / an unchanged frame, never an exception surface for the UI.
"""

from __future__ import annotations

import pandas as pd

FILTER_OPS = ("equals", "not_equals", "in", "not_in",
              "greater_than", "less_than")
QUERY_AGGS = {"sum": "sum", "average": "mean", "median": "median",
              "min": "min", "max": "max", "count": "count"}


# --------------------------------------------------------------------------- #
# Filters
# --------------------------------------------------------------------------- #
def validate_filter(spec: dict, df: pd.DataFrame) -> bool:
    if not isinstance(spec, dict):
        return False
    col, op = spec.get("column"), spec.get("op")
    if col not in df.columns or op not in FILTER_OPS:
        return False
    value = spec.get("value")
    if op in ("in", "not_in"):
        return (isinstance(value, list) and len(value) > 0
                and all(str(v).strip() for v in value))
    if value is None or isinstance(value, (list, dict)):
        return False
    return bool(str(value).strip())  # reject empty/whitespace values


def _column_mask(series: pd.Series, op: str, value) -> pd.Series:
    """Boolean mask for one filter, tolerant of type mismatches."""
    if pd.api.types.is_datetime64_any_dtype(series):
        # Year shorthand: {"op": "equals", "value": 2026} on a date column.
        if op in ("equals", "not_equals") and str(value).isdigit() and len(str(value)) == 4:
            mask = series.dt.year == int(value)
            return mask if op == "equals" else ~mask
        ts = pd.to_datetime(value, errors="coerce")
        if pd.isna(ts):
            return pd.Series(True, index=series.index)  # unusable -> no-op
        if op == "greater_than":
            return series > ts
        if op == "less_than":
            return series < ts
        mask = series.dt.normalize() == ts.normalize()
        return mask if op == "equals" else ~mask

    if op in ("greater_than", "less_than"):
        left = pd.to_numeric(series, errors="coerce")
        right = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
        if pd.isna(right):
            return pd.Series(True, index=series.index)
        return left > right if op == "greater_than" else left < right

    values = value if isinstance(value, list) else [value]
    str_series = series.astype(str).str.strip().str.casefold()
    str_values = {str(v).strip().casefold() for v in values}
    mask = str_series.isin(str_values)
    return mask if op in ("equals", "in") else ~mask


def apply_filters(df: pd.DataFrame, filters: list[dict]) -> pd.DataFrame:
    """All valid filters ANDed together; invalid ones are skipped."""
    view = df
    for spec in filters or []:
        if not validate_filter(spec, df):
            continue
        view = view[_column_mask(view[spec["column"]], spec["op"], spec["value"])]
    return view


def filter_label(spec: dict) -> str:
    """Human-readable chip label, e.g. 'region = North' or 'date in 2026'."""
    op_text = {"equals": "=", "not_equals": "≠", "in": "in", "not_in": "not in",
               "greater_than": ">", "less_than": "<"}[spec["op"]]
    value = spec["value"]
    if isinstance(value, list):
        value = ", ".join(str(v) for v in value[:4]) + ("…" if len(value) > 4 else "")
    return f"{spec['column']} {op_text} {value}"


# --------------------------------------------------------------------------- #
# Whitelisted queries (answer_question)
# --------------------------------------------------------------------------- #
def validate_query(spec: dict, df: pd.DataFrame) -> bool:
    if not isinstance(spec, dict):
        return False
    if spec.get("agg") not in QUERY_AGGS:
        return False
    metric = spec.get("metric")
    if spec["agg"] != "count":
        if metric not in df.columns:
            return False
        if not pd.to_numeric(df[metric], errors="coerce").notna().any():
            return False  # nothing in the column parses as a number
    group_by = spec.get("group_by")
    if group_by is not None and group_by not in df.columns:
        return False
    for f in spec.get("filters") or []:
        if not validate_filter(f, df):
            return False
    return True


def run_query(df: pd.DataFrame, spec: dict) -> dict | None:
    """Execute a validated query spec. Returns
    {"kind": "scalar", "value": float, "rows_used": int} or
    {"kind": "table", "rows": [(group, value), ...], "rows_used": int}.
    """
    if not validate_query(spec, df):
        return None
    view = apply_filters(df, spec.get("filters") or [])
    if view.empty:
        return {"kind": "empty", "rows_used": 0}

    agg = QUERY_AGGS[spec["agg"]]
    metric, group_by = spec.get("metric"), spec.get("group_by")

    if group_by is None:
        if spec["agg"] == "count":
            value = float(len(view))
        else:
            value = float(getattr(pd.to_numeric(view[metric], errors="coerce"), agg)())
        return {"kind": "scalar", "value": value, "rows_used": len(view)}

    if spec["agg"] == "count":
        grouped = view.groupby(group_by, dropna=True).size()
    else:
        numeric = pd.to_numeric(view[metric], errors="coerce")
        grouped = numeric.groupby(view[group_by]).agg(agg)
    ascending = spec.get("sort") == "asc"
    grouped = grouped.sort_values(ascending=ascending)
    top_n = min(int(spec.get("top_n") or 5), 10)
    rows = [(str(k), float(v)) for k, v in grouped.head(top_n).items()]
    return {"kind": "table", "rows": rows, "rows_used": len(view)}


def format_answer(spec: dict, result: dict, compact) -> str:
    """Deterministic plain-language answer — no second AI call, so the
    text can never contradict the computed numbers."""
    if result["kind"] == "empty":
        return "No rows match that question's filters, so there's nothing to compute."
    agg_word = {"sum": "Total", "average": "Average", "median": "Median",
                "min": "Minimum", "max": "Maximum", "count": "Count"}[spec["agg"]]
    metric = spec.get("metric") or "rows"
    suffix = f" (based on {result['rows_used']:,} rows)"
    if result["kind"] == "scalar":
        return f"{agg_word} of {metric}: {compact(result['value'])}{suffix}."
    lines = [f"{agg_word} of {metric} by {spec['group_by']}{suffix}:"]
    for i, (group, value) in enumerate(result["rows"], start=1):
        lines.append(f"{i}. {group} — {compact(value)}")
    return "\n".join(lines)
