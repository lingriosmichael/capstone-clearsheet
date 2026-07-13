"""Deterministic data profiling. Pure pandas — no Streamlit, no AI.

This module is the analytical engine of the app. Every number the user
ever sees originates here (or in charts.py); the LLM only rephrases.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from config import FINAL_TYPES, SAMPLE_ROWS

CURRENCY_RE = re.compile(r"^\s*[\$€£]?\s*-?[\d.,]+\s*[\$€£]?\s*$")
CATEGORY_UNIQUE_LIMIT = 25  # object cols with <= this many uniques are categories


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
        return "number", ""
    if pd.api.types.is_datetime64_any_dtype(series):
        return "date", ""

    # Object columns: probe the values.
    sample = s.astype(str).head(500)

    # Boolean-ish text
    lowered = set(sample.str.strip().str.lower().unique())
    if lowered and lowered <= {"true", "false", "yes", "no", "y", "n", "0", "1"}:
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
    numeric = pd.to_numeric(sample.str.replace(",", "", regex=False), errors="coerce")
    if numeric.notna().mean() >= 0.8:
        return "number", "Text values parse as numbers."

    if s.nunique() <= CATEGORY_UNIQUE_LIMIT:
        return "category", ""
    return "text", ""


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

    issues = []
    dup = int(df.duplicated().sum())
    if dup:
        issues.append(f"{dup} duplicate row(s) found.")
    for c in columns:
        if c["missing_pct"] >= 20:
            issues.append(
                f"Column '{c['name']}' is missing {c['missing_pct']}% of its values."
            )
        if c["unique_count"] <= 1 and len(df) > 1:
            issues.append(f"Column '{c['name']}' has a single constant value.")

    # Outliers (IQR) on genuinely numeric columns
    for col in df.select_dtypes(include=[np.number]).columns:
        s = df[col].dropna()
        if len(s) < 10:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        if outliers:
            issues.append(
                f"Column '{col}' contains {outliers} statistical outlier(s) (IQR method)."
            )

    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "duplicate_rows": dup,
        "columns": columns,
        "issues": issues,
        "sample_rows": df.head(SAMPLE_ROWS).astype(str).to_dict(orient="records"),
    }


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

        label = (spec.get("label") or "").strip()
        if label and label != col:
            rename[col] = label
    if rename:
        out = out.rename(columns=rename)
    return out


def schema_types(schema: list[dict]) -> dict[str, str]:
    """Map final column label -> final type, for downstream chart logic."""
    return {
        (spec.get("label") or spec["name"]).strip() or spec["name"]:
            spec.get("final_type", "text")
        for spec in schema
    }


# --------------------------------------------------------------------------- #
# Summary statistics (feed for the AI / templated summary)
# --------------------------------------------------------------------------- #
def compute_summary_stats(df: pd.DataFrame, types: dict[str, str]) -> dict:
    """Everything a summary needs, computed deterministically."""
    stats: dict = {"row_count": int(len(df)), "column_count": int(len(df.columns))}

    numeric_cols = [c for c, t in types.items() if t == "number" and c in df.columns]
    date_cols = [c for c, t in types.items() if t == "date" and c in df.columns]
    cat_cols = [c for c, t in types.items() if t == "category" and c in df.columns]

    stats["numeric"] = {}
    for col in numeric_cols[:5]:
        s = df[col].dropna()
        if s.empty:
            continue
        stats["numeric"][col] = {
            "sum": round(float(s.sum()), 2),
            "mean": round(float(s.mean()), 2),
            "min": round(float(s.min()), 2),
            "max": round(float(s.max()), 2),
        }

    stats["categories"] = {}
    for col in cat_cols[:3]:
        vc = df[col].value_counts(normalize=True).head(3)
        stats["categories"][col] = {
            str(k): f"{round(100 * v, 1)}%" for k, v in vc.items()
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
                    "second_half_vs_first_half_pct": change,
                }

    missing = {
        str(c): int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()
    }
    if missing:
        stats["missing_values"] = missing
    return stats
