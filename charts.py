"""Chart candidate generation and rendering. Pure pandas + Plotly — no Streamlit.

The heuristic layer here guarantees a sensible dashboard with zero AI.
The AI (ai.py) only *ranks and titles* these candidates; every spec is
validated against the real DataFrame before it is ever rendered.

Styling follows the design system in theme.py: deep forest green series
on white cards, dashed sand gridlines, Inter labels.
"""

from __future__ import annotations

import re

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

from config import DEFAULT_CHART_COUNT, MAX_BAR_CATEGORIES, MAX_CANDIDATE_CHARTS
from profiling import identifier_columns, is_identifier_column
from theme import PALETTE

VALID_CHART_TYPES = {"line", "bar", "scatter", "histogram"}
VALID_AGGS = {"sum", "mean", "count"}
VALID_SORTS = {"value_desc", "value_asc", "label_asc", "label_desc"}
VALID_ORIENTATIONS = {"horizontal", "vertical"}
VALID_TIME_GRAINS = {"auto", "day", "week", "month", "quarter"}
STORY_ROLE_COUNTS = {
    "overview": 3,
    "landscape": 2,
    "business_driver": 2,
    "decision": 2,
}
_MEASURE_PRIORITY_HINTS = {
    "return": 24,
    "returned": 24,
    "revenue": 22,
    "sales": 22,
    "price": 20,
    "discount": 20,
    "rating": 18,
    "rate": 18,
    "amount": 18,
    "cost": 18,
    "purchase": 16,
    "delay": 16,
    "views": 14,
    "count": 12,
    "quantity": 12,
}
_MEASURE_DEPRIORITY_HINTS = {
    "age": 10,
    "latitude": 12,
    "longitude": 12,
    "postal": 10,
    "zipcode": 10,
    "zip": 10,
}
_CATEGORY_PRIORITY_HINTS = {
    "returned": 28,
    "status": 22,
    "category": 20,
    "segment": 18,
    "channel": 18,
    "device": 16,
    "method": 16,
    "shipping": 16,
    "coupon": 14,
}


def _name_tokens(name: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(name).lower()))


def _context_tokens(context: dict | None) -> set[str]:
    if not context:
        return set()
    raw = " ".join(str(v or "") for v in context.values()).lower()
    tokens = set(re.findall(r"[a-z0-9]+", raw))
    return tokens - {
        "the", "and", "for", "with", "from", "that", "this", "what", "which",
        "should", "help", "answer", "about", "into", "your", "their", "most",
        "business", "story", "focus", "question",
    }


def _unique_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def _numeric_series(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").dropna()


def _measure_priority(name: str) -> int:
    tokens = _name_tokens(name)
    score = sum(weight for token, weight in _MEASURE_PRIORITY_HINTS.items() if token in tokens)
    score -= sum(weight for token, weight in _MEASURE_DEPRIORITY_HINTS.items() if token in tokens)
    return score


def _category_priority(series: pd.Series, name: str) -> int:
    tokens = _name_tokens(name)
    non_null = series.dropna()
    nunique = int(non_null.nunique())
    score = sum(weight for token, weight in _CATEGORY_PRIORITY_HINTS.items() if token in tokens)
    if nunique == 2:
        score += 18
    elif nunique <= 6:
        score += 10
    elif nunique > MAX_BAR_CATEGORIES:
        score -= 25
    return score


def _has_isolated_extreme(series: pd.Series) -> bool:
    s = _numeric_series(series)
    if len(s) < 40:
        return False
    q01 = float(s.quantile(0.01))
    q05 = float(s.quantile(0.05))
    q95 = float(s.quantile(0.95))
    q99 = float(s.quantile(0.99))
    q25 = float(s.quantile(0.25))
    q50 = float(s.quantile(0.50))
    q75 = float(s.quantile(0.75))
    iqr = abs(q75 - q25)

    high_baseline = max(abs(q95), abs(q99), 1.0)
    low_baseline = max(abs(q01), abs(q05), 1.0)
    high_tail = abs(float(s.max())) >= high_baseline * 4
    low_tail = abs(float(s.min())) >= low_baseline * 4
    high_gap = abs(float(s.max()) - q50) > max(iqr * 20, 100.0)
    low_gap = abs(float(s.min()) - q50) > max(iqr * 20, 100.0)
    return (high_tail and high_gap) or (low_tail and low_gap)


def _supports_distribution_chart(series: pd.Series) -> bool:
    s = _numeric_series(series)
    if len(s) < 40 or s.nunique() < 8:
        return False
    return not _has_isolated_extreme(series)


def _supports_scatter(series_x: pd.Series, series_y: pd.Series) -> bool:
    x = _numeric_series(series_x)
    y = _numeric_series(series_y)
    if len(x) < 40 or len(y) < 40:
        return False
    if _has_isolated_extreme(series_x) or _has_isolated_extreme(series_y):
        return False
    return True


def _is_binary_group_column(series: pd.Series) -> bool:
    s = _numeric_series(series)
    if s.empty or s.nunique() > 2:
        return False
    return set(s.unique().tolist()) <= {0.0, 1.0}


def _diverse_candidate_subset(specs: list[dict], limit: int) -> list[dict]:
    """Keep strong candidates while preserving chart-type variety."""
    if len(specs) <= limit:
        return specs

    selected: list[dict] = []
    selected_keys: set[tuple] = set()

    def key_for(spec: dict) -> tuple:
        return (spec.get("type"), spec.get("x"), spec.get("y"), spec.get("agg"))

    def add_first(match) -> None:
        for spec in specs:
            spec_key = key_for(spec)
            if spec_key in selected_keys:
                continue
            if match(spec):
                selected.append(spec)
                selected_keys.add(spec_key)
                return

    add_first(lambda s: s["type"] == "line")
    add_first(lambda s: s["type"] == "histogram")
    add_first(lambda s: s["type"] == "bar" and s.get("agg") == "count")
    add_first(lambda s: s["type"] == "bar" and s.get("agg") == "mean")
    add_first(lambda s: s["type"] == "scatter")

    for spec in specs:
        if len(selected) >= limit:
            break
        spec_key = key_for(spec)
        if spec_key in selected_keys:
            continue
        selected.append(spec)
        selected_keys.add(spec_key)

    return selected[:limit]

# --------------------------------------------------------------------------- #
# Plotly template (registered once at import)
# --------------------------------------------------------------------------- #
pio.templates["clearsheet"] = go.layout.Template(
    layout=dict(
        colorway=[PALETTE["green_deep"], PALETTE["amber"], PALETTE["green_mid"],
                  PALETTE["rust"], "#9DB4B3"],
        font=dict(family="Inter, sans-serif", size=12.5,
                  color=PALETTE["ink"]),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor=PALETTE["grid"], griddash="dot",
                   zeroline=False, linecolor=PALETTE["grid"],
                   tickfont=dict(color=PALETTE["muted"])),
        yaxis=dict(gridcolor=PALETTE["grid"], griddash="dot",
                   zeroline=False, linecolor="rgba(0,0,0,0)",
                   tickfont=dict(color=PALETTE["muted"])),
        hoverlabel=dict(bgcolor=PALETTE["green_deep"],
                        font=dict(color="#FFFFFF", family="Inter")),
        margin=dict(l=8, r=8, t=16, b=8),
    )
)


# --------------------------------------------------------------------------- #
# Candidate generation (heuristics — always runs)
# --------------------------------------------------------------------------- #
def candidate_charts(df: pd.DataFrame, types: dict[str, str]) -> list[dict]:
    """Build chart specs from the approved schema using simple rules:

    date + numeric     -> line (trend over time)
    category           -> bar (count of rows per group)
    category + numeric -> bar (comparison across groups)
    numeric + numeric  -> scatter (relationship)
    single numeric     -> histogram (distribution)

    Row-identifier columns (e.g. PassengerId) are integer and unique per row;
    summing them is meaningless, so they are excluded from the numeric measures
    and never charted as a quantity.
    """
    date_cols = [c for c, t in types.items() if t == "date" and c in df.columns]
    num_cols = [c for c, t in types.items() if t == "number" and c in df.columns]
    cat_cols = [
        c
        for c, t in types.items()
        if t in {"category", "boolean"} and c in df.columns
    ]
    binary_group_cols = [
        c for c in num_cols
        if c in df.columns and _is_binary_group_column(df[c])
    ]
    cat_cols = list(dict.fromkeys(cat_cols + binary_group_cols))

    # Keep identifiers out of the pool of things we sum / average / plot.
    num_cols = [c for c in num_cols if c not in identifier_columns(df, num_cols)]
    num_cols = sorted(
        num_cols,
        key=lambda c: (
            _measure_priority(c) - (35 if _has_isolated_extreme(df[c]) else 0),
            -df[c].isna().mean(),
        ),
        reverse=True,
    )
    cat_cols = sorted(
        cat_cols,
        key=lambda c: (
            _category_priority(df[c], c),
            -df[c].isna().mean(),
        ),
        reverse=True,
    )

    date_pool = date_cols[:2]
    measure_pool = num_cols[:6]
    count_category_pool = cat_cols[:8]
    comparison_category_pool = cat_cols[:6]

    specs_by_key: dict[tuple, dict] = {}

    def add_spec(spec: dict, score: float) -> None:
        key = (spec["type"], spec.get("x"), spec.get("y"), spec.get("agg"))
        ranked = {**spec, "heuristic_score": round(float(score), 1)}
        if key not in specs_by_key or ranked["heuristic_score"] > specs_by_key[key]["heuristic_score"]:
            specs_by_key[key] = ranked

    for d in date_pool:
        for n in measure_pool[:4]:
            add_spec(
                {"type": "line", "x": d, "y": n, "agg": "sum",
                 "title": f"{n} over time"},
                88 + _measure_priority(n),
            )

    # Count of rows per category — the natural "how many in each group" chart
    # (and the correct answer for things like passengers per gender).
    for c in count_category_pool:
        nunique = int(df[c].dropna().nunique())
        if 1 < nunique <= MAX_BAR_CATEGORIES:
            add_spec(
                {"type": "bar", "x": c, "y": None, "agg": "count",
                 "title": f"Count by {c}"},
                92 + _category_priority(df[c], c),
            )

    for c in comparison_category_pool:
        nunique = int(df[c].dropna().nunique())
        if not (1 < nunique <= MAX_BAR_CATEGORIES):
            continue
        for n in measure_pool:
            if c == n:
                continue
            score = 76 + _category_priority(df[c], c) + _measure_priority(n)
            if _has_isolated_extreme(df[n]):
                score -= 28
            add_spec(
                {"type": "bar", "x": c, "y": n, "agg": "mean",
                 "title": f"Average {n} by {c}"},
                score,
            )

    scatter_pairs = 0
    for i, x_col in enumerate(measure_pool):
        for y_col in measure_pool[i + 1:]:
            if not _supports_scatter(df[x_col], df[y_col]):
                continue
            score = 28 + _measure_priority(x_col) + _measure_priority(y_col)
            add_spec(
                {"type": "scatter", "x": x_col, "y": y_col, "agg": None,
                 "title": f"{y_col} vs {x_col}"},
                score,
            )
            scatter_pairs += 1
            if scatter_pairs >= 4:
                break
        if scatter_pairs >= 4:
            break

    for n in measure_pool:
        if not _supports_distribution_chart(df[n]):
            continue
        score = 22 + _measure_priority(n)
        add_spec(
            {"type": "histogram", "x": n, "y": None, "agg": None,
             "title": f"Distribution of {n}"},
            score,
        )

    specs = sorted(
        specs_by_key.values(),
        key=lambda spec: spec.get("heuristic_score", 0),
        reverse=True,
    )
    specs = _diverse_candidate_subset(specs, MAX_CANDIDATE_CHARTS)
    for i, s in enumerate(specs):
        s["id"] = f"chart_{i}"
    return specs


def spec_subtitle(spec: dict) -> str:
    """Small muted line under the chart title, e.g. 'Sum of Revenue by Region'."""
    if spec.get("story_subtitle"):
        return str(spec["story_subtitle"])
    kind, x, y, agg = spec["type"], spec.get("x"), spec.get("y"), spec.get("agg")
    if kind == "line":
        return f"{(agg or 'sum').capitalize()} of {y} per period"
    if kind == "bar":
        if agg == "count":
            return f"Number of rows in each {x}"
        return f"{(agg or 'sum').capitalize()} of {y} by {x}"
    if kind == "scatter":
        return f"Each point is one row · {y} against {x}"
    return f"How values of {x} are distributed"


def _story_title_and_subtitle(spec: dict, role: str, stats: dict) -> tuple[str, str]:
    x, y = spec.get("x"), spec.get("y")
    target = (stats.get("target_analysis") or {}).get("target_column")
    if role == "overview":
        if spec.get("type") == "line" and y:
            return (
                f"How {y.replace('_', ' ').title()} Changes Over Time",
                "Broad view of the main trend before narrowing into specific business questions",
            )
        if spec.get("type") == "histogram" and x:
            return (
                f"How {x.replace('_', ' ').title()} Is Distributed",
                "General view of the spread and typical range in the data",
            )
        if spec.get("type") == "bar" and spec.get("agg") == "count" and x:
            return (
                f"How Orders Are Spread Across {x.replace('_', ' ').title()}",
                "High-level picture of where activity is concentrated",
            )
        return (
            spec.get("title") or "Overview of the data",
            "General orientation before moving into the business question",
        )
    if role == "landscape":
        label = x or y or "the data"
        return (
            f"What Stands Out Across {label.replace('_', ' ').title()}",
            "A second broad view that adds context before moving into business-specific patterns",
        )
    if role == "business_driver":
        if target and y == target and x:
            return (
                f"Where {target.replace('_', ' ').title()} Is Highest",
                f"Business-focused view of how {target.replace('_', ' ')} changes across {x.replace('_', ' ')}",
            )
        return (
            spec.get("title") or "Where the business signal is strongest",
            "The clearest business-relevant pattern after the general overview",
        )
    if role == "decision":
        label = y or x or "the next step"
        return (
            f"What to Watch Next in {label.replace('_', ' ').title()}",
            "A practical follow-up view that helps turn the pattern into action",
        )
    label = x or y or "the data"
    return (
        f"What Seems Linked to {label.replace('_', ' ').title()}",
        "Supporting view that helps connect the general picture to the business context",
    )


def _story_score(
    spec: dict,
    role: str,
    stats: dict,
    context_tokens: set[str],
    used_x: set[str],
    used_y: set[str],
    used_types: set[str],
) -> float:
    score = float(spec.get("heuristic_score", 0))
    x, y, chart_type, agg = spec.get("x"), spec.get("y"), spec.get("type"), spec.get("agg")
    target = stats.get("target_analysis") or {}
    target_col = target.get("target_column")
    segment_cols = {s["column"] for s in target.get("segment_signals") or []}
    numeric_cols = {s["column"] for s in target.get("numeric_signals") or []}
    pattern_cols = set((stats.get("category_patterns") or {}).keys())
    likely_distribution_cols = {
        col for col, values in (stats.get("numeric") or {}).items()
        if (values.get("spread_pct_of_mean") or 0) >= 20
    }

    tokens = _name_tokens(x or "") | _name_tokens(y or "") | _name_tokens(spec.get("title", ""))
    context_overlap = len(tokens & context_tokens)

    if role == "overview":
        score += 3 * context_overlap
        if chart_type == "line":
            score += 130
        elif chart_type == "histogram" and x in likely_distribution_cols:
            score += 115
        elif chart_type == "bar" and agg == "count":
            score += 100
            if x in pattern_cols:
                score += 20
        elif chart_type == "scatter":
            score -= 40
        if target_col and (x == target_col or y == target_col):
            score -= 120
    elif role == "landscape":
        score += 5 * context_overlap
        if chart_type == "histogram" and x in likely_distribution_cols:
            score += 110
        elif chart_type == "bar" and agg == "count":
            score += 95
        elif chart_type == "line":
            score += 85
        elif chart_type == "scatter":
            score += 40
        if target_col and y == target_col:
            score -= 70
    elif role == "business_driver":
        score += 11 * context_overlap
        if target_col and y == target_col and x in segment_cols:
            score += 145
        elif target_col and y == target_col:
            score += 125
        elif target_col and x == target_col and agg == "count":
            score += 75
        if y in numeric_cols and (x == target_col or x in segment_cols):
            score += 130
        elif y in numeric_cols:
            score += 105
        elif chart_type == "histogram" and x in numeric_cols:
            score += 75
    else:  # decision
        score += 8 * context_overlap
        if target_col and x == target_col and agg == "count":
            score += 120
        elif chart_type == "line":
            score += 80
        elif chart_type == "histogram" and x in likely_distribution_cols:
            score += 70
        elif x in pattern_cols or x in segment_cols:
            score += 50

    if x in used_x:
        score -= 35
    if y in used_y and y is not None:
        score -= 28
    if role == "decision" and x in used_x:
        score -= 25
    if role == "decision" and y in used_y and y is not None:
        score -= 25
    if chart_type in used_types:
        score -= 48
    if role in {"overview", "landscape"} and used_types:
        if chart_type not in used_types:
            score += 36
    elif role in {"business_driver", "decision"} and chart_type not in used_types:
        score += 18
    return score


def storyline_order(
    specs: list[dict],
    stats: dict,
    context: dict | None = None,
    chart_count: int = DEFAULT_CHART_COUNT,
) -> list[dict]:
    """Order charts as a short narrative instead of a flat relevance list."""
    if not specs:
        return []

    remaining = [dict(spec) for spec in specs]
    selected: list[dict] = []
    used_x: set[str] = set()
    used_y: set[str] = set()
    used_types: set[str] = set()
    context_tokens = _context_tokens(context)
    max_slots = max(1, chart_count)
    roles: list[str] = []
    for role, count in STORY_ROLE_COUNTS.items():
        roles.extend([role] * count)
    roles = roles[:max_slots]

    for role in roles:
        if not remaining:
            break
        ranked = sorted(
            remaining,
            key=lambda spec: _story_score(
                spec, role, stats, context_tokens, used_x, used_y, used_types
            ),
            reverse=True,
        )
        choice = ranked[0]
        if role == "overview" and choice.get("type") == "bar" and choice.get("agg") == "count":
            choice = {**choice, "orientation": "vertical", "top_n": min(6, _validated_top_n(choice))}
        elif role == "landscape" and choice.get("type") == "bar" and choice.get("agg") == "count":
            choice = {**choice, "orientation": "vertical", "sort": "label_asc", "top_n": min(6, _validated_top_n(choice))}
        title, subtitle = _story_title_and_subtitle(choice, role, stats)
        enriched = {
            **choice,
            "story_role": role,
            "story_subtitle": subtitle,
        }
        if not choice.get("title") or choice.get("title", "").startswith("Average ") or choice.get("title", "").startswith("Count by ") or choice.get("title", "").startswith("Distribution of "):
            enriched["title"] = title
        selected.append(enriched)
        used_x.add(choice.get("x"))
        if choice.get("y") is not None:
            used_y.add(choice.get("y"))
        used_types.add(choice.get("type"))
        remaining = [spec for spec in remaining if spec.get("id") != choice.get("id")]

    return selected + remaining


def _validated_top_n(spec: dict) -> int:
    try:
        top_n = int(spec.get("top_n") or MAX_BAR_CATEGORIES)
    except (TypeError, ValueError):
        return MAX_BAR_CATEGORIES
    return max(1, min(top_n, MAX_BAR_CATEGORIES))


def _validated_bin_count(spec: dict) -> int:
    try:
        count = int(spec.get("bin_count") or 20)
    except (TypeError, ValueError):
        return 20
    return max(2, min(count, 80))


def spec_failure_reason(spec: dict, df: pd.DataFrame) -> str | None:
    """Short user-facing reason when a spec cannot be rendered."""
    if not isinstance(spec, dict):
        return "The assistant didn't return a valid chart definition."
    chart_type = spec.get("type")
    if chart_type not in VALID_CHART_TYPES:
        return "That chart type isn't supported here."
    x, y, agg = spec.get("x"), spec.get("y"), spec.get("agg")
    if x not in df.columns:
        return f"I couldn't find the x-axis column '{x}' in this data."
    is_count_bar = chart_type == "bar" and agg == "count"
    if chart_type in ("line", "bar", "scatter") and not is_count_bar and y not in df.columns:
        return f"I couldn't find the y-axis column '{y}' in this data."
    if chart_type in ("line", "bar") and agg not in VALID_AGGS:
        return "That aggregation isn't supported for this chart."
    if chart_type == "histogram" and y is not None:
        return "Histograms only use one numeric column."
    if chart_type != "histogram" and spec.get("bin_count") is not None:
        return "Bin counts only apply to histograms."
    if chart_type != "bar":
        if spec.get("sort") is not None or spec.get("orientation") is not None or spec.get("top_n") is not None:
            return "Sorting, orientation, and top-N limits only apply to bar charts."
    if chart_type != "line" and spec.get("time_grain") is not None:
        return "Time grain only applies to line charts."
    if spec.get("sort") is not None and spec.get("sort") not in VALID_SORTS:
        return "I can only sort by value or label, ascending or descending."
    if spec.get("orientation") is not None and spec.get("orientation") not in VALID_ORIENTATIONS:
        return "Bar charts can only be horizontal or vertical."
    if spec.get("time_grain") is not None and spec.get("time_grain") not in VALID_TIME_GRAINS:
        return "Line charts can only use auto, day, week, month, or quarter grouping."
    if spec.get("top_n") is not None:
        try:
            top_n = int(spec.get("top_n"))
        except (TypeError, ValueError):
            return "Top N needs to be a whole number."
        if top_n < 1:
            return "Top N must be at least 1."
    if spec.get("bin_count") is not None:
        try:
            bin_count = int(spec.get("bin_count"))
        except (TypeError, ValueError):
            return "Bin count needs to be a whole number."
        if bin_count < 2:
            return "Bin count must be at least 2."
    return None


# --------------------------------------------------------------------------- #
# Enforcement gate — every rendered/interpreted spec passes through here
# --------------------------------------------------------------------------- #
def coerce_identifier_measure(spec: dict, df: pd.DataFrame) -> dict:
    """Guard against summing or averaging a row identifier, wherever the spec
    came from — the auto heuristic, the manual "Add a chart" form, or the chat
    assistant. If a bar tries to sum/average an ID column, rewrite it to a plain
    row count (the only meaningful aggregate for an identifier). Any other spec
    is returned unchanged.

    Centralising it here means no individual caller has to remember the check:
    build_figure and chart_data_summary both run every spec through it.
    """
    if not isinstance(spec, dict) or spec.get("type") != "bar":
        return spec
    y, agg = spec.get("y"), spec.get("agg")
    if agg in ("sum", "mean") and y in df.columns and is_identifier_column(df[y]):
        fixed = dict(spec)
        fixed["y"] = None
        fixed["agg"] = "count"
        if spec.get("x"):
            fixed["title"] = f"Count by {spec['x']}"
        return fixed
    return spec


# --------------------------------------------------------------------------- #
# Validation (the gate every spec passes before rendering)
# --------------------------------------------------------------------------- #
def validate_spec(spec: dict, df: pd.DataFrame) -> bool:
    """True only if this spec can be rendered against the real DataFrame."""
    return spec_failure_reason(spec, df) is None


# --------------------------------------------------------------------------- #
# Figure building
# --------------------------------------------------------------------------- #
def build_figure(df: pd.DataFrame, spec: dict):
    """Render a validated spec into a themed Plotly figure (title lives in
    the surrounding card, not in the figure)."""
    spec = coerce_identifier_measure(spec, df)
    kind, x, y, agg = spec["type"], spec.get("x"), spec.get("y"), spec.get("agg")

    if kind == "line":
        data = df[[x, y]].dropna()
        dates = pd.to_datetime(data[x], errors="coerce")
        data = data.assign(**{x: dates}).dropna()
        time_grain = spec.get("time_grain") or "auto"
        span_days = (data[x].max() - data[x].min()).days if len(data) else 0
        if time_grain == "week":
            data = data.set_index(x)[y].resample("W-MON").agg(agg).reset_index()
        elif time_grain == "month":
            data = data.set_index(x)[y].resample("MS").agg(agg).reset_index()
        elif time_grain == "quarter":
            data = data.set_index(x)[y].resample("QS").agg(agg).reset_index()
        elif time_grain == "day":
            data = getattr(data.groupby(x)[y], agg)().reset_index()
        elif span_days > 92 or data[x].nunique() > 200:
            data = data.set_index(x)[y].resample("MS").agg(agg).reset_index()
        else:
            data = getattr(data.groupby(x)[y], agg)().reset_index()
        show_markers = len(data) <= 40
        fig = px.line(data, x=x, y=y, markers=show_markers)
        fig.update_traces(
            line=dict(width=2.4, color=PALETTE["green_deep"]),
            marker=dict(size=7, color=PALETTE["green_deep"],
                        line=dict(width=2, color="#FFFFFF")),
            hovertemplate="%{x|%b %d, %Y}<br>%{y:,.0f}<extra></extra>",
        )
        fig.update_xaxes(showgrid=False, title=None)
        fig.update_yaxes(tickformat="~s", title=None)
        fig.update_layout(hovermode="x unified")

    elif kind == "bar":
        if agg == "count":
            grouped = df[x].dropna().value_counts()
            value_label = "count"
        else:
            data = df[[x, y]].dropna()
            grouped = getattr(data.groupby(x)[y], agg)()
            value_label = y
        sort_mode = spec.get("sort") or "value_desc"
        top_n = _validated_top_n(spec)
        if sort_mode == "value_asc":
            grouped = grouped.sort_values(ascending=True).head(top_n)
        elif sort_mode == "label_asc":
            grouped = grouped.sort_index().head(top_n)
        elif sort_mode == "label_desc":
            grouped = grouped.sort_index(ascending=False).head(top_n)
        else:
            grouped = grouped.sort_values(ascending=False).head(top_n)
        plot_df = grouped.rename("__value__").reset_index()
        plot_df.columns = [x, value_label]
        orientation = spec.get("orientation") or "horizontal"
        if orientation == "vertical":
            fig = px.bar(plot_df, x=x, y=value_label, text=value_label)
            fig.update_traces(marker_color=PALETTE["green_deep"],
                              marker_line_width=0, width=0.55,
                              texttemplate="%{y:.3~s}", textposition="outside",
                              textfont=dict(size=11.5, color=PALETTE["muted"]),
                              cliponaxis=False,
                              hovertemplate="%{x}: %{y:,.0f}<extra></extra>")
            y_max = float(plot_df[value_label].max()) if len(plot_df) else 0.0
            fig.update_yaxes(griddash="dot", tickformat="~s", title=None,
                             range=[0, y_max * 1.18 if y_max else 1])
            fig.update_xaxes(showgrid=False, title=None,
                             tickfont=dict(color=PALETTE["ink"], size=12.5))
        else:
            if sort_mode in {"value_desc", "label_desc"}:
                plot_df = plot_df.iloc[::-1].reset_index(drop=True)
            fig = px.bar(plot_df, x=value_label, y=x, orientation="h",
                         text=value_label)
            fig.update_traces(marker_color=PALETTE["green_deep"],
                              marker_line_width=0, width=0.55,
                              texttemplate="%{x:.3~s}", textposition="outside",
                              textfont=dict(size=11.5, color=PALETTE["muted"]),
                              cliponaxis=False,
                              hovertemplate="%{y}: %{x:,.0f}<extra></extra>")
            x_max = float(plot_df[value_label].max()) if len(plot_df) else 0.0
            fig.update_xaxes(griddash="dot", tickformat="~s", title=None,
                             range=[0, x_max * 1.18 if x_max else 1])
            fig.update_yaxes(showgrid=False, title=None,
                             tickfont=dict(color=PALETTE["ink"], size=12.5))

    elif kind == "scatter":
        fig = px.scatter(df.dropna(subset=[x, y]), x=x, y=y, opacity=0.75)
        fig.update_traces(marker=dict(size=8, color=PALETTE["green_mid"],
                                      line=dict(width=1, color="#FFFFFF")))
        fig.update_xaxes(tickformat="~s")
        fig.update_yaxes(tickformat="~s")

    else:  # histogram
        fig = px.histogram(df.dropna(subset=[x]), x=x, nbins=_validated_bin_count(spec))
        fig.update_traces(marker_color=PALETTE["amber"],
                          marker_line=dict(width=1, color="#FFFFFF"),
                          hovertemplate="%{x}<br>%{y} rows<extra></extra>")
        fig.update_layout(bargap=0.08)
        fig.update_xaxes(showgrid=False, title=None, tickformat="~s")
        fig.update_yaxes(title=None)

    fig.update_layout(template="clearsheet", height=320, showlegend=False)
    return fig


# --------------------------------------------------------------------------- #
# Aggregated data package for the "Interpret" feature
# --------------------------------------------------------------------------- #
def chart_data_summary(df: pd.DataFrame, spec: dict) -> dict | None:
    """The aggregates behind a chart, packaged for the LLM to describe.

    Only computed values leave this function — for scatter, correlation and
    ranges rather than the raw point pairs; for histogram, bin counts.
    Returns None if the spec doesn't validate against the DataFrame.
    """
    if not validate_spec(spec, df):
        return None
    spec = coerce_identifier_measure(spec, df)
    kind, x, y, agg = spec["type"], spec.get("x"), spec.get("y"), spec.get("agg")

    if kind == "line":
        data = df[[x, y]].dropna()
        dates = pd.to_datetime(data[x], errors="coerce")
        data = data.assign(**{x: dates}).dropna()
        if data.empty:
            return None
        span_days = (data[x].max() - data[x].min()).days
        if span_days > 92 or data[x].nunique() > 200:
            series = data.set_index(x)[y].resample("MS").agg(agg)
        else:
            series = getattr(data.groupby(x)[y], agg)()
        series = series.dropna()
        points = [(k.strftime("%Y-%m-%d"), round(float(v), 2))
                  for k, v in series.tail(36).items()]
        return {"chart": "line", "metric": y, "aggregation": agg,
                "period_points": points,
                "first": points[0] if points else None,
                "last": points[-1] if points else None,
                "peak": (str(series.idxmax().date()), round(float(series.max()), 2)),
                "low": (str(series.idxmin().date()), round(float(series.min()), 2))}

    if kind == "bar":
        if agg == "count":
            grouped = df[x].dropna().value_counts()
            metric = "row count"
        else:
            data = df[[x, y]].dropna()
            grouped = getattr(data.groupby(x)[y], agg)()
            metric = y
        sort_mode = spec.get("sort") or "value_desc"
        top_n = _validated_top_n(spec)
        if sort_mode == "value_asc":
            grouped = grouped.sort_values(ascending=True).head(top_n)
        elif sort_mode == "label_asc":
            grouped = grouped.sort_index().head(top_n)
        elif sort_mode == "label_desc":
            grouped = grouped.sort_index(ascending=False).head(top_n)
        else:
            grouped = grouped.sort_values(ascending=False).head(top_n)
        total = float(grouped.sum()) or 1.0
        return {"chart": "bar", "metric": metric, "by": x, "aggregation": agg,
                "categories": [
                    {"name": str(k), "value": round(float(v), 2),
                     "share_pct": round(100 * float(v) / total, 1)}
                    for k, v in grouped.items()]}

    if kind == "scatter":
        data = df[[x, y]].dropna()
        xs = pd.to_numeric(data[x], errors="coerce")
        ys = pd.to_numeric(data[y], errors="coerce")
        both = pd.concat([xs, ys], axis=1).dropna()
        if len(both) < 3:
            return None
        corr = float(both.corr().iloc[0, 1])
        return {"chart": "scatter", "x": x, "y": y, "points_count": len(both),
                "correlation": round(corr, 3),
                "x_range": [round(float(both[x].min()), 2), round(float(both[x].max()), 2)],
                "y_range": [round(float(both[y].min()), 2), round(float(both[y].max()), 2)]}

    # histogram
    values = pd.to_numeric(df[x], errors="coerce").dropna()
    if values.empty:
        return None
    import numpy as np
    counts, edges = np.histogram(values, bins=_validated_bin_count(spec))
    return {"chart": "histogram", "metric": x, "values_count": int(len(values)),
            "mean": round(float(values.mean()), 2),
            "median": round(float(values.median()), 2),
            "bins": [{"from": round(float(edges[i]), 2),
                      "to": round(float(edges[i + 1]), 2),
                      "count": int(c)} for i, c in enumerate(counts)]}
