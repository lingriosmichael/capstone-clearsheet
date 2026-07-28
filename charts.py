"""Chart candidate generation and rendering. Pure pandas + Plotly — no Streamlit.

The heuristic layer here guarantees a sensible dashboard with zero AI.
The AI (ai.py) only *ranks and titles* these candidates; every spec is
validated against the real DataFrame before it is ever rendered.

Styling follows the design system in theme.py: deep forest green series
on white cards, dashed sand gridlines, Inter labels.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

from config import MAX_BAR_CATEGORIES, MAX_CANDIDATE_CHARTS
from profiling import identifier_columns, is_identifier_column
from theme import PALETTE

VALID_CHART_TYPES = {"line", "bar", "scatter", "histogram"}
VALID_AGGS = {"sum", "mean", "count"}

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
    cat_cols = [c for c, t in types.items() if t == "category" and c in df.columns]

    # Keep identifiers out of the pool of things we sum / average / plot.
    num_cols = [c for c in num_cols if c not in identifier_columns(df, num_cols)]

    specs: list[dict] = []

    for d in date_cols[:1]:
        for n in num_cols[:3]:
            specs.append(
                {"type": "line", "x": d, "y": n, "agg": "sum",
                 "title": f"{n} over time"}
            )

    # Count of rows per category — the natural "how many in each group" chart
    # (and the correct answer for things like passengers per gender).
    for c in cat_cols[:2]:
        specs.append(
            {"type": "bar", "x": c, "y": None, "agg": "count",
             "title": f"Count by {c}"}
        )

    for c in cat_cols[:2]:
        for n in num_cols[:2]:
            specs.append(
                {"type": "bar", "x": c, "y": n, "agg": "sum",
                 "title": f"{n} by {c}"}
            )

    if len(num_cols) >= 2:
        specs.append(
            {"type": "scatter", "x": num_cols[0], "y": num_cols[1], "agg": None,
             "title": f"{num_cols[1]} vs {num_cols[0]}"}
        )

    for n in num_cols[:2]:
        specs.append(
            {"type": "histogram", "x": n, "y": None, "agg": None,
             "title": f"Distribution of {n}"}
        )

    specs = specs[:MAX_CANDIDATE_CHARTS]
    for i, s in enumerate(specs):
        s["id"] = f"chart_{i}"
    return specs


def spec_subtitle(spec: dict) -> str:
    """Small muted line under the chart title, e.g. 'Sum of Revenue by Region'."""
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
    if not isinstance(spec, dict):
        return False
    if spec.get("type") not in VALID_CHART_TYPES:
        return False
    x, y, agg = spec.get("x"), spec.get("y"), spec.get("agg")
    if x not in df.columns:
        return False
    # Count bars aggregate rows, so they need no y column; every other
    # line/bar/scatter does.
    is_count_bar = spec["type"] == "bar" and agg == "count"
    if spec["type"] in ("line", "bar", "scatter") and not is_count_bar:
        if y not in df.columns:
            return False
    if spec["type"] in ("line", "bar") and agg not in VALID_AGGS:
        return False
    return True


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
        span_days = (data[x].max() - data[x].min()).days if len(data) else 0
        if span_days > 92 or data[x].nunique() > 200:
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
        grouped = grouped.sort_values(ascending=False).head(MAX_BAR_CATEGORIES)
        # Horizontal, largest on top (plotly h-bars draw bottom-up)
        grouped = grouped.sort_values(ascending=True)
        plot_df = grouped.rename("__value__").reset_index()
        plot_df.columns = [x, value_label]
        fig = px.bar(plot_df, x=value_label, y=x, orientation="h",
                     text=value_label)
        fig.update_traces(marker_color=PALETTE["green_deep"],
                          marker_line_width=0, width=0.55,
                          texttemplate="%{x:.3~s}", textposition="outside",
                          textfont=dict(size=11.5, color=PALETTE["muted"]),
                          cliponaxis=False,
                          hovertemplate="%{y}: %{x:,.0f}<extra></extra>")
        x_max = float(plot_df[value_label].max())
        fig.update_xaxes(griddash="dot", tickformat="~s", title=None,
                         range=[0, x_max * 1.18])
        fig.update_yaxes(showgrid=False, title=None,
                         tickfont=dict(color=PALETTE["ink"], size=12.5))

    elif kind == "scatter":
        fig = px.scatter(df.dropna(subset=[x, y]), x=x, y=y, opacity=0.75)
        fig.update_traces(marker=dict(size=8, color=PALETTE["green_mid"],
                                      line=dict(width=1, color="#FFFFFF")))
        fig.update_xaxes(tickformat="~s")
        fig.update_yaxes(tickformat="~s")

    else:  # histogram
        fig = px.histogram(df.dropna(subset=[x]), x=x)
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
        grouped = grouped.sort_values(ascending=False).head(MAX_BAR_CATEGORIES)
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
    counts, edges = np.histogram(values, bins=10)
    return {"chart": "histogram", "metric": x, "values_count": int(len(values)),
            "mean": round(float(values.mean()), 2),
            "median": round(float(values.median()), 2),
            "bins": [{"from": round(float(edges[i]), 2),
                      "to": round(float(edges[i + 1]), 2),
                      "count": int(c)} for i, c in enumerate(counts)]}
