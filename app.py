"""ClearSheet — upload a spreadsheet, review it, get an instant dashboard.

This is the only module that imports Streamlit. All analysis lives in
profiling.py / charts.py, all AI calls in ai.py, all constants in config.py.
"""

from __future__ import annotations

import hashlib
import io

import pandas as pd
import streamlit as st

import ai
import charts
import config
import profiling
import theme

st.set_page_config(page_title="ClearSheet", page_icon="📊", layout="wide")
st.markdown(theme.GLOBAL_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Session state & helpers
# --------------------------------------------------------------------------- #
DEFAULTS = {
    "step": 1,            # 1=Upload, 2=Review, 3=Dashboard
    "df_raw": None,       # DataFrame as uploaded
    "df_cleaned": None,   # df_raw after approved cleaning fixes, before schema
    "df_final": None,     # DataFrame after approved schema
    "file_hash": None,    # caching key for AI calls
    "profile": None,      # pandas profile dict
    "ai_review": None,    # validated LLM schema review (or None)
    "schema_editor": None,  # DataFrame backing st.data_editor
    "cleaning_candidates": [],  # detected cleaning candidates (all kinds)
    "chart_specs": [],    # validated candidate specs
    "visible_charts": [],  # ids currently shown
    "summary_text": "",
    "stats": None,
    "summary_is_ai": False,
    "custom_chart_count": 0,
    "custom_kpis": [],       # user-added scorecard specs
    "custom_kpi_count": 0,
}


def init_state() -> None:
    for key, value in DEFAULTS.items():
        st.session_state.setdefault(key, value)


def reset_app() -> None:
    for key, value in DEFAULTS.items():
        st.session_state[key] = value
    # Drop chart-toggle widget state so a new dataset starts fresh.
    for key in [k for k in st.session_state if k.startswith("toggle_")]:
        del st.session_state[key]


def get_api_key() -> str | None:
    try:
        return st.secrets.get("GROQ_API_KEY")
    except Exception:
        return None


init_state()
API_KEY = get_api_key()
AI_ON = ai.is_available(API_KEY)


# --------------------------------------------------------------------------- #
# Sidebar (persistent)
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown(theme.sidebar_brand(), unsafe_allow_html=True)
    st.markdown(theme.ai_status(AI_ON), unsafe_allow_html=True)
    if st.button("↺ Start over", use_container_width=True):
        reset_app()
        st.rerun()


# --------------------------------------------------------------------------- #
# STEP 1 — Upload
# --------------------------------------------------------------------------- #
def read_upload(uploaded) -> pd.DataFrame | None:
    """Read CSV/XLSX with friendly errors. Returns None on failure."""
    size_mb = uploaded.size / (1024 * 1024)
    if size_mb > config.MAX_FILE_MB:
        st.error(
            f"That file is {size_mb:.0f} MB — the limit is "
            f"{config.MAX_FILE_MB} MB. Try a smaller extract."
        )
        return None

    raw = uploaded.getvalue()
    st.session_state.file_hash = hashlib.md5(raw).hexdigest()

    try:
        if uploaded.name.lower().endswith(".csv"):
            try:
                df = pd.read_csv(io.BytesIO(raw))
            except UnicodeDecodeError:
                df = pd.read_csv(io.BytesIO(raw), encoding="latin-1")
        else:
            xls = pd.ExcelFile(io.BytesIO(raw))
            sheet = xls.sheet_names[0]
            if len(xls.sheet_names) > 1:
                sheet = st.selectbox(
                    "This workbook has multiple sheets — which one should "
                    "we analyze?",
                    xls.sheet_names,
                )
            df = pd.read_excel(xls, sheet_name=sheet)
    except Exception:
        st.error(
            "Sorry — we couldn't read that file. Please check it opens "
            "correctly in Excel and try again."
        )
        return None

    if df.empty or len(df.columns) == 0:
        st.error("The file appears to be empty. Please try another one.")
        return None
    df.columns = [str(c) for c in df.columns]
    return df


def build_schema_editor(profile: dict, ai_review: dict | None) -> pd.DataFrame:
    """Merge pandas inference with AI suggestions into the editable table."""
    ai_cols = {c["name"]: c for c in (ai_review or {}).get("columns", [])}
    rows = []
    for col in profile["columns"]:
        suggestion = ai_cols.get(col["name"], {})
        rows.append(
            {
                "Column": col["name"],
                "Detected type": col["inferred_type"],
                "Final type": suggestion.get("type") or col["inferred_type"],
                "Display label": suggestion.get("label") or col["name"],
                "Missing %": col["missing_pct"],
                "Notes": suggestion.get("note") or col["note"],
            }
        )
    return pd.DataFrame(rows)


ACTION_LABELS = {
    "treat_as_missing": "Treat as missing",
    "map_to_canonical": "Merge into the common value",
    "normalize_to_canonical": "Merge into the common format",
    "drop_duplicates": "Drop duplicate rows",
    "fill_mean": "Fill with mean",
    "fill_median": "Fill with median",
    "drop_rows": "Drop affected rows",
    "cap_to_bounds": "Cap to IQR bounds",
    "parse_day_first": "Parse as day-first (DD/MM/YYYY)",
    "parse_month_first": "Parse as month-first (MM/DD/YYYY)",
    "leave_as_is": "Leave as-is",
}

# Kinds shown together with a plain apply/reject checkbox-style row (safe,
# binary fixes). Everything else gets its own heading below.
QUICK_FIX_KINDS = ("duplicate_rows", "sentinel_missing", "typo", "formatting_variant")

KIND_HEADINGS = {
    "missing_numeric": "Missing numeric values",
    "outlier": "Statistical outliers",
    "mixed_date_format": "Ambiguous date formats",
    "range_violation": "Implausible values",
    "logical_inconsistency": "Cross-column consistency",
}


def render_cleaning_row(c: dict) -> None:
    """One suggestion: description (+ AI reasoning) and an explicit decision.

    Nothing is applied by default — the candidate's 'action' starts (and
    stays) "leave_as_is" until the user actively clicks Apply. Once a
    decision is made, the buttons are replaced with a locked-in confirmation
    so it's clear the choice has been made — Reject requires an extra
    confirm step since it means deliberately ignoring the recommendation.

    A candidate whose recommendation is already "leave as-is" (e.g. an
    outlier the AI decided not to touch) has nothing to decide — it's shown
    as information only, no buttons.
    """
    recommended = c["recommended_action"]
    with st.container(border=True):
        cols = st.columns([2, 5, 1, 1])
        with cols[0]:
            st.markdown(f"**{c['column'] or 'All rows'}**")
        with cols[1]:
            st.write(c["description"])
            if recommended == "leave_as_is":
                st.caption(f"🤖 {c['reason']}")
            else:
                st.caption(f"🤖 Suggests: {ACTION_LABELS[recommended]} — {c['reason']}")

        if recommended == "leave_as_is":
            with cols[2]:
                if len(c["allowed_actions"]) == 1:
                    st.caption("Flagged for review")
                else:
                    st.caption("No fix needed")
            return

        status = c.get("status", "pending")
        if status == "pending":
            with cols[2]:
                if st.button("Apply", key=f"apply_{c['id']}", use_container_width=True):
                    c["action"] = recommended
                    c["status"] = "applied"
                    st.rerun()
            with cols[3]:
                if st.button("Reject", key=f"reject_{c['id']}", use_container_width=True):
                    c["status"] = "confirm_reject"
                    st.rerun()
        elif status == "confirm_reject":
            with cols[1]:
                st.warning("Leave this data as-is and ignore the suggestion?")
            with cols[2]:
                if st.button(
                    "Yes, reject", key=f"confirm_reject_{c['id']}",
                    type="primary", use_container_width=True,
                ):
                    c["action"] = "leave_as_is"
                    c["status"] = "rejected"
                    st.rerun()
            with cols[3]:
                if st.button("Cancel", key=f"cancel_reject_{c['id']}", use_container_width=True):
                    c["status"] = "pending"
                    st.rerun()
        elif status == "applied":
            with cols[2]:
                st.caption("✅ Applied")
        elif status == "rejected":
            with cols[2]:
                st.caption("↩ Left as-is")


def step_upload() -> None:
    st.markdown(theme.stepper(1), unsafe_allow_html=True)
    st.markdown(
        theme.page_header(
            "Step 1 of 3", "Upload your data",
            "Drop in a CSV or Excel file and we'll take it from there — "
            "no formulas or pivot tables needed.",
        ),
        unsafe_allow_html=True,
    )
    _, center, _ = st.columns([1, 2, 1])
    with center:
        uploaded = st.file_uploader(
            "Choose a file", type=["csv", "xlsx"], label_visibility="collapsed"
        )
        if uploaded is None:
            return
        df = read_upload(uploaded)
        if df is None:
            return

        st.success(f"Loaded **{len(df):,} rows × {len(df.columns)} columns**.")
        st.dataframe(df.head(config.MAX_SHEET_PREVIEW), use_container_width=True)

        if st.button("Continue to review →", type="primary",
                     use_container_width=True):
            with st.spinner("Analyzing your data…"):
                st.session_state.df_raw = df
                st.session_state.profile = profiling.profile_dataframe(df)
                st.session_state.ai_review = ai.review_schema(
                    API_KEY, st.session_state.profile
                )
                st.session_state.schema_editor = build_schema_editor(
                    st.session_state.profile, st.session_state.ai_review
                )

                candidates = st.session_state.profile["cleaning_candidates"]

                # Cross-column checks: the LLM only proposes WHAT relationship
                # to check (from a fixed rule vocabulary, real column names
                # only); pandas evaluates it against the real data — the LLM
                # never asserts a violation itself. Skipped entirely if AI is
                # unavailable, since there's no generic way to guess which
                # columns relate to each other without that semantic step.
                rules = ai.propose_consistency_rules(API_KEY, st.session_state.profile)
                if rules:
                    consistency_candidates = profiling.evaluate_consistency_rules(
                        df, rules
                    )
                    if consistency_candidates:
                        st.session_state.profile["issues"].extend(
                            c["description"] for c in consistency_candidates
                        )
                        candidates = candidates + consistency_candidates

                # Only ask the LLM to decide on candidates with a real choice
                # — a single-option (always-leave-as-is) candidate has
                # nothing to pick between.
                decidable = [c for c in candidates if len(c["allowed_actions"]) > 1]
                ai_fixes = ai.review_cleaning_fixes(API_KEY, decidable)
                for c in candidates:
                    override = (ai_fixes or {}).get(c["id"])
                    if override:
                        c["action"] = override["action"]
                        c["reason"] = override["reason"] or c["reason"]
                    # Freeze the recommendation before any user decision, so
                    # the Apply button always knows what "Apply" means.
                    c["recommended_action"] = c["action"]
                    c["status"] = "pending"
                    # No silent default: nothing is actually applied unless
                    # the user explicitly accepts it in Step 2.
                    if c["recommended_action"] != "leave_as_is":
                        c["action"] = "leave_as_is"
                st.session_state.cleaning_candidates = candidates
            st.session_state.step = 2
            st.rerun()


# --------------------------------------------------------------------------- #
# STEP 2 — Review & approve
# --------------------------------------------------------------------------- #
def step_review() -> None:
    st.markdown(theme.stepper(2), unsafe_allow_html=True)
    st.markdown(
        theme.page_header(
            "Step 2 of 3", "Review your columns",
            "We've checked each column. Adjust anything that looks wrong, "
            "then approve to build your dashboard.",
        ),
        unsafe_allow_html=True,
    )

    review = st.session_state.ai_review
    if review and review.get("overview"):
        st.info(f"🤖 {review['overview']}")

    issues = st.session_state.profile["issues"]
    if issues:
        with st.expander(f"⚠️ {len(issues)} thing(s) worth knowing", expanded=True):
            for issue in issues:
                st.write(f"- {issue}")

    candidates = st.session_state.cleaning_candidates
    if candidates:
        with st.expander(
            f"🧹 {len(candidates)} data cleaning suggestion(s)", expanded=True
        ):
            st.caption(
                "Nothing is changed until you decide. Apply a suggestion to "
                "accept it, or reject it to leave that data as-is."
            )
            quick = [c for c in candidates if c["kind"] in QUICK_FIX_KINDS]
            for c in quick:
                render_cleaning_row(c)
            for kind, heading in KIND_HEADINGS.items():
                kind_candidates = [c for c in candidates if c["kind"] == kind]
                if not kind_candidates:
                    continue
                st.markdown(f"**{heading}**")
                for c in kind_candidates:
                    render_cleaning_row(c)

    edited = st.data_editor(
        st.session_state.schema_editor,
        hide_index=True,
        use_container_width=True,
        disabled=["Column", "Detected type", "Missing %", "Notes"],
        column_config={
            "Final type": st.column_config.SelectboxColumn(
                "Final type",
                options=config.FINAL_TYPES,
                required=True,
                help="How this column should be treated in the dashboard.",
            ),
            "Display label": st.column_config.TextColumn(
                "Display label", help="Friendly name shown on charts."
            ),
            "Missing %": st.column_config.NumberColumn(format="%.1f%%"),
        },
        key="schema_editor_widget",
    )

    col_back, col_go = st.columns([1, 3])
    with col_back:
        if st.button("← Back"):
            st.session_state.step = 1
            st.rerun()
    with col_go:
        if st.button("Approve & build my dashboard →", type="primary",
                     use_container_width=True):
            schema = [
                {
                    "name": row["Column"],
                    "final_type": row["Final type"],
                    "label": row["Display label"],
                }
                for _, row in edited.iterrows()
            ]
            with st.spinner("Building your dashboard…"):
                # Each candidate's 'action' already reflects the user's
                # Apply/Reject decisions (or the AI/deterministic default,
                # for anything the user didn't touch).
                df_cleaned = profiling.apply_cleaning_fixes(
                    st.session_state.df_raw, candidates
                )
                st.session_state.df_cleaned = df_cleaned

                df_final = profiling.apply_schema(df_cleaned, schema)
                types = profiling.schema_types(schema)

                # Heuristic candidates, validated against the real frame.
                specs = [
                    s for s in charts.candidate_charts(df_final, types)
                    if charts.validate_spec(s, df_final)
                ]

                # AI ranking layer (optional): re-order/re-title picks.
                picks = ai.rank_charts(API_KEY, specs, types)
                if picks:
                    by_id = {s["id"]: s for s in specs}
                    ordered, seen = [], set()
                    for p in picks:
                        spec = dict(by_id[p["id"]])
                        if p["title"]:
                            spec["title"] = p["title"]
                        ordered.append(spec)
                        seen.add(p["id"])
                    ordered += [s for s in specs if s["id"] not in seen]
                    specs = ordered
                visible = [s["id"] for s in specs[: config.DEFAULT_CHART_COUNT]]

                # Summary: AI narration of pandas-computed stats, or template.
                stats = profiling.compute_summary_stats(df_final, types)
                st.session_state.stats = stats
                summary = ai.business_summary(API_KEY, stats)
                st.session_state.summary_is_ai = summary is not None
                st.session_state.summary_text = summary or ai.fallback_summary(
                    stats
                )

                st.session_state.df_final = df_final
                st.session_state.chart_specs = specs
                st.session_state.visible_charts = visible
                st.session_state.custom_kpis = []
                # New dashboard → drop any toggle state from a previous one.
                for k in [k for k in st.session_state if k.startswith("toggle_")]:
                    del st.session_state[k]
            st.session_state.step = 3
            st.rerun()


# --------------------------------------------------------------------------- #
# STEP 3 — Dashboard
# --------------------------------------------------------------------------- #
KPI_AGGS = {"sum": pd.Series.sum, "average": pd.Series.mean,
            "median": pd.Series.median, "min": pd.Series.min,
            "max": pd.Series.max}


def add_scorecard_form(df: pd.DataFrame) -> None:
    """Sidebar form: user builds one custom scorecard at a time."""
    with st.sidebar.expander("➕ Add a scorecard"):
        numeric_cols = [c for c in df.columns
                        if pd.api.types.is_numeric_dtype(df[c])]
        if not numeric_cols:
            st.info("Scorecards need a numeric column — this data has none.")
            return
        col = st.selectbox("Column", numeric_cols, key="add_kpi_col")
        agg = st.selectbox("Value", sorted(KPI_AGGS), key="add_kpi_agg")
        label = st.text_input("Label (optional)", key="add_kpi_label",
                              placeholder="e.g. Best order")
        if st.button("Add to dashboard", use_container_width=True,
                     key="add_kpi_btn"):
            st.session_state.custom_kpi_count += 1
            st.session_state.custom_kpis.append({
                "id": f"kpi_custom_{st.session_state.custom_kpi_count}",
                "column": col, "agg": agg,
                "label": label.strip() or f"{agg.title()} {col}",
            })
            st.rerun()


def build_custom_kpi(df: pd.DataFrame, spec: dict) -> dict | None:
    """Render a user-added scorecard spec; pandas computes the value."""
    if spec["column"] not in df.columns:
        return None
    series = pd.to_numeric(df[spec["column"]], errors="coerce")
    value = KPI_AGGS[spec["agg"]](series)
    value_str = "—" if pd.isna(value) else theme.compact(float(value))
    icon = "sum" if spec["agg"] == "sum" else "avg"
    return {
        "id": spec["id"], "label": spec["label"],
        "html": theme.kpi_card(spec["label"], value_str,
                               f"{spec['agg']} of {spec['column']}",
                               "flat", icon),
    }


def add_chart_form(df: pd.DataFrame) -> None:
    """Sidebar form: user builds one custom chart at a time."""
    with st.sidebar.expander("➕ Add a chart"):
        kind = st.selectbox("Chart type", sorted(charts.VALID_CHART_TYPES))
        x = st.selectbox("X axis", list(df.columns), key="add_x")
        y = agg = None
        if kind in ("line", "bar", "scatter"):
            y = st.selectbox("Y axis", list(df.columns), key="add_y")
        if kind in ("line", "bar"):
            agg = st.selectbox("Aggregation", sorted(charts.VALID_AGGS))
        if st.button("Add to dashboard", use_container_width=True):
            st.session_state.custom_chart_count += 1
            spec = {
                "id": f"custom_{st.session_state.custom_chart_count}",
                "type": kind, "x": x, "y": y, "agg": agg,
                "title": f"{y} by {x}" if y else f"Distribution of {x}",
            }
            if charts.validate_spec(spec, df):
                st.session_state.chart_specs.append(spec)
                st.session_state.visible_charts.append(spec["id"])
                st.rerun()
            else:
                st.error("That combination can't be charted — try other columns.")


def build_kpis(stats: dict) -> list[dict]:
    """Turn the pandas-computed stats into up to 4 KPI cards.

    Each card is {"id", "label", "html"} — id/label are used by the
    sidebar toggles, html is the rendered card.
    """
    cards = [{
        "id": "kpi_rows", "label": "Rows analyzed",
        "html": theme.kpi_card("Rows analyzed", f"{stats['row_count']:,}",
                               f"{stats['column_count']} columns", "flat", "rows"),
    }]

    trend = stats.get("trend") or {}
    numeric = stats.get("numeric", {})
    if numeric:
        primary, s = next(iter(numeric.items()))
        delta_text, direction = "", "flat"
        if trend.get("metric") == primary:
            pct = trend["second_half_vs_first_half_pct"]
            direction = "up" if pct >= 0 else "down"
            delta_text = f"{'+' if pct >= 0 else '−'}{abs(pct)}% vs earlier period"
        cards.append({
            "id": "kpi_total", "label": f"Total {primary}",
            "html": theme.kpi_card(f"Total {primary}", theme.compact(s["sum"]),
                                   delta_text, direction, "sum"),
        })
        cards.append({
            "id": "kpi_avg", "label": f"Average {primary}",
            "html": theme.kpi_card(f"Average {primary}", theme.compact(s["mean"]),
                                   f"range {theme.compact(s['min'])}–"
                                   f"{theme.compact(s['max'])}", "flat", "avg"),
        })

    categories = stats.get("categories", {})
    if categories:
        col, top = next(iter(categories.items()))
        leader, share = next(iter(top.items()))
        cards.append({
            "id": "kpi_top", "label": f"Top {col}",
            "html": theme.kpi_card(f"Top {col}", leader,
                                   f"{share} of rows", "flat", "tag"),
        })
    return cards[:4]


def step_dashboard() -> None:
    df = st.session_state.df_final
    specs = st.session_state.chart_specs

    st.markdown(theme.stepper(3), unsafe_allow_html=True)
    st.markdown(
        theme.page_header("Step 3 of 3", "Your dashboard"),
        unsafe_allow_html=True,
    )
    st.write("")

    # --- KPI card row (built-in + custom, only those toggled on) ---
    kpis = build_kpis(st.session_state.stats or {"row_count": len(df),
                                                 "column_count": len(df.columns)})
    kpis += [card for spec in st.session_state.custom_kpis
             if (card := build_custom_kpi(df, spec)) is not None]
    for kpi in kpis:
        key = f"toggle_{kpi['id']}"
        if key not in st.session_state:
            st.session_state[key] = True  # all scorecards on by default
    visible_kpis = [k for k in kpis if st.session_state[f"toggle_{k['id']}"]]
    for i in range(0, len(visible_kpis), 4):
        row = visible_kpis[i:i + 4]
        for col, kpi in zip(st.columns(len(row)), row):
            with col:
                st.markdown(kpi["html"], unsafe_allow_html=True)

    # --- "In plain language" summary card ---
    st.markdown(
        theme.summary_card(st.session_state.summary_text,
                           st.session_state.summary_is_ai),
        unsafe_allow_html=True,
    )
    if not st.session_state.summary_is_ai and AI_ON is False:
        st.caption("Add a Groq API key to get a richer, AI-written summary.")

    # --- Sidebar: edit dashboard ---
    # Same single-source-of-truth pattern for all toggles: the widget key is
    # seeded once and never combined with a changing `value=` default, which
    # would swallow clicks (the "click twice" bug).
    with st.sidebar:
        st.subheader("Edit dashboard")
        st.caption("Scorecards")
        for kpi in kpis:
            st.checkbox(kpi["label"], key=f"toggle_{kpi['id']}")
        add_scorecard_form(df)
        st.caption("Charts")
        for spec in specs:
            key = f"toggle_{spec['id']}"
            if key not in st.session_state:
                st.session_state[key] = spec["id"] in st.session_state.visible_charts
            shown = st.checkbox(spec["title"], key=key)
            if shown and spec["id"] not in st.session_state.visible_charts:
                st.session_state.visible_charts.append(spec["id"])
            elif not shown and spec["id"] in st.session_state.visible_charts:
                st.session_state.visible_charts.remove(spec["id"])
        add_chart_form(df)

    # --- Chart grid ---
    visible = [s for s in specs if s["id"] in st.session_state.visible_charts]
    if not visible:
        st.warning(
            "No charts selected. Use the sidebar to switch some on, or add "
            "your own."
        )
        return
    cols = st.columns(2)
    for i, spec in enumerate(visible):
        with cols[i % 2]:
            with st.container(border=True):
                st.markdown(
                    f'<div class="chart-title">{spec["title"]}</div>'
                    f'<div class="chart-sub">{charts.spec_subtitle(spec)}</div>',
                    unsafe_allow_html=True,
                )
                try:
                    st.plotly_chart(
                        charts.build_figure(df, spec),
                        use_container_width=True,
                        config={"displayModeBar": False},
                    )
                except Exception:
                    st.warning(f"Couldn't render “{spec['title']}” — skipped.")

    with st.expander("View approved data"):
        st.dataframe(df, use_container_width=True)


# --------------------------------------------------------------------------- #
# Router
# --------------------------------------------------------------------------- #
if st.session_state.step == 1:
    step_upload()
elif st.session_state.step == 2:
    step_review()
else:
    step_dashboard()
