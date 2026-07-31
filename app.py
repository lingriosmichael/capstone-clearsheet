"""ClearSheet — upload a spreadsheet, review it, get an instant dashboard.

This is the only module that imports Streamlit. All analysis lives in
profiling.py / charts.py, all AI calls in ai.py, all constants in config.py.
"""

from __future__ import annotations

import copy
import json
import hashlib
import io
from pathlib import Path

import pandas as pd
import streamlit as st

import ai
import charts
import config
import merge
import profiling
import theme
import views

st.set_page_config(page_title="ClearSheet", page_icon="📊", layout="wide")
st.markdown(theme.GLOBAL_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Session state & helpers
# --------------------------------------------------------------------------- #
DEFAULTS = {
    "step": 1,            # 1=Upload, 2=Review, 3=Dashboard
    "session_tokens": 0,  # running estimate of AI tokens used this session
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
    "context_dataset_about": "",  # what the dataset represents
    "context_focus": "",     # what the narrative should emphasize
    "context_business_question": "",  # what business question to help answer
    "dataset_context": "",   # optional extra notes for the summary
    "summary_context_applied": "",  # context last used for the stored summary
    "summary_cache": {},     # cached summaries keyed by filters + context
    "custom_chart_count": 0,
    "custom_kpis": [],       # user-added scorecard specs
    "custom_kpi_count": 0,
    "types": {},             # approved column types (context for the assistant)
    "chat_history": [],      # assistant transcript: [{"role", "content"}]
    "filters": [],           # active global filter specs
    "dash_undo": None,       # snapshot for one-level undo of chat actions
    "approved_state": None,  # dashboard state as of approval (for reset)
    "interpretations": {},   # cache: (chart id + filters) -> {"text", "is_ai"}
    "interp_hidden": [],     # cache keys the user closed (reopen is free)
    "hidden_kpis": [],       # scorecard ids hidden by toggle or chat (durable)
    "is_sample_demo": None,  # label of the sample file in use, or None for a real upload
    # --- Merge Tables (optional, inline within Upload) ---
    "show_merge": False,        # whether the merge panel is currently active
    "df_right": None,           # second uploaded DataFrame, pre-merge
    "merge_file_hash": None,
    "merge_key_suggestions": [],
    "merge_join_type": "inner",
    "_primary_upload_size": 0,  # bytes, for the combined-size check
}

# Widget keys used only inside render_merge_form(). Kept as an explicit list
# (rather than a session-state scan) so _clear_merge_state can delete them —
# must be kept in sync with the key= args used in render_merge_form below.
MERGE_WIDGET_KEYS = [
    "merge_uploader",
    "merge_sheet_select",       # f"{key_prefix}_sheet_select" for key_prefix="merge"
    "merge_left_key_widget",
    "merge_right_key_widget",
    "merge_join_type_widget",
]

# Shared layout for upload dropzones so the primary and merge upload boxes
# stay visually consistent even though one lives inside an expander.
UPLOAD_BOX_COLUMNS = [1, 2, 1]


def init_state() -> None:
    for key, value in DEFAULTS.items():
        st.session_state.setdefault(key, copy.deepcopy(value))


def reset_app() -> None:
    for key, value in DEFAULTS.items():
        st.session_state[key] = copy.deepcopy(value)
    # Drop chart-toggle widget state so a new dataset starts fresh.
    for key in [k for k in st.session_state if k.startswith("toggle_")]:
        del st.session_state[key]


def get_ai_provider() -> str:
    try:
        name = st.secrets.get("AI_PROVIDER", config.DEFAULT_AI_PROVIDER)
    except Exception:
        return config.DEFAULT_AI_PROVIDER
    return name if name in config.AI_MODELS else config.DEFAULT_AI_PROVIDER


def get_api_key(provider: str) -> str | None:
    try:
        return st.secrets.get(config.AI_API_KEY_SECRETS.get(provider))
    except Exception:
        return None


init_state()
# Kept outside DEFAULTS/reset_app() on purpose: "Start over" mid-session should
# land on a blank Upload step, not send a returning user back to the pitch.
st.session_state.setdefault("view", "landing")  # "landing" | "app"

# Provider is a runtime choice (sidebar selectbox below), not just a deploy-time
# default — kept outside DEFAULTS/reset_app() for the same reason as "view": a
# "Start over" on the current dataset shouldn't also silently switch your AI
# backend back to the secrets.toml default.
AI_PROVIDERS = list(config.AI_MODELS)
st.session_state.setdefault("ai_provider", get_ai_provider())
if st.session_state.ai_provider not in AI_PROVIDERS:
    st.session_state.ai_provider = get_ai_provider()
AI_PROVIDER = st.session_state.ai_provider

# Groq and OpenAI tokens aren't the same unit — mixing them into one running
# "session estimate" would be meaningless, so switching providers starts a
# fresh count. (Each provider's own request-quota snapshot is independent
# already — see ai.last_quota — so nothing else needs resetting here.)
if st.session_state.get("_ai_provider_seen") != AI_PROVIDER:
    st.session_state.session_tokens = 0
    st.session_state._ai_provider_seen = AI_PROVIDER

AI_SETTINGS = ai.AISettings(api_key=get_api_key(AI_PROVIDER), provider=AI_PROVIDER)
AI_ON = AI_SETTINGS.available


def current_summary_context() -> dict | None:
    """Structured narrative context for the plain-language summary."""
    context = {
        "dataset_about": (st.session_state.context_dataset_about or "").strip(),
        "focus": (st.session_state.context_focus or "").strip(),
        "business_question": (
            st.session_state.context_business_question or ""
        ).strip(),
        "additional_notes": (st.session_state.dataset_context or "").strip(),
    }
    return {k: v for k, v in context.items() if v} or None


def summary_context_signature(context: dict | None = None) -> str:
    return json.dumps(context or {}, sort_keys=True, default=str)


def render_context_editor() -> None:
    st.caption(
        "The summary is always written for a non-technical audience. Add "
        "business context so it can tell a clearer story."
    )
    left, right = st.columns(2)
    with left:
        st.text_input(
            "What is this dataset about?",
            key="context_dataset_about",
            placeholder="Example: Ecommerce orders for our DACH online shop",
        )
        st.text_input(
            "What business question should this help answer?",
            key="context_business_question",
            placeholder="Example: Where are returns creating the biggest operational pressure?",
        )
    with right:
        st.text_input(
            "What should the summary focus on?",
            key="context_focus",
            placeholder="Example: Return risk, channel mix, and the patterns that matter most",
        )
    st.text_area(
        "Additional notes (optional)",
        key="dataset_context",
        height=110,
        placeholder=(
            "Example: Keep it narrative, not technical. Lead with the main "
            "takeaway, then explain what stands out and why it matters."
        ),
    )


def build_summary_text(
    stats: dict, context: dict | None = None
) -> tuple[str, bool]:
    """Generate one summary from deterministic stats plus optional context."""
    summary = ai.business_summary(AI_SETTINGS, stats, context=context)
    return (summary or ai.fallback_summary(stats, context=context), summary is not None)


def store_base_summary(stats: dict) -> None:
    """Refresh the full-dataset narrative stored in session state."""
    context = current_summary_context()
    text, is_ai = build_summary_text(stats, context)
    st.session_state.summary_text = text
    st.session_state.summary_is_ai = is_ai
    st.session_state.summary_context_applied = summary_context_signature(context)


def filtered_summary_key(filters: list[dict], context: dict | None) -> str:
    return json.dumps(
        {"filters": filters, "context": context or {}},
        sort_keys=True,
        default=str,
    )


# --------------------------------------------------------------------------- #
# Sidebar (persistent once inside the tool; hidden on the landing view —
# "Start over" and AI status are app-chrome with nothing to act on yet)
# --------------------------------------------------------------------------- #
if st.session_state.view == "app":
    with st.sidebar:
        st.markdown(theme.sidebar_brand(), unsafe_allow_html=True)
        st.selectbox(
            "AI provider",
            AI_PROVIDERS,
            format_func=lambda p: config.AI_PROVIDER_LABELS.get(p, p),
            key="ai_provider",
        )
        st.markdown(
            theme.ai_status(
                AI_ON,
                provider_label=config.AI_PROVIDER_LABELS.get(
                    AI_PROVIDER, AI_PROVIDER),
            ),
            unsafe_allow_html=True,
        )
        if AI_ON:
            # Fold in tokens billed since the last rerun, then render the bar
            # from the latest header snapshot. Both reflect the previous
            # interaction and catch up on the next rerun (a snapshot, not a
            # live ticker).
            st.session_state.session_tokens += ai.drain_pending_tokens()
            st.markdown(
                theme.ai_capacity(
                    ai.last_quota(AI_PROVIDER),
                    st.session_state.session_tokens,
                    low_pct=config.CAPACITY_LOW_PCT,
                    provider_label=config.AI_PROVIDER_LABELS.get(
                        AI_PROVIDER, AI_PROVIDER),
                ),
                unsafe_allow_html=True,
            )
        if st.button("↺ Start over", use_container_width=True):
            reset_app()
            st.rerun()
else:
    st.markdown(theme.HIDE_SIDEBAR_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# STEP 1 — Upload
# --------------------------------------------------------------------------- #
@st.cache_data
def _load_sample_bytes(path_str: str) -> bytes:
    return Path(path_str).read_bytes()


class _SampleFile:
    """Adapts an on-disk sample file to the UploadedFile-like interface
    read_upload() expects (.name, .size, .getvalue()), so sample quick-start
    flows through the exact same loading/validation path as a real upload.
    """

    def __init__(self, path: Path):
        self._bytes = _load_sample_bytes(str(path))
        self.name = path.name
        self.size = len(self._bytes)

    def getvalue(self) -> bytes:
        return self._bytes


def read_upload(uploaded, key_prefix: str = "primary") -> pd.DataFrame | None:
    """Read CSV/XLSX with friendly errors. Returns None on failure.

    key_prefix distinguishes widget keys / session-state targets when this
    is called for a second (merge) upload alongside the primary one.
    """
    size_mb = uploaded.size / (1024 * 1024)
    if size_mb > config.MAX_FILE_MB:
        st.error(
            f"That file is {size_mb:.0f} MB — the limit is "
            f"{config.MAX_FILE_MB} MB. Try a smaller extract."
        )
        return None

    raw = uploaded.getvalue()
    hash_key = "file_hash" if key_prefix == "primary" else "merge_file_hash"
    st.session_state[hash_key] = hashlib.md5(raw).hexdigest()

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
                    key=f"{key_prefix}_sheet_select",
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


def _load_sample_into_session(sample: dict) -> bool:
    sample_file = _SampleFile(Path(__file__).parent / sample["path"])
    df = read_upload(sample_file)
    if df is None:
        return False
    st.session_state.df_raw = df
    st.session_state._primary_upload_size = sample_file.size
    st.session_state.is_sample_demo = sample["label"]
    return True


def render_sample_demo_banner() -> None:
    if st.session_state.is_sample_demo:
        st.markdown(
            theme.sample_demo_banner(st.session_state.is_sample_demo),
            unsafe_allow_html=True,
        )


# --------------------------------------------------------------------------- #
# Landing page (view == "landing", shown before anyone has entered the tool)
# --------------------------------------------------------------------------- #
def render_landing() -> None:
    st.markdown(
        f'<div class="landing-brand">{theme.sidebar_brand()}</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown(theme.landing_hero_text(AI_ON), unsafe_allow_html=True)
    with right:
        st.markdown(theme.example_dashboard_mock(), unsafe_allow_html=True)

    st.markdown(theme.sample_headline(), unsafe_allow_html=True)
    cols = st.columns(len(config.SAMPLE_FILES))
    for col, sample in zip(cols, config.SAMPLE_FILES):
        with col:
            if st.button(
                sample["label"], use_container_width=True, type="primary",
                key=f"landing_sample_{sample['path']}",
            ):
                if _load_sample_into_session(sample):
                    st.session_state.view = "app"
                    st.rerun()
            st.markdown(
                f'<div class="sample-desc">{sample["description"]}</div>',
                unsafe_allow_html=True,
            )

    st.markdown(theme.upload_own_prompt(), unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 1, 1])
    with mid:
        if st.button("Upload your own spreadsheet instead", use_container_width=True):
            st.session_state.view = "app"
            st.rerun()

    st.markdown(theme.how_it_works(), unsafe_allow_html=True)
    st.markdown(theme.trust_badges(), unsafe_allow_html=True)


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


def prepare_cleaning_candidates(
    df: pd.DataFrame, profile: dict
) -> list[dict]:
    """Build review candidates from deterministic checks plus optional AI."""
    candidates = profile["cleaning_candidates"]

    # Cross-column checks: the LLM only proposes WHAT relationship
    # to check (from a fixed rule vocabulary, real column names
    # only); pandas evaluates it against the real data — the LLM
    # never asserts a violation itself. Skipped entirely if AI is
    # unavailable, since there's no generic way to guess which
    # columns relate to each other without that semantic step.
    rules = ai.propose_consistency_rules(AI_SETTINGS, profile)
    if rules:
        consistency_candidates = profiling.evaluate_consistency_rules(df, rules)
        if consistency_candidates:
            profile["issues"].extend(
                c["description"] for c in consistency_candidates
            )
            candidates = candidates + consistency_candidates

    # Only ask the LLM to decide on candidates with a real choice
    # — a single-option (always-leave-as-is) candidate has
    # nothing to pick between.
    decidable = [c for c in candidates if len(c["allowed_actions"]) > 1]
    ai_fixes = ai.review_cleaning_fixes(AI_SETTINGS, decidable)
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
    return candidates


ACTION_LABELS = {
    "treat_as_missing": "Treat as missing",
    "clip_to_valid_range": "Clip to valid range",
    "impute_invalid_with_median": "Replace invalid values with median",
    "scale_values": "Convert to the expected scale",
    "map_to_canonical": "Merge into the common value",
    "normalize_to_canonical": "Merge into the common format",
    "drop_duplicates": "Drop duplicate rows",
    "fill_mean": "Fill with mean",
    "fill_median": "Fill with median",
    "fill_mode": "Fill with most common value",
    "drop_rows": "Drop affected rows",
    "cap_to_bounds": "Cap to IQR bounds",
    "parse_day_first": "Parse as day-first (DD/MM/YYYY)",
    "parse_month_first": "Parse as month-first (MM/DD/YYYY)",
    "leave_as_is": "Leave as-is",
}

# Kinds shown together with a plain apply/reject checkbox-style row (safe,
# binary fixes). Everything else gets its own heading below.
QUICK_FIX_KINDS = (
    "duplicate_rows",
    "sentinel_missing",
    "typo",
    "formatting_variant",
)

KIND_HEADINGS = {
    "semantic_category_merge": "Semantic category merges",
    "mixed_type": "Mixed data types",
    "missing_numeric": "Missing numeric values",
    "missing_value": "Missing values",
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
            st.markdown(f"**{c['column'] or 'Dataset-wide'}**")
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


def _semantic_group_widget_key(candidates: list[dict]) -> str:
    first = candidates[0]
    canonical = first["detail"]["canonical_value"]
    members = [
        item["value"] for item in first["detail"].get("cluster_members", [])
    ]
    payload = "|".join([str(first["column"]), canonical, *members])
    return hashlib.md5(payload.encode("utf-8")).hexdigest()[:12]


def _formatting_group_widget_key(candidates: list[dict]) -> str:
    first = candidates[0]
    canonical = first["detail"]["canonical_value"]
    variants = sorted(c["detail"]["variant_value"] for c in candidates)
    payload = "|".join([str(first["column"]), canonical, *variants])
    return hashlib.md5(payload.encode("utf-8")).hexdigest()[:12]


def render_semantic_merge_group(candidates: list[dict]) -> None:
    """Render one semantic-alias cluster as a single review card."""
    first = candidates[0]
    canonical = first["detail"]["canonical_value"]
    group_key = _semantic_group_widget_key(candidates)
    recommended = [
        c for c in candidates if c["recommended_action"] == "map_to_canonical"
    ]
    statuses = {c.get("status", "pending") for c in candidates}
    if "confirm_reject" in statuses:
        group_status = "confirm_reject"
    elif statuses == {"applied"}:
        group_status = "applied"
    elif statuses == {"rejected"}:
        group_status = "rejected"
    else:
        group_status = "pending"

    def apply_group_recommendation() -> None:
        for cand in candidates:
            cand["action"] = cand["recommended_action"]
            cand["status"] = "applied"

    def reject_group_recommendation() -> None:
        for cand in candidates:
            cand["action"] = "leave_as_is"
            cand["status"] = "rejected"

    with st.container(border=True):
        cols = st.columns([2, 5, 1, 1])
        with cols[0]:
            st.markdown(f"**{first['column']}**")
        with cols[1]:
            aliases = ", ".join(
                f"{cand['detail']['variant_value']} ({cand['detail']['variant_count']})"
                for cand in candidates
            )
            st.write(
                f"Possible semantic aliases can be merged into **{canonical}**."
            )
            st.caption(f"Aliases in this cluster: {aliases}")
            if recommended:
                suggested = ", ".join(
                    cand["detail"]["variant_value"] for cand in recommended
                )
                st.caption(
                    f"🤖 Suggests merging into '{canonical}': {suggested}."
                )
                for cand in recommended:
                    st.caption(
                        f"• {cand['detail']['variant_value']}: {cand['reason']}"
                    )
            else:
                st.caption(
                    "🤖 No merge recommended automatically. Review the aliases manually."
                )

        if not recommended:
            with cols[2]:
                st.caption("No fix needed")
            return

        if group_status == "pending":
            with cols[2]:
                if st.button(
                    "Apply all",
                    key=f"apply_semantic_{group_key}",
                    use_container_width=True,
                ):
                    apply_group_recommendation()
                    st.rerun()
            with cols[3]:
                if st.button(
                    "Reject all",
                    key=f"reject_semantic_{group_key}",
                    use_container_width=True,
                ):
                    for cand in candidates:
                        cand["status"] = "confirm_reject"
                    st.rerun()
        elif group_status == "confirm_reject":
            with cols[1]:
                st.warning(
                    f"Leave all aliases in this cluster as-is instead of merging into '{canonical}'?"
                )
            with cols[2]:
                if st.button(
                    "Yes, reject",
                    key=f"confirm_reject_semantic_{group_key}",
                    type="primary",
                    use_container_width=True,
                ):
                    reject_group_recommendation()
                    st.rerun()
            with cols[3]:
                if st.button(
                    "Cancel",
                    key=f"cancel_reject_semantic_{group_key}",
                    use_container_width=True,
                ):
                    for cand in candidates:
                        cand["status"] = "pending"
                    st.rerun()
        elif group_status == "applied":
            with cols[2]:
                st.caption("✅ Applied")
        elif group_status == "rejected":
            with cols[2]:
                st.caption("↩ Left as-is")


def render_formatting_variant_group(candidates: list[dict]) -> None:
    """Render multiple formatting variants targeting the same canonical value."""
    first = candidates[0]
    canonical = first["detail"]["canonical_value"]
    group_key = _formatting_group_widget_key(candidates)
    recommended = [
        c for c in candidates
        if c["recommended_action"] == "normalize_to_canonical"
    ]
    statuses = {c.get("status", "pending") for c in candidates}
    if "confirm_reject" in statuses:
        group_status = "confirm_reject"
    elif statuses == {"applied"}:
        group_status = "applied"
    elif statuses == {"rejected"}:
        group_status = "rejected"
    else:
        group_status = "pending"

    def apply_group_recommendation() -> None:
        for cand in candidates:
            cand["action"] = cand["recommended_action"]
            cand["status"] = "applied"

    def reject_group_recommendation() -> None:
        for cand in candidates:
            cand["action"] = "leave_as_is"
            cand["status"] = "rejected"

    with st.container(border=True):
        cols = st.columns([2, 5, 1, 1])
        with cols[0]:
            st.markdown(f"**{first['column']}**")
        with cols[1]:
            variants = ", ".join(
                f"{cand['detail']['variant_value']} ({cand['detail']['variant_count']})"
                for cand in candidates
            )
            st.write(
                f"Formatting variants can be normalized into **{canonical}**."
            )
            st.caption(f"Variants in this cluster: {variants}")
            if recommended:
                st.caption(
                    f"🤖 Suggests: {ACTION_LABELS['normalize_to_canonical']} — "
                    f"{first['reason']}"
                )
            else:
                st.caption("🤖 No normalization recommended automatically.")

        if not recommended:
            with cols[2]:
                st.caption("No fix needed")
            return

        if group_status == "pending":
            with cols[2]:
                if st.button(
                    "Apply all",
                    key=f"apply_formatting_{group_key}",
                    use_container_width=True,
                ):
                    apply_group_recommendation()
                    st.rerun()
            with cols[3]:
                if st.button(
                    "Reject all",
                    key=f"reject_formatting_{group_key}",
                    use_container_width=True,
                ):
                    for cand in candidates:
                        cand["status"] = "confirm_reject"
                    st.rerun()
        elif group_status == "confirm_reject":
            with cols[1]:
                st.warning(
                    f"Leave all formatting variants in this cluster as-is instead of normalizing to '{canonical}'?"
                )
            with cols[2]:
                if st.button(
                    "Yes, reject",
                    key=f"confirm_reject_formatting_{group_key}",
                    type="primary",
                    use_container_width=True,
                ):
                    reject_group_recommendation()
                    st.rerun()
            with cols[3]:
                if st.button(
                    "Cancel",
                    key=f"cancel_reject_formatting_{group_key}",
                    use_container_width=True,
                ):
                    for cand in candidates:
                        cand["status"] = "pending"
                    st.rerun()
        elif group_status == "applied":
            with cols[2]:
                st.caption("✅ Applied")
        elif group_status == "rejected":
            with cols[2]:
                st.caption("↩ Left as-is")


def step_upload() -> None:
    st.markdown(theme.stepper(1), unsafe_allow_html=True)
    st.markdown(
        theme.page_header(
            "Step 1 of 3", "Upload your data",
            "Drop in a CSV or Excel file and we'll take it from there.",
        ),
        unsafe_allow_html=True,
    )

    _, center, _ = st.columns(UPLOAD_BOX_COLUMNS)

    with center:
        if st.session_state.df_raw is None:
            uploaded = st.file_uploader(
                "Choose a file", type=["csv", "xlsx"], label_visibility="collapsed"
            )
            if uploaded is not None:
                df = read_upload(uploaded)
                if df is not None:
                    st.session_state.df_raw = df
                    st.session_state._primary_upload_size = uploaded.size
                    st.session_state.is_sample_demo = None

        if st.session_state.df_raw is None:
            return

    df = st.session_state.df_raw
    merging = st.session_state.show_merge or st.session_state.df_right is not None

    # While a second table is being merged in, its preview (inside the
    # expander below) is the one table worth looking at — showing this one
    # too just doubles up the page for no reason.
    if not merging:
        st.success(f"Loaded **{len(df):,} rows × {len(df.columns)} columns**.")
        st.dataframe(df.head(config.MAX_SHEET_PREVIEW), use_container_width=True)

    with st.expander("🔗 Add another table (optional)", expanded=merging):
        render_merge_form(df)

    with st.container(border=True):
        st.markdown("**Add context for the summary**")
        render_context_editor()

    if not merging:
        btn_col, _ = st.columns([1, 3])
        with btn_col:
            if st.button("Continue to review →", type="primary",
                         use_container_width=True):
                try:
                    with st.spinner("Analyzing your data…"):
                        profile = profiling.profile_dataframe(df)
                        ai_review = ai.review_schema(AI_SETTINGS, profile)
                        schema_editor = build_schema_editor(profile, ai_review)
                        candidates = prepare_cleaning_candidates(df, profile)
                except Exception:
                    st.error(
                        "Something went wrong analyzing your data. Try again, "
                        "or start over with a different file."
                    )
                    return
                st.session_state.profile = profile
                st.session_state.ai_review = ai_review
                st.session_state.schema_editor = schema_editor
                st.session_state.cleaning_candidates = candidates
                st.session_state.step = 2
                st.rerun()


# --------------------------------------------------------------------------- #
# STEP 1 (inline) — Merge in a second table
# --------------------------------------------------------------------------- #
def _clear_merge_state() -> None:
    st.session_state.show_merge = False
    st.session_state.df_right = None
    st.session_state.merge_file_hash = None
    st.session_state.merge_key_suggestions = []
    for k in MERGE_WIDGET_KEYS:
        if k in st.session_state:
            del st.session_state[k]


def render_merge_form(df_left: pd.DataFrame) -> None:
    st.caption(
        "Bring in a second file and join it to your working data on a "
        "shared column."
    )

    if st.session_state.df_right is not None:
        if st.button("✕ Remove second table"):
            _clear_merge_state()
            st.rerun()

    _, center, _ = st.columns(UPLOAD_BOX_COLUMNS)
    with center:
        uploaded = st.file_uploader(
            "Second file to merge in", type=["csv", "xlsx"], key="merge_uploader"
        )
    if uploaded is None:
        return

    if not merge.check_combined_size(
        st.session_state._primary_upload_size, uploaded.size
    ):
        st.error(
            f"Combined size of both files exceeds {config.MAX_COMBINED_MB} MB "
            "— try a smaller second file."
        )
        return

    df_right = read_upload(uploaded, key_prefix="merge")
    if df_right is None:
        return
    st.session_state.show_merge = True
    st.session_state.df_right = df_right

    st.success(
        f"Loaded second table: **{len(df_right):,} rows × "
        f"{len(df_right.columns)} columns**."
    )

    suggestions = merge.suggest_join_keys(df_left, df_right)
    st.session_state.merge_key_suggestions = suggestions
    left_cols, right_cols = list(df_left.columns), list(df_right.columns)
    left_default, right_default = (
        (suggestions[0]["left"], suggestions[0]["right"]) if suggestions
        else (left_cols[0], right_cols[0])
    )

    col_l, col_r = st.columns(2)
    with col_l:
        left_key = st.selectbox(
            "Left key column (your working data)", left_cols,
            index=left_cols.index(left_default), key="merge_left_key_widget",
        )
    with col_r:
        right_key = st.selectbox(
            "Right key column (new table)", right_cols,
            index=right_cols.index(right_default), key="merge_right_key_widget",
        )

    if suggestions:
        # st.popover (not st.expander — expanders can't nest inside the
        # outer "Add another table" expander this form now lives in).
        with st.popover("Why these columns?"):
            for s in suggestions:
                tag = ("exact name match" if s["exact_name_match"]
                       else f"{s['overlap_pct']:.0%} value overlap")
                st.write(f"- **{s['left']}** ↔ **{s['right']}** ({tag})")

    join_type = st.radio(
        "Join type", ["inner", "left"], horizontal=True,
        key="merge_join_type_widget",
        help="Inner keeps only matched rows. Left keeps every row from your "
             "working data, filling unmatched columns with blanks.",
    )

    # Merged live, on every rerun of this form — the point is to always show
    # what confirming right now would produce, not a stale snapshot from the
    # last time a button was clicked.
    with st.spinner("Merging tables…"):
        try:
            merged, stats = merge.merge_frames(
                df_left, df_right, left_key, right_key, join_type
            )
        except pd.errors.MergeError:
            st.error(
                "We couldn't merge these tables — the key columns you "
                "picked don't look compatible. Try a different pair."
            )
            return
        except Exception:
            st.error(
                "Something went wrong while merging these tables. Try "
                "different key columns, or a different join type."
            )
            return

    st.markdown(f"**Merged preview** — {len(merged.columns)} columns")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(theme.kpi_card("Rows (yours)", f"{stats['rows_left']:,}"),
                    unsafe_allow_html=True)
    with c2:
        st.markdown(theme.kpi_card("Rows (new table)", f"{stats['rows_right']:,}"),
                    unsafe_allow_html=True)
    with c3:
        st.markdown(theme.kpi_card("Rows matched", f"{stats['rows_matched']:,}"),
                    unsafe_allow_html=True)
    with c4:
        st.markdown(theme.kpi_card("Rows unmatched", f"{stats['rows_unmatched']:,}"),
                    unsafe_allow_html=True)

    if stats["grew"]:
        st.warning(
            "This merge increased your row count — one or more keys "
            "matched multiple times on the other side (a many-to-many "
            "join). Double-check your key choice."
        )
    if stats["dtype_coerced"]:
        st.warning(
            "The key columns had different data types (e.g. text vs "
            "number) and were converted to match before merging. Review "
            "the preview below for accuracy."
        )

    st.dataframe(merged.head(config.MAX_SHEET_PREVIEW), use_container_width=True)

    if stats["rows_result"] == 0:
        st.warning(
            "This merge matched 0 rows — confirming now would give you an "
            "empty result. Double-check your key columns first."
        )

    if st.button("Confirm merge", type="primary", use_container_width=True):
        st.session_state.df_raw = merged
        st.session_state.is_sample_demo = None
        _clear_merge_state()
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
    render_sample_demo_banner()

    review = st.session_state.ai_review
    if review and review.get("overview"):
        st.info(f"🤖 {review['overview']}")

    with st.expander("📝 Dataset context", expanded=bool(current_summary_context())):
        st.caption(
            "This context frames the plain-language narrative, but never "
            "changes the underlying data."
        )
        render_context_editor()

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
            quick_other = [c for c in quick if c["kind"] != "formatting_variant"]
            for c in quick_other:
                render_cleaning_row(c)

            formatting_candidates = [
                c for c in quick if c["kind"] == "formatting_variant"
            ]
            formatting_groups: dict[str, list[dict]] = {}
            for c in formatting_candidates:
                key = f"{c['column']}::{c['detail']['canonical_value']}"
                formatting_groups.setdefault(key, []).append(c)
            for grouped_candidates in formatting_groups.values():
                render_formatting_variant_group(grouped_candidates)

            for kind, heading in KIND_HEADINGS.items():
                kind_candidates = [c for c in candidates if c["kind"] == kind]
                if not kind_candidates:
                    continue
                st.markdown(f"**{heading}**")
                if kind == "semantic_category_merge":
                    groups: dict[str, list[dict]] = {}
                    for c in kind_candidates:
                        groups.setdefault(_semantic_group_widget_key([c]), []).append(c)
                    for grouped_candidates in groups.values():
                        render_semantic_merge_group(grouped_candidates)
                else:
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
            duplicate_labels = profiling.duplicate_schema_labels(schema)
            if duplicate_labels:
                shown = ", ".join(f"'{label}'" for label in duplicate_labels)
                st.error(
                    "Display labels must be unique before building the "
                    f"dashboard. Rename: {shown}."
                )
                return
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
                stats = profiling.compute_summary_stats(df_final, types)

                # Heuristic candidates, validated against the real frame.
                specs = [
                    s for s in charts.candidate_charts(df_final, types)
                    if charts.validate_spec(s, df_final)
                ]
                specs = charts.storyline_order(
                    specs,
                    stats,
                    context=current_summary_context(),
                    chart_count=config.DEFAULT_CHART_COUNT,
                )

                # AI ranking layer (optional): re-order/re-title picks.
                picks = ai.rank_charts(
                    AI_SETTINGS,
                    specs,
                    types,
                    context=current_summary_context(),
                    stats=stats,
                )
                if picks:
                    by_id = {s["id"]: s for s in specs}
                    ordered, seen = [], set()
                    for p in picks:
                        spec = dict(by_id[p["id"]])
                        if p["title"]:
                            spec["title"] = p["title"]
                        if p.get("subtitle"):
                            spec["story_subtitle"] = p["subtitle"]
                        if p.get("story_role"):
                            spec["story_role"] = p["story_role"]
                        ordered.append(spec)
                        seen.add(p["id"])
                    ordered += [s for s in specs if s["id"] not in seen]
                    specs = ordered
                visible = [s["id"] for s in specs[: config.DEFAULT_CHART_COUNT]]

                # Summary: AI narration of pandas-computed stats, or template.
                st.session_state.stats = stats
                st.session_state.summary_cache = {}
                store_base_summary(stats)

                st.session_state.df_final = df_final
                st.session_state.chart_specs = specs
                st.session_state.visible_charts = visible
                st.session_state.custom_kpis = []
                st.session_state.types = types
                st.session_state.chat_history = []
                st.session_state.filters = []
                st.session_state.hidden_kpis = []
                st.session_state.dash_undo = None
                st.session_state.approved_state = {
                    "chart_specs": copy.deepcopy(specs),
                    "visible_charts": list(visible),
                }
                # New dashboard → drop any toggle state from a previous one.
                for k in [k for k in st.session_state if k.startswith("toggle_")]:
                    del st.session_state[k]
            st.session_state.step = 3
            st.rerun()


# --------------------------------------------------------------------------- #
# STEP 3 — Dashboard
# --------------------------------------------------------------------------- #
def current_types(df: pd.DataFrame) -> dict[str, str]:
    """Approved schema types; derived from dtypes if state predates them."""
    if st.session_state.types:
        return st.session_state.types
    out = {}
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            out[c] = "date"
        elif pd.api.types.is_numeric_dtype(df[c]):
            out[c] = "number"
        else:
            out[c] = "category"
    return out


def dashboard_config(kpis: list[dict], specs: list[dict]) -> list[dict]:
    """Compact description of what's on screen, sent to the assistant."""
    elements = [{"id": k["id"], "kind": "scorecard", "title": k["label"],
                 "visible": st.session_state.get(f"toggle_{k['id']}", True)}
                for k in kpis]
    elements += [{"id": s["id"], "kind": "chart", "type": s["type"],
                  "x": s.get("x"), "y": s.get("y"), "title": s["title"],
                  "agg": s.get("agg"), "bin_count": s.get("bin_count"),
                  "sort": s.get("sort"), "top_n": s.get("top_n"),
                  "orientation": s.get("orientation"),
                  "time_grain": s.get("time_grain"),
                  "visible": s["id"] in st.session_state.visible_charts}
                 for s in specs]
    return elements


def apply_chat_create(df: pd.DataFrame, spec: dict) -> str | None:
    """Apply a validated create-spec from the assistant.

    Returns None on success, or a user-facing failure message. Chart specs
    pass the exact same charts.validate_spec gate as every other chart.
    """
    if spec["kind"] == "scorecard":
        st.session_state.custom_kpi_count += 1
        st.session_state.custom_kpis.append({
            "id": f"kpi_custom_{st.session_state.custom_kpi_count}",
            "column": spec["column"], "agg": spec["agg"],
            "label": spec["label"]
            or f"{spec['agg'].title()} {spec['column']}",
        })
        return None

    chart = {"id": f"custom_{st.session_state.custom_chart_count + 1}",
             "type": spec["type"], "x": spec["x"], "y": spec["y"],
             "agg": spec["agg"],
             "title": spec["title"]
             or (f"{spec['y']} by {spec['x']}" if spec["y"]
                 else f"Distribution of {spec['x']}")}
    for key in ("bin_count", "sort", "top_n", "orientation", "time_grain"):
        if spec.get(key) is not None:
            chart[key] = spec.get(key)
    if not charts.validate_spec(chart, df):
        return (
            charts.spec_failure_reason(chart, df)
            or "I couldn't build that chart with this data."
        )
    st.session_state.custom_chart_count += 1
    st.session_state.chart_specs.append(chart)
    st.session_state.visible_charts.append(chart["id"])
    return None


def _dash_snapshot() -> dict:
    return {
        "chart_specs": copy.deepcopy(st.session_state.chart_specs),
        "visible_charts": list(st.session_state.visible_charts),
        "custom_kpis": copy.deepcopy(st.session_state.custom_kpis),
        "filters": copy.deepcopy(st.session_state.filters),
        "hidden_kpis": list(st.session_state.hidden_kpis),
    }


def _dash_restore(snap: dict) -> None:
    st.session_state.chart_specs = snap["chart_specs"]
    st.session_state.visible_charts = snap["visible_charts"]
    st.session_state.custom_kpis = snap["custom_kpis"]
    st.session_state.filters = snap["filters"]
    st.session_state.hidden_kpis = snap.get("hidden_kpis", [])


def apply_chat_turn(df_full: pd.DataFrame, df_view: pd.DataFrame,
                    turn: dict) -> str:
    """Apply one validated assistant turn. Returns the chat reply.

    Mutating intents snapshot state first (one-level undo). Every path
    returns a message — silent failures are prohibited.
    """
    intent, spec = turn["intent"], turn["spec"]
    reply = turn["message"]

    if intent in ("clarify", "refuse"):
        return reply

    if intent == "undo":
        snap = st.session_state.dash_undo
        if snap is None:
            return "There's nothing to undo yet."
        _dash_restore(snap)
        st.session_state.dash_undo = None
        return reply

    if intent == "answer_question":
        # Questions respect the current filtered view, plus their own filters.
        result = views.run_query(df_view, spec)
        if result is None:
            cols = ", ".join(df_full.columns)
            return (f"I couldn't compute that from this data. "
                    f"Available columns: {cols}.")
        return reply + "\n" + views.format_answer(spec, result, theme.compact)

    # ---- mutating intents below: snapshot for undo -------------------------
    snap = _dash_snapshot()

    if intent == "filter":
        if not views.validate_filter(spec, df_full):
            return ("That filter doesn't match the data. Available columns: "
                    + ", ".join(df_full.columns) + ".")
        existing = st.session_state.filters
        if spec in existing:
            return "That filter is already active."
        replaced = any(f.get("column") == spec["column"] for f in existing)
        st.session_state.filters = [
            f for f in existing if f.get("column") != spec["column"]
        ]
        st.session_state.filters.append(spec)
        st.session_state.dash_undo = snap
        remaining = len(views.apply_filters(df_full, st.session_state.filters))
        if remaining == 0:
            reply += " Heads up: no rows match the active filters."
        elif replaced and "updated" not in reply.lower():
            reply = f"Updated the filter on {spec['column']}."
        return reply

    if intent == "reset":
        if spec["what"] == "filters":
            st.session_state.filters = []
            st.session_state.dash_undo = snap
            return reply
        approved = st.session_state.approved_state
        if approved is None:
            return "I don't have an approved state to reset to."
        st.session_state.chart_specs = copy.deepcopy(approved["chart_specs"])
        st.session_state.visible_charts = list(approved["visible_charts"])
        st.session_state.custom_kpis = []
        st.session_state.filters = []
        st.session_state.hidden_kpis = []
        for k in [k for k in st.session_state if k.startswith("toggle_")]:
            del st.session_state[k]
        st.session_state.dash_undo = snap
        return reply

    if intent == "remove":
        target = spec["target_id"]
        st.session_state[f"toggle_{target}"] = False
        if target.startswith("kpi"):
            if target not in st.session_state.hidden_kpis:
                st.session_state.hidden_kpis.append(target)
        elif target in st.session_state.visible_charts:
            st.session_state.visible_charts.remove(target)
        st.session_state.dash_undo = snap
        return reply

    if intent == "show":
        target = spec["target_id"]
        st.session_state[f"toggle_{target}"] = True
        if target.startswith("kpi"):
            st.session_state.hidden_kpis = [
                k for k in st.session_state.hidden_kpis if k != target
            ]
        elif target not in st.session_state.visible_charts:
            st.session_state.visible_charts.append(target)
        st.session_state.dash_undo = snap
        return reply

    if intent == "modify":
        target = spec["target_id"]
        for i, chart in enumerate(st.session_state.chart_specs):
            if chart["id"] == target:
                candidate = {**chart, **spec["changes"], "id": target}
                if not charts.validate_spec(candidate, df_full):
                    return (
                        charts.spec_failure_reason(candidate, df_full)
                        or "That change isn't possible with this data."
                    )
                st.session_state.chart_specs[i] = candidate
                st.session_state.dash_undo = snap
                return reply
        return "I couldn't find that chart — it may be a scorecard, which I can't modify yet."

    if intent == "create":
        failure = apply_chat_create(df_full, spec)
        if failure:
            return failure
        st.session_state.dash_undo = snap
        return reply

    return reply


def render_interpretation(df: pd.DataFrame, spec: dict) -> None:
    """On-demand AI description under a chart. Cached per chart + filter
    state + dataset context so re-clicks are free and the text can't
    outlive the view or context it describes. Closable; reopening a closed
    one comes from the cache. Hidden entirely without an API key."""
    if not AI_ON:
        return
    context = current_summary_context()
    cache_key = json.dumps([spec, st.session_state.filters, context],
                           sort_keys=True, default=str)
    cached = st.session_state.interpretations.get(cache_key)
    hidden = cache_key in st.session_state.interp_hidden

    if cached and not hidden:
        pill = "AI" if cached["is_ai"] else "Data"
        text_col, close_col = st.columns([11, 1])
        with text_col:
            st.markdown(
                f'<div class="chart-interpret">'
                f'<span class="summary-pill">{pill}</span> {cached["text"]}</div>',
                unsafe_allow_html=True,
            )
        with close_col:
            if st.button("✕", key=f"interp_close_{spec['id']}",
                         help="Hide this interpretation"):
                st.session_state.interp_hidden.append(cache_key)
                st.rerun()
        return

    if st.button("✦ Interpret", key=f"interpret_{spec['id']}"):
        if cached:  # was closed — reopen from cache, no new AI call
            st.session_state.interp_hidden.remove(cache_key)
            st.rerun()
        with st.spinner("Reading the chart…"):
            data = charts.chart_data_summary(df, spec)
            text = ai.interpret_chart(AI_SETTINGS, spec["title"], data,
                                      context=context)
            is_ai = text is not None
            if not text and data:  # AI unavailable/failed — describe it anyway
                text = ai.fallback_chart_interpretation(data)
        if text:
            st.session_state.interpretations[cache_key] = {
                "text": text, "is_ai": is_ai,
            }
            st.rerun()
        else:
            st.caption("Couldn't interpret this chart right now — try again "
                       "in a moment.")


def assistant_chat(df_full: pd.DataFrame, df_view: pd.DataFrame,
                   kpis: list[dict], specs: list[dict]) -> None:
    """Sidebar chat panel. Hidden without an API key (chat is additive:
    filters also have chips, elements have toggles and forms)."""
    if not AI_ON:
        return
    with st.sidebar:
        st.subheader("Assistant")
        history = st.session_state.chat_history
        if not history:
            st.caption('Try: "bar chart of revenue by region" · "only show '
                       '2026" · "which region grew fastest?" · "undo that"')
        for msg in history[-12:]:
            role = "user" if msg["role"] == "user" else "ai"
            content = msg["content"].replace("\n", "<br>")
            st.markdown(
                f'<div class="chat-msg {role}">{content}</div>',
                unsafe_allow_html=True,
            )
        with st.form("chat_form", clear_on_submit=True):
            text = st.text_input("Message", key="chat_input_text",
                                 label_visibility="collapsed",
                                 placeholder="Add, filter, change or ask…")
            sent = st.form_submit_button("Send", use_container_width=True)
    if not (sent and text.strip()):
        return

    history.append({"role": "user", "content": text.strip()})
    with st.spinner("Thinking…"):
        turn = ai.assistant_turn(
            AI_SETTINGS, text, current_types(df_full),
            dashboard_config(kpis, specs),
            st.session_state.filters, history[:-1],
            identifiers=profiling.identifier_columns(df_full),
        )
    reply = apply_chat_turn(df_full, df_view, turn)
    history.append({"role": "assistant", "content": reply})
    st.rerun()


KPI_AGGS = {"count": lambda s: s.notna().sum(), "sum": pd.Series.sum,
            "average": pd.Series.mean, "median": pd.Series.median,
            "min": pd.Series.min, "max": pd.Series.max}


def add_scorecard_form(df: pd.DataFrame) -> None:
    """Inline form (inside the Edit dashboard expander): add one scorecard."""
    st.markdown("**➕ Add a scorecard**")
    ids = profiling.identifier_columns(df)
    col = st.selectbox("Column", list(df.columns), key="add_kpi_col")
    # Sum/average/etc. only make sense for a real numeric measure. Identifiers
    # and non-numeric columns can only be counted.
    if pd.api.types.is_numeric_dtype(df[col]) and col not in ids:
        agg_choices = sorted(KPI_AGGS)
    else:
        agg_choices = ["count"]
    agg = st.selectbox("Value", agg_choices, key="add_kpi_agg")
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
    col = df[spec["column"]]
    # Count works on any column (including identifiers) and counts non-null
    # records — computed on the raw column, not a numeric coercion.
    if spec["agg"] == "count":
        value_str = theme.compact(float(col.notna().sum()))
        return {
            "id": spec["id"], "label": spec["label"],
            "html": theme.kpi_card(spec["label"], value_str,
                                   "count of records", "flat", "rows"),
        }
    # Backstop: a stale spec may still point an additive aggregate at an
    # identifier. Summing/averaging an ID is meaningless, so fall back to a
    # non-null record count instead of a misleading number.
    if (spec["agg"] in ("sum", "average", "median")
            and profiling.is_identifier_column(col)):
        value_str = theme.compact(float(col.notna().sum()))
        return {
            "id": spec["id"], "label": spec["label"],
            "html": theme.kpi_card(spec["label"], value_str,
                                   "count of records", "flat", "rows"),
        }
    series = pd.to_numeric(col, errors="coerce")
    value = KPI_AGGS[spec["agg"]](series)
    value_str = "—" if pd.isna(value) else theme.compact(float(value))
    icon = "sum" if spec["agg"] == "sum" else "avg"
    return {
        "id": spec["id"], "label": spec["label"],
        "html": theme.kpi_card(spec["label"], value_str,
                               "", "flat", icon),
    }


def add_chart_form(df: pd.DataFrame) -> None:
    """Inline form (inside the Edit dashboard expander): add one chart."""
    st.markdown("**➕ Add a chart**")
    ids = profiling.identifier_columns(df)
    kind = st.selectbox("Chart type", sorted(charts.VALID_CHART_TYPES))
    x = st.selectbox("X axis", list(df.columns), key="add_x")
    y = agg = None
    if kind in ("line", "bar", "scatter"):
        # Identifiers aren't measurable quantities, so keep them out of the
        # y-axis (the summed/plotted value).
        y_choices = [c for c in df.columns if c not in ids]
        y = st.selectbox("Y axis", y_choices, key="add_y")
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


_FILTER_OP_LABELS = {
    "is": "equals", "is not": "not_equals",
    "is one of (comma-separated)": "in",
    "is not one of (comma-separated)": "not_in",
    "greater than": "greater_than", "less than": "less_than",
}


def add_filter_form(df_full: pd.DataFrame) -> None:
    """Inline form: add a global filter by hand — the manual counterpart
    of the chat's filter intent, so filtering never requires AI."""
    st.markdown("**➕ Add a filter**")
    col = st.selectbox("Column", list(df_full.columns), key="add_filter_col")
    op_label = st.selectbox("Condition", list(_FILTER_OP_LABELS),
                            key="add_filter_op")
    raw = st.text_input("Value", key="add_filter_value",
                        placeholder="e.g. 2026 or North")
    if st.button("Apply filter", use_container_width=True,
                 key="add_filter_btn"):
        op = _FILTER_OP_LABELS[op_label]
        value = ([v.strip() for v in raw.split(",") if v.strip()]
                 if op in ("in", "not_in") else raw.strip())
        spec = {"column": col, "op": op, "value": value}
        if views.validate_filter(spec, df_full):
            st.session_state.filters.append(spec)
            st.rerun()
        else:
            st.error("Please enter a value for the filter.")
    if st.session_state.filters:
        if st.button(f"Clear all filters ({len(st.session_state.filters)})",
                     use_container_width=True, key="clear_filters_btn"):
            st.session_state.filters = []
            st.rerun()


def build_kpis(stats: dict) -> list[dict]:
    """Turn the pandas-computed stats into up to 4 KPI cards.

    Each card is {"id", "label", "html"} — id/label are used by the
    sidebar toggles, html is the rendered card.
    """
    cards = [{
        "id": "kpi_rows", "label": "Rows analyzed",
        "html": theme.kpi_card("Rows analyzed", f"{stats['row_count']:,}",
                               "", "flat", "rows"),
    }]

    numeric = stats.get("numeric", {})
    if numeric:
        primary, s = next(iter(numeric.items()))
        cards.append({
            "id": "kpi_total", "label": f"Total {primary}",
            "html": theme.kpi_card(f"Total {primary}", theme.compact(s["sum"]),
                                   "", "flat", "sum"),
        })
        cards.append({
            "id": "kpi_avg", "label": f"Average {primary}",
            "html": theme.kpi_card(f"Average {primary}", theme.compact(s["mean"]),
                                   "", "flat", "avg"),
        })

    categories = stats.get("categories", {})
    if categories:
        col, top = next(iter(categories.items()))
        leader, share = next(iter(top.items()))
        cards.append({
            "id": "kpi_top", "label": f"Top {col}",
            "html": theme.kpi_card(f"Top {col}", leader,
                                   "", "flat", "tag"),
        })
    return cards[:4]


def step_dashboard() -> None:
    df_full = st.session_state.df_final
    specs = st.session_state.chart_specs

    # --- filtered view: everything below renders from df ---
    active = [f for f in st.session_state.filters
              if views.validate_filter(f, df_full)]
    df = views.apply_filters(df_full, active) if active else df_full

    st.markdown(theme.stepper(3), unsafe_allow_html=True)
    st.markdown(
        theme.page_header("Step 3 of 3", "Your dashboard"),
        unsafe_allow_html=True,
    )
    render_sample_demo_banner()

    # --- filter chips (visible, individually removable — never hidden state)
    if active:
        chip_cols = st.columns([2.2] * len(active) + [10 - 2.2 * len(active)]
                               if len(active) < 4 else [1] * len(active))
        removed = None
        for i, f in enumerate(active):
            with chip_cols[min(i, len(chip_cols) - 1)]:
                if st.button(f"✕ {views.filter_label(f)}", key=f"chip_{i}",
                             use_container_width=True):
                    removed = f
        if removed is not None:
            st.session_state.filters = [f for f in st.session_state.filters
                                        if f != removed]
            st.rerun()
        st.caption(f"Filtered: {len(df):,} of {len(df_full):,} rows — "
                   "all scorecards, charts and the summary reflect this view.")
        if df.empty:
            st.warning("No rows match the active filters. Remove a chip "
                       "above or ask the assistant to clear filters.")
    st.write("")

    # --- stats: stored ones normally; recomputed from the view when filtered
    if active and not df.empty:
        view_stats = profiling.compute_summary_stats(df, current_types(df_full))
    elif active:
        view_stats = {"row_count": 0, "column_count": len(df_full.columns)}
    else:
        view_stats = st.session_state.stats or {"row_count": len(df),
                                                "column_count": len(df.columns)}

    # --- KPI card row (built-in + custom, only those toggled on) ---
    kpis = build_kpis(view_stats)
    kpis += [card for spec in st.session_state.custom_kpis
             if (card := build_custom_kpi(df, spec)) is not None]
    for kpi in kpis:
        key = f"toggle_{kpi['id']}"
        if key not in st.session_state:
            # Durable source of truth: hidden_kpis survives chat reruns,
            # which drop un-instantiated widget keys.
            st.session_state[key] = kpi["id"] not in st.session_state.hidden_kpis
    visible_kpis = [k for k in kpis if st.session_state[f"toggle_{k['id']}"]]
    for i in range(0, len(visible_kpis), 4):
        row = visible_kpis[i:i + 4]
        for col, kpi in zip(st.columns(len(row)), row):
            with col:
                st.markdown(kpi["html"], unsafe_allow_html=True)

    with st.expander("📝 Dataset context", expanded=False):
        st.caption(
            "Update the business context behind the narrative. Refresh to "
            "apply changes to the saved full-dataset summary."
        )
        render_context_editor()
        if (
            not active
            and summary_context_signature(current_summary_context())
            != (st.session_state.summary_context_applied or "")
        ):
            st.warning(
                "The context has changed. Refresh the narrative to apply it to "
                "the stored dashboard summary."
            )
            if st.button("Refresh narrative with this context",
                         use_container_width=True):
                st.session_state.summary_cache = {}
                store_base_summary(
                    st.session_state.stats
                    or {"row_count": len(df_full), "column_count": len(df_full.columns)}
                )
                st.rerun()

    # --- "In plain language" summary card ---
    if active:
        if df.empty:
            st.markdown(
                theme.summary_card("No rows match the active filters.", False),
                unsafe_allow_html=True,
            )
        else:
            context = current_summary_context()
            cache_key = filtered_summary_key(
                active, context
            )
            cached = st.session_state.summary_cache.get(cache_key)
            if cached is None:
                text, is_ai = build_summary_text(
                    view_stats, context
                )
                cached = {"text": text, "is_ai": is_ai}
                st.session_state.summary_cache[cache_key] = cached
            st.markdown(
                theme.summary_card(cached["text"], cached["is_ai"]),
                unsafe_allow_html=True,
            )
        st.caption("Summary recomputed for the filtered view.")
    else:
        st.markdown(
            theme.summary_card(st.session_state.summary_text,
                               st.session_state.summary_is_ai),
            unsafe_allow_html=True,
        )
        if st.session_state.summary_context_applied:
            st.caption("Narrative framed using your dataset context.")
        if not st.session_state.summary_is_ai and AI_ON is False:
            st.caption("Add a Groq API key to get a richer, AI-written summary.")

    # --- Sidebar: edit dashboard ---
    # Same single-source-of-truth pattern for all toggles: the widget key is
    # seeded once and never combined with a changing `value=` default, which
    # would swallow clicks (the "click twice" bug).
    assistant_chat(df_full, df, kpis, specs)

    # Manual controls: collapsed when the assistant is available, expanded
    # otherwise (then it's the primary interface). Everything the chat can
    # change stays visible and reversible here — chat is additive, never
    # the only path.
    with st.sidebar, st.expander("🎛 Edit dashboard", expanded=not AI_ON):
        st.caption("Scorecards")
        for kpi in kpis:
            shown = st.checkbox(kpi["label"], key=f"toggle_{kpi['id']}")
            if shown and kpi["id"] in st.session_state.hidden_kpis:
                st.session_state.hidden_kpis.remove(kpi["id"])
            elif not shown and kpi["id"] not in st.session_state.hidden_kpis:
                st.session_state.hidden_kpis.append(kpi["id"])
        add_scorecard_form(df)
        st.divider()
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
        st.divider()
        st.caption("Filters")
        add_filter_form(df_full)

    # --- Chart grid ---
    if df.empty:
        return  # filtered to nothing; warning already shown above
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
                    continue
                render_interpretation(df, spec)

    with st.expander("View approved data"):
        st.dataframe(df, use_container_width=True)


# --------------------------------------------------------------------------- #
# Router
# --------------------------------------------------------------------------- #
if st.session_state.view == "landing":
    render_landing()
elif st.session_state.step == 1:
    step_upload()
elif st.session_state.step == 2:
    step_review()
else:
    step_dashboard()
