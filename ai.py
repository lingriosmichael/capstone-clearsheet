"""AI enhancement layer (Groq). Pure Python — no Streamlit.

Design rules enforced here:
  * The LLM never computes numbers; it receives pandas-computed facts
    (profiles, stats, chart candidates) and returns language or rankings.
  * Every structured response is strict JSON, parsed defensively and
    validated by the caller against the real DataFrame.
  * Every public function has a deterministic fallback, so a missing key
    or a failed call degrades gracefully instead of crashing.
"""

from __future__ import annotations

import json
import re
import sys
import threading
from dataclasses import dataclass
from datetime import date

from config import (
    AI_MAX_RETRIES,
    AI_MODELS,
    AI_TIMEOUT_SECONDS,
    DEFAULT_CHART_COUNT,
    FINAL_TYPES,
)
from providers import ChatResult, build_provider

_JSON_FENCE_RE = re.compile(r"```(?:json)?|```", re.IGNORECASE)


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AISettings:
    """Everything ai.py needs to reach the configured LLM provider. Built once
    in app.py (the only place allowed to read st.secrets) and threaded through
    every public function here, the same way a bare api_key used to be."""
    api_key: str | None
    provider: str

    @property
    def available(self) -> bool:
        return bool(self.api_key and self.api_key.strip())


# --------------------------------------------------------------------------- #
# Rate-limit telemetry
#
# Every provider returns its daily request budget and reset countdown in
# response headers (providers.py normalizes this per-vendor). We snapshot the
# most recent one per provider here and expose it to app.py, which renders the
# sidebar capacity bar. This module never imports Streamlit, so the data
# crosses the boundary as a plain dict + a drainable token counter rather than
# by writing session state directly.
#
# Streamlit runs each session's script in its own thread, so these globals are
# shared across concurrent users of one process. _LAST_QUOTA is keyed by
# provider name and org-scoped by design (a provider's limit is per-org, not
# per-session) so cross-session visibility within the same provider is
# expected — but the provider itself is a per-session runtime choice (see
# app.py's sidebar selector), so one vendor's snapshot must never bleed into
# another's. _PENDING_TOKENS is protected by a lock purely to avoid a lost
# update if two sessions call _capture_quota at the same instant.
# --------------------------------------------------------------------------- #
_LAST_QUOTA: dict[str, dict] = {}  # provider -> snapshot from its most recent response
_PENDING_TOKENS = 0                # tokens billed since the last drain (see app.py)
_TOKENS_LOCK = threading.Lock()


def last_quota(provider: str) -> dict | None:
    """Rate-limit snapshot from the most recent call to this provider, or
    None if no call to it has happened yet this process. Org-scoped and
    point-in-time."""
    return _LAST_QUOTA.get(provider)


def drain_pending_tokens() -> int:
    """Tokens billed since the last drain; resets to 0. app.py calls this once
    per rerun to accumulate a session estimate, so each call is counted once."""
    global _PENDING_TOKENS
    with _TOKENS_LOCK:
        n, _PENDING_TOKENS = _PENDING_TOKENS, 0
    return n


def _capture_quota(provider: str, result: ChatResult) -> None:
    """Read token usage + rate-limit snapshot off a ChatResult. Never raises:
    telemetry must not break an otherwise-working AI call."""
    global _PENDING_TOKENS
    try:
        if result.used_tokens:
            with _TOKENS_LOCK:
                _PENDING_TOKENS += result.used_tokens
        if result.quota:
            _LAST_QUOTA[provider] = result.quota
    except Exception as e:
        print(f"[AI DEBUG] quota capture failed: {type(e).__name__}: {e}",
              file=sys.stderr)


def _chat(settings: AISettings, system: str, user: str,
          json_mode: bool = False) -> str | None:
    """One chat completion; returns raw text or None on any failure.

    json_mode uses the provider's native JSON output mode (guaranteed
    syntactically valid JSON); if the model rejects that parameter, we
    silently fall back to a plain call so nothing new can break.
    """
    try:
        provider = build_provider(settings.provider, settings.api_key,
                                   AI_TIMEOUT_SECONDS)
        model = AI_MODELS[settings.provider]
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        if json_mode:
            try:
                result = provider.chat(model, messages, json_mode=True)
                _capture_quota(settings.provider, result)
                return result.text
            except Exception as e:
                print(f"[AI DEBUG] json-mode call failed: "
                      f"{type(e).__name__}: {e}", file=sys.stderr)
        result = provider.chat(model, messages)
        _capture_quota(settings.provider, result)
        return result.text
    except Exception as e:
        print(f"[AI DEBUG] chat call failed: {type(e).__name__}: {e}",
              file=sys.stderr)
        return None


def _extract_json(raw: str) -> dict | list | None:
    """Parse JSON out of a model reply, tolerating fences and prose
    wrappers ('Here is the JSON: {...}')."""
    cleaned = _JSON_FENCE_RE.sub("", raw).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start, end = cleaned.find(open_ch), cleaned.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start:end + 1])
            except json.JSONDecodeError:
                continue
    return None


def _chat_json(settings: AISettings, system: str, user: str) -> dict | list | None:
    """Chat expecting strict JSON. JSON mode + tolerant parsing, retries
    once, else None."""
    for _ in range(1 + AI_MAX_RETRIES):
        raw = _chat(settings, system, user, json_mode=True)
        if raw is None:
            continue
        result = _extract_json(raw)
        if result is not None:
            return result
        print(f"[AI DEBUG] unparseable JSON reply (first 300 chars): "
              f"{raw[:300]!r}", file=sys.stderr)
    return None


# --------------------------------------------------------------------------- #
# 1) Schema review — explanations + suggested labels/types
# --------------------------------------------------------------------------- #
_SCHEMA_SYSTEM = (
    "You are a data analyst helping a non-technical business user understand "
    "their spreadsheet. Respond ONLY with valid JSON, no prose, no markdown "
    "fences. Schema: {\"overview\": string (2-3 friendly sentences about the "
    "dataset and any quality issues, no jargon), \"columns\": [{\"name\": "
    "string (must exactly match a provided column name), \"label\": string "
    "(short human-friendly display name), \"type\": string (one of "
    + json.dumps(FINAL_TYPES)
    + "), \"note\": string (one plain-language sentence, empty if nothing "
    "useful to say)}]}."
)


def review_schema(settings: AISettings, profile: dict) -> dict | None:
    """LLM commentary on the pandas profile. Returns validated dict or None."""
    if not settings.available:
        return None
    payload = {
        "row_count": profile["row_count"],
        "columns": [
            {k: c[k] for k in
             ("name", "inferred_type", "missing_pct", "unique_count", "sample_values")}
            for c in profile["columns"]
        ],
        "issues": profile["issues"],
        "sample_rows": profile["sample_rows"],
    }
    result = _chat_json(settings, _SCHEMA_SYSTEM, json.dumps(payload))
    if not isinstance(result, dict):
        return None

    valid_names = {c["name"] for c in profile["columns"]}
    columns = []
    for item in result.get("columns", []):
        if not isinstance(item, dict) or item.get("name") not in valid_names:
            continue  # hallucinated column -> discard
        columns.append(
            {
                "name": item["name"],
                "label": str(item.get("label") or item["name"])[:60],
                "type": item.get("type")
                if item.get("type") in FINAL_TYPES
                else None,
                "note": str(item.get("note") or "")[:200],
            }
        )
    overview = str(result.get("overview") or "").strip()
    if not columns and not overview:
        return None
    return {"overview": overview, "columns": columns}


# --------------------------------------------------------------------------- #
# 2) Chart ranking — pick and title the most relevant candidates
# --------------------------------------------------------------------------- #
_RANK_SYSTEM = (
    "You are a BI expert choosing dashboard charts for a business audience. "
    "You are given candidate chart specs. Respond ONLY with valid JSON, no "
    "prose, no fences. Schema: {\"selected\": [{\"id\": string (must exactly "
    "match a candidate id), \"title\": string (short, business-friendly chart "
    "title)}]}. Pick the "
    f"{DEFAULT_CHART_COUNT} most decision-relevant charts, best first."
)


def rank_charts(
    settings: AISettings, candidates: list[dict], types: dict[str, str]
) -> list[dict] | None:
    """Return [{'id', 'title'}] for the AI's picks, or None for fallback."""
    if not settings.available or not candidates:
        return None
    payload = {"column_types": types, "candidates": candidates}
    result = _chat_json(settings, _RANK_SYSTEM, json.dumps(payload))
    if not isinstance(result, dict):
        return None

    valid_ids = {c["id"] for c in candidates}
    picks = []
    for item in result.get("selected", []):
        if isinstance(item, dict) and item.get("id") in valid_ids:
            picks.append(
                {"id": item["id"], "title": str(item.get("title") or "")[:80]}
            )
    return picks[:DEFAULT_CHART_COUNT] or None


# --------------------------------------------------------------------------- #
# 3) Business summary — narrate pandas-computed stats
# --------------------------------------------------------------------------- #
_SUMMARY_SYSTEM = (
    "You are a strong business storyteller writing for a non-technical "
    "audience. You receive statistics computed programmatically from the "
    "user's data, plus optional business context supplied by the user. The "
    "context may include what the dataset is about, what business question the "
    "summary should help answer, what to focus on, and extra narrative notes. "
    "Write 110-160 words of plain-language narrative prose. Lead with the "
    "single most important takeaway, then explain the most relevant pattern or "
    "imbalance, then close with why that matters in business terms. Use the "
    "context to choose emphasis and language, but never as factual evidence. "
    "Use ONLY the computed facts provided for claims, numbers, and "
    "comparisons. Prefer a few high-signal numbers over a long metric list. "
    "Avoid technical phrasing such as 'dataset', 'records', 'variables', "
    "'mean', 'median', 'standard deviation', or methodology commentary unless "
    "there is no clearer plain-English alternative. Never say 'this dataset "
    "appears to represent'. Never invent causes, motives, or unsupported "
    "recommendations. No headings, no bullet points, no markdown; just clear, "
    "natural storytelling prose."
)


def business_summary(
    settings: AISettings, stats: dict, context: dict | None = None
) -> str | None:
    if not settings.available:
        return None
    payload = {
        "summary_stats": stats,
        "dataset_context": context or None,
    }
    text = _chat(settings, _SUMMARY_SYSTEM, json.dumps(payload))
    return text.strip() if text else None


# --------------------------------------------------------------------------- #
# 4) Cleaning sanity check — confirm/override deterministic fix candidates
# --------------------------------------------------------------------------- #
_CLEANING_SYSTEM = (
    "You are a meticulous data-quality assistant. You will receive a list of "
    "candidate data-cleaning fixes that were already detected statistically, "
    "each with the exact facts already computed (counts, means, medians, IQR "
    "bounds, or matched values) and that candidate's own fixed list of "
    "allowed_actions. For each candidate, choose the single best action from "
    "ITS OWN allowed_actions — never invent an action, value, or number that "
    "isn't already given. Judge case by case: e.g. two values that are "
    "textually similar but plausibly distinct real-world categories should "
    "NOT be merged; semantic aliases like 'US' / 'USA' / 'United States' "
    "should be merged only when they clearly refer to the same business "
    "concept; a statistical outlier that looks like a plausible real value is "
    "often best left as-is rather than capped or dropped. Respond "
    "ONLY with valid JSON, no prose, no markdown fences. Schema: {\"fixes\": "
    "[{\"id\": string (must exactly match a provided candidate id), "
    "\"action\": string (must be one of that candidate's allowed_actions), "
    "\"reason\": string (one short plain-language sentence justifying the "
    "choice)}]}. Decide for every candidate you're given."
)


def review_cleaning_fixes(
    settings: AISettings, candidates: list[dict]
) -> dict[str, dict] | None:
    """LLM decision + justification for each deterministic cleaning candidate.

    Returns {candidate_id: {'action': str, 'reason': str}} for candidates the
    LLM decided on; any id not present keeps its deterministic default action.
    Returns None if AI is unavailable/fails, so callers can just use defaults.
    """
    if not settings.available or not candidates:
        return None
    payload = [
        {
            k: c[k]
            for k in ("id", "column", "kind", "description", "allowed_actions", "detail")
        }
        for c in candidates
    ]
    result = _chat_json(settings, _CLEANING_SYSTEM, json.dumps(payload))
    if not isinstance(result, dict):
        return None

    by_id = {c["id"]: c for c in candidates}
    fixes = {}
    for item in result.get("fixes", []):
        if not isinstance(item, dict):
            continue
        cand = by_id.get(item.get("id"))
        if cand is None:
            continue  # hallucinated id -> discard
        action = item.get("action")
        if action not in cand["allowed_actions"]:
            continue  # hallucinated/invalid action -> discard, keep default
        fixes[cand["id"]] = {
            "action": action,
            "reason": str(item.get("reason") or "")[:160],
        }
    return fixes or None


# --------------------------------------------------------------------------- #
# 5) Cross-column consistency — LLM proposes WHAT to check, pandas checks it
# --------------------------------------------------------------------------- #
_CONSISTENCY_RULE_TYPES = (
    "less_than_or_equal", "date_order", "sum_equals", "product_equals"
)
_CONSISTENCY_SYSTEM = (
    "You are a meticulous data analyst. Given a dataset's column names, "
    "inferred types, and a few sample rows, propose cross-column consistency "
    "rules that SHOULD hold if the data is correct — e.g. a 'clicks' column "
    "should not exceed an 'impressions' column, an end-date column should "
    "not precede a start-date column, or a total should equal the sum of "
    "its parts. Only propose rules you're reasonably confident about from "
    "the column names/samples given — skip anything uncertain, and propose "
    "at most 5. Respond ONLY with valid JSON, no prose, no markdown fences. "
    "Schema: {\"rules\": [ONE OF: "
    "{\"type\": \"less_than_or_equal\", \"column_a\": string, \"column_b\": "
    "string} meaning column_a should be <= column_b; "
    "{\"type\": \"date_order\", \"start_column\": string, \"end_column\": "
    "string} meaning start_column should be on/before end_column; "
    "{\"type\": \"sum_equals\", \"part_columns\": [string, ...], "
    "\"total_column\": string} meaning the parts should sum to the total; "
    "{\"type\": \"product_equals\", \"factor_a\": string, \"factor_b\": "
    "string, \"result_column\": string} meaning factor_a times factor_b "
    "should equal the result]}. Every column name must exactly match a "
    "provided column name. Return {\"rules\": []} if nothing is clearly "
    "checkable."
)


def propose_consistency_rules(settings: AISettings, profile: dict) -> list[dict] | None:
    """LLM-proposed cross-column rules, validated against real column names.

    The LLM only proposes WHAT relationship to check, from a fixed
    vocabulary of rule types — profiling.evaluate_consistency_rules does the
    actual evaluation against the real DataFrame, so the LLM never asserts a
    violation itself, only points at what to look at.
    """
    if not settings.available:
        return None
    payload = {
        "columns": [
            {"name": c["name"], "inferred_type": c["inferred_type"]}
            for c in profile["columns"]
        ],
        "sample_rows": profile["sample_rows"],
    }
    result = _chat_json(settings, _CONSISTENCY_SYSTEM, json.dumps(payload))
    if not isinstance(result, dict):
        return None

    valid_names = {c["name"] for c in profile["columns"]}
    rules = []
    for item in result.get("rules", []):
        if not isinstance(item, dict):
            continue
        rtype = item.get("type")
        if rtype not in _CONSISTENCY_RULE_TYPES:
            continue
        if rtype == "sum_equals":
            parts = item.get("part_columns")
            if (
                not isinstance(parts, list)
                or not parts
                or any(p not in valid_names for p in parts)
                or item.get("total_column") not in valid_names
            ):
                continue
        elif rtype == "less_than_or_equal":
            if item.get("column_a") not in valid_names or item.get("column_b") not in valid_names:
                continue
        elif rtype == "date_order":
            if item.get("start_column") not in valid_names or item.get("end_column") not in valid_names:
                continue
        elif rtype == "product_equals":
            if (
                item.get("factor_a") not in valid_names
                or item.get("factor_b") not in valid_names
                or item.get("result_column") not in valid_names
            ):
                continue
        rules.append(item)
    return rules[:5] or None


def fallback_summary(stats: dict, context: dict | None = None) -> str:
    """Deterministic summary from the same stats — used when AI is unavailable."""
    parts = []
    if context:
        if context.get("dataset_about"):
            parts.append(f"For {context['dataset_about']}, the clearest story starts with the overall shape of the data.")
        if context.get("focus"):
            parts.append(f"The focus here is on {context['focus']}.")
        if context.get("business_question"):
            parts.append(
                f"This summary is framed to help answer: {context['business_question']}"
            )
    else:
        parts.append("The clearest story starts with the overall shape of the data.")

    parts.append(
        f"The analysis covers {stats['row_count']:,} rows across "
        f"{stats['column_count']} fields."
    )
    for col, rng in stats.get("date_range", {}).items():
        parts.append(f"The time window in '{col}' runs from {rng['from']} to {rng['to']}.")
    for col, s in list(stats.get("numeric", {}).items())[:3]:
        parts.append(
            f"For '{col}', the typical value is around {s['mean']:,}, "
            f"with values ranging from {s['min']:,} to {s['max']:,}."
        )
    for col, pattern in stats.get("category_patterns", {}).items():
        if not pattern:
            continue
        leader = pattern["leader"]
        share = pattern["leader_share_pct"]
        gap = pattern["leader_gap_pct_points"]
        if pattern.get("runner_up") is not None:
            parts.append(
                f"In '{col}', {leader} is clearly leading at {share}% of rows, "
                f"{gap} percentage points ahead of {pattern['runner_up']}."
            )
        else:
            parts.append(
                f"In '{col}', {leader} accounts for {share}% of rows."
            )
    trend = stats.get("trend")
    if trend:
        pct = abs(trend["second_half_vs_first_half_pct"])
        if trend["direction"] == "flat":
            parts.append(
                f"'{trend['metric']}' stayed roughly flat ({pct}% change) in "
                f"the later part of the period compared with the earlier part."
            )
        else:
            parts.append(
                f"'{trend['metric']}' moved {trend['direction']} by {pct}% in "
                f"the later part of the period compared with the earlier part."
            )
    missing = stats.get("missing_patterns") or {}
    if missing:
        top_missing = next(iter(missing.items()))
        parts.append(
            f"One caution point is '{top_missing[0]}', where "
            f"{top_missing[1]['pct']}% of rows are blank."
        )
    elif stats.get("missing_values"):
        parts.append(
            "Some fields contain missing values, so the visible patterns should "
            "be read with that in mind."
        )
    if context and context.get("additional_notes"):
        parts.append(f"Context for reading this: {context['additional_notes']}")
    return " ".join(parts)


# --------------------------------------------------------------------------- #
# 6) Dashboard assistant — full chat protocol (simplified all-intent version)
# --------------------------------------------------------------------------- #
# One strict-JSON response per user message: {"intent", "spec", "message"}.
# Live intents: create, modify, remove, filter, undo, reset, answer_question,
# clarify, refuse. Unknown intents are coerced to a refusal.

ASSISTANT_INTENTS_LIVE = ("create", "modify", "remove", "filter", "undo",
                          "reset", "answer_question", "clarify", "refuse")
_KPI_AGG_NAMES = ["count", "sum", "average", "median", "min", "max"]
_FILTER_OPS = ["equals", "not_equals", "in", "not_in",
               "greater_than", "less_than"]
_QUERY_AGGS = ["sum", "average", "median", "min", "max", "count"]

_ASSISTANT_SYSTEM = (
    "You are ClearSheet's dashboard assistant. The user controls and questions "
    "a spreadsheet dashboard by chatting with you. You NEVER compute values, "
    "never write code, and act strictly within the provided columns and "
    "dashboard elements. You receive: column names/types, the current "
    "dashboard elements (with ids), currently active filters, and recent "
    "turns. Respond ONLY with valid JSON, no prose, no fences. Schema: "
    '{"intent": string, "spec": object or null, "message": string (1-2 '
    "friendly sentences shown in chat)}. Intents:\n"
    "create — add a chart or scorecard. spec is ONE of:\n"
    '  {"kind": "chart", "type": "line"|"bar"|"scatter"|"histogram", '
    '"x": string, "y": string or null (null only for histogram), '
    '"agg": "sum"|"mean"|"count", "title": string (short)}\n'
    '  {"kind": "scorecard", "column": string (number column), '
    '"agg": ' + json.dumps(_KPI_AGG_NAMES) + ', "label": string} '
    '(e.g. "scorecard for total conversions" -> {"kind": "scorecard", '
    '"column": "conversions", "agg": "sum", "label": "Total conversions"})\n'
    "  (date+number -> line, category+number -> bar, number+number -> "
    "scatter, one number -> histogram)\n"
    'modify — change an existing chart. spec: {"target_id": string (must '
    'exactly match a dashboard chart id), "changes": object with any of '
    'type/x/y/agg/title}. Scorecards cannot be modified yet — refuse those.\n'
    'remove — hide an element. spec: {"target_id": string (chart or '
    "scorecard id)}. If a reference like 'the line chart' matches several "
    "elements, use intent clarify and list the matching titles instead of "
    "guessing.\n"
    'filter — narrow the WHOLE dashboard. spec: {"column": string, "op": '
    + json.dumps(_FILTER_OPS) + ', "value": scalar, or list for in/not_in}. '
    "For a year on a date column use op equals with the year number "
    '(e.g. {"column": "date", "op": "equals", "value": 2026}).\n'
    'undo — revert the most recent assistant action. spec: null.\n'
    'reset — spec: {"what": "filters"} to clear all filters or '
    '{"what": "dashboard"} to restore the dashboard to its approved state.\n'
    "answer_question — a factual question answerable from the data. spec: "
    '{"agg": ' + json.dumps(_QUERY_AGGS) + ', "metric": string (number '
    'column; null only when agg is count), "group_by": string or null, '
    '"filters": [filter specs as above] or null, "sort": "desc"|"asc", '
    '"top_n": int (<=10)}. The software computes the answer; your message '
    "is shown BEFORE the computed result, so keep it to a short lead-in "
    'like "Here is what the data says:". Never state numbers yourself.\n'
    "clarify — the request is ambiguous; ask ONE short question. spec: null.\n"
    "refuse — impossible or out of bounds (unknown columns, derived/computed "
    "columns, forecasts, anything outside this dataset, off-topic). spec: "
    "null; explain kindly and list available columns when columns were the "
    "problem.\n"
    "Never invent columns, ids, numbers, or capabilities. When in doubt "
    "between guessing and clarifying, clarify."
)


_KPI_AGG_SYNONYMS = {"total": "sum", "avg": "average", "mean": "average"}
_CHART_AGG_SYNONYMS = {"total": "sum", "average": "mean", "avg": "mean"}


def _columns_refusal(name, types) -> dict:
    cols = ", ".join(types)
    return {"intent": "refuse", "spec": None,
            "message": (f"I couldn't find a column called '{name}' in this "
                        f"data. Available columns: {cols}.")}


def _check_filter_spec(spec, types) -> dict | None:
    if not isinstance(spec, dict):
        return None
    if spec.get("column") not in types or spec.get("op") not in _FILTER_OPS:
        return None
    value = spec.get("value")
    if spec["op"] in ("in", "not_in"):
        if not isinstance(value, list) or not value:
            return None
    elif value is None or isinstance(value, (list, dict)):
        return None
    return {"column": spec["column"], "op": spec["op"], "value": value}


def assistant_turn(
    settings: AISettings,
    message: str,
    types: dict[str, str],
    dashboard: list[dict],
    filters: list[dict] | None = None,
    history: list[dict] | None = None,
    identifiers: set[str] | None = None,
) -> dict:
    """One chat turn. Always returns a safe dict, never raises.

    Specs are pre-checked here (columns, ids, whitelisted values); app.py
    re-validates charts/filters/queries against the real DataFrame before
    anything reaches the dashboard. `identifiers` names columns that are row
    identifiers — summing or averaging them is meaningless, so those requests
    are coerced to a count (or refused for scorecards).
    """
    ids = identifiers or set()
    fallback = {
        "intent": "refuse", "spec": None,
        "message": ("Sorry — I couldn't process that just now. Please try "
                    "rephrasing, or use the manual controls in the sidebar."),
    }
    if not settings.available or not message.strip():
        return fallback

    payload = {
        "columns": types,
        "dashboard": dashboard,
        "active_filters": filters or [],
        "history": (history or [])[-8:],
        "user_message": message.strip()[:400],
    }
    result = _chat_json(settings, _ASSISTANT_SYSTEM, json.dumps(payload))
    if not isinstance(result, dict):
        return fallback

    intent = result.get("intent")
    chat_message = str(result.get("message") or "").strip()[:500]
    spec = result.get("spec")
    valid_ids = {d["id"] for d in dashboard}

    if intent in ("clarify", "refuse"):
        return {"intent": intent, "spec": None,
                "message": chat_message or fallback["message"]}

    if intent == "undo":
        return {"intent": "undo", "spec": None,
                "message": chat_message or "Undoing the last change."}

    if intent == "reset":
        what = (spec or {}).get("what")
        if what not in ("filters", "dashboard"):
            return fallback
        return {"intent": "reset", "spec": {"what": what},
                "message": chat_message or f"Resetting {what}."}

    if intent == "filter":
        clean = _check_filter_spec(spec, types)
        if clean is None:
            bad = (spec or {}).get("column") if isinstance(spec, dict) else None
            if bad is not None and bad not in types:
                return _columns_refusal(bad, types)
            return fallback
        return {"intent": "filter", "spec": clean,
                "message": chat_message or "Filter applied."}

    if intent == "remove":
        if not isinstance(spec, dict) or spec.get("target_id") not in valid_ids:
            return fallback
        return {"intent": "remove", "spec": {"target_id": spec["target_id"]},
                "message": chat_message or "Removed it."}

    if intent == "modify":
        if not isinstance(spec, dict) or spec.get("target_id") not in valid_ids:
            return fallback
        changes = spec.get("changes")
        if not isinstance(changes, dict) or not changes:
            return fallback
        allowed = {k: v for k, v in changes.items()
                   if k in ("type", "x", "y", "agg", "title")}
        for key in ("x", "y"):
            if key in allowed and allowed[key] is not None and allowed[key] not in types:
                return fallback
        if not allowed:
            return fallback
        return {"intent": "modify",
                "spec": {"target_id": spec["target_id"], "changes": allowed},
                "message": chat_message or "Updated the chart."}

    if intent == "answer_question":
        if not isinstance(spec, dict) or spec.get("agg") not in _QUERY_AGGS:
            return fallback
        q_agg = spec["agg"]
        metric = spec.get("metric")
        if q_agg != "count" and metric not in types:
            return _columns_refusal(metric, types)
        # Totalling or averaging an identifier is meaningless — count instead.
        if metric in ids and q_agg in ("sum", "mean", "average"):
            q_agg, metric = "count", None
        group_by = spec.get("group_by")
        if group_by is not None and group_by not in types:
            return _columns_refusal(group_by, types)
        q_filters = []
        for f in spec.get("filters") or []:
            cf = _check_filter_spec(f, types)
            if cf is None:
                return fallback
            q_filters.append(cf)
        clean = {"agg": q_agg, "metric": metric, "group_by": group_by,
                 "filters": q_filters, "sort": spec.get("sort") or "desc",
                 "top_n": spec.get("top_n") or 5}
        return {"intent": "answer_question", "spec": clean,
                "message": chat_message or "Here's what the data says:"}

    if intent == "create":
        if not isinstance(spec, dict):
            return fallback
        kind = spec.get("kind")
        if kind == "chart":
            raw_agg = str(spec.get("agg") or "sum").lower()
            clean = {"kind": "chart", "type": spec.get("type"),
                     "x": spec.get("x"), "y": spec.get("y"),
                     "agg": _CHART_AGG_SYNONYMS.get(raw_agg, raw_agg),
                     "title": str(spec.get("title") or "")[:80]}
            if clean["x"] not in types:
                return _columns_refusal(clean["x"], types)
            if clean["y"] is not None and clean["y"] not in types:
                return _columns_refusal(clean["y"], types)
            # Never sum/average an identifier — count rows in each group instead.
            if clean["y"] in ids and clean["agg"] in ("sum", "mean"):
                clean["y"] = None
                clean["agg"] = "count"
                clean["title"] = f"Count by {clean['x']}"
            return {"intent": "create", "spec": clean,
                    "message": chat_message or "Added it to your dashboard."}
        if kind == "scorecard":
            if spec.get("column") not in types:
                return _columns_refusal(spec.get("column"), types)
            agg = str(spec.get("agg") or "").lower()
            agg = _KPI_AGG_SYNONYMS.get(agg, agg)
            spec["agg"] = agg
            if agg not in _KPI_AGG_NAMES:
                return {"intent": "refuse", "spec": None,
                        "message": ("I can build scorecards with count, sum, "
                                    "average, median, min or max — try e.g. "
                                    "'scorecard for total conversions'.")}
            # An identifier can only be counted, never summed/averaged.
            if spec["column"] in ids and agg != "count":
                agg = "count"
            clean = {"kind": "scorecard", "column": spec["column"],
                     "agg": agg,
                     "label": str(spec.get("label") or "")[:60]}
            return {"intent": "create", "spec": clean,
                    "message": chat_message or "Added it to your dashboard."}
        return fallback

    return fallback


# --------------------------------------------------------------------------- #
# 7) Chart interpretation — describe the aggregates behind one chart
# --------------------------------------------------------------------------- #
_INTERPRET_SYSTEM = (
    "You are a friendly business analyst. You receive the aggregated data "
    "behind ONE dashboard chart (already computed programmatically) plus the "
    "chart's title. Write 2-3 plain sentences describing what the chart "
    "shows: the standout values, rough proportions, and the overall pattern. "
    "Use ONLY the numbers provided — never invent, extrapolate, or round "
    "beyond what is given. Do NOT speculate about causes, reasons, or "
    "business context; describe, don't explain why. No headings, bullets, "
    "or markdown — just prose."
)

_INTERPRET_SYSTEM_WITH_CONTEXT = (
    "You are a friendly business analyst. You receive the aggregated data "
    "behind ONE dashboard chart (already computed programmatically), the "
    "chart's title, and business context the user supplied (what the "
    "dataset is about, the business question, what to focus on). Write 2-3 "
    "plain sentences explaining WHY this chart matters for that context — "
    "connect its standout values or pattern to the stated business question "
    "or focus. Use ONLY the numbers provided for any claim, number, or "
    "comparison — never invent or extrapolate. Use the context only to "
    "choose relevance and framing, never as a source of facts. No headings, "
    "bullets, or markdown — just prose."
)


def interpret_chart(
    settings: AISettings, title: str, data: dict, context: dict | None = None
) -> str | None:
    """2-3 sentence description of a chart's aggregates, or None on failure.

    Without context: purely descriptive. With context: explains why the
    chart matters for the user's stated business question/focus.
    """
    if not settings.available or not data:
        return None
    if context:
        payload = {"title": title, "data": data, "dataset_context": context}
        text = _chat(settings, _INTERPRET_SYSTEM_WITH_CONTEXT, json.dumps(payload))
    else:
        payload = {"title": title, "data": data}
        text = _chat(settings, _INTERPRET_SYSTEM, json.dumps(payload))
    return text.strip()[:600] if text else None


def _fmt_period(period: str) -> str:
    """'2024-01-01' -> 'Jan 2024' for a month boundary, else the raw string."""
    try:
        y, m, d = (int(p) for p in period.split("-"))
        if d == 1:
            return date(y, m, 1).strftime("%b %Y")
    except (ValueError, AttributeError):
        pass
    return period


def _correlation_strength(corr: float) -> str:
    mag = abs(corr)
    strength = "strong" if mag >= 0.7 else "moderate" if mag >= 0.3 else "weak"
    return f"{strength} {'positive' if corr >= 0 else 'negative'}"


def fallback_chart_interpretation(data: dict) -> str:
    """Deterministic chart description built from the same aggregates the LLM
    would receive — used when AI is unavailable or a call fails, so
    'Interpret' always returns something useful instead of an apology."""
    kind = data.get("chart")

    if kind == "line":
        metric, agg = data.get("metric", "this metric"), data.get("aggregation", "sum")
        first, last, peak, low = (
            data.get("first"), data.get("last"), data.get("peak"), data.get("low")
        )
        parts = []
        if first and last:
            direction = ("rose" if last[1] > first[1]
                         else "fell" if last[1] < first[1] else "held steady")
            parts.append(
                f"{metric} ({agg}) {direction} from {first[1]:,} in "
                f"{_fmt_period(first[0])} to {last[1]:,} in {_fmt_period(last[0])}."
            )
        if peak and low:
            parts.append(
                f"It peaked at {peak[1]:,} in {_fmt_period(peak[0])} and was "
                f"lowest at {low[1]:,} in {_fmt_period(low[0])}."
            )
        return " ".join(parts) or f"No usable {metric} data points to summarize."

    if kind == "bar":
        cats = data.get("categories") or []
        metric, by, agg = (
            data.get("metric", "this metric"), data.get("by", "category"),
            data.get("aggregation", "sum")
        )
        if not cats:
            return f"No categories to summarize for {metric} by {by}."
        top = cats[0]
        if agg == "count":
            parts = [f"By {by}, {top['name']} leads at {top['share_pct']}% "
                     f"of rows ({top['value']:,})."]
        else:
            parts = [f"By {by}, {metric} ({agg}) is led by {top['name']} at "
                     f"{top['share_pct']}% ({top['value']:,})."]
        if len(cats) > 1:
            parts.append(f"{cats[1]['name']} follows at {cats[1]['share_pct']}%.")
        if len(cats) > 2:
            parts.append(f"{len(cats)} categories are shown in total.")
        return " ".join(parts)

    if kind == "scatter":
        x, y = data.get("x", "x"), data.get("y", "y")
        corr = data.get("correlation", 0)
        parts = [
            f"Across {data.get('points_count', 0):,} rows, {x} and {y} show a "
            f"{_correlation_strength(corr)} correlation ({corr:+.2f})."
        ]
        x_range, y_range = data.get("x_range"), data.get("y_range")
        if x_range and y_range:
            parts.append(
                f"{x} ranges from {x_range[0]:,} to {x_range[1]:,}; {y} ranges "
                f"from {y_range[0]:,} to {y_range[1]:,}."
            )
        return " ".join(parts)

    if kind == "histogram":
        metric = data.get("metric", "this metric")
        bins = data.get("bins") or []
        count = data.get("values_count", 0)
        parts = [
            f"{metric} across {count:,} values has a mean of "
            f"{data.get('mean', 0):,} and a median of {data.get('median', 0):,}."
        ]
        if bins:
            busiest = max(bins, key=lambda b: b["count"])
            parts.append(
                f"Most values fall between {busiest['from']:,} and "
                f"{busiest['to']:,} ({busiest['count']:,} of {count:,})."
            )
        return " ".join(parts)

    return "This chart's aggregates aren't available to summarize right now."
