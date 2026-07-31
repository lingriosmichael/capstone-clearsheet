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
import time
from dataclasses import dataclass
from datetime import date

from config import (
    AI_ASSISTANT_FAILURE_COOLDOWN_SECONDS,
    AI_ASSISTANT_MAX_RETRIES,
    AI_ASSISTANT_TIMEOUT_SECONDS,
    AI_FAILURE_COOLDOWN_SECONDS,
    AI_MAX_RETRIES,
    AI_MODELS,
    AI_STRUCTURED_MAX_RETRIES,
    AI_STRUCTURED_TIMEOUT_SECONDS,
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
_STRUCTURED_AI_COOLDOWN_UNTIL = 0.0
_LAST_STRUCTURED_AI_FAILURE = "The assistant didn't get a usable structured reply."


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


def _structured_ai_available() -> bool:
    return time.monotonic() >= _STRUCTURED_AI_COOLDOWN_UNTIL


def structured_ai_failure_message() -> str:
    remaining = max(0.0, _STRUCTURED_AI_COOLDOWN_UNTIL - time.monotonic())
    if remaining >= 1:
        return (
            f"{_LAST_STRUCTURED_AI_FAILURE} Please try again in about "
            f"{int(round(remaining))} seconds."
        )
    return _LAST_STRUCTURED_AI_FAILURE


def _mark_structured_ai_failed(
    reason: str,
    cooldown_seconds: float = AI_FAILURE_COOLDOWN_SECONDS,
) -> None:
    global _STRUCTURED_AI_COOLDOWN_UNTIL
    global _LAST_STRUCTURED_AI_FAILURE
    _LAST_STRUCTURED_AI_FAILURE = reason
    _STRUCTURED_AI_COOLDOWN_UNTIL = time.monotonic() + max(cooldown_seconds, 0)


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


def _chat(
    settings: AISettings,
    system: str,
    user: str,
    json_mode: bool = False,
    timeout_seconds: float = AI_TIMEOUT_SECONDS,
) -> str | None:
    """One chat completion; returns raw text or None on any failure.

    json_mode uses the provider's native JSON output mode (guaranteed
    syntactically valid JSON); if the model rejects that parameter, we
    silently fall back to a plain call so nothing new can break.
    """
    try:
        provider = build_provider(settings.provider, settings.api_key,
                                   timeout_seconds)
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


def _chat_json(
    settings: AISettings,
    system: str,
    user: str,
    *,
    timeout_seconds: float = AI_STRUCTURED_TIMEOUT_SECONDS,
    retries: int = AI_STRUCTURED_MAX_RETRIES,
    cooldown_seconds: float = AI_FAILURE_COOLDOWN_SECONDS,
    unavailable_reason: str | None = None,
) -> dict | list | None:
    """Chat expecting strict JSON. JSON mode + tolerant parsing, retries
    once, else None."""
    if not _structured_ai_available():
        if unavailable_reason:
            _mark_structured_ai_failed(unavailable_reason, cooldown_seconds=0)
        return None

    for _ in range(1 + retries):
        raw = _chat(
            settings,
            system,
            user,
            json_mode=True,
            timeout_seconds=timeout_seconds,
        )
        if raw is None:
            continue
        if not raw.strip():
            print("[AI DEBUG] empty JSON reply", file=sys.stderr)
            _mark_structured_ai_failed(
                "The assistant got an empty structured reply from the AI.",
                cooldown_seconds=cooldown_seconds,
            )
            return None
        result = _extract_json(raw)
        if result is not None:
            return result
        print(f"[AI DEBUG] unparseable JSON reply (first 300 chars): "
              f"{raw[:300]!r}", file=sys.stderr)
        _mark_structured_ai_failed(
            "The assistant got a malformed structured reply from the AI.",
            cooldown_seconds=cooldown_seconds,
        )
        return None
    _mark_structured_ai_failed(
        "The assistant timed out before the AI returned a usable structured reply.",
        cooldown_seconds=cooldown_seconds,
    )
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
    "title), \"subtitle\": string (1 short line explaining why this chart is "
    "in the story), \"story_role\": string (one of "
    + json.dumps(["overview", "landscape", "business_driver", "decision"])
    + ")}]}. Pick the "
    f"{DEFAULT_CHART_COUNT} most decision-relevant charts, best first, as a "
    "coherent story sequence. The story should usually move through these "
    "roles in order: 3 overview charts, 2 landscape charts, 2 "
    "business_driver charts, and 2 decision charts. Start "
    "with broad, orienting charts that help a user understand the shape of "
    "the data before narrowing into the business question. Only after those "
    "general views should the sequence move into the strongest business-"
    "specific signals and what the business should watch next. Prefer charts "
    "that directly help answer the user's business question or focus when "
    "that context is provided, but do not make the first chart too narrow or "
    "too tactical if a broader overview is available. Prefer some variety in "
    "chart types when the data supports it; avoid returning four very similar "
    "bar charts unless there is genuinely no better alternative. Prefer "
    "simple comparisons across groups or over time. Avoid generic charts that "
    "are hard for a non-technical audience to act on, especially scatter "
    "plots and raw numeric distributions, unless they are clearly the best "
    "option. Avoid redundant charts that repeat the same point with the same "
    "columns. If a candidate includes a heuristic_score, treat higher scores "
    "as the stronger default."
)


def rank_charts(
    settings: AISettings,
    candidates: list[dict],
    types: dict[str, str],
    context: dict | None = None,
    stats: dict | None = None,
) -> list[dict] | None:
    """Return [{'id', 'title'}] for the AI's picks, or None for fallback."""
    if not settings.available or not candidates:
        return None
    payload = {
        "column_types": types,
        "dataset_context": context or None,
        "summary_stats": stats or None,
        "candidates": candidates,
    }
    result = _chat_json(settings, _RANK_SYSTEM, json.dumps(payload))
    if not isinstance(result, dict):
        return None

    valid_ids = {c["id"] for c in candidates}
    picks = []
    for item in result.get("selected", []):
        if isinstance(item, dict) and item.get("id") in valid_ids:
            picks.append(
                {
                    "id": item["id"],
                    "title": str(item.get("title") or "")[:80],
                    "subtitle": str(item.get("subtitle") or "")[:140],
                    "story_role": str(item.get("story_role") or "")[:40],
                }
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
    "Write 180-260 words of plain-language narrative prose. If a business "
    "question is provided, explicitly connect the summary back to that "
    "question in natural language in both the opening and the closing. Do not "
    "quote the question verbatim; answer it in your own words. If the question "
    "contains multiple parts, address them in order: what is happening, what "
    "seems to be driving it, and where the business should focus first. Lead "
    "with the single most important takeaway, then explain the strongest "
    "supporting patterns, then close with what that means for the business. "
    "Use the context to choose emphasis and language, but never as factual "
    "evidence. Use ONLY the computed facts provided for claims, numbers, and "
    "comparisons. Prefer a handful of high-signal findings over a long metric "
    "list. Keep numbers sparse: include only the few figures needed to make "
    "the point clear, usually no more than 3 numeric facts in the whole "
    "summary. Prefer rounded, business-friendly language such as 'about 43%' "
    "or 'roughly three in five purchases' when helpful, and avoid stacking "
    "several numbers in one sentence. Avoid technical phrasing "
    "such as 'dataset', 'records', 'variables', 'mean', 'median', 'minimum', "
    "'maximum', 'standard deviation', 'IQR', 'skew', or methodology "
    "commentary. If target-focused insights are provided, prioritize them "
    "over general distributions. When both rate-based and volume-based target "
    "signals are provided, distinguish them clearly: the highest rate is not "
    "always the largest operational burden. Do not quote raw diagnostic stat "
    "lists. Never say 'this dataset appears to represent'. Never invent "
    "causes, motives, or unsupported recommendations. No headings, no bullet "
    "points, no markdown; just clear, natural storytelling prose."
)

_SUMMARY_REWRITE_SYSTEM = (
    "You rewrite business summaries for a non-technical audience. You will "
    "receive a draft summary plus the original business context. Rewrite it so "
    "it reads like a polished short report, not a template. Keep the same "
    "facts and do not add new ones. If a business question is provided, refer "
    "back to it naturally in the opening and closing without quoting it "
    "verbatim. Expand overly short drafts so they feel complete and answer the "
    "question properly. Make it less analytical and more business-friendly. "
    "Use fewer numbers, keep only the most decision-relevant figures, and "
    "prefer rounded language over exact values or metric lists. Avoid "
    "technical terms such as mean, median, minimum, maximum, standard "
    "deviation, IQR, skew, and methodology language. No headings, no bullet "
    "points, no markdown; just natural prose."
)

_TECHNICAL_SUMMARY_PATTERNS = (
    re.compile(r"\bmean\b", re.IGNORECASE),
    re.compile(r"\bmedian\b", re.IGNORECASE),
    re.compile(r"\bminimum\b", re.IGNORECASE),
    re.compile(r"\bmaximum\b", re.IGNORECASE),
    re.compile(r"\bstandard deviation\b", re.IGNORECASE),
    re.compile(r"\biqr\b", re.IGNORECASE),
    re.compile(r"\bskew(?:ed)?\b", re.IGNORECASE),
    re.compile(r"\bquartile\b", re.IGNORECASE),
    re.compile(r"\bmax of\b", re.IGNORECASE),
    re.compile(r"\bmin of\b", re.IGNORECASE),
    re.compile(r"\bpercentage points?\b", re.IGNORECASE),
    re.compile(r"\blift\b", re.IGNORECASE),
    re.compile(r"\bspread\b", re.IGNORECASE),
    re.compile(r"\bdistribution\b", re.IGNORECASE),
    re.compile(r"\brate-based\b", re.IGNORECASE),
    re.compile(r"\bvolume-based\b", re.IGNORECASE),
)

_SUMMARY_NUMBER_RE = re.compile(r"\b\d[\d,]*(?:\.\d+)?%?\b")
_MULTI_NUMBER_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def _summary_is_too_technical(text: str) -> bool:
    return any(pattern.search(text) for pattern in _TECHNICAL_SUMMARY_PATTERNS)


def _summary_is_too_numeric(text: str) -> bool:
    cleaned = str(text or "").strip()
    if not cleaned:
        return False
    numbers = _SUMMARY_NUMBER_RE.findall(cleaned)
    if len(numbers) >= 7:
        return True
    numeric_sentences = 0
    for sentence in _MULTI_NUMBER_SENTENCE_RE.split(cleaned):
        if len(_SUMMARY_NUMBER_RE.findall(sentence)) >= 2:
            numeric_sentences += 1
    return numeric_sentences >= 2


def _summary_is_too_short(text: str, context: dict | None = None) -> bool:
    words = len((text or "").split())
    if context and context.get("business_question"):
        return words < 150
    return words < 120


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
    if not text:
        return None
    cleaned = text.strip()
    if (
        _summary_is_too_technical(cleaned)
        or _summary_is_too_numeric(cleaned)
        or _summary_is_too_short(cleaned, context)
    ):
        rewrite_payload = {
            "draft_summary": cleaned,
            "dataset_context": context or None,
        }
        revised = _chat(settings, _SUMMARY_REWRITE_SYSTEM, json.dumps(rewrite_payload))
        if not revised:
            return None
        cleaned = revised.strip()
        if (
            _summary_is_too_technical(cleaned)
            or _summary_is_too_numeric(cleaned)
            or _summary_is_too_short(cleaned, context)
        ):
            return None
    return cleaned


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
    "concept; values that share only a generic token such as 'card' or "
    "'payment' are usually sibling categories, not aliases; a statistical "
    "outlier that looks like a plausible real value is often best left as-is "
    "rather than capped or dropped; and for hard-bounded metrics such as "
    "percentages, rates, or ratings, slight violations are often better "
    "clipped to the valid range than nulled out; when only a tiny share of "
    "rows is affected, dropping those rows can be cleaner than imputing; and "
    "when too many rows are affected to drop, replacing just the invalid "
    "cells with the median can be better than leaving new missing values. "
    "If a small minority of values clearly appears to use the wrong scale "
    "(for example 0.42 in a percentage column or 37 in a 0-1 rate column), "
    "prefer the provided scale-conversion action. Respond "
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

_CONSISTENCY_STOPWORDS = frozenset({
    "amount", "avg", "average", "count", "days", "id", "max", "mean", "median",
    "min", "minutes", "num", "rate", "ratio", "share", "sum", "total", "value",
})
_CONSISTENCY_COMPATIBLE_PAIRS = {
    frozenset(("clicks", "impressions")),
    frozenset(("returns", "purchases")),
    frozenset(("returned", "purchased")),
    frozenset(("discount", "price")),
}
_CONSISTENCY_UNIT_TOKENS = {
    "days", "hours", "minutes", "seconds", "weeks", "months", "years",
}


def _consistency_tokens(name: str) -> set[str]:
    return {
        token for token in re.findall(r"[a-z0-9]+", str(name).lower())
        if token and token not in _CONSISTENCY_STOPWORDS
    }


def _less_than_rule_is_plausible(column_a: str, column_b: str) -> bool:
    tokens_a = _consistency_tokens(column_a)
    tokens_b = _consistency_tokens(column_b)
    if not tokens_a or not tokens_b:
        return False

    units_a = tokens_a & _CONSISTENCY_UNIT_TOKENS
    units_b = tokens_b & _CONSISTENCY_UNIT_TOKENS
    if units_a and units_b and units_a != units_b:
        return False

    shared = (tokens_a & tokens_b) - _CONSISTENCY_UNIT_TOKENS
    if shared:
        return True

    if frozenset(tokens_a | tokens_b) in _CONSISTENCY_COMPATIBLE_PAIRS:
        return True

    return False


def _sum_rule_is_plausible(parts: list[str], total_column: str) -> bool:
    total_tokens = _consistency_tokens(total_column)
    if not total_tokens:
        return False
    return any(_consistency_tokens(part) & total_tokens for part in parts)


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
                or not _sum_rule_is_plausible(parts, item.get("total_column"))
            ):
                continue
        elif rtype == "less_than_or_equal":
            if (
                item.get("column_a") not in valid_names
                or item.get("column_b") not in valid_names
                or not _less_than_rule_is_plausible(
                    item.get("column_a"), item.get("column_b")
                )
            ):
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
    context = context or {}
    context_text = " ".join(
        str(context.get(key) or "")
        for key in ("dataset_about", "business_question", "focus", "additional_notes")
    ).lower()
    context_tokens = set(re.findall(r"[a-z0-9]+", context_text))
    context_tokens -= {
        "the", "and", "for", "with", "from", "that", "this", "what", "which",
        "should", "help", "answer", "about", "into", "your", "their", "most",
        "strongest", "linked", "risk", "business",
    }

    def relevance(name: str) -> int:
        return len(set(re.findall(r"[a-z0-9]+", str(name).lower())) & context_tokens)

    def share_text(pct: float) -> str:
        if pct >= 74:
            return f"about three quarters ({pct:.0f}%)"
        if pct >= 58:
            return f"about three in five ({pct:.0f}%)"
        if pct >= 48:
            return f"about half ({pct:.0f}%)"
        if pct >= 24:
            return f"about one in three ({pct:.0f}%)"
        return f"about {pct:.0f}%"

    def outcome_label(target_column: str | None) -> str:
        if not target_column:
            return "the outcome"
        label = str(target_column).replace("_", " ").lower()
        if "return" in label:
            return "returns"
        if "convert" in label:
            return "conversions"
        if "churn" in label:
            return "churn"
        if "fraud" in label:
            return "fraud cases"
        if "cancel" in label:
            return "cancellations"
        if "default" in label:
            return "defaults"
        return label

    def outcome_rate_label(target_column: str | None) -> str:
        if not target_column:
            return "outcome rate"
        label = str(target_column).replace("_", " ").lower()
        if "return" in label:
            return "return rate"
        if "convert" in label:
            return "conversion rate"
        if "churn" in label:
            return "churn rate"
        if "fraud" in label:
            return "fraud rate"
        if "cancel" in label:
            return "cancellation rate"
        if "default" in label:
            return "default rate"
        return f"{label} rate"

    about = context.get("dataset_about")
    question = context.get("business_question")
    focus = context.get("focus")
    notes = context.get("additional_notes")

    def compact_subject(text: str | None) -> str:
        if not text:
            return "this data"
        cleaned = " ".join(str(text).split())
        lowered = cleaned.lower()
        if "online retail" in lowered:
            return "these online retail purchases"
        if len(cleaned) > 90:
            cleaned = cleaned[:90].rsplit(" ", 1)[0]
        return cleaned.rstrip(".,;:") or "this data"

    subject = compact_subject(about)

    category_patterns = sorted(
        (stats.get("category_patterns") or {}).items(),
        key=lambda item: (
            relevance(item[0]),
            item[1].get("leader_gap_pct_points", 0),
            item[1].get("leader_share_pct", 0),
        ),
        reverse=True,
    )
    trend = stats.get("trend")
    missing = stats.get("missing_patterns") or {}
    target = stats.get("target_analysis") or {}
    numeric = sorted(
        (stats.get("numeric") or {}).items(),
        key=lambda item: (
            relevance(item[0]),
            item[1].get("spread_pct_of_mean") or 0,
        ),
        reverse=True,
    )
    date_ranges = list((stats.get("date_range") or {}).items())

    target_col = target.get("target_column")
    outcome_name = outcome_label(target_col)
    outcome_rate_name = outcome_rate_label(target_col)
    target_segments = target.get("segment_signals") or []
    target_volume = target.get("volume_signals") or []
    target_numeric = target.get("numeric_signals") or []
    overall_target_rate = target.get("positive_rate_pct")
    top_category_relevance = relevance(category_patterns[0][0]) if category_patterns else -1
    top_numeric_relevance = relevance(numeric[0][0]) if numeric else -1

    main_takeaway = None
    if target_segments:
        top = target_segments[0]
        main_takeaway = (
            f"The clearest high-rate signal in {subject} is {top['column']}: "
            f"{top['group']} has an unusually high {outcome_rate_name} at {share_text(top['target_rate_pct'])}."
        )
    elif target_numeric:
        top = target_numeric[0]
        main_takeaway = (
            f"The clearest high-rate signal in {subject} is {top['column']}: "
            f"the {top['band']} values show the highest {outcome_rate_name} at {share_text(top['target_rate_pct'])}."
        )
    elif numeric and top_numeric_relevance > top_category_relevance:
        col, values = numeric[0]
        spread = values.get("spread_pct_of_mean")
        if spread and spread >= 80:
            main_takeaway = (
                f"The clearest pattern in {subject} is that {col} varies a lot, "
                "which suggests the picture is not the same across all purchases or customers."
            )
    if main_takeaway is None and category_patterns:
        col, pattern = category_patterns[0]
        main_takeaway = (
            f"The clearest pattern in {subject} is concentration: "
            f"{pattern['leader']} leads {col} at {share_text(pattern['leader_share_pct'])}."
        )
    elif main_takeaway is None and trend:
        direction = "grew" if trend["direction"] == "up" else "fell" if trend["direction"] == "down" else "stayed broadly stable"
        main_takeaway = (
            f"The clearest pattern in {subject} is change over time: "
            f"{trend['metric']} {direction}."
        )
    elif main_takeaway is None and numeric:
        col, values = numeric[0]
        if values.get("spread_pct_of_mean") and values["spread_pct_of_mean"] >= 100:
            main_takeaway = (
                f"The clearest pattern in {subject} is wide variation in {col}, "
                "which suggests not all purchases or customers behave the same way."
            )
    if main_takeaway is None:
        main_takeaway = f"The clearest pattern in {subject} is that it contains several distinct customer and purchase groups worth comparing."

    parts = []
    if question:
        parts.append(
            f"To answer the business question, {main_takeaway[0].lower()}{main_takeaway[1:]}"
        )
    else:
        parts.append(main_takeaway)

    if overall_target_rate is not None:
        parts.append(
            f"Overall, {outcome_name} account for {share_text(overall_target_rate)} of the total."
        )

    if target_segments:
        top = target_segments[0]
        parts.append(
            f"One of the clearest patterns appears in {top['column']}: {top['group']} has a noticeably higher {outcome_rate_name} at {share_text(top['target_rate_pct'])}."
        )
        if len(target_segments) > 1:
            second = target_segments[1]
            parts.append(
                f"Another clear pattern appears in {second['column']}, where {second['group']} also stands out with a higher-than-usual {outcome_rate_name}."
            )

    if target_volume:
        top = target_volume[0]
        parts.append(
            f"In terms of scale, the biggest concentration sits in {top['group']} within {top['column']}, so that area likely carries the heaviest operational burden."
        )
        if (
            target_segments
            and top["column"] == target_segments[0]["column"]
            and top["group"] == target_segments[0]["group"]
        ):
            parts.append(
                "In this case, the highest-rate segment is also one of the largest contributors by volume."
            )
        else:
            related_rate_column = None
            for signal in target_segments:
                if signal["column"] != top["column"]:
                    related_rate_column = signal["column"]
                    break
            if related_rate_column:
                related_volume = next(
                    (
                        signal for signal in target_volume
                        if signal["column"] == related_rate_column
                    ),
                    None,
                )
                if related_volume is not None:
                    parts.append(
                        f"Within {related_volume['column']}, the largest share of cases comes from {related_volume['group']}."
                    )

    if target_numeric:
        top = target_numeric[0]
        parts.append(
            f"There is also a noticeable pattern in {top['column']}, especially in the {top['band']} range, where the {outcome_rate_name} is higher than usual."
        )
        if len(target_numeric) > 1:
            second = target_numeric[1]
            parts.append(
                f"A similar but smaller pattern appears in {second['column']}, especially in the {second['band']} range."
            )

    if (
        not target_segments
        and not target_numeric
        and numeric
        and top_numeric_relevance > top_category_relevance
    ):
        col, values = numeric[0]
        if values.get("spread_pct_of_mean") and values["spread_pct_of_mean"] >= 80:
            parts.append(
                f"{col} changes noticeably across the data, so it is unlikely that one simple rule explains every case."
            )

    if not target_segments and category_patterns:
        col, pattern = category_patterns[0]
        sentence = (
            f"In {col}, {pattern['leader']} is the largest group at "
            f"{share_text(pattern['leader_share_pct'])}."
        )
        if pattern.get("runner_up") is not None:
            sentence += (
                f" The next largest group is {pattern['runner_up']}, so the mix is not evenly spread."
            )
        if pattern.get("top_3_share_pct") and pattern["top_3_share_pct"] < 95:
            sentence += (
                f" The top three groups together make up {share_text(pattern['top_3_share_pct'])}."
            )
        parts.append(sentence)

    if trend:
        pct = abs(trend["second_half_vs_first_half_pct"])
        if trend["direction"] == "flat":
            parts.append(
                f"Across the time period, {trend['metric']} stayed fairly steady."
            )
        else:
            parts.append(
                f"Across the time period, {trend['metric']} moved clearly {trend['direction']}."
            )
    elif date_ranges:
        col, rng = date_ranges[0]
        parts.append(
            f"The available time coverage for {col} runs from {rng['from']} to {rng['to']}."
        )

    if missing:
        col, info = next(iter(missing.items()))
        if info["pct"] >= 99:
            parts.append(
                f"One important blind spot is {col}: it is blank in essentially every row."
            )
        elif info["pct"] >= 1 or info.get("count", 0) >= 5:
            parts.append(
                f"One caution point is {col}, which is blank in about {info['pct']:.0f}% of rows."
            )

    if focus:
        parts.append(
            f"Taken together, these patterns are the clearest signals for {focus.lower().rstrip('.')}"
        )

    if notes:
        compact_notes = " ".join(str(notes).split())
        if len(compact_notes) > 140:
            compact_notes = compact_notes[:140].rsplit(" ", 1)[0] + "…"
        parts.append(f"In practical terms, keep in mind: {compact_notes}")

    close = "This matters because it highlights where the business should look first."
    if question:
        close = (
            "This helps answer where return pressure is coming from, what seems "
            "to be associated with it, and which customers, products, or order "
            "conditions are most worth reviewing first."
        )
    elif focus:
        close = (
            f"This matters because it shows where to focus next on {focus}."
        )
    parts.append(close)

    return " ".join(parts)


# --------------------------------------------------------------------------- #
# 6) Dashboard assistant — full chat protocol (simplified all-intent version)
# --------------------------------------------------------------------------- #
# One strict-JSON response per user message: {"intent", "spec", "message"}.
# Live intents: create, modify, remove, filter, undo, reset, answer_question,
# clarify, refuse. Unknown intents are coerced to a refusal.

ASSISTANT_INTENTS_LIVE = ("create", "modify", "remove", "show", "filter", "undo",
                          "reset", "answer_question", "clarify", "refuse")
_KPI_AGG_NAMES = ["count", "sum", "average", "median", "min", "max"]
_FILTER_OPS = ["equals", "not_equals", "in", "not_in",
               "greater_than", "less_than"]
_QUERY_AGGS = ["sum", "average", "median", "min", "max", "count"]
_CHART_SORTS = ["value_desc", "value_asc", "label_asc", "label_desc"]
_CHART_ORIENTATIONS = ["horizontal", "vertical"]
_LINE_TIME_GRAINS = ["auto", "day", "week", "month", "quarter"]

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
    '"agg": "sum"|"mean"|"count", "title": string (short), optional '
    '"bin_count": int for histograms, optional "sort": '
    + json.dumps(_CHART_SORTS)
    + ', optional "top_n": int, optional "orientation": '
    + json.dumps(_CHART_ORIENTATIONS)
    + ', optional "time_grain": '
    + json.dumps(_LINE_TIME_GRAINS)
    + "}\n"
    '  {"kind": "scorecard", "column": string (number column), '
    '"agg": ' + json.dumps(_KPI_AGG_NAMES) + ', "label": string} '
    '(e.g. "scorecard for total conversions" -> {"kind": "scorecard", '
    '"column": "conversions", "agg": "sum", "label": "Total conversions"})\n'
    "  (date+number -> line, category+number -> bar, number+number -> "
    "scatter, one number -> histogram)\n"
    'modify — change an existing chart. spec: {"target_id": string (must '
    'exactly match a dashboard chart id), "changes": object with any of '
    'type/x/y/agg/title/bin_count/sort/top_n/orientation/time_grain}. '
    'Scorecards cannot be modified yet — refuse those.\n'
    'remove — hide an element. spec: {"target_id": string (chart or '
    "scorecard id)}. If a reference like 'the line chart' matches several "
    "elements, use intent clarify and list the matching titles instead of "
    "guessing.\n"
    'show — show a hidden chart or scorecard again. spec: {"target_id": '
    "string (chart or scorecard id)}.\n"
    'filter — narrow the WHOLE dashboard. spec: {"column": string, "op": '
    + json.dumps(_FILTER_OPS) + ', "value": scalar, or list for in/not_in}. '
    "For a year on a date column use op equals with the year number "
    '(e.g. {"column": "date", "op": "equals", "value": 2026}).\n'
    "If the user is changing an existing filter on the same column, replace "
    "the old filter instead of stacking a second one.\n"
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


def _assistant_fallback(message: str | None = None) -> dict:
    return {
        "intent": "refuse",
        "spec": None,
        "message": message
        or ("I couldn't turn that into a safe dashboard action. Try naming "
            "the chart or column more directly, or use the sidebar controls."),
    }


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
        "message": structured_ai_failure_message() if not _structured_ai_available()
        else ("Sorry — I couldn't process that just now. Try rephrasing more "
              "directly, or use the manual controls in the sidebar."),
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
    result = _chat_json(
        settings,
        _ASSISTANT_SYSTEM,
        json.dumps(payload),
        timeout_seconds=AI_ASSISTANT_TIMEOUT_SECONDS,
        retries=AI_ASSISTANT_MAX_RETRIES,
        cooldown_seconds=AI_ASSISTANT_FAILURE_COOLDOWN_SECONDS,
    )
    if not isinstance(result, dict):
        return _assistant_fallback(structured_ai_failure_message())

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
            return _assistant_fallback(
                "I understood that as a filter request, but I couldn't turn "
                "it into a valid filter."
            )
        return {"intent": "filter", "spec": clean,
                "message": chat_message or "Filter applied."}

    if intent == "remove":
        if not isinstance(spec, dict) or spec.get("target_id") not in valid_ids:
            return _assistant_fallback(
                "I couldn't match that to a visible chart or scorecard on the dashboard."
            )
        return {"intent": "remove", "spec": {"target_id": spec["target_id"]},
                "message": chat_message or "Removed it."}

    if intent == "show":
        if not isinstance(spec, dict) or spec.get("target_id") not in valid_ids:
            return _assistant_fallback(
                "I couldn't match that to a chart or scorecard I can show again."
            )
        return {"intent": "show", "spec": {"target_id": spec["target_id"]},
                "message": chat_message or "Showing it again."}

    if intent == "modify":
        if not isinstance(spec, dict) or spec.get("target_id") not in valid_ids:
            return _assistant_fallback(
                "I couldn't tell which chart you wanted to change."
            )
        changes = spec.get("changes")
        if not isinstance(changes, dict) or not changes:
            return _assistant_fallback(
                "I understood that as a chart change, but I couldn't extract the actual change."
            )
        allowed = {k: v for k, v in changes.items()
                   if k in (
                       "type", "x", "y", "agg", "title", "bin_count", "sort",
                       "top_n", "orientation", "time_grain",
                   )}
        if "agg" in allowed:
            raw_agg = str(allowed["agg"] or "").lower()
            allowed["agg"] = _CHART_AGG_SYNONYMS.get(raw_agg, raw_agg)
        for key in ("x", "y"):
            if key in allowed and allowed[key] is not None and allowed[key] not in types:
                return _columns_refusal(allowed[key], types)
        if "sort" in allowed and allowed["sort"] not in _CHART_SORTS:
            return _assistant_fallback(
                "I can sort charts by value or label, ascending or descending."
            )
        if "orientation" in allowed and allowed["orientation"] not in _CHART_ORIENTATIONS:
            return _assistant_fallback(
                "I can switch bar charts between horizontal and vertical."
            )
        if "time_grain" in allowed and allowed["time_grain"] not in _LINE_TIME_GRAINS:
            return _assistant_fallback(
                "I can group line charts by day, week, month, quarter, or leave them on auto."
            )
        if "bin_count" in allowed:
            try:
                allowed["bin_count"] = int(allowed["bin_count"])
            except (TypeError, ValueError):
                return _assistant_fallback(
                    "Histogram bin counts need to be a whole number."
                )
        if "top_n" in allowed:
            try:
                allowed["top_n"] = int(allowed["top_n"])
            except (TypeError, ValueError):
                return _assistant_fallback(
                    "Top N needs to be a whole number."
                )
        if not allowed:
            return _assistant_fallback(
                "I understood the chart reference, but not the specific change."
            )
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
            return _assistant_fallback()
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
            if spec.get("sort") in _CHART_SORTS:
                clean["sort"] = spec.get("sort")
            if spec.get("orientation") in _CHART_ORIENTATIONS:
                clean["orientation"] = spec.get("orientation")
            if spec.get("time_grain") in _LINE_TIME_GRAINS:
                clean["time_grain"] = spec.get("time_grain")
            try:
                if spec.get("bin_count") is not None:
                    clean["bin_count"] = int(spec.get("bin_count"))
                if spec.get("top_n") is not None:
                    clean["top_n"] = int(spec.get("top_n"))
            except (TypeError, ValueError):
                return _assistant_fallback(
                    "I could not use the requested chart setting because one of the numeric options was invalid."
                )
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
