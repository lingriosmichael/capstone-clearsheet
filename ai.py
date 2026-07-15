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

from config import (
    DEFAULT_CHART_COUNT,
    FINAL_TYPES,
    GROQ_MAX_RETRIES,
    GROQ_MODEL,
    GROQ_TIMEOUT_SECONDS,
)

_JSON_FENCE_RE = re.compile(r"```(?:json)?|```", re.IGNORECASE)


# --------------------------------------------------------------------------- #
# Client plumbing
# --------------------------------------------------------------------------- #
def is_available(api_key: str | None) -> bool:
    return bool(api_key and api_key.strip())


def _client(api_key: str):
    from groq import Groq  # lazy import: app still runs if SDK is absent

    return Groq(api_key=api_key, timeout=GROQ_TIMEOUT_SECONDS)


def _chat(api_key: str, system: str, user: str) -> str | None:
    """One chat completion; returns raw text or None on any failure."""
    try:
        client = _client(api_key)
        resp = client.chat.completions.create(
            model=GROQ_MODEL,
            max_tokens=1200,
            temperature=0.3,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return resp.choices[0].message.content
    except Exception:
        return None


def _chat_json(api_key: str, system: str, user: str) -> dict | list | None:
    """Chat expecting strict JSON. Strips fences, retries once, else None."""
    for _ in range(1 + GROQ_MAX_RETRIES):
        raw = _chat(api_key, system, user)
        if raw is None:
            continue
        cleaned = _JSON_FENCE_RE.sub("", raw).strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            continue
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


def review_schema(api_key: str | None, profile: dict) -> dict | None:
    """LLM commentary on the pandas profile. Returns validated dict or None."""
    if not is_available(api_key):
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
    result = _chat_json(api_key, _SCHEMA_SYSTEM, json.dumps(payload))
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
    api_key: str | None, candidates: list[dict], types: dict[str, str]
) -> list[dict] | None:
    """Return [{'id', 'title'}] for the AI's picks, or None for fallback."""
    if not is_available(api_key) or not candidates:
        return None
    payload = {"column_types": types, "candidates": candidates}
    result = _chat_json(api_key, _RANK_SYSTEM, json.dumps(payload))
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
    "You are a friendly business analyst. You receive statistics that were "
    "computed programmatically from the user's data. Write a 120-180 word "
    "plain-language summary of the key takeaways for a non-technical manager: "
    "trends, standouts, and anything worth attention. Use ONLY the numbers "
    "provided — never invent or extrapolate figures. No headings, no bullet "
    "points, no markdown; just warm, clear prose."
)


def business_summary(api_key: str | None, stats: dict) -> str | None:
    if not is_available(api_key):
        return None
    text = _chat(api_key, _SUMMARY_SYSTEM, json.dumps(stats))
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
    api_key: str | None, candidates: list[dict]
) -> dict[str, dict] | None:
    """LLM decision + justification for each deterministic cleaning candidate.

    Returns {candidate_id: {'action': str, 'reason': str}} for candidates the
    LLM decided on; any id not present keeps its deterministic default action.
    Returns None if AI is unavailable/fails, so callers can just use defaults.
    """
    if not is_available(api_key) or not candidates:
        return None
    payload = [
        {
            k: c[k]
            for k in ("id", "column", "kind", "description", "allowed_actions", "detail")
        }
        for c in candidates
    ]
    result = _chat_json(api_key, _CLEANING_SYSTEM, json.dumps(payload))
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


def propose_consistency_rules(api_key: str | None, profile: dict) -> list[dict] | None:
    """LLM-proposed cross-column rules, validated against real column names.

    The LLM only proposes WHAT relationship to check, from a fixed
    vocabulary of rule types — profiling.evaluate_consistency_rules does the
    actual evaluation against the real DataFrame, so the LLM never asserts a
    violation itself, only points at what to look at.
    """
    if not is_available(api_key):
        return None
    payload = {
        "columns": [
            {"name": c["name"], "inferred_type": c["inferred_type"]}
            for c in profile["columns"]
        ],
        "sample_rows": profile["sample_rows"],
    }
    result = _chat_json(api_key, _CONSISTENCY_SYSTEM, json.dumps(payload))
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


def fallback_summary(stats: dict) -> str:
    """Templated summary from the same stats — used when AI is unavailable."""
    parts = [
        f"Your dataset contains {stats['row_count']:,} rows across "
        f"{stats['column_count']} columns."
    ]
    for col, rng in stats.get("date_range", {}).items():
        parts.append(f"'{col}' spans {rng['from']} to {rng['to']}.")
    for col, s in list(stats.get("numeric", {}).items())[:3]:
        parts.append(
            f"'{col}' totals {s['sum']:,} with an average of {s['mean']:,} "
            f"(range {s['min']:,} to {s['max']:,})."
        )
    for col, top in stats.get("categories", {}).items():
        if not top:
            continue
        leader, share = next(iter(top.items()))
        parts.append(f"The most common '{col}' is {leader} ({share} of rows).")
    trend = stats.get("trend")
    if trend:
        direction = "up" if trend["second_half_vs_first_half_pct"] >= 0 else "down"
        parts.append(
            f"'{trend['metric']}' trended {direction} "
            f"{abs(trend['second_half_vs_first_half_pct'])}% in the later half "
            f"of the period compared with the earlier half."
        )
    if stats.get("missing_values"):
        parts.append(
            "Note: some columns contain missing values, which are excluded "
            "from the charts."
        )
    return " ".join(parts)
