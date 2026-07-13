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
