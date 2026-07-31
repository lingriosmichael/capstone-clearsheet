"""Central configuration for the app.

Everything that might need a quick change lives here, so tweaks
(like Groq rotating its model lineup) are a one-line edit.
"""

# --- AI provider ---------------------------------------------------------------
DEFAULT_AI_PROVIDER = "groq"  # used if secrets.toml doesn't set AI_PROVIDER

AI_MODELS = {  # change here when a vendor rotates models
    "groq": "llama-3.3-70b-versatile",
    "openai": "gpt-5-mini",
}
AI_API_KEY_SECRETS = {  # provider -> the st.secrets key holding its API key
    "groq": "GROQ_API_KEY",
    "openai": "OPENAI_API_KEY",
}
AI_PROVIDER_LABELS = {  # provider -> display name for the sidebar capacity bar
    "groq": "Groq",
    "openai": "OpenAI",
}

AI_TIMEOUT_SECONDS = 45
AI_MAX_RETRIES = 1  # retries after a failed/unparseable response
AI_STRUCTURED_TIMEOUT_SECONDS = 25
AI_STRUCTURED_MAX_RETRIES = 0
AI_FAILURE_COOLDOWN_SECONDS = 45
AI_ASSISTANT_TIMEOUT_SECONDS = 30
AI_ASSISTANT_MAX_RETRIES = 1
AI_ASSISTANT_FAILURE_COOLDOWN_SECONDS = 12

# Requests-remaining share below which the sidebar capacity bar warns (amber).
CAPACITY_LOW_PCT = 0.20

# --- File handling -----------------------------------------------------------
MAX_FILE_MB = 50
MAX_COMBINED_MB = 50     # combined size cap when merging a second table in
SAMPLE_ROWS = 5          # rows sent to the LLM as a data sample
MAX_SHEET_PREVIEW = 200  # rows shown in the upload preview

# --- Sample data (landing quick-start) ----------------------------------------
# order_accounts.csv is intentionally excluded: it's the join-key companion
# file for the "Add another table" merge demo, not a standalone sample.
SAMPLE_FILES = [
    {
        "path": "samples/sales_orders.xlsx",
        "label": "Sales orders",
        "description": "Revenue by region, segment, and repeat customers.",
    },
    {
        "path": "samples/website_traffic.xlsx",
        "label": "Website traffic",
        "description": "Sessions, bounce rate, and device/country breakdowns.",
    },
    {
        "path": "samples/marketing_campaigns.xlsx",
        "label": "Marketing campaigns",
        "description": "Spend, clicks, and conversions by channel.",
    },
]

# --- Dashboard ---------------------------------------------------------------
MAX_CANDIDATE_CHARTS = 18   # heuristic candidates generated
DEFAULT_CHART_COUNT = 9     # charts shown by default (AI picks; fallback = first N)
MAX_BAR_CATEGORIES = 15     # top-N categories shown in bar charts

# --- Type system -------------------------------------------------------------
# The final types a user can assign in the review step.
FINAL_TYPES = ["number", "date", "category", "text", "boolean"]

# --- Data cleaning -------------------------------------------------------------
MIN_ROWS_FOR_CLEANING = 10  # below this, skip sentinel/typo detection entirely

SENTINEL_TOKENS = frozenset({
    "", "n/a", "na", "n.a.", "none", "null", "nil", "nan",
    "unknown", "unk", "-", "--", "?", "??", "tbd", "missing",
    "not available", "not applicable",
    "999", "-999", "9999", "-9999",
})
SENTINEL_MAX_SHARE = 0.5  # skip a column if a token is >50% of it (likely real data)

TYPO_SIMILARITY_THRESHOLD = 0.84         # difflib.SequenceMatcher.ratio() cutoff
TYPO_MAX_VARIANT_COUNT = 3               # only flag variants occurring this rarely
TYPO_MAX_VARIANT_FREQUENCY_RATIO = 0.10  # variant must be <=10% as frequent as canonical
TYPO_MIN_CANONICAL_COUNT = 5             # canonical value needs enough occurrences
TYPO_MAX_UNIQUE_VALUES = 50              # only scan columns this small

MIXED_TYPE_SAMPLE_SIZE = 500
MIXED_TYPE_MIN_BUCKET_COUNT = 2
MIXED_TYPE_MIN_BUCKET_SHARE = 0.1
SEMANTIC_CATEGORY_MAX_UNIQUE_VALUES = 80
SEMANTIC_CATEGORY_MIN_CANONICAL_COUNT = 2
SEMANTIC_CATEGORY_TOKEN_OVERLAP = 0.5
SEMANTIC_CATEGORY_SHORT_CODE_MAX_LEN = 4
SEMANTIC_GENERIC_TOKENS = frozenset({
    "account", "app", "card", "channel", "method", "mode", "pay", "payment",
    "plan", "service", "status", "type",
})

DATE_AMBIGUITY_MIN_EVIDENCE = 2  # rows needed on each side to call a date column's format "mixed"

RANGE_VIOLATION_MAX_SHARE = 0.1           # violators must be a small minority
RANGE_VIOLATION_MIN_MAJORITY_SHARE = 0.9  # the dominant sign must be at least this common
PERCENTAGE_NAME_HINTS = ("pct", "percent", "rate", "ratio")
UNIT_INTERVAL_NAME_HINTS = ("rate", "ratio", "share", "probability", "prob", "fraction")
NON_NEGATIVE_NAME_HINTS = frozenset({
    "age", "count", "days", "duration", "hour", "hours", "minute", "minutes",
    "num", "qty", "quantity", "second", "seconds", "session", "time", "views",
})
SIGNED_MEASURE_HINTS = frozenset({
    "balance", "change", "delta", "delay", "difference", "drift", "lag", "lead",
    "loss", "net", "offset", "profit", "variance",
})
RATING_NAME_HINTS = ("rating", "score")
HARD_RANGE_MAX_SHARE = 0.5
HARD_RANGE_CLIP_MAX_RELATIVE_OVERSHOOT = 0.1
RANGE_VIOLATION_DROP_ROWS_MAX_SHARE = 0.01
SCALE_INCONSISTENCY_MAX_SHARE = 0.05
OUTLIER_MAX_SHARE = 0.03

CONSISTENCY_ABS_TOLERANCE = 0.01
CONSISTENCY_REL_TOLERANCE = 0.01       # 1% relative tolerance, for float rounding
CONSISTENCY_MAX_VIOLATION_SHARE = 0.5  # if most rows "violate", the rule is probably mismatched, not the data
