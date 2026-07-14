"""Central configuration for the app.

Everything that might need a quick change lives here, so tweaks
(like Groq rotating its model lineup) are a one-line edit.
"""

# --- Groq / AI ---------------------------------------------------------------
GROQ_MODEL = "llama-3.3-70b-versatile"  # change here when Groq rotates models
GROQ_TIMEOUT_SECONDS = 30
GROQ_MAX_RETRIES = 1  # retries after a failed/unparseable response

# --- File handling -----------------------------------------------------------
MAX_FILE_MB = 50
MAX_COMBINED_MB = 50     # combined size cap when merging a second table in
SAMPLE_ROWS = 5          # rows sent to the LLM as a data sample
MAX_SHEET_PREVIEW = 200  # rows shown in the upload preview

# --- Dashboard ---------------------------------------------------------------
MAX_CANDIDATE_CHARTS = 10   # heuristic candidates generated
DEFAULT_CHART_COUNT = 4     # charts shown by default (AI picks; fallback = first N)
MAX_BAR_CATEGORIES = 15     # top-N categories shown in bar charts

# --- Type system -------------------------------------------------------------
# The final types a user can assign in the review step.
FINAL_TYPES = ["number", "date", "category", "text", "boolean"]
