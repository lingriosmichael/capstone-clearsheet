# 📊 ClearSheet

Upload a spreadsheet → review an automated quality check and cleaning
suggestions → get an instant interactive dashboard with a plain-language
business summary and a built-in assistant you can ask questions.

Built for non-technical business users: no formulas, no pivot tables, no code.

## How it works

A three-step wizard on a single page:

1. **Upload** — drop in a `.csv` or `.xlsx` file (multi-sheet workbooks get a
   sheet selector). Optionally **add a second table** and ClearSheet suggests
   join keys and merges them for you (see "Joining a second table" below).
2. **Review** — the app profiles your data with pandas (column types, missing
   values, duplicates, outliers) and proposes concrete **cleaning fixes** you
   can apply or reject one by one. If a Groq API key is configured, AI explains
   the findings in plain language and suggests friendly labels and types. You
   accept or override everything before continuing.
3. **Dashboard** — interactive Plotly charts chosen for your data, scorecard
   KPIs, a business-friendly summary banner, and an assistant you can chat with
   to ask questions, filter, and reshape the dashboard. Sidebar controls let
   you show/hide anything or add your own charts, scorecards, and filters.

## Architecture principle

**Pandas computes, the LLM communicates.** All statistics, type inference,
quality checks, cleaning, filtering, and query answers are deterministic
pandas code. The LLM (Groq, `llama-3.3-70b-versatile`) only interprets,
ranks, labels, and turns your questions into *specs* — it never generates a
number, so it can never hallucinate one. Every structured AI response is
strict JSON, validated against the real DataFrame before anything is
rendered or computed; anything referencing a non-existent column is silently
discarded.

```
app.py         Wizard UI — the only file that imports Streamlit
profiling.py   Type inference, quality checks, cleaning candidates, summary stats (pure pandas)
charts.py      Heuristic chart candidates, spec validation, themed Plotly figures
views.py       Filters and whitelisted queries — the engine behind the assistant (pure pandas)
merge.py       Join-key suggestion and deterministic two-table merge (pure pandas)
ai.py          Groq calls, strict-JSON parsing, fallbacks
theme.py       Design system: OKLCH-derived palette, CSS, KPI/summary/stepper components
config.py      Model name, limits, constants
samples/       Demo Excel files (see "Demo sample files" below)
.streamlit/
  config.toml         Streamlit theme (token-derived colors) + 50 MB upload cap
  secrets.toml.example  Template — copy to secrets.toml and add your Groq key
```

The visual design follows the project's OKLCH design tokens (deep teal
primary, warm cream background, amber accent; Fraunces display / Inter
body). All tokens live in `theme.py` as hex with their OKLCH source
annotated; `charts.py` registers a matching Plotly template.

## The cleaning step

In the Review step, ClearSheet scans your data and proposes fixes. Nothing
changes until you decide — each suggestion has an explicit Apply / Reject
choice, and untouched suggestions keep their sensible default. Detections
include:

- **Quick fixes** — missing-value sentinels (`N/A`, `-`, `999`, …), likely
  typos in category values, inconsistent formatting variants, and exact
  duplicate rows.
- **Reviewed suggestions** — semantic category merges (values that mean the
  same thing), mixed data types in one column, missing numeric values,
  statistical outliers, ambiguous date formats, implausible values, and
  cross-column consistency rules (e.g. a total that should equal the sum of
  its parts).

With a Groq key, the AI adds a plain-language reason to each suggestion; the
detections themselves are always deterministic pandas.

## The dashboard assistant

Below the charts, a chat assistant lets you steer the dashboard in plain
language. The LLM only emits a validated spec — pandas does the work — so
answers can never contradict the numbers. You can:

- **Ask questions** ("what's the average order value in the North region?") and
  get a computed answer.
- **Add, remove, or retitle** charts and scorecards.
- **Filter** the whole dashboard to a subset of rows (the summary and every
  chart update together).
- **Undo** the last change or **reset** the dashboard.

Every chart also has an **Interpret** button that turns that chart's
aggregates into a short plain-language reading.

## Joining a second table

In the Upload step, "🔗 Add another table (optional)" lets you bring in a
lookup or companion file. ClearSheet ranks candidate join keys (exact
column-name matches first, then value overlap), aligns mismatched dtypes so
matches aren't silently dropped, and reports how many rows matched before you
commit. Inner and left joins are supported. The combined upload must stay
under the size cap in `config.py`.

## Fallback mode

If `GROQ_API_KEY` is missing (or any call fails), the app keeps working —
the AI layer is an enhancement, never a single point of failure:

- Profiling and cleaning detection still run (pandas), just without AI
  explanations.
- Heuristic rules still pick sensible charts (date + number → line,
  category + number → bar, …).
- A templated statistical summary replaces the AI-written one.
- The assistant's manual counterparts still work: add-chart, add-scorecard,
  and add-filter forms in the sidebar don't need AI at all.

### Architecture chart

```mermaid
flowchart LR
    A["1 · Upload<br/><small>app.py · merge.py</small>"] --> B["2 · Review<br/><small>profiling.py · ai.py</small>"]
    B --> C["3 · Dashboard<br/><small>charts.py · views.py · ai.py</small>"]
    B -. "no API key → built-in rules" .-> C
    S["config.py · theme.py"] -.-> A & B & C
```

## Installation

**Requires Python 3.10–3.12.** Python 3.13+ is not yet supported by the
pinned dependencies — newer interpreters can install mismatched native
wheels (pyarrow, pandas) that crash with a segmentation fault on first
use. On macOS, install a supported version with `brew install python@3.12`
and create the venv with `python3.12` explicitly.

```bash
git clone <your-repo-url>
cd clearsheet

python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install --no-cache-dir -r requirements.txt
```

## Configuration (optional, for AI features)

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

Then edit `.streamlit/secrets.toml` and paste your key:

```toml
GROQ_API_KEY = "gsk_..."
```

Get a free key at [console.groq.com](https://console.groq.com).
`secrets.toml` is listed in `.gitignore` — never commit a real key.

To change the model, edit `GROQ_MODEL` in `config.py` (one line).

## Run

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## Demo sample files

The `samples/` folder contains ready-made Excel files, each designed to
showcase a specific part of the app. All contain synthetic data.

`samples/website_traffic.xlsx` — showcase the **Dashboard**

`samples/sales_orders.xlsx` — showcase the **Review step**

`samples/marketing_campaigns.xlsx` — showcase the **multi-sheet selector**

`samples/order_accounts.csv` — the join-key companion for `sales_orders`,
used to demo **"Add another table"** (not offered as a standalone sample).

## Troubleshooting

**"Connection error" in the browser / segmentation fault in the terminal
right after uploading a file.** This is a native-library mismatch, not an
app bug — almost always pyarrow (Streamlit's DataFrame serializer) built
for the wrong Python version or CPU architecture. Checklist:

1. Confirm the venv uses Python 3.10–3.12: `python --version` inside the
   activated venv. If not, recreate it with `python3.12 -m venv .venv`.
2. On Apple Silicon Macs, confirm Python is native:
   `python -c "import platform; print(platform.machine())"` must print
   `arm64`, not `x86_64`.
3. Reinstall pyarrow without the wheel cache:
   `pip install --force-reinstall --no-cache-dir pyarrow==17.0.0`
4. Verify the fix without launching Streamlit:

   ```bash
   python -c "
   import pandas as pd, pyarrow as pa
   df = pd.read_excel('samples/website_traffic.xlsx')
   pa.Table.from_pandas(df)
   print('arrow serialization ok')
   "
   ```

If that prints the ok line, the app will run.

## Privacy

- Your data lives only in server memory for the duration of the session —
  nothing is written to disk or a database. "Start over" (or closing the
  tab) discards it.
- Only the **schema and computed aggregates** are sent to Groq: column names,
  inferred types, profiling statistics, and a 5-row sample; for chart
  interpretation, the already-aggregated values behind that one chart; for
  the assistant, your question plus the schema and current dashboard state —
  never the full dataset.
- Per Groq's API terms, inline API data is not retained or used for
  training. If your data is highly sensitive, review Groq's current data
  policy and your hosting choice as part of your own assessment.

## Verifying it works

1. **With a key:** upload `samples/website_traffic.xlsx` → read the AI
   overview and per-column suggestions → apply or reject the cleaning
   suggestions → approve → see AI-curated charts, KPI scorecards, and a
   written summary. Ask the assistant a question and add a filter.
2. **Without a key:** the identical flow completes with heuristic
   profiling, default charts, and a templated summary — no crashes.
3. Upload `samples/marketing_campaigns.xlsx` → a sheet selector appears.
4. From `samples/sales_orders.xlsx`, open "Add another table" and merge in
   `samples/order_accounts.csv` → a suggested join key and match stats appear.
5. Upload a malformed file → a friendly error, not a traceback.

## Out of scope (v1)

Drag-and-drop grid editing, saved dashboards, user accounts, data export,
geographic/map charts, and multi-series charts — all candidates for v2.
