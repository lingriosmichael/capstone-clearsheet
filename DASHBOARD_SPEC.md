# Dashboard Implementation Spec

## Purpose

This document describes how the ClearSheet dashboard is implemented, with a
focus on:

- how graphs are generated
- how graphs are rendered
- which libraries are involved
- how the dashboard state is assembled
- where AI is used and where it is explicitly not used

The implementation is centered around five modules:

- `app.py`: Streamlit UI, session state, and dashboard assembly
- `charts.py`: chart-spec generation, validation, and Plotly figure creation
- `profiling.py`: deterministic pandas-based data preparation and summary stats
- `ai.py`: optional AI ranking, retitling, and summary narration (provider-agnostic)
- `providers.py`: the Groq/OpenAI adapter layer `ai.py` calls through
- `views.py`: deterministic filter and query execution used by the assistant


## Stack

### Runtime/UI

- `Streamlit`
  - page shell
  - sidebar
  - file upload
  - controls and toggles
  - chart mounting via `st.plotly_chart(...)`

### Data engine

- `pandas`
  - file loading
  - type coercion
  - grouping
  - aggregation
  - date parsing
  - resampling
  - summary-stat computation

### Charting

- `plotly.express`
  - line, bar, scatter, histogram figure construction
- `plotly.graph_objects`
  - template definition
- `plotly.io`
  - template registration under the name `clearsheet`

### Optional AI

- `providers.py` — a shared adapter over the `groq` and `openai` SDKs (both
  mirror the same chat-completions call/response shape), selected at
  runtime via `ai.AISettings`:
  - schema commentary
  - chart ranking and retitling
  - plain-language summary generation
  - dashboard chat intent parsing
  - chart interpretation text
  - per-provider rate-limit/token telemetry, surfaced as the sidebar AI
    capacity bar

AI is not used to compute metrics, aggregations, axes, or plotted values.


## High-Level Flow

The dashboard is produced only after the user approves the review step.

1. User uploads a CSV or Excel file in `app.py`.
2. The user can optionally add structured narrative context in Upload:
   - what the dataset is about
   - who the summary is for
   - what it should focus on
   - extra narrative notes
3. `profiling.profile_dataframe(...)` computes deterministic profile facts.
4. User approves or overrides cleaning and final schema.
5. `profiling.apply_cleaning_fixes(...)` creates `df_cleaned`.
6. `profiling.apply_schema(...)` creates `df_final`.
7. `profiling.schema_types(...)` builds a `column -> final type` mapping.
8. `charts.candidate_charts(df_final, types)` creates candidate chart specs.
9. `charts.validate_spec(...)` filters invalid specs.
10. `ai.rank_charts(...)` optionally reorders and retitles the validated specs.
11. The first `DEFAULT_CHART_COUNT` specs are marked visible by default.
12. `profiling.compute_summary_stats(...)` computes KPI/summary inputs.
13. `store_base_summary(...)` builds the first plain-language summary from
    deterministic stats plus optional user context.
14. `step_dashboard()` renders KPI cards, summary card, and Plotly charts.
15. The user can then keep editing the dashboard through sidebar controls or
    the assistant chat without regenerating the whole dashboard.

The actual dashboard render happens in `app.py` when `step == 3`.


## Rendering Entry Point

The chart rendering path is:

1. `step_dashboard()` selects the visible specs from session state.
2. For each visible spec, it calls:

   `charts.build_figure(df, spec)`

3. The returned Plotly figure is mounted with:

   `st.plotly_chart(..., use_container_width=True, config={"displayModeBar": False})`

This means Streamlit is the host container, but Plotly is the graph renderer.


## Source of Truth for Dashboard State

Dashboard state is stored in `st.session_state` in `app.py`.

Relevant keys:

- `df_final`: fully approved dataset used by the dashboard
- `chart_specs`: all validated chart specs available to render
- `visible_charts`: chart ids currently enabled in the sidebar
- `stats`: deterministic summary stats used for KPI cards and summary
- `summary_text`: summary text shown above the charts
- `summary_is_ai`: whether summary text came from AI or fallback logic
- `context_dataset_about`: structured field describing what the dataset is about
- `context_audience`: structured field describing the target reader
- `context_focus`: structured field describing what the summary should emphasize
- `dataset_context`: optional freeform narrative notes
- `summary_context_applied`: normalized snapshot of the context used for the
  stored unfiltered dashboard summary
- `summary_cache`: cached summaries keyed by `filters + context`
- `custom_kpis`: user-added scorecard specs
- `custom_chart_count` / `custom_kpi_count`: id counters
- `types`: approved column-type map used as assistant context
- `chat_history`: recent assistant transcript
- `filters`: active global filter specs applied to the whole dashboard
- `dash_undo`: one-level snapshot for assistant undo
- `approved_state`: frozen approved dashboard state used by reset
- `hidden_kpis`: durable list of scorecards hidden by toggle or chat
- `interpretations`: cached AI chart-interpretation text
- `interp_hidden`: interpretation cache keys the user has closed

The dashboard does not recompute chart specs on every widget interaction.
Instead, it persists generated specs in session state and toggles visibility.

The summary behaves similarly:

- the full-dataset summary is stored once after approval
- filtered summaries are recomputed on demand
- filtered summaries are cached by active filters plus current narrative
  context


## Graph Generation Model

Graph generation is spec-driven.

A chart spec is a plain dictionary with this shape:

```python
{
    "id": "chart_0",
    "type": "line" | "bar" | "scatter" | "histogram",
    "x": "<column name>",
    "y": "<column name or None>",
    "agg": "sum" | "mean" | "count" | None,
    "title": "<display title>",
}
```

These specs are created by heuristics in `charts.candidate_charts(...)`.

### Candidate generation rules

The logic is intentionally simple and deterministic:

- first date column + up to first 3 numeric columns -> line charts
- up to first 2 category columns + up to first 2 numeric columns -> bar charts
- first 2 numeric columns -> one scatter plot
- up to first 2 numeric columns -> histogram charts

The module caps total candidates at `MAX_CANDIDATE_CHARTS` from `config.py`.

Current dashboard constants:

- `MAX_CANDIDATE_CHARTS = 10`
- `DEFAULT_CHART_COUNT = 4`
- `MAX_BAR_CATEGORIES = 15`

### Type dependency

Chart generation depends on the approved final schema, not raw pandas dtypes.

That matters because:

- the user can relabel columns
- the user can override types
- cleaning fixes may change downstream parseability

So the dashboard is generated from `df_final + schema_types`, not from the raw
upload.


## Identifier Handling

The dashboard treats row identifiers as a first-class concept.

A row identifier means a column such as `PassengerId`, `user_id`, or
`order_number` that is unique per row and should not be treated as a measurable
quantity.

Detection lives in `profiling.is_identifier_column(...)`:

- only integer-valued columns are considered
- the column must be near-unique across non-null rows
- naming is not used as the primary signal

`profiling.identifier_columns(...)` exposes that heuristic to the rest of the
dashboard.

### Why this exists

Summing or averaging identifiers is usually meaningless.

Examples:

- sum of order ids
- average passenger id
- median user id

Those numbers are mathematically valid but analytically wrong, so the
implementation consistently prefers row counts when an identifier is involved.

### Where identifiers are enforced

1. `charts.candidate_charts(...)`
   - removes identifier columns from the numeric-measure pool
   - generated line, bar, scatter, and histogram charts therefore do not use
     identifiers as plotted quantities
2. `add_chart_form(...)` in `app.py`
   - excludes identifiers from manual y-axis choices
3. `charts.coerce_identifier_measure(...)`
   - rewrites any bar chart that tries to `sum` or `mean` an identifier into a
     `count` bar
   - this applies no matter where the spec came from: heuristic generation,
     manual chart creation, or assistant chat
4. `add_scorecard_form(...)` in `app.py`
   - only offers `count` for identifiers or non-numeric columns
5. `build_custom_kpi(...)`
   - if a stale scorecard spec still points an additive aggregate at an
     identifier, it falls back to non-null row count instead of showing a
     misleading value
6. `ai.assistant_turn(...)`
   - receives the identifier set as context
   - coerces chart requests that sum/average identifiers into counts
   - coerces identifier scorecards to `count`
   - converts identifier-based question requests such as total/average into a
     count query where appropriate

The important design point is that identifier handling is not left to prompt
quality alone. The assistant is informed about identifiers, but deterministic
Python backstops still enforce safe behavior.


## Validation Layer

Every chart spec is validated before rendering by `charts.validate_spec(...)`.

Validation checks:

- spec must be a dict
- `type` must be one of:
  - `line`
  - `bar`
  - `scatter`
  - `histogram`
- `x` must exist in the dataframe
- `y` must exist for `line`, `bar`, and `scatter`
- `agg` must be valid for `line` and `bar`

This is the gate that prevents bad AI output or invalid user-defined chart
combinations from crashing the renderer.

`charts.validate_spec(...)` checks structural validity only. Identifier safety
is handled separately by the coercion layer described above.


## AI Role in Charting

AI does not create the initial chart universe.

It only receives already-generated candidate specs plus approved column types.
Its job is:

- choose the most relevant charts
- reorder them
- optionally replace chart titles with better business-facing titles

`ai.rank_charts(...)` returns a list like:

```python
[{"id": "chart_2", "title": "Monthly revenue trend"}]
```

The app then:

- matches those ids back to real specs
- rewrites the title when provided
- preserves all non-selected specs after the selected ones

If AI is unavailable or fails:

- the heuristic chart order is used unchanged
- the first `DEFAULT_CHART_COUNT` charts become visible

The same principle applies elsewhere in the dashboard:

- AI may choose, rename, interpret, or translate user intent
- deterministic code still computes every metric, filter, aggregation, and
  chart payload


## Chart Rendering Rules by Type

All figures are built in `charts.build_figure(...)`.

### 1. Line charts

Input rule:

- uses columns `x=date`, `y=numeric`

Processing:

- keeps only non-null rows for `x` and `y`
- coerces `x` with `pd.to_datetime(..., errors="coerce")`
- drops rows that still fail date parsing

Aggregation behavior:

- if date span is greater than 92 days, or unique dates exceed 200:
  - resample to month start with `resample("MS").agg(agg)`
- else:
  - group directly by date and aggregate

Presentation:

- Plotly Express line chart
- markers shown only when result length is `<= 40`
- unified hover mode on x-axis
- y-axis uses compact numeric tick formatting
- hover date format is `"%b %d, %Y"`

Implication:

Longer time series are automatically compressed to monthly buckets to avoid
over-dense plots.

### 2. Bar charts

Input rule:

- uses columns `x=category`, `y=numeric`

Processing:

- drop null rows
- `groupby(category)[numeric].agg(agg)`
- sort descending
- keep top `MAX_BAR_CATEGORIES`
- reverse sort for horizontal display so the largest bar appears at the top

Presentation:

- horizontal bar chart
- numeric value labels displayed outside bars
- compact tick formatting on x-axis
- no y-grid

Implication:

This chart is optimized for ranked category comparison, not exhaustive
category browsing.

### 3. Scatter charts

Input rule:

- uses `x=numeric`, `y=numeric`

Processing:

- rows missing either axis are dropped
- no aggregation is applied
- each point corresponds to one row

Presentation:

- Plotly Express scatter
- semi-transparent points
- white outline around markers
- compact numeric tick formatting on both axes

Implication:

This is the only default chart type that stays at row-level granularity.

### 4. Histograms

Input rule:

- uses one numeric column on `x`

Processing:

- null x values are dropped
- no explicit binning logic is coded here, so Plotly chooses defaults

Presentation:

- amber bars
- hover shows `x` and row count
- reduced bar gap

Implication:

Distribution behavior is mostly delegated to Plotly’s histogram defaults.


## Styling System

The charts use a custom Plotly template registered in `charts.py` as
`pio.templates["clearsheet"]`.

### Template defaults

- colorway:
  - deep teal
  - amber
  - mid teal
  - rust
  - muted green-gray
- font:
  - `Inter, sans-serif`
- transparent `paper_bgcolor`
- transparent `plot_bgcolor`
- dotted grid lines using theme grid color
- custom hover label colors
- compact margins

Every figure ends with:

```python
fig.update_layout(template="clearsheet", height=320, showlegend=False)
```

### Card and page styling

The surrounding dashboard chrome is not Plotly. It is custom CSS from
`theme.py`, injected into Streamlit through:

```python
st.markdown(theme.GLOBAL_CSS, unsafe_allow_html=True)
```

Important chart-container styles:

- white card background
- light border
- rounded corners
- small header area above each chart
- chart title in `Fraunces`
- subtitle in muted `Inter`

The actual title shown above the chart is not the Plotly figure title. It is
HTML rendered by Streamlit immediately before the Plotly chart.


## KPI Row and Summary Generation

The dashboard is more than graphs. It also includes KPI cards and one summary
block above the chart grid.

### KPI cards

Built in `build_kpis(...)` in `app.py`.

Inputs:

- `stats` from `profiling.compute_summary_stats(...)`

Built-in cards include:

- rows analyzed
- total of primary numeric metric
- average of primary numeric metric
- top category value

Custom KPI cards can be added from the sidebar using numeric columns and
aggregations from:

- `sum`
- `average`
- `median`
- `min`
- `max`

Identifiers are a special case:

- identifier columns can be counted
- they cannot meaningfully be summed or averaged
- stale identifier KPI specs fall back to count at render time

### Summary block

`profiling.compute_summary_stats(...)` produces a deterministic summary payload:

- row count
- column count
- numeric column stats:
  - sum
  - mean
  - median
  - min
  - max
  - standard deviation
  - spread as a percent of mean when available
- top category shares
- category concentration patterns:
  - leading category
  - runner-up when available
  - lead gap in percentage points
  - top-3 share
- date ranges
- simple first-half vs second-half trend:
  - first-half total
  - second-half total
  - percentage change
  - coarse direction (`up` / `down` / `flat`)
- missing-value counts
- top missingness patterns with percentages

Then:

- `current_summary_context()` assembles optional user-provided context from
  Upload/Review/Dashboard:
  - dataset purpose
  - audience
  - focus
  - extra notes
- `ai.business_summary(...)` converts the stats plus that context into prose if
  AI is enabled
- otherwise `ai.fallback_summary(...)` produces a deterministic text summary
  from the same stats and context

### Summary context model

The summary has a dedicated context feature that lives outside the dataset
itself.

Users can edit it in three places:

- Upload
- Review
- Dashboard

The fields are:

- `What is this dataset about?`
- `Who is the summary for?`
- `What should the summary focus on?`
- `Additional notes`

This context is framing, not evidence.

That means:

- it can change tone, emphasis, and audience language
- it cannot override computed facts
- it must not introduce unsupported claims

### Full vs filtered summary behavior

There are two summary modes in the dashboard:

1. Full dataset summary
   - generated once when the dashboard is approved
   - stored in `summary_text` / `summary_is_ai`
   - tied to a snapshot of the context in `summary_context_applied`
2. Filtered summary
   - recomputed from the filtered dataframe
   - uses the current structured context
   - cached in `summary_cache`

If the user edits context in Dashboard after build:

- the stored full-dataset summary is marked stale
- a `Refresh narrative with this context` action regenerates it
- filtered summaries automatically use the latest context because their cache
  key includes context


## Sidebar Editing Model

Once the dashboard exists, the sidebar becomes an editor for visibility and
extensions.

Supported interactions:

- toggle built-in KPI cards on/off
- toggle generated charts on/off
- add custom scorecards
- add custom charts
- add manual global filters
- use the assistant to add, modify, hide, filter, reset, undo, or query
  dashboard elements

Custom charts use the same spec structure as generated charts and still go
through `charts.validate_spec(...)`.

If valid:

- the spec is appended to `chart_specs`
- its id is appended to `visible_charts`

So user-added charts and heuristic charts share the same render pipeline.


## Chat Assistant

The dashboard has an optional sidebar assistant in `assistant_chat(...)` in
`app.py`.

It is additive, not foundational:

- if AI is off, the dashboard still works
- chart toggles, filter controls, and add-chart/add-scorecard forms remain
  available
- the assistant is a natural-language layer over existing dashboard actions

### Visibility

The chat panel is shown only when a valid AI key is available.

When visible, the assistant receives:

- approved column types from `current_types(df_full)`
- the current dashboard layout from `dashboard_config(...)`
- active global filters from session state
- recent conversation history
- identifier column names from `profiling.identifier_columns(df_full)`

### Intent protocol

`ai.assistant_turn(...)` converts one user message into one strict JSON action:

```python
{"intent": "...", "spec": {...} or None, "message": "..."}
```

Supported live intents are:

- `create`
- `modify`
- `remove`
- `filter`
- `undo`
- `reset`
- `answer_question`
- `clarify`
- `refuse`

The LLM never applies changes directly. `app.py` validates and executes the
intent afterward.

### Execution path

The assistant flow is:

1. `assistant_chat(...)` collects the user message.
2. `ai.assistant_turn(...)` returns a validated intent object.
3. `apply_chat_turn(...)` executes that intent against session state.
4. For analytical questions, `views.run_query(...)` computes the result.
5. `views.format_answer(...)` converts that deterministic result into display
   text.

This keeps the assistant in a planning/translation role, not a computation
role.

### What the assistant can do

`create`

- add a chart
- add a scorecard

`modify`

- update an existing chart's type, axes, aggregation, or title
- scorecards are not modifiable through chat yet

`remove`

- hide a chart
- hide a scorecard

`filter`

- add a global dashboard filter stored in `st.session_state.filters`

`undo`

- restore a one-level snapshot stored in `dash_undo`

`reset`

- clear all filters
- or restore the dashboard to the approved post-build state

`answer_question`

- ask factual questions against the current filtered view
- optionally add extra per-question filters
- all aggregation runs through `views.py`, not the LLM

### Undo and reset model

Assistant mutations snapshot the current dashboard first via `_dash_snapshot()`.

That snapshot contains:

- `chart_specs`
- `visible_charts`
- `custom_kpis`
- `filters`
- `hidden_kpis`

`undo` restores exactly that snapshot via `_dash_restore(...)`.

`reset` supports two scopes:

- `{"what": "filters"}` clears active filters only
- `{"what": "dashboard"}` restores the approved dashboard state and clears
  chat-made additions and filters

### Filter semantics

Filters created by chat and filters created manually share the same spec shape
and the same validator in `views.validate_filter(...)`.

Global filters affect:

- KPI cards
- chart rendering
- assistant questions
- chart-interpretation cache keys

Question-specific filters are additive on top of the current global filtered
view.

### Safety model

The assistant is intentionally boxed in:

- unknown columns are refused
- hallucinated dashboard ids are discarded
- invalid chart/filter/query specs are rejected
- ambiguous references should trigger `clarify`
- identifier misuse is coerced or refused as described earlier

If the AI is unavailable or returns bad JSON, the app falls back to a safe
refusal message and the manual controls remain available.

### Current limitations

- only charts can be modified through chat
- undo is one level deep
- the assistant cannot define derived columns or forecast values
- it operates strictly within the approved dataset and current dashboard state


## Chart Interpretation

Each rendered chart can optionally be described by AI via `render_interpretation(...)`.

Flow:

1. The user clicks `Interpret`.
2. `charts.chart_data_summary(...)` computes a deterministic summary payload for
   that chart under the current filters.
3. `ai.interpret_chart(...)` turns only that provided payload into 2-3
   sentences (with dataset context, if any is set, it explains *why* the
   chart matters instead of only describing it).
4. If the AI call is unavailable or fails, `ai.fallback_chart_interpretation(...)`
   builds a deterministic description from the same payload — one branch per
   chart kind (line: trend + peak/low; bar: leading category + share;
   scatter: correlation strength/direction + ranges; histogram: mean/median +
   busiest bin) — so `Interpret` never just apologizes.
5. The text is cached by `chart spec + active filters + dataset context`,
   tagged with whether it came from the model or the fallback so the UI can
   show an "AI" or "Data" pill accordingly.

This is descriptive only. Neither the AI path nor the fallback inspects raw
rows or computes aggregates itself — both only reformat what
`chart_data_summary(...)` already computed.


## AI Provider Selection and Capacity Telemetry

The active AI provider is not fixed at deploy time only — it's a per-session
choice, visible in the sidebar across all three wizard steps:

- `app.py` derives a deploy-time default from `AI_PROVIDER` in
  `secrets.toml` (falling back to `config.DEFAULT_AI_PROVIDER` if unset or
  unrecognized), then a sidebar dropdown lets the running session override
  it via `st.session_state["ai_provider"]`.
- Every `ai.py` public function takes an `AISettings` (api key + provider
  name) instead of a bare key, so switching providers requires no plumbing
  beyond that one session-state value — see "Module Responsibilities
  Summary" below.
- `ai.last_quota(provider)` is keyed by provider name rather than a single
  global. This became necessary once the provider turned into a runtime
  choice: Groq's and OpenAI's daily request allowances are independent
  numbers, and a single shared snapshot would show one vendor's numbers
  under the other's label right after a switch.
- The sidebar's "AI capacity today" bar renders from that snapshot: percent
  remaining (always suffixed "remaining", never a bare percentage, so it
  can't be misread as usage), requests left of the daily limit, a reset
  countdown, and a session token estimate. It reflects the *last completed
  call*, not a live ticker, and only updates on the next Streamlit rerun.
- Switching providers resets the session token estimate (Groq and OpenAI
  tokens aren't the same unit) but does **not** clear either provider's
  quota snapshot — switching back to a provider already used in this
  session still shows its real numbers, not a blank state.


## Error Handling and Fallbacks

### No AI key / provider call fails

The dashboard still works:

- chart candidates still come from heuristics
- validation still runs
- visible defaults still work
- summary uses deterministic fallback text
- structured summary context is still used by that fallback
- chart interpretation falls back to `ai.fallback_chart_interpretation(...)`
  instead of showing nothing

`ai.AISettings.available` gates every AI call; whether it's false because no
key is configured for the active provider, or a call raised (rate limit,
timeout, unsupported parameter for that model), the fallback path is
identical — the caller never has to distinguish "no key" from "key present
but the call failed."

### Unknown or misconfigured provider

If `AI_PROVIDER` in `secrets.toml` doesn't match a name in
`config.AI_MODELS`, `app.py` falls back to `config.DEFAULT_AI_PROVIDER`
rather than silently leaving AI in a broken "on but never works" state. A
provider selected in the sidebar without its matching API key configured
behaves like any other missing-key case above.

### Bad AI output

AI responses are treated as optional and untrusted:

- strict JSON expected
- retries are limited
- hallucinated ids are discarded
- invalid types or titles do not block the dashboard

### Chat failure

Assistant chat is also fail-safe:

- malformed AI intent output falls back to a refusal response
- invalid filter/query/chart specs are rechecked in Python
- impossible requests do not mutate the dashboard state
- manual controls remain available as a non-AI fallback

### Summary-context mismatch

The dashboard also handles narrative-context drift explicitly:

- if the current Dashboard context differs from the one used to build the
  stored summary, the app warns that the narrative is stale
- the stored full-dataset summary is not silently mutated
- filtered summaries are safe to recompute because they are derived from
  current filters plus current context

### Chart render failure

Each chart render is wrapped in `try/except` in `step_dashboard()`.
If a figure build fails, the app shows a warning for that chart and continues.


## Constraints and Current Behavior

### Hard-coded chart vocabulary

Only four chart types are supported out of the box:

- line
- bar
- scatter
- histogram

There are no:

- stacked bars
- grouped bars
- area charts
- pie charts
- box plots
- heatmaps
- dual-axis charts

### Single-series assumptions

Generated charts are single-series charts. There is no automatic `color=...`
split or faceting.

### Limited semantic selection

The chart heuristic only inspects the first few columns of each approved type:

- first date column
- first few numeric columns
- first few category columns

This keeps generation simple but means relevant later columns may never become
default candidates.

### Narrative quality still depends on the stats payload

Structured context improves framing, but it does not let the model infer facts
that are not present in `compute_summary_stats(...)`.

So better storytelling comes from the combination of:

- richer deterministic signals
- stronger prompts
- clearer user context

### Fixed chart height

All charts render at `height=320`.

### Histogram bin control

Histogram binning is left to Plotly defaults. There is no project-specific
bin-size policy in the code.


## Exact Answer: How Are the Graphs Being Rendered?

They are rendered by Plotly figures built in `charts.build_figure(...)` and
mounted into the Streamlit page with `st.plotly_chart(...)` inside
`step_dashboard()`.

More specifically:

1. `pandas` prepares or aggregates the data.
2. `plotly.express` builds the figure object.
3. `fig.update_traces(...)` and `fig.update_layout(...)` apply project styling.
4. The custom Plotly template `clearsheet` supplies default theme behavior.
5. Streamlit embeds the resulting Plotly figure in a two-column dashboard grid.


## Module Responsibilities Summary

### `app.py`

- owns UI flow
- stores session state
- triggers chart generation after schema approval
- renders the dashboard
- collects and edits structured summary context
- caches filtered summaries

### `charts.py`

- defines valid chart types and aggregations
- creates candidate chart specs
- validates specs
- converts specs into Plotly figures

### `profiling.py`

- computes deterministic profile facts
- applies cleaning and schema transformations
- computes summary stats for KPI cards and summaries
- detects identifier columns
- derives narrative-ready signals for the summary payload

### `ai.py`

- optionally reorders and retitles chart specs
- optionally writes summary prose
- optionally parses assistant chat intents
- optionally writes chart interpretations, with a deterministic fallback
  (`fallback_chart_interpretation`) when the call is unavailable or fails
- uses structured summary context for framing when present
- holds `AISettings` (api key + active provider) and threads it through
  every public function — never reads `st.secrets` itself
- delegates the actual HTTP call/response shape to `providers.py`; tracks a
  per-provider rate-limit/token snapshot for the sidebar capacity bar
- never computes chart data

### `providers.py`

- defines `AIProvider`, the interface every vendor adapter implements
- `_OpenAICompatibleProvider` holds the call/parse logic shared by Groq and
  OpenAI (both SDKs mirror the same request/response shape); per-vendor
  quirks (e.g. OpenAI's newer models requiring `max_completion_tokens`
  instead of `max_tokens`, and rejecting a custom `temperature`) are
  expressed as small overridable class attributes, not duplicated methods
- normalizes rate-limit headers into a single `{req_limit, req_remaining,
  req_reset_s}` shape regardless of vendor
- `build_provider(name, api_key, timeout)` is the only construction point —
  adding a vendor means one new subclass plus one registry entry

### `views.py`

- validates assistant-created filter specs
- applies global and per-question filters
- executes deterministic grouped queries
- formats computed answers for chat


## Recommended Extension Points

If you want to evolve this dashboard implementation, the safest extension
points are:

1. `charts.candidate_charts(...)`
   - add more candidate-generation logic
2. `charts.validate_spec(...)`
   - expand the supported spec schema
3. `charts.build_figure(...)`
   - add new figure builders
4. `profiling.compute_summary_stats(...)`
   - enrich KPI and summary inputs
5. `add_chart_form(...)` in `app.py`
   - expose more chart controls to the user
6. `ai.assistant_turn(...)` + `apply_chat_turn(...)`
   - expand the assistant's intent vocabulary safely
7. `views.run_query(...)`
   - support richer deterministic question types
8. `providers.py` — subclass `AIProvider` (or `_OpenAICompatibleProvider` for
   any other OpenAI-shaped SDK) and add one line to its registry
   - add a new AI vendor without touching `ai.py`, prompts, or app logic

The main architectural rule worth keeping is the current one:

`pandas computes, AI communicates`.
