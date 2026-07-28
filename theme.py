"""Design system for the dashboard, extracted from the user's reference design.

Pure Python (no Streamlit import): this module only produces CSS and HTML
strings that app.py injects. Palette: deep forest green on warm cream,
white cards, serif display type (Fraunces), Inter body.
"""

from __future__ import annotations

import math

PALETTE = {
    # User's design tokens (converted from OKLCH to sRGB hex)
    "green_deep": "#1C5757",   # primary — oklch(0.42 0.06 195), deep teal
    "amber": "#E4AC59",        # accent — oklch(0.78 0.12 75), warm amber
    "green_text": "#308E63",   # success — oklch(0.58 0.11 160), positive deltas
    "rust": "#C5372F",         # destructive — oklch(0.55 0.18 28), negative deltas
    "cream": "#FDFAF4",        # background — oklch(0.985 0.008 85)
    "ink": "#112227",          # text — oklch(0.24 0.025 220)
    # Derived supporting tones (tints of the tokens above)
    "green_mid": "#447D7C",    # secondary chart series
    "green_soft": "#D9ECEC",   # icon chips, badges
    "card": "#FFFFFF",
    "border": "#E8E4DC",
    "grid": "#E2DED5",         # chart gridlines
    "muted": "#57666B",        # labels, captions
}

GLOBAL_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif;
    color: {PALETTE["ink"]};
}}
h1, h2, h3 {{
    font-family: 'Fraunces', Georgia, serif !important;
    font-weight: 600 !important;
    color: {PALETTE["ink"]} !important;
    letter-spacing: -0.01em;
}}

/* KPI cards ------------------------------------------------------------- */
.kpi-card {{
    background: {PALETTE["card"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 16px;
    padding: 18px 20px 16px 20px;
    min-height: 138px;
}}
.kpi-top {{
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 14px;
}}
.kpi-chip {{
    width: 34px; height: 34px; border-radius: 10px;
    background: {PALETTE["green_soft"]};
    display: flex; align-items: center; justify-content: center;
}}
.kpi-chip svg {{ stroke: {PALETTE["green_deep"]}; }}
.kpi-delta {{
    font-size: 12.5px; font-weight: 600;
}}
.kpi-delta.up   {{ color: {PALETTE["green_text"]}; }}
.kpi-delta.down {{ color: {PALETTE["rust"]}; }}
.kpi-delta.flat {{ color: {PALETTE["muted"]}; }}
.kpi-value {{
    font-family: 'Fraunces', Georgia, serif;
    font-size: 34px; font-weight: 600; line-height: 1.1;
    color: {PALETTE["ink"]};
}}
.kpi-label {{
    font-size: 13.5px; color: {PALETTE["muted"]}; margin-top: 6px;
}}

/* AI summary card -------------------------------------------------------- */
.summary-card {{
    background: linear-gradient(135deg, #F4F6F0 0%, {PALETTE["card"]} 65%);
    border: 1px solid {PALETTE["border"]};
    border-radius: 18px;
    padding: 22px 26px;
    margin: 6px 0 10px 0;
}}
.summary-head {{
    display: flex; align-items: center; gap: 12px; margin-bottom: 10px;
}}
.summary-icon {{
    width: 34px; height: 34px; border-radius: 10px;
    background: {PALETTE["amber"]}; color: {PALETTE["ink"]};
    display: flex; align-items: center; justify-content: center;
    font-size: 16px;
}}
.summary-title {{
    font-family: 'Fraunces', Georgia, serif;
    font-size: 20px; font-weight: 600;
}}
.summary-pill {{
    font-size: 10.5px; font-weight: 600; letter-spacing: 0.08em;
    color: {PALETTE["green_deep"]}; background: {PALETTE["green_soft"]};
    border-radius: 999px; padding: 3px 10px; text-transform: uppercase;
}}
.summary-body {{
    font-size: 15px; line-height: 1.65; color: {PALETTE["ink"]};
}}

/* Chart cards (scoped: only wrappers that contain a chart title) --------- */
div[data-testid="stVerticalBlockBorderWrapper"]:has(.chart-title) {{
    background: {PALETTE["card"]};
    border: 1px solid {PALETTE["border"]} !important;
    border-radius: 16px !important;
    padding: 6px 6px 0 6px;
}}
.chart-title {{
    font-family: 'Fraunces', Georgia, serif;
    font-size: 19px; font-weight: 600; margin: 2px 0 0 2px;
}}
.chart-sub {{
    font-size: 12.5px; color: {PALETTE["muted"]}; margin: 1px 0 0 2px;
}}

/* Buttons ----------------------------------------------------------------- */
.stButton > button[kind="primary"] {{
    border-radius: 999px;
    font-weight: 600;
}}

/* Quiet the Streamlit chrome ---------------------------------------------- */
#MainMenu, footer, [data-testid="stToolbar"] {{ visibility: hidden; }}
.block-container {{
    padding-top: 2.0rem; padding-bottom: 3rem;
    max-width: 1280px;
}}
section[data-testid="stMain"] [data-testid="stVerticalBlock"] {{
    gap: 0.8rem;
}}
/* Fallback spacing for the main area, mirroring the sidebar fix:
   real bottom margins that don't depend on Streamlit's flex-gap internals. */
section[data-testid="stMain"] [data-testid="stElementContainer"],
section[data-testid="stMain"] .element-container {{
    margin-bottom: 0.8rem;
}}

/* Page header -------------------------------------------------------------- */
.page-eyebrow {{
    font-size: 11.5px; font-weight: 600; letter-spacing: 0.14em;
    text-transform: uppercase; color: {PALETTE["green_deep"]};
    margin-bottom: 2px;
}}
h1.page-title {{
    font-family: 'Fraunces', Georgia, serif !important;
    font-size: 32px !important; font-weight: 600 !important;
    line-height: 1.15 !important;
    color: {PALETTE["ink"]} !important;
    margin: 0 !important; padding: 0 !important;
}}
.page-sub {{
    font-size: 14.5px; color: {PALETTE["muted"]};
    margin: 4px 0 14px 0 !important;
}}

/* Step indicator ------------------------------------------------------------ */
.stepper {{
    display: flex; gap: 8px; align-items: center;
    margin: 4px 0 12px 0 !important;
}}
.step-pill {{
    font-size: 12px; font-weight: 600; border-radius: 999px;
    padding: 5px 14px; border: 1px solid {PALETTE["border"]};
    color: {PALETTE["muted"]}; background: {PALETTE["card"]};
}}
.step-pill.active {{
    background: {PALETTE["green_deep"]}; color: #FFFFFF;
    border-color: {PALETTE["green_deep"]};
}}
.step-pill.done {{
    background: {PALETTE["green_soft"]}; color: {PALETTE["green_deep"]};
    border-color: {PALETTE["green_soft"]};
}}
.step-arrow {{ color: {PALETTE["border"]}; font-size: 13px; }}

/* File uploader ---------------------------------------------------------- */
section[data-testid="stFileUploaderDropzone"] {{
    background: {PALETTE["card"]};
    border: 1.5px dashed {PALETTE["green_deep"]};
    border-radius: 16px;
    padding: 26px 22px;
}}
section[data-testid="stFileUploaderDropzone"] button {{
    border-radius: 999px;
    border: 1px solid {PALETTE["green_deep"]};
    color: {PALETTE["green_deep"]};
}}

/* Sidebar -------------------------------------------------------------- */
section[data-testid="stSidebar"] {{
    background: {PALETTE["card"]};
    border-right: 1px solid {PALETTE["border"]};
}}
section[data-testid="stSidebar"] .block-container {{
    padding-top: 1.6rem;
}}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
    gap: 0.55rem;
}}
/* Fallback spacing that does not depend on Streamlit's flex-gap internals:
   put a real bottom margin on each element container in the sidebar. */
section[data-testid="stSidebar"] [data-testid="stElementContainer"],
section[data-testid="stSidebar"] .element-container {{
    margin-bottom: 0.55rem;
}}
.side-brand {{
    display: flex; align-items: center; gap: 10px; margin-bottom: 2px;
}}
.side-mark {{
    width: 30px; height: 30px; border-radius: 9px;
    background: {PALETTE["green_deep"]}; color: #FFFFFF;
    display: flex; align-items: center; justify-content: center;
    font-family: 'Fraunces', Georgia, serif; font-size: 15px; font-weight: 600;
}}
.side-name {{
    font-family: 'Fraunces', Georgia, serif;
    font-size: 21px; font-weight: 600; color: {PALETTE["ink"]};
}}
.side-status {{
    display: flex; align-items: flex-start; gap: 8px;
    font-size: 12.5px; line-height: 1.45; color: {PALETTE["muted"]};
    background: {PALETTE["cream"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 10px; padding: 8px 11px;
    margin: 10px 0 14px 0 !important;
}}
.side-status .dot {{
    width: 8px; height: 8px; border-radius: 999px; margin-top: 4px;
    flex: 0 0 8px;
}}
.side-status .dot.on  {{ background: {PALETTE["green_text"]}; }}
.side-status .dot.off {{ background: {PALETTE["amber"]}; }}

/* Landing page hero (left column, next to the mock preview) --------------- */
.landing-brand {{ margin-bottom: 30px; }}
.landing-hero {{
    text-align: left; padding-top: 18px;
}}
.hero-eyebrow {{
    font-size: 11.5px; font-weight: 600; letter-spacing: 0.14em;
    text-transform: uppercase; color: {PALETTE["green_deep"]};
    margin-bottom: 8px;
}}
h1.landing-hero-title {{
    font-family: 'Fraunces', Georgia, serif !important;
    font-size: 36px !important; font-weight: 600 !important;
    line-height: 1.18 !important;
    color: {PALETTE["ink"]} !important;
    margin: 0 !important; padding: 0 !important;
}}
.landing-hero-sub {{
    font-size: 15px; line-height: 1.6; color: {PALETTE["muted"]};
    margin: 14px 0 0 0; max-width: 460px;
}}

/* Example-dashboard mock (right column of the hero) ------------------------ */
.mock-card {{
    background: {PALETTE["card"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 16px;
    padding: 18px 20px;
    margin-top: 18px;
}}
.mock-chrome {{ display: flex; gap: 6px; margin-bottom: 16px; }}
.mock-chrome span {{
    width: 8px; height: 8px; border-radius: 999px; background: {PALETTE["border"]};
}}
.mock-kpis {{ display: flex; gap: 22px; margin-bottom: 16px; }}
.mock-kpi-value {{
    font-family: 'Fraunces', Georgia, serif;
    font-size: 22px; font-weight: 600; color: {PALETTE["ink"]};
}}
.mock-kpi-label {{ font-size: 11px; color: {PALETTE["muted"]}; margin-top: 2px; }}
.mock-chart {{
    display: flex; align-items: flex-end; gap: 8px; height: 84px; margin-bottom: 12px;
}}
.mock-bar {{
    flex: 1; border-radius: 4px 4px 0 0;
    background: linear-gradient(180deg, {PALETTE["green_mid"]}, {PALETTE["green_deep"]});
}}
.mock-bar.alt {{ background: {PALETTE["amber"]}; opacity: 0.85; }}
.mock-caption {{
    font-size: 11px; color: {PALETTE["muted"]}; text-align: center; font-style: italic;
}}

/* Sample section headline (the dominant, primary action) ------------------- */
.sample-headline {{ text-align: center; margin: 36px 0 18px 0; }}
h2.sample-headline-title {{
    font-family: 'Fraunces', Georgia, serif !important;
    font-size: 24px !important; font-weight: 600 !important;
    color: {PALETTE["ink"]} !important; margin: 0 !important;
}}
.sample-headline-sub {{
    font-size: 13.5px; color: {PALETTE["muted"]}; margin-top: 4px;
}}

/* How it works (3-step explainer) ------------------------------------------ */
.hiw-row {{
    display: flex; gap: 14px; flex-wrap: wrap;
    margin: 0 0 22px 0;
}}
.hiw-card {{
    flex: 1 1 200px;
    background: {PALETTE["card"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 14px;
    padding: 16px 18px;
}}
.hiw-num {{
    width: 26px; height: 26px; border-radius: 999px;
    background: {PALETTE["green_deep"]}; color: #FFFFFF;
    display: flex; align-items: center; justify-content: center;
    font-size: 12.5px; font-weight: 600; margin-bottom: 10px;
}}
.hiw-title {{
    font-family: 'Fraunces', Georgia, serif;
    font-size: 16.5px; font-weight: 600; margin-bottom: 4px;
}}
.hiw-body {{
    font-size: 13px; line-height: 1.5; color: {PALETTE["muted"]};
}}

/* Trust row ------------------------------------------------------------------ */
.trust-row {{
    display: flex; gap: 14px; flex-wrap: wrap;
    margin: 0 0 24px 0;
}}
.trust-item {{
    flex: 1 1 200px; display: flex; gap: 10px;
    background: {PALETTE["green_soft"]};
    border-radius: 12px; padding: 12px 14px;
}}
.trust-mark {{
    width: 20px; height: 20px; border-radius: 999px; flex: 0 0 20px;
    background: {PALETTE["green_deep"]}; color: #FFFFFF;
    display: flex; align-items: center; justify-content: center;
    font-size: 11px; font-weight: 700;
}}
.trust-title {{
    font-size: 13px; font-weight: 600; color: {PALETTE["ink"]};
}}
.trust-body {{
    font-size: 12px; line-height: 1.45; color: {PALETTE["muted"]}; margin-top: 2px;
}}

/* Sample-data quick start ---------------------------------------------------- */
.sample-caption {{
    text-align: center; font-size: 13px; color: {PALETTE["muted"]};
    margin: 22px 0 8px 0;
}}
.sample-desc {{
    text-align: center; font-size: 12px; line-height: 1.4;
    color: {PALETTE["muted"]}; margin: 6px 4px 0 4px;
}}

/* Assistant chat ---------------------------------------------------------- */
.chat-msg {{
    font-size: 13px; line-height: 1.5;
    border-radius: 12px; padding: 8px 11px;
    margin: 2px 0;
}}
.chat-msg.user {{
    background: {PALETTE["green_soft"]}; color: {PALETTE["ink"]};
    border: 1px solid {PALETTE["border"]};
}}
.chat-msg.ai {{
    background: {PALETTE["cream"]}; color: {PALETTE["ink"]};
    border: 1px solid {PALETTE["border"]};
}}

/* Chart interpretation strip --------------------------------------------- */
.chart-interpret {{
    font-size: 13px; line-height: 1.55; color: {PALETTE["ink"]};
    background: {PALETTE["cream"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 10px; padding: 9px 12px; margin: 2px 4px 10px 4px;
}}
.chart-interpret .summary-pill {{ margin-right: 6px; }}

/* AI capacity bar (sidebar) ---------------------------------------------- */
.cap-wrap {{
    background: {PALETTE["cream"]}; border: 1px solid {PALETTE["border"]};
    border-radius: 10px; padding: 11px 12px; margin: 0 0 14px 0;
}}
.cap-row {{
    display: flex; align-items: baseline; justify-content: space-between;
    margin-bottom: 7px;
}}
.cap-label {{
    font-size: 10.5px; font-weight: 600; letter-spacing: 0.08em;
    text-transform: uppercase; color: {PALETTE["muted"]};
}}
.cap-pct {{
    font-family: 'Fraunces', Georgia, serif; font-size: 17px; font-weight: 600;
    color: {PALETTE["ink"]};
}}
.cap-pct-suffix {{
    font-family: 'Inter', sans-serif; font-size: 10.5px; font-weight: 600;
    color: {PALETTE["muted"]}; margin-left: 3px;
}}
.cap-track {{
    height: 8px; border-radius: 999px; background: {PALETTE["border"]};
    overflow: hidden;
}}
.cap-fill {{ height: 100%; border-radius: 999px; transition: width .5s ease; }}
.cap-fill.ok   {{ background: {PALETTE["green_text"]}; }}
.cap-fill.low  {{ background: {PALETTE["amber"]}; }}
.cap-fill.none {{ background: {PALETTE["rust"]}; }}
.cap-sub {{
    font-size: 11.5px; color: {PALETTE["muted"]}; line-height: 1.4; margin-top: 8px;
}}
.cap-sub strong {{ color: {PALETTE["ink"]}; font-weight: 600; }}
.cap-est {{
    font-size: 11px; color: {PALETTE["muted"]}; margin-top: 6px;
}}
.cap-note {{
    font-size: 10.5px; color: {PALETTE["muted"]}; line-height: 1.4;
    margin-top: 8px; padding-top: 8px; border-top: 1px dashed {PALETTE["border"]};
}}
</style>
"""

# Injected only on the landing view — the sidebar (Start over / AI status)
# has nothing to act on before someone has entered the tool.
HIDE_SIDEBAR_CSS = """
<style>
section[data-testid="stSidebar"] { display: none; }
</style>
"""

_ICONS = {
    "rows": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke-width="2"><path d="M3 5h18M3 12h18M3 19h18"/></svg>',
    "sum": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke-width="2"><path d="M18 4H6l7 8-7 8h12"/></svg>',
    "avg": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke-width="2"><path d="M4 19L19 4M7 4h4v4M13 16h4v4" transform="translate(0.5,0.5)"/></svg>',
    "tag": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke-width="2"><path d="M20 12l-8 8-9-9V4h7z"/><circle cx="7.5" cy="7.5" r="1.4"/></svg>',
}


def compact(value: float) -> str:
    """77123.4 -> '77.1K'; 1_240_000 -> '1.2M'; 42 -> '42'."""
    a = abs(value)
    if a >= 1_000_000:
        s = f"{value / 1_000_000:.1f}M"
    elif a >= 1_000:
        s = f"{value / 1_000:.1f}K"
    elif a >= 100 or value == int(value):
        s = f"{value:,.0f}"
    else:
        s = f"{value:,.2f}"
    return s.replace(".0K", "K").replace(".0M", "M")


def kpi_card(label: str, value: str, delta_text: str = "",
             direction: str = "flat", icon: str = "rows") -> str:
    arrow = {"up": "↗", "down": "↘", "flat": "·"}[direction]
    delta_html = (
        f'<div class="kpi-delta {direction}">{arrow} {delta_text}</div>'
        if delta_text else "<div></div>"
    )
    return f"""
<div class="kpi-card">
  <div class="kpi-top">
    <div class="kpi-chip">{_ICONS.get(icon, _ICONS["rows"])}</div>
    {delta_html}
  </div>
  <div class="kpi-value">{value}</div>
  <div class="kpi-label">{label}</div>
</div>"""


def summary_card(text: str, is_ai: bool) -> str:
    pill = "AI summary" if is_ai else "Data summary"
    return f"""
<div class="summary-card">
  <div class="summary-head">
    <div class="summary-icon">✦</div>
    <div class="summary-title">In plain language</div>
    <div class="summary-pill">{pill}</div>
  </div>
  <div class="summary-body">{text}</div>
</div>"""


STEP_NAMES = ["Upload", "Review", "Dashboard"]


def stepper(current: int) -> str:
    """1-indexed wizard progress pills: done · active · upcoming."""
    pills = []
    for i, name in enumerate(STEP_NAMES, start=1):
        cls = "active" if i == current else ("done" if i < current else "")
        mark = "✓ " if i < current else f"{i} · "
        pills.append(f'<span class="step-pill {cls}">{mark}{name}</span>')
    arrow = '<span class="step-arrow">›</span>'
    return f'<div class="stepper">{arrow.join(pills)}</div>'


def page_header(eyebrow: str, title: str, subtitle: str = "") -> str:
    sub = f'<div class="page-sub">{subtitle}</div>' if subtitle else ""
    return (f'<div class="page-eyebrow">{eyebrow}</div>'
            f'<h1 class="page-title">{title}</h1>{sub}')


def landing_hero_text(ai_on: bool = True) -> str:
    explain = (
        "and it's explained in plain English — the AI narrates, it never invents one."
        if ai_on else
        "no AI required to see it — turn one on anytime for a plain-English narration."
    )
    return f"""
<div class="landing-hero">
  <div class="hero-eyebrow">Spreadsheet in, insight out</div>
  <h1 class="landing-hero-title">Turn any spreadsheet into a dashboard your team actually understands.</h1>
  <div class="landing-hero-sub">No formulas, no pivot tables, no data team.
  Every number is computed straight from your data, {explain}</div>
</div>"""


def example_dashboard_mock() -> str:
    bar_heights = [55, 85, 40, 95, 62, 78]
    bars = "".join(
        f'<div class="mock-bar{" alt" if i % 2 else ""}" style="height:{h}%"></div>'
        for i, h in enumerate(bar_heights)
    )
    return f"""
<div class="mock-card">
  <div class="mock-chrome"><span></span><span></span><span></span></div>
  <div class="mock-kpis">
    <div>
      <div class="mock-kpi-value">1.2M</div>
      <div class="mock-kpi-label">Total sessions</div>
    </div>
    <div>
      <div class="mock-kpi-value">+18%</div>
      <div class="mock-kpi-label">vs last period</div>
    </div>
  </div>
  <div class="mock-chart">{bars}</div>
  <div class="mock-caption">Example dashboard — yours reflects your data.</div>
</div>"""


def sample_headline() -> str:
    return """
<div class="sample-headline">
  <h2 class="sample-headline-title">See a live dashboard in 10 seconds</h2>
  <div class="sample-headline-sub">Pick a sample below — no file needed, no signup.</div>
</div>"""


def upload_own_prompt() -> str:
    return '<div class="sample-caption">Have your own spreadsheet?</div>'


HOW_IT_WORKS_STEPS = [
    ("1", "Upload", "Drop in a CSV or Excel file. No account, no setup."),
    ("2", "Review", "Approve or reject each cleaning suggestion we find. "
                     "Nothing changes without your OK."),
    ("3", "Dashboard", "Get KPIs, charts, and a plain-language summary — "
                        "in your language, not analyst-speak."),
]


def how_it_works() -> str:
    cards = "".join(
        f"""<div class="hiw-card">
  <div class="hiw-num">{num}</div>
  <div class="hiw-title">{title}</div>
  <div class="hiw-body">{body}</div>
</div>""" for num, title, body in HOW_IT_WORKS_STEPS
    )
    return f'<div class="hiw-row">{cards}</div>'


TRUST_POINTS = [
    ("Numbers you can verify", "Every stat is computed by pandas. The AI only "
     "narrates it in plain English — it never invents a figure."),
    ("Works with or without AI", "No AI key configured? ClearSheet still "
     "profiles, cleans, and charts your data — just without the narration."),
    ("Nothing leaves this session", "Your file stays in memory for this "
     "session only. If AI is on, only column names and a small sample are "
     "shared — never your full dataset."),
]


def trust_badges() -> str:
    items = "".join(
        f"""<div class="trust-item">
  <div class="trust-mark">✓</div>
  <div>
    <div class="trust-title">{title}</div>
    <div class="trust-body">{body}</div>
  </div>
</div>""" for title, body in TRUST_POINTS
    )
    return f'<div class="trust-row">{items}</div>'


def sample_demo_banner(sample_label: str) -> str:
    return (f'<div class="chart-interpret"><span class="summary-pill">Sample '
            f'data</span>You\'re exploring <strong>{sample_label}</strong> — '
            f'see how ClearSheet catches data issues and builds your '
            f'dashboard automatically.</div>')


def sidebar_brand() -> str:
    return ('<div class="side-brand"><div class="side-mark">CS</div>'
            '<div class="side-name">ClearSheet</div></div>')


def ai_status(enabled: bool, provider_label: str = "Groq") -> str:
    if enabled:
        dot, text = "on", "AI enhancement is on."
    else:
        dot, text = "off", (f"AI is off (no {provider_label} key) — running in "
                            "rules-based mode. Everything still works.")
    return (f'<div class="side-status"><span class="dot {dot}"></span>'
            f'<span>{text}</span></div>')


def _fmt_duration(seconds: float | None) -> str | None:
    """Seconds -> '3h 42m' / '51m' / 'under 1m'. None if not a usable value."""
    if not seconds or seconds < 0:
        return None
    h, rem = divmod(int(seconds), 3600)
    m = rem // 60
    if h and m:
        return f"{h}h {m:02d}m"
    if h:
        return f"{h}h"
    if m:
        return f"{m}m"
    return "under 1m"


def ai_capacity(quota: dict | None, session_tokens: int = 0,
                low_pct: float = 0.20, provider_label: str = "your AI provider") -> str:
    """Sidebar AI-capacity panel driven by ai.last_quota().

    Shows requests remaining today (real, header-backed) plus its reset
    countdown, and an optional per-session token estimate. Before the first
    AI call of the process there is no header data, so it shows a neutral
    'available after your first request' state rather than a fake 0/100%.

    The headline number always says "remaining" explicitly (never a bare
    percentage) so it can't be misread as usage/exposure at a glance.
    provider_label names the active backend (e.g. "Groq"/"OpenAI") so the
    disclosure stays accurate no matter which one is configured.
    """
    note = (f"Tracks ClearSheet's daily {provider_label} request allowance — "
            "not how much of your spreadsheet data is sent per request.")
    limit = (quota or {}).get("req_limit")
    remaining = (quota or {}).get("req_remaining")

    if not limit or remaining is None:  # no call yet this process
        return (
            '<div class="cap-wrap">'
            '<div class="cap-row"><span class="cap-label">AI capacity today</span>'
            f'<span class="cap-pct" style="color:{PALETTE["muted"]}">—</span></div>'
            '<div class="cap-track"><div class="cap-fill" style="width:0"></div></div>'
            '<div class="cap-sub">Available after your first AI request.</div>'
            f'<div class="cap-note">{note}</div>'
            '</div>'
        )

    pct = max(0.0, min(1.0, remaining / limit))
    state = "none" if remaining <= 0 else ("low" if pct < low_pct else "ok")
    reset = _fmt_duration((quota or {}).get("req_reset_s"))

    if state == "none":
        sub = ('<strong>Daily limit reached.</strong> ClearSheet is using its '
               'built-in analysis.')
        if reset:
            sub += f' Full AI capacity returns in {reset}.'
    else:
        sub = f'<strong>{remaining:,}</strong> of {limit:,} requests left'
        if reset:
            sub += f' · resets in {reset}'

    est = ''
    if session_tokens > 0:
        est = (f'<div class="cap-est">≈ {compact(session_tokens)} tokens used '
               f'this session (estimate)</div>')

    # Floor, don't round: rounding 999/1000 up to "100% remaining" would
    # overstate capacity on a number clients treat as literal.
    pct_int = math.floor(pct * 100)

    return (
        '<div class="cap-wrap">'
        '<div class="cap-row"><span class="cap-label">AI capacity today</span>'
        f'<span class="cap-pct">{pct_int}%'
        f'<span class="cap-pct-suffix">remaining</span></span></div>'
        f'<div class="cap-track"><div class="cap-fill {state}" '
        f'style="width:{pct_int}%"></div></div>'
        f'<div class="cap-sub">{sub}</div>{est}'
        f'<div class="cap-note">{note}</div>'
        '</div>'
    )
