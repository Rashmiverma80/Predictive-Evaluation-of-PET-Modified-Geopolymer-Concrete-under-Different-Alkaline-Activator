"""Theme palettes, publication-grade CSS, and Plotly styling helpers."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

DARK_PALETTE = {
    "mode": "Dark",
    "bg": "#000000",
    "sidebar_bg": "#06080C",
    "card": "#0D1117",
    "card_alt": "#131922",
    "border": "#1F2937",
    "border_strong": "#334155",
    "text": "#F3F4F6",
    "text_muted": "#9CA3AF",
    "text_dim": "#6B7280",
    "accent": "#38BDF8",      # Sky blue (primary)
    "accent_2": "#F97316",    # Amber/orange (secondary)
    "success": "#10B981",     # Emerald
    "danger": "#F43F5E",      # Rose
    "warning": "#F59E0B",     # Amber
    "purple": "#A78BFA",      # Violet
    "neutral": "#94A3B8",     # Slate
    "grid": "rgba(148, 163, 184, 0.14)",
    "zero_line": "rgba(243, 244, 246, 0.45)",
    "envelope_fill": "rgba(56, 189, 248, 0.10)",
    "band95_fill": "rgba(56, 189, 248, 0.16)",
    "band90_fill": "rgba(16, 185, 129, 0.24)",
    "hover_bg": "#111827",
    "hover_border": "#374151",
    "plotly_template": "plotly_dark",
    "seq_scale": "Viridis",
    "div_scale": "RdBu_r",
    "kde_scale": [
        [0.0, "#0D1117"],
        [0.25, "#0C4A6E"],
        [0.55, "#0284C7"],
        [0.80, "#38BDF8"],
        [1.0, "#E0F2FE"],
    ],
}

LIGHT_PALETTE = {
    "mode": "Light",
    "bg": "#FFFFFF",
    "sidebar_bg": "#F8FAFC",
    "card": "#F8FAFC",
    "card_alt": "#F1F5F9",
    "border": "#E2E8F0",
    "border_strong": "#CBD5E1",
    "text": "#0F172A",
    "text_muted": "#475569",
    "text_dim": "#64748B",
    "accent": "#1D4ED8",      # Publication royal blue
    "accent_2": "#C2410C",    # Publication burnt orange
    "success": "#047857",     # Deep emerald
    "danger": "#BE123C",      # Deep rose/crimson
    "warning": "#B45309",     # Deep amber
    "purple": "#6D28D9",      # Deep violet
    "neutral": "#64748B",     # Slate
    "grid": "rgba(15, 23, 42, 0.09)",
    "zero_line": "rgba(15, 23, 42, 0.55)",
    "envelope_fill": "rgba(29, 78, 216, 0.08)",
    "band95_fill": "rgba(29, 78, 216, 0.13)",
    "band90_fill": "rgba(4, 120, 87, 0.20)",
    "hover_bg": "#FFFFFF",
    "hover_border": "#CBD5E1",
    "plotly_template": "plotly_white",
    "seq_scale": "Viridis",
    "div_scale": "RdBu_r",
    "kde_scale": [
        [0.0, "#F8FAFC"],
        [0.25, "#DBEAFE"],
        [0.55, "#60A5FA"],
        [0.80, "#1D4ED8"],
        [1.0, "#1E3A8A"],
    ],
}

MODEL_COLORS_DARK = {
    "GWO-CatBoost": "#F43F5E",
    "Optuna-Stacking": "#38BDF8",
    "XGB": "#10B981",
    "CatB": "#A78BFA",
    "GBR": "#F97316",
    "LGBM": "#FBBF24",
    "RF": "#94A3B8",
    "BAG": "#64748B",
    "DT": "#E879F9",
    "SVR": "#6B7280",
}

MODEL_COLORS_LIGHT = {
    "GWO-CatBoost": "#BE123C",
    "Optuna-Stacking": "#1D4ED8",
    "XGB": "#047857",
    "CatB": "#6D28D9",
    "GBR": "#C2410C",
    "LGBM": "#B45309",
    "RF": "#475569",
    "BAG": "#64748B",
    "DT": "#A21CAF",
    "SVR": "#94A3B8",
}


def get_palette(mode: str = "Light") -> dict:
    return DARK_PALETTE if mode == "Dark" else LIGHT_PALETTE


def get_model_colors(mode: str = "Light") -> dict[str, str]:
    return MODEL_COLORS_DARK if mode == "Dark" else MODEL_COLORS_LIGHT


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha:.3f})"


def inject_theme_css(mode: str = "Light") -> None:
    p = get_palette(mode)
    css = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

    :root {{
        --bg: {p['bg']};
        --sidebar-bg: {p['sidebar_bg']};
        --card: {p['card']};
        --card-alt: {p['card_alt']};
        --border: {p['border']};
        --border-strong: {p['border_strong']};
        --text: {p['text']};
        --text-muted: {p['text_muted']};
        --text-dim: {p['text_dim']};
        --accent: {p['accent']};
        --accent-2: {p['accent_2']};
        --success: {p['success']};
        --danger: {p['danger']};
        --warning: {p['warning']};
    }}

    html, body, [class*="css"], .stApp {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        color: var(--text) !important;
        background-color: var(--bg) !important;
    }}

    .stApp {{
        background-color: var(--bg) !important;
    }}

    /* Hide Streamlit footer & menu noise while preserving sidebar toggle */
    #MainMenu {{ visibility: hidden; }}
    footer {{ visibility: hidden; }}
    [data-testid="stDecoration"] {{ display: none; }}
    [data-testid="stToolbar"] {{ background: transparent !important; }}
    header[data-testid="stHeader"] {{
        background: transparent !important;
        height: 2.6rem !important;
    }}

    .block-container {{
        padding-top: 2.2rem !important;
        padding-bottom: 2.4rem !important;
        padding-left: 1.8rem !important;
        padding-right: 1.8rem !important;
        max-width: 1460px !important;
    }}

    /* Sidebar styling */
    section[data-testid="stSidebar"] {{
        background-color: var(--sidebar-bg) !important;
        border-right: 1px solid var(--border) !important;
    }}
    section[data-testid="stSidebar"] .block-container {{
        padding-top: 1.2rem !important;
        padding-left: 1.0rem !important;
        padding-right: 1.0rem !important;
    }}
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] div {{
        color: var(--text);
    }}

    /* Top Academic Header */
    .sci-header {{
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: flex-start;
        gap: 12px;
        padding-bottom: 14px;
        margin-bottom: 10px;
        border-bottom: 1px solid var(--border);
    }}
    .sci-title {{
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        color: var(--text);
        line-height: 1.2;
        margin: 0;
    }}
    .sci-subtitle {{
        font-size: 0.84rem;
        color: var(--text-muted);
        margin-top: 5px;
        line-height: 1.35;
    }}
    .sci-headline-badge {{
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 6px 12px;
        border: 1px solid var(--border-strong);
        border-radius: 6px;
        background-color: var(--card);
        font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace;
        font-size: 0.76rem;
        color: var(--text);
        font-variant-numeric: tabular-nums;
        white-space: nowrap;
    }}
    .sci-dot {{
        width: 7px;
        height: 7px;
        border-radius: 999px;
        background-color: var(--success);
        display: inline-block;
    }}

    /* Cards & KPIs */
    .kpi-card {{
        background-color: var(--card);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 14px 16px;
        height: 100%;
        min-height: 118px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }}
    .kpi-card.primary {{
        border-top: 2px solid var(--accent);
    }}
    .kpi-card.emerald {{
        border-top: 2px solid var(--success);
    }}
    .kpi-card.amber {{
        border-top: 2px solid var(--accent-2);
    }}
    .kpi-card.rose {{
        border-top: 2px solid var(--danger);
    }}
    .kpi-label {{
        font-size: 0.71rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--text-muted);
        margin-bottom: 6px;
    }}
    .kpi-value {{
        font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace;
        font-size: 1.72rem;
        font-weight: 700;
        color: var(--text);
        line-height: 1.1;
        font-variant-numeric: tabular-nums;
        letter-spacing: -0.02em;
    }}
    .kpi-value.compact {{
        font-size: 1.28rem;
    }}
    .kpi-unit {{
        font-size: 0.85rem;
        font-weight: 500;
        color: var(--text-muted);
        margin-left: 4px;
    }}
    .kpi-meta {{
        font-size: 0.76rem;
        color: var(--text-muted);
        margin-top: 8px;
        line-height: 1.35;
        font-variant-numeric: tabular-nums;
    }}
    .kpi-pill {{
        display: inline-block;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.69rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        border: 1px solid var(--border-strong);
        background-color: var(--card-alt);
        color: var(--text);
        margin-top: 6px;
        width: fit-content;
    }}
    .kpi-pill.success {{
        color: var(--success);
        border-color: {hex_to_rgba(p['success'], 0.45)};
        background-color: {hex_to_rgba(p['success'], 0.12)};
    }}
    .kpi-pill.accent {{
        color: var(--accent);
        border-color: {hex_to_rgba(p['accent'], 0.45)};
        background-color: {hex_to_rgba(p['accent'], 0.12)};
    }}
    .kpi-pill.warning {{
        color: var(--warning);
        border-color: {hex_to_rgba(p['warning'], 0.45)};
        background-color: {hex_to_rgba(p['warning'], 0.12)};
    }}
    .kpi-pill.danger {{
        color: var(--danger);
        border-color: {hex_to_rgba(p['danger'], 0.45)};
        background-color: {hex_to_rgba(p['danger'], 0.12)};
    }}

    /* Coupled Readout & Baseline Badges */
    .coupled-readout {{
        background-color: var(--card);
        border: 1px solid var(--border);
        border-radius: 6px;
        padding: 7px 10px;
        margin-top: -8px;
        margin-bottom: 10px;
        font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace;
        font-size: 0.73rem;
        color: var(--text-muted);
        display: flex;
        justify-content: space-between;
        font-variant-numeric: tabular-nums;
    }}
    .coupled-readout strong {{
        color: var(--text);
        font-weight: 600;
    }}
    .baseline-card {{
        background-color: var(--card);
        border: 1px solid var(--border);
        border-radius: 6px;
        padding: 10px 12px;
        margin-top: 8px;
        font-size: 0.75rem;
        color: var(--text-muted);
        line-height: 1.5;
    }}
    .baseline-card-title {{
        font-size: 0.68rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--text-muted);
        margin-bottom: 6px;
    }}
    .baseline-grid {{
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 4px 10px;
        font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace;
        font-size: 0.73rem;
        color: var(--text);
        font-variant-numeric: tabular-nums;
    }}

    /* Section Headings */
    .section-title {{
        font-size: 0.96rem;
        font-weight: 600;
        color: var(--text);
        letter-spacing: -0.01em;
        margin: 14px 0 6px 0;
        padding-bottom: 5px;
        border-bottom: 1px solid var(--border);
    }}
    .section-caption {{
        font-size: 0.78rem;
        color: var(--text-muted);
        margin: -2px 0 10px 0;
        line-height: 1.4;
    }}
    .sidebar-section-label {{
        font-size: 0.69rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--text-muted);
        margin: 12px 0 6px 0;
    }}

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 6px;
        border-bottom: 1px solid var(--border);
        padding-bottom: 0;
    }}
    .stTabs [data-baseweb="tab"] {{
        height: 40px;
        padding: 0 18px;
        border-radius: 6px 6px 0 0;
        background-color: transparent;
        border: 1px solid transparent;
        border-bottom: none;
        color: var(--text-muted) !important;
        font-size: 0.86rem;
        font-weight: 500;
    }}
    .stTabs [data-baseweb="tab"]:hover {{
        color: var(--text) !important;
        background-color: var(--card);
    }}
    .stTabs [aria-selected="true"] {{
        color: var(--accent) !important;
        background-color: var(--card) !important;
        border-color: var(--border) !important;
        border-bottom: 2px solid var(--accent) !important;
        font-weight: 600;
    }}

    /* Buttons */
    .stButton > button, .stDownloadButton > button {{
        background-color: var(--card) !important;
        color: var(--text) !important;
        border: 1px solid var(--border-strong) !important;
        border-radius: 6px !important;
        font-size: 0.76rem !important;
        font-weight: 500 !important;
        padding: 0.34rem 0.55rem !important;
        transition: border-color 0.15s ease, background-color 0.15s ease;
    }}
    .stButton > button:hover, .stDownloadButton > button:hover {{
        border-color: var(--accent) !important;
        color: var(--accent) !important;
        background-color: var(--card-alt) !important;
    }}

    /* Inputs, Selectbox, Radio, Checkbox, Expanders */
    .stSelectbox > div > div,
    .stMultiSelect > div > div {{
        background-color: var(--card) !important;
        border-color: var(--border-strong) !important;
        color: var(--text) !important;
    }}
    [data-baseweb="popover"],
    [data-baseweb="menu"] {{
        background-color: var(--card) !important;
        color: var(--text) !important;
    }}
    [data-testid="stExpander"] {{
        background-color: var(--card) !important;
        border: 1px solid var(--border) !important;
        border-radius: 8px !important;
    }}
    [data-testid="stExpander"] summary {{
        color: var(--text) !important;
        font-weight: 600 !important;
        font-size: 0.86rem !important;
    }}
    [data-testid="stDataFrame"] {{
        border: 1px solid var(--border) !important;
        border-radius: 6px !important;
    }}

    /* Slider accent overrides (remove default Streamlit red) */
    [data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {{
        background-color: var(--accent) !important;
        border-color: var(--accent) !important;
    }}
    [data-testid="stSlider"] [data-baseweb="slider"] > div > div > div {{
        background-color: var(--accent) !important;
    }}
    [data-testid="stRadio"] label p,
    [data-testid="stCheckbox"] label p,
    [data-testid="stToggle"] label p,
    [data-testid="stSelectbox"] label p,
    [data-testid="stSlider"] label p {{
        color: var(--text) !important;
        font-size: 0.81rem !important;
    }}
    [data-testid="stRadio"] div[role="radiogroup"] {{
        gap: 0.5rem;
    }}
    [data-testid="stMetric"] {{
        background-color: var(--card);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 10px 12px;
    }}

    .sci-footnote {{
        font-size: 0.74rem;
        color: var(--text-dim);
        border-top: 1px solid var(--border);
        padding-top: 10px;
        margin-top: 22px;
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 8px;
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def style_plotly(
    fig: go.Figure,
    mode: str = "Light",
    height: int = 390,
    title: str | None = None,
    margin: dict | None = None,
) -> go.Figure:
    """Apply consistent scientific Dark/Light theming to any Plotly figure."""
    p = get_palette(mode)
    default_margin = dict(l=54, r=24, t=52 if title else 28, b=48)
    if margin:
        default_margin.update(margin)

    layout_kwargs: dict = dict(
        template=p["plotly_template"],
        height=height,
        paper_bgcolor=p["card"],
        plot_bgcolor=p["card"],
        font=dict(
            family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
            color=p["text"],
            size=12,
        ),
        margin=default_margin,
        hoverlabel=dict(
            bgcolor=p["hover_bg"],
            bordercolor=p["hover_border"],
            font=dict(color=p["text"], family="JetBrains Mono, monospace", size=11.5),
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            borderwidth=0,
            font=dict(size=11, color=p["text_muted"]),
        ),
    )
    if title:
        layout_kwargs["title"] = dict(
            text=title,
            x=0.01,
            xanchor="left",
            y=0.97,
            font=dict(size=13, color=p["text"], family="Inter, sans-serif"),
        )

    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        gridcolor=p["grid"],
        zerolinecolor=p["zero_line"],
        linecolor=p["border_strong"],
        tickfont=dict(color=p["text_muted"], size=10.5),
        title_font=dict(color=p["text"], size=11.5),
        showline=True,
    )
    fig.update_yaxes(
        gridcolor=p["grid"],
        zerolinecolor=p["zero_line"],
        linecolor=p["border_strong"],
        tickfont=dict(color=p["text_muted"], size=10.5),
        title_font=dict(color=p["text"], size=11.5),
        showline=True,
    )
    return fig
