"""Deployable Streamlit Web Application for the Email Spam Detection System.

Redesigned with a dark obsidian security-console interface while preserving all
Naive Bayes classification, explainability, batch CSV, and analytics features.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.naive_bayes import ComplementNB

from text_utils import clean_email_text, combine_email, extract_email_stats

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "spam_classifier.joblib"
METRICS_PATH = BASE_DIR / "model" / "metrics.json"

# Security console palette matching .streamlit/config.toml
BG_DARK = "#070C12"
SIDEBAR_BG = "#090F17"
CARD_BG = "#0E1621"
INNER_BG = "#0A1018"
BORDER_COLOR = "#1C2938"
GRID_COLOR = "#1B2736"
TEXT_MAIN = "#EEF2F7"
TEXT_SECONDARY = "#8FA0B5"
TEXT_MUTED = "#607286"
ACCENT_CYAN = "#38C6D6"
ACCENT_SPAM = "#E26D7A"
ACCENT_HAM = "#2ECC9A"
ACCENT_WARN = "#D9A441"

st.set_page_config(
    page_title="Spam Shield AI | Email Security Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _render_html(markup: str) -> None:
    """Render HTML flush-left so Markdown never turns indented lines into code blocks."""
    cleaned = "\n".join(line.lstrip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Inline SVG Icons
# ---------------------------------------------------------------------------
SHIELD_SVG = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#38C6D6" '
    'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
    '<path d="m9 12 2 2 4-4"/></svg>'
)
SHIELD_MINI_SVG = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#607286" '
    'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
    '<path d="m9 12 2 2 4-4"/></svg>'
)
BELL_SVG = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#8FA0B5" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M6 8a6 6 0 0 1 12 0c0 7 3 9 3 9H3s3-2 3-9"/>'
    '<path d="M10.3 21a1.94 1.94 0 0 0 3.4 0"/></svg>'
)
ICON_SCAN = (
    '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/>'
    '<path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/>'
    '<line x1="7" y1="12" x2="17" y2="12"/></svg>'
)
ICON_FILE = (
    '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
    '<polyline points="14 2 14 8 20 8"/><line x1="8" y1="13" x2="16" y2="13"/>'
    '<line x1="8" y1="17" x2="13" y2="17"/></svg>'
)
ICON_BAR_CHART = (
    '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
    '<line x1="6" y1="20" x2="6" y2="14"/><line x1="12" y1="20" x2="12" y2="4"/>'
    '<line x1="18" y1="20" x2="18" y2="10"/></svg>'
)
ICON_WORKFLOW = (
    '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
    '<rect x="3" y="3" width="6" height="6" rx="1"/><rect x="15" y="3" width="6" height="6" rx="1"/>'
    '<rect x="9" y="15" width="6" height="6" rx="1"/>'
    '<path d="M6 9v3a1 1 0 0 0 1 1h10a1 1 0 0 0 1-1V9"/><line x1="12" y1="13" x2="12" y2="15"/></svg>'
)
ICON_TARGET_CYAN = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#38C6D6" '
    'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
    '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/>'
    '<circle cx="12" cy="12" r="1.4" fill="#38C6D6"/></svg>'
)
ICON_PULSE_GREEN = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#2ECC9A" '
    'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
    '<polyline points="22 12 18 12 15 20 9 4 6 12 2 12"/></svg>'
)
ICON_TREND_CYAN = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#38C6D6" '
    'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
    '<polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/>'
    '<polyline points="16 7 22 7 22 13"/></svg>'
)
ICON_DB_AMBER = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#D9A441" '
    'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
    '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/>'
    '<path d="M3 12c0 1.66 4 3 9 3s9-1.34 9-3"/></svg>'
)
ICON_MAIL_TEAL = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#38C6D6" '
    'stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round">'
    '<rect x="3" y="5" width="18" height="14" rx="2"/>'
    '<polyline points="3 7 12 13 21 7"/></svg>'
)
ICON_FILTER_TEAL = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#38C6D6" '
    'stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round">'
    '<polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/></svg>'
)
ICON_NODES_TEAL = ICON_WORKFLOW.replace('stroke="currentColor"', 'stroke="#38C6D6"').replace('width="13" height="13"', 'width="15" height="15"')
ICON_EMPTY_DOC = (
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#38C6D6" '
    'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
    '<polyline points="14 2 14 8 20 8"/><line x1="8" y1="13" x2="16" y2="13"/>'
    '<line x1="8" y1="17" x2="13" y2="17"/></svg>'
)

# ---------------------------------------------------------------------------
# Global Console CSS
# ---------------------------------------------------------------------------
CONSOLE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

:root {
  --bg-canvas: #070C12; --bg-sidebar: #090F17; --bg-card: #0E1621; --bg-inner: #0A1018;
  --border: #1C2938; --border-strong: #26384B; --text-main: #EEF2F7; --text-sec: #8FA0B5;
  --text-muted: #607286; --cyan: #38C6D6; --cyan-dim: rgba(56,198,214,0.11);
  --cyan-border: rgba(56,198,214,0.32); --green: #2ECC9A; --green-dim: rgba(46,204,154,0.11);
  --green-border: rgba(46,204,154,0.32); --red: #E26D7A; --red-dim: rgba(226,109,122,0.11);
  --red-border: rgba(226,109,122,0.34); --amber: #D9A441;
}

html, body, [class*="css"] { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; color: var(--text-main); }
.stApp { background-color: var(--bg-canvas); color: var(--text-main); }
header[data-testid="stHeader"] { background: transparent; height: 2.2rem; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding: 0.9rem 2rem 1.5rem 2rem; max-width: 1400px; }

/* Sidebar */
section[data-testid="stSidebar"] { background-color: var(--bg-sidebar); border-right: 1px solid var(--border); min-width: 245px; max-width: 265px; }
section[data-testid="stSidebar"] > div:first-child { padding-top: 0.95rem; }
section[data-testid="stSidebar"] .block-container { padding: 0.5rem 0.95rem 1rem 0.95rem; }
.sb-brand { display: flex; align-items: center; gap: 0.7rem; padding: 0.15rem 0.2rem 1.05rem 0.2rem; margin-bottom: 0.75rem; border-bottom: 1px solid var(--border); }
.sb-brand-icon { width: 34px; height: 34px; border-radius: 9px; background: #0D1D25; border: 1px solid #1E4450; display: flex; align-items: center; justify-content: center; flex-shrink: 0; }
.sb-brand-title { font-size: 0.96rem; font-weight: 700; color: var(--text-main); line-height: 1.2; }
.sb-brand-sub { font-size: 0.7rem; color: var(--text-muted); margin-top: 0.08rem; }
.sb-section-lbl { font-family: 'JetBrains Mono', monospace; font-size: 0.64rem; letter-spacing: 0.11em; text-transform: uppercase; color: var(--text-muted); font-weight: 600; margin: 0.25rem 0 0.55rem 0.25rem; }

/* Sidebar Nav */
section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 0.3rem; }
section[data-testid="stSidebar"] div[role="radiogroup"] label { position: relative; display: flex; align-items: center; gap: 0.65rem; background: transparent; border: 1px solid transparent; border-radius: 8px; padding: 0.56rem 0.75rem; margin: 0; cursor: pointer; transition: all 0.15s ease; }
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover { background: rgba(255,255,255,0.03); border-color: var(--border); }
section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"],
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) { background: linear-gradient(90deg, rgba(56,198,214,0.14) 0%, rgba(56,198,214,0.07) 100%); border-color: rgba(56,198,214,0.28); }
section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"]::after,
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked)::after { content: ""; position: absolute; right: 8px; top: 50%; transform: translateY(-50%); width: 3px; height: 16px; border-radius: 2px; background: var(--cyan); }
section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child { display: none; }
section[data-testid="stSidebar"] div[role="radiogroup"] label::before { content: ""; width: 15px; height: 15px; flex-shrink: 0; background-color: var(--text-muted); -webkit-mask-repeat: no-repeat; -webkit-mask-position: center; -webkit-mask-size: contain; mask-repeat: no-repeat; mask-position: center; mask-size: contain; }
section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"]::before,
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked)::before { background-color: var(--cyan); }
section[data-testid="stSidebar"] div[role="radiogroup"] label:nth-of-type(1)::before { -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 7V5a2 2 0 0 1 2-2h2'/%3E%3Cpath d='M17 3h2a2 2 0 0 1 2 2v2'/%3E%3Cpath d='M21 17v2a2 2 0 0 1-2 2h-2'/%3E%3Cpath d='M7 21H5a2 2 0 0 1-2-2v-2'/%3E%3Cline x1='7' y1='12' x2='17' y2='12'/%3E%3C/svg%3E"); mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 7V5a2 2 0 0 1 2-2h2'/%3E%3Cpath d='M17 3h2a2 2 0 0 1 2 2v2'/%3E%3Cpath d='M21 17v2a2 2 0 0 1-2 2h-2'/%3E%3Cpath d='M7 21H5a2 2 0 0 1-2-2v-2'/%3E%3Cline x1='7' y1='12' x2='17' y2='12'/%3E%3C/svg%3E"); }
section[data-testid="stSidebar"] div[role="radiogroup"] label:nth-of-type(2)::before { -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z'/%3E%3Cpolyline points='14 2 14 8 20 8'/%3E%3Cline x1='8' y1='13' x2='16' y2='13'/%3E%3Cline x1='8' y1='17' x2='13' y2='17'/%3E%3C/svg%3E"); mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z'/%3E%3Cpolyline points='14 2 14 8 20 8'/%3E%3Cline x1='8' y1='13' x2='16' y2='13'/%3E%3Cline x1='8' y1='17' x2='13' y2='17'/%3E%3C/svg%3E"); }
section[data-testid="stSidebar"] div[role="radiogroup"] label:nth-of-type(3)::before { -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cline x1='6' y1='20' x2='6' y2='14'/%3E%3Cline x1='12' y1='20' x2='12' y2='4'/%3E%3Cline x1='18' y1='20' x2='18' y2='10'/%3E%3C/svg%3E"); mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cline x1='6' y1='20' x2='6' y2='14'/%3E%3Cline x1='12' y1='20' x2='12' y2='4'/%3E%3Cline x1='18' y1='20' x2='18' y2='10'/%3E%3C/svg%3E"); }
section[data-testid="stSidebar"] div[role="radiogroup"] label:nth-of-type(4)::before { -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='3' y='3' width='6' height='6' rx='1'/%3E%3Crect x='15' y='3' width='6' height='6' rx='1'/%3E%3Crect x='9' y='15' width='6' height='6' rx='1'/%3E%3Cpath d='M6 9v3a1 1 0 0 0 1 1h10a1 1 0 0 0 1-1V9'/%3E%3Cline x1='12' y1='13' x2='12' y2='15'/%3E%3C/svg%3E"); mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='3' y='3' width='6' height='6' rx='1'/%3E%3Crect x='15' y='3' width='6' height='6' rx='1'/%3E%3Crect x='9' y='15' width='6' height='6' rx='1'/%3E%3Cpath d='M6 9v3a1 1 0 0 0 1 1h10a1 1 0 0 0 1-1V9'/%3E%3Cline x1='12' y1='13' x2='12' y2='15'/%3E%3C/svg%3E"); }
section[data-testid="stSidebar"] div[role="radiogroup"] label p { font-size: 0.84rem; font-weight: 500; color: var(--text-sec); margin: 0; }
section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"] p,
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p { color: var(--cyan); font-weight: 600; }

/* Sidebar Telemetry */
.sb-telemetry-spacer { height: 22vh; min-height: 2.5rem; }
.sb-telemetry { background: #0B121B; border: 1px solid var(--border); border-radius: 10px; padding: 0.85rem 0.9rem; }
.sb-tele-hdr { display: flex; align-items: center; gap: 0.45rem; font-family: 'JetBrains Mono', monospace; font-size: 0.62rem; letter-spacing: 0.09em; text-transform: uppercase; color: var(--text-muted); font-weight: 600; margin-bottom: 0.65rem; }
.sb-tele-row { display: flex; justify-content: space-between; align-items: center; font-size: 0.78rem; padding: 0.24rem 0; }
.sb-tele-k { color: var(--text-muted); }
.sb-tele-v { font-family: 'JetBrains Mono', monospace; color: var(--text-main); font-weight: 600; font-size: 0.78rem; }
.sb-footer-note { display: flex; align-items: center; gap: 0.45rem; font-size: 0.72rem; color: var(--text-muted); padding: 0.75rem 0.2rem 0 0.2rem; }

/* Dots, Topbar, Headers */
.dot { width: 6px; height: 6px; border-radius: 50%; display: inline-block; flex-shrink: 0; }
.dot-cyan { background: var(--cyan); } .dot-green { background: var(--green); }
.dot-red { background: var(--red); } .dot-amber { background: var(--amber); } .dot-muted { background: var(--text-muted); }
.topbar { display: flex; align-items: center; justify-content: space-between; padding-bottom: 0.85rem; margin-bottom: 1.25rem; border-bottom: 1px solid var(--border); }
.topbar-crumb { font-size: 0.8rem; color: var(--text-muted); display: flex; align-items: center; gap: 0.55rem; }
.topbar-crumb strong { color: var(--text-main); font-weight: 600; }
.topbar-right { display: flex; align-items: center; gap: 0.55rem; }
.online-pill { display: inline-flex; align-items: center; gap: 0.42rem; padding: 0.28rem 0.72rem; border-radius: 6px; background: rgba(46,204,154,0.08); border: 1px solid rgba(46,204,154,0.28); color: #4AD9AA; font-family: 'JetBrains Mono', monospace; font-size: 0.66rem; font-weight: 600; letter-spacing: 0.07em; text-transform: uppercase; }
.icon-btn-box { width: 30px; height: 30px; border-radius: 6px; background: #0D141E; border: 1px solid var(--border); display: inline-flex; align-items: center; justify-content: center; }

.page-hdr { display: flex; align-items: flex-end; justify-content: space-between; gap: 1rem; margin-bottom: 1.2rem; flex-wrap: wrap; }
.page-eyebrow { font-family: 'JetBrains Mono', monospace; font-size: 0.67rem; letter-spacing: 0.11em; text-transform: uppercase; color: var(--text-muted); font-weight: 600; margin-bottom: 0.35rem; }
.page-eyebrow span { color: var(--cyan); }
.page-title { font-size: 1.78rem; font-weight: 700; letter-spacing: -0.025em; color: var(--text-main); margin: 0; line-height: 1.15; }
.page-subtitle { font-size: 0.87rem; color: var(--text-sec); margin: 0.32rem 0 0 0; }
.page-tag { display: inline-flex; align-items: center; gap: 0.45rem; padding: 0.38rem 0.78rem; border-radius: 7px; background: #0B121B; border: 1px solid var(--border-strong); color: var(--text-sec); font-family: 'JetBrains Mono', monospace; font-size: 0.67rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; white-space: nowrap; }

/* KPI Grids & Cards */
.kpi-grid-4 { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.85rem; margin-bottom: 1.15rem; }
.kpi-grid-5 { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 0.8rem; margin-bottom: 1.1rem; }
.kpi-card { background: var(--bg-card); border: 1px solid var(--border); border-radius: 10px; padding: 0.95rem 1.05rem 0.88rem 1.05rem; transition: border-color 0.16s ease; }
.kpi-card:hover { border-color: var(--border-strong); }
.kpi-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.42rem; }
.kpi-lbl { font-family: 'JetBrains Mono', monospace; font-size: 0.64rem; letter-spacing: 0.08em; text-transform: uppercase; color: var(--text-muted); font-weight: 600; }
.kpi-val { font-family: 'JetBrains Mono', monospace; font-size: 1.62rem; font-weight: 700; color: var(--text-main); letter-spacing: -0.02em; line-height: 1.15; }
.kpi-sub { display: flex; align-items: center; gap: 0.4rem; font-size: 0.72rem; color: var(--text-muted); margin-top: 0.48rem; }

/* Bordered Streamlit Containers -> Console Cards */
div[data-testid="stVerticalBlockBorderWrapper"] { background: var(--bg-card); border: 1px solid var(--border) !important; border-radius: 11px !important; padding: 1.05rem 1.15rem !important; }
div[data-testid="stVerticalBlockBorderWrapper"] > div { gap: 0.65rem; }

.panel-hdr { display: flex; align-items: flex-start; justify-content: space-between; gap: 0.75rem; padding-bottom: 0.75rem; margin-bottom: 0.2rem; border-bottom: 1px solid #162230; }
.panel-hdr-plain { display: flex; align-items: flex-start; justify-content: space-between; gap: 0.75rem; margin-bottom: 0.35rem; }
.panel-hdr-left { display: flex; align-items: center; gap: 0.72rem; }
.panel-icon { width: 34px; height: 34px; border-radius: 8px; background: #0D1C24; border: 1px solid #1D3D47; display: flex; align-items: center; justify-content: center; flex-shrink: 0; }
.panel-title { font-size: 0.96rem; font-weight: 700; color: var(--text-main); line-height: 1.25; }
.panel-sub { font-size: 0.76rem; color: var(--text-muted); margin-top: 0.1rem; }
.step-badge { font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; font-weight: 700; color: var(--cyan); background: rgba(56,198,214,0.10); border: 1px solid rgba(56,198,214,0.30); border-radius: 6px; padding: 0.22rem 0.48rem; flex-shrink: 0; }
.status-pill { display: inline-flex; align-items: center; gap: 0.4rem; padding: 0.24rem 0.62rem; border-radius: 5px; font-family: 'JetBrains Mono', monospace; font-size: 0.63rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; white-space: nowrap; }
.pill-idle { background: #131D2A; border: 1px solid #243344; color: var(--text-sec); }
.pill-spam { background: var(--red-dim); border: 1px solid var(--red-border); color: #F098A2; }
.pill-ham { background: var(--green-dim); border: 1px solid var(--green-border); color: #5CE0B5; }
.pill-cyan { background: var(--cyan-dim); border: 1px solid var(--cyan-border); color: var(--cyan); }

/* Inputs, Sliders & Buttons */
div[data-baseweb="input"] > div, div[data-baseweb="textarea"] > div, div[data-baseweb="select"] > div { background: var(--bg-inner) !important; border: 1px solid var(--border) !important; border-radius: 7px !important; color: var(--text-main) !important; }
div[data-baseweb="input"] > div:focus-within, div[data-baseweb="textarea"] > div:focus-within, div[data-baseweb="select"] > div:focus-within { border-color: var(--cyan) !important; box-shadow: 0 0 0 1px rgba(56,198,214,0.28) !important; }
input, textarea { color: var(--text-main) !important; font-size: 0.85rem !important; }
input::placeholder, textarea::placeholder { color: #4A5B6E !important; }
label[data-testid="stWidgetLabel"] p { color: #CBD5E1 !important; font-size: 0.78rem !important; font-weight: 600 !important; }

.thresh-hdr { display: flex; justify-content: space-between; align-items: center; margin: 0.35rem 0 0.1rem 0; }
.thresh-lbl { font-size: 0.79rem; font-weight: 600; color: #CBD5E1; }
.thresh-meta { display: flex; justify-content: space-between; font-family: 'JetBrains Mono', monospace; font-size: 0.66rem; color: var(--text-muted); margin: -0.45rem 0 0.45rem 0; }
div[data-testid="stSlider"] div[role="slider"] { background: var(--cyan) !important; border: 2px solid #0A1620 !important; box-shadow: 0 0 0 2px rgba(56,198,214,0.28) !important; }

div.stButton > button, div.stDownloadButton > button { background: #101A26; border: 1px solid var(--border-strong); border-radius: 7px; color: #D5E0EC; font-size: 0.8rem; font-weight: 600; padding: 0.48rem 0.9rem; transition: all 0.15s ease; }
div.stButton > button:hover, div.stDownloadButton > button:hover { background: #162334; border-color: rgba(56,198,214,0.45); color: var(--text-main); }
div.stButton > button[kind="primary"] { background: var(--cyan) !important; border: 1px solid var(--cyan) !important; color: #061318 !important; font-weight: 700 !important; }
div.stButton > button[kind="primary"]:hover { background: #4AD3E2 !important; border-color: #4AD3E2 !important; }
div.stButton > button[kind="primary"] p, div.stButton > button[kind="primary"] span { color: #061318 !important; font-weight: 700 !important; }
div.stButton > button:disabled, div.stDownloadButton > button:disabled { background: #0D141E !important; border-color: var(--border) !important; color: #4C5F73 !important; }

.sample-lbl { font-family: 'JetBrains Mono', monospace; font-size: 0.63rem; letter-spacing: 0.09em; text-transform: uppercase; color: var(--text-muted); font-weight: 600; margin: 0.45rem 0 0.15rem 0; }
div[class*="st-key-sample_spam_"] button { background: rgba(226,109,122,0.06); border-color: rgba(226,109,122,0.28); color: #EA8F99; font-size: 0.76rem; padding: 0.34rem 0.65rem; }
div[class*="st-key-sample_spam_"] button:hover { background: rgba(226,109,122,0.14); border-color: rgba(226,109,122,0.50); color: #F6B2BA; }
div[class*="st-key-sample_spam_"] button p::before { content: ""; display: inline-block; width: 6px; height: 6px; border-radius: 50%; background: #E26D7A; margin-right: 0.45rem; vertical-align: middle; }
div[class*="st-key-sample_ham_"] button { background: rgba(46,204,154,0.06); border-color: rgba(46,204,154,0.28); color: #5ED8AE; font-size: 0.76rem; padding: 0.34rem 0.65rem; }
div[class*="st-key-sample_ham_"] button:hover { background: rgba(46,204,154,0.14); border-color: rgba(46,204,154,0.50); color: #88E8C7; }
div[class*="st-key-sample_ham_"] button p::before { content: ""; display: inline-block; width: 6px; height: 6px; border-radius: 50%; background: #2ECC9A; margin-right: 0.45rem; vertical-align: middle; }

/* Gauge + Verdict + Diagnostics + Previews */
.gv-card { display: flex; align-items: center; gap: 1.35rem; background: var(--bg-inner); border: 1px solid var(--border); border-radius: 9px; padding: 0.95rem 1.25rem; flex-wrap: wrap; }
.gv-gauge { flex: 0 0 auto; text-align: center; }
.gv-legend { display: flex; justify-content: center; gap: 0.75rem; font-family: 'JetBrains Mono', monospace; font-size: 0.6rem; letter-spacing: 0.05em; margin-top: 0.1rem; }
.gv-info { flex: 1 1 200px; }
.gv-title { font-size: 1.24rem; font-weight: 700; color: var(--text-main); margin: 0; line-height: 1.2; }
.gv-sub { font-size: 0.81rem; color: var(--text-sec); margin: 0.28rem 0 0.5rem 0; line-height: 1.45; }
.gv-meta { font-family: 'JetBrains Mono', monospace; font-size: 0.66rem; letter-spacing: 0.06em; color: var(--text-muted); text-transform: uppercase; }
.gv-meta strong { color: var(--text-main); }

.diag-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.6rem; }
.diag-tile { background: var(--bg-inner); border: 1px solid var(--border); border-radius: 8px; padding: 0.62rem 0.75rem; }
.diag-lbl { font-size: 0.7rem; color: var(--text-muted); margin-bottom: 0.18rem; }
.diag-val { font-family: 'JetBrains Mono', monospace; font-size: 1rem; font-weight: 700; color: var(--text-main); }

.inner-card { background: var(--bg-inner); border: 1px solid var(--border); border-radius: 9px; padding: 0.82rem 0.95rem; }
.inner-hdr { display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.45rem; }
.inner-title { font-size: 0.8rem; font-weight: 600; color: var(--text-main); }
.inner-tag { font-family: 'JetBrains Mono', monospace; font-size: 0.6rem; letter-spacing: 0.07em; text-transform: uppercase; color: var(--text-muted); }
.chart-empty { height: 78px; border-top: 1px dashed #213042; border-bottom: 1px dashed #213042; background-image: linear-gradient(to right, rgba(33,48,66,0.5) 1px, transparent 1px); background-size: 25% 100%; margin-bottom: 0.4rem; }
.chart-axis-row { display: flex; justify-content: space-between; font-size: 0.68rem; }
.email-preview { background: #070C12; border: 1px solid #162230; border-radius: 7px; padding: 0.72rem 0.88rem; font-size: 0.82rem; line-height: 1.62; color: #B8C7D9; max-height: 160px; overflow-y: auto; }
.hl-spam { background: rgba(226,109,122,0.22); color: #F7BAC1; border-bottom: 1.5px solid var(--red); padding: 0.04rem 0.22rem; border-radius: 3px; font-weight: 600; }
.hl-ham { background: rgba(46,204,154,0.18); color: #8DE7C8; border-bottom: 1.5px solid var(--green); padding: 0.04rem 0.22rem; border-radius: 3px; font-weight: 600; }
.legend-row { display: flex; gap: 1.1rem; align-items: center; font-size: 0.72rem; margin-top: 0.25rem; }

/* Upload, Empty Table & Donut */
section[data-testid="stFileUploaderDropzone"] { background: var(--bg-inner) !important; border: 1.5px dashed #243648 !important; border-radius: 9px !important; padding: 1.35rem 1rem !important; }
section[data-testid="stFileUploaderDropzone"]:hover { border-color: rgba(56,198,214,0.45) !important; }
.empty-table-wrap { background: var(--bg-inner); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }
.empty-table-hdr { display: grid; grid-template-columns: 0.55fr 2.2fr 1.1fr 1.1fr; padding: 0.55rem 0.85rem; background: #101A26; border-bottom: 1px solid var(--border); font-family: 'JetBrains Mono', monospace; font-size: 0.62rem; letter-spacing: 0.07em; text-transform: uppercase; color: var(--text-muted); }
.empty-table-body { padding: 2.6rem 1rem; text-align: center; }
.empty-table-title { font-size: 0.9rem; font-weight: 600; color: var(--text-main); margin-top: 0.65rem; }
.empty-table-sub { font-size: 0.77rem; color: var(--text-muted); margin-top: 0.2rem; }
.table-footer { display: flex; justify-content: space-between; font-family: 'JetBrains Mono', monospace; font-size: 0.62rem; letter-spacing: 0.07em; color: var(--text-muted); text-transform: uppercase; margin-top: 0.45rem; }
.donut-leg-row { display: flex; justify-content: space-between; align-items: center; font-size: 0.78rem; padding: 0.3rem 0.1rem; border-top: 1px solid #15202D; }
.donut-leg-left { display: flex; align-items: center; gap: 0.45rem; color: var(--text-sec); }
.donut-leg-val { font-family: 'JetBrains Mono', monospace; color: var(--text-main); font-weight: 600; font-size: 0.76rem; }

/* Confusion Matrix, Comparison, Keywords, Report */
.cm-grid { display: grid; grid-template-columns: 74px 1fr 1fr; gap: 0.5rem; align-items: center; margin-top: 0.45rem; }
.cm-axis-top { font-family: 'JetBrains Mono', monospace; font-size: 0.62rem; letter-spacing: 0.08em; text-transform: uppercase; color: var(--text-muted); text-align: center; }
.cm-axis-side { font-size: 0.76rem; color: var(--text-sec); font-weight: 500; }
.cm-cell { border-radius: 8px; padding: 0.95rem 0.5rem; text-align: center; }
.cm-good { background: #102424; border: 1px solid #1D4340; }
.cm-bad { background: #22151C; border: 1px solid #45242F; }
.cm-num { font-family: 'JetBrains Mono', monospace; font-size: 1.3rem; font-weight: 700; line-height: 1.15; }
.cm-num-good { color: #3AD2A6; } .cm-num-bad { color: #E26D7A; }
.cm-lbl { font-size: 0.68rem; color: var(--text-sec); margin-top: 0.2rem; }

.comp-list { display: flex; flex-direction: column; gap: 0.68rem; background: var(--bg-inner); border: 1px solid var(--border); border-radius: 8px; padding: 0.85rem 0.9rem; margin-top: 0.45rem; }
.comp-row-top { display: flex; justify-content: space-between; align-items: baseline; font-size: 0.77rem; margin-bottom: 0.26rem; gap: 0.5rem; }
.comp-name { color: var(--text-main); font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.comp-val { font-family: 'JetBrains Mono', monospace; font-size: 0.74rem; color: var(--text-sec); font-weight: 600; flex-shrink: 0; }
.comp-track { height: 7px; border-radius: 4px; background: #172331; overflow: hidden; }
.comp-fill-best { height: 100%; border-radius: 4px; background: var(--cyan); }
.comp-fill { height: 100%; border-radius: 4px; background: #3A6475; }
.comp-ticks { display: flex; justify-content: space-between; font-family: 'JetBrains Mono', monospace; font-size: 0.58rem; color: var(--text-muted); margin-top: 0.2rem; }

.kw-box { background: var(--bg-inner); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; margin-top: 0.45rem; }
.kw-hdr { display: flex; justify-content: space-between; padding: 0.48rem 0.8rem; background: #101A26; border-bottom: 1px solid var(--border); font-family: 'JetBrains Mono', monospace; font-size: 0.61rem; letter-spacing: 0.08em; text-transform: uppercase; color: var(--text-muted); }
.kw-list { max-height: 220px; overflow-y: auto; padding: 0.25rem 0; }
.kw-row { display: grid; grid-template-columns: 1fr 82px 48px; gap: 0.5rem; align-items: center; padding: 0.34rem 0.8rem; border-bottom: 1px solid #121D2A; font-size: 0.77rem; }
.kw-row:last-child { border-bottom: none; }
.kw-word { font-family: 'JetBrains Mono', monospace; color: var(--text-main); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.kw-bar-track { height: 5px; border-radius: 3px; background: #162230; overflow: hidden; }
.kw-bar-spam { height: 100%; background: var(--red); border-radius: 3px; }
.kw-bar-ham { height: 100%; background: var(--green); border-radius: 3px; }
.kw-score { font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; text-align: right; color: var(--text-sec); }

.rep-table { width: 100%; border-collapse: collapse; background: var(--bg-inner); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; margin-top: 0.45rem; font-size: 0.8rem; }
.rep-table th { text-align: left; padding: 0.62rem 0.9rem; background: #101A26; border-bottom: 1px solid var(--border); font-family: 'JetBrains Mono', monospace; font-size: 0.62rem; letter-spacing: 0.08em; text-transform: uppercase; color: var(--text-muted); font-weight: 600; }
.rep-table td { padding: 0.62rem 0.9rem; border-bottom: 1px solid #131F2C; font-family: 'JetBrains Mono', monospace; color: var(--text-sec); font-size: 0.78rem; }
.rep-table tr:last-child td { border-bottom: none; }
.rep-table td.rep-cls { font-family: 'Inter', sans-serif; font-weight: 600; color: var(--text-main); }
.rep-table tr.rep-overall td { background: rgba(56,198,214,0.04); color: var(--text-main); }
.rep-highlight { color: var(--cyan) !important; font-weight: 700 !important; }

/* How It Works */
.pipe-strip { display: flex; align-items: center; justify-content: space-between; gap: 0.9rem; background: var(--bg-card); border: 1px solid var(--border); border-radius: 10px; padding: 0.9rem 1.15rem; margin-bottom: 1rem; flex-wrap: wrap; }
.pipe-steps { display: flex; align-items: center; gap: 0.5rem; flex-wrap: wrap; flex: 1; justify-content: flex-end; }
.pipe-pill { background: var(--bg-inner); border: 1px solid var(--border); border-radius: 7px; padding: 0.48rem 0.85rem; font-size: 0.77rem; font-weight: 600; color: var(--text-main); white-space: nowrap; }
.pipe-pill span { font-family: 'JetBrains Mono', monospace; color: var(--cyan); margin-right: 0.4rem; font-size: 0.7rem; }
.pipe-arrow { color: var(--text-muted); font-family: 'JetBrains Mono', monospace; font-size: 0.85rem; }
.stage-card { background: var(--bg-card); border: 1px solid var(--border); border-radius: 11px; padding: 1.1rem 1.15rem; height: 100%; display: flex; flex-direction: column; justify-content: space-between; min-height: 225px; }
.stage-top { display: flex; align-items: center; gap: 0.65rem; margin-bottom: 0.75rem; }
.stage-num { font-family: 'JetBrains Mono', monospace; font-size: 0.64rem; font-weight: 700; letter-spacing: 0.09em; color: var(--cyan); text-transform: uppercase; }
.stage-title { font-size: 1.02rem; font-weight: 700; color: var(--text-main); margin: 0 0 0.45rem 0; line-height: 1.3; }
.stage-desc { font-size: 0.81rem; color: var(--text-sec); line-height: 1.55; margin-bottom: 0.85rem; }
.stage-io { background: var(--bg-inner); border: 1px solid var(--border); border-radius: 7px; padding: 0.62rem 0.78rem; font-size: 0.75rem; }
.stage-io-row { display: grid; grid-template-columns: 62px 1fr; padding: 0.16rem 0; align-items: baseline; }
.stage-io-k { font-family: 'JetBrains Mono', monospace; font-size: 0.62rem; letter-spacing: 0.07em; color: var(--cyan); text-transform: uppercase; font-weight: 600; }
.stage-io-v { color: var(--text-main); font-weight: 500; }
.eq-box { background: var(--bg-inner); border: 1px solid var(--border-strong); border-radius: 8px; padding: 1.1rem 1rem; text-align: center; font-family: 'JetBrains Mono', monospace; font-size: 1.06rem; color: var(--text-main); letter-spacing: 0.02em; margin: 0.55rem 0 0.85rem 0; }
.eq-term-row { display: grid; grid-template-columns: 105px 1fr; gap: 0.5rem; font-size: 0.78rem; padding: 0.25rem 0; color: var(--text-sec); }
.eq-term-k { font-family: 'JetBrains Mono', monospace; color: var(--cyan); font-weight: 600; font-size: 0.74rem; }
.dec-step { background: var(--bg-inner); border: 1px solid var(--border); border-radius: 8px; padding: 0.68rem 0.82rem; margin-bottom: 0.52rem; }
.dec-step:last-child { margin-bottom: 0; }
.dec-step-title { font-size: 0.79rem; font-weight: 700; margin-bottom: 0.16rem; }
.dec-step-desc { font-size: 0.75rem; color: var(--text-sec); }
.stack-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.75rem; margin-top: 0.55rem; }
.stack-tile { background: var(--bg-inner); border: 1px solid var(--border); border-radius: 8px; padding: 0.78rem 0.9rem; }
.stack-k { font-family: 'JetBrains Mono', monospace; font-size: 0.61rem; letter-spacing: 0.08em; color: var(--cyan); text-transform: uppercase; font-weight: 600; margin-bottom: 0.28rem; }
.stack-t { font-size: 0.84rem; font-weight: 700; color: var(--text-main); margin-bottom: 0.18rem; }
.stack-d { font-size: 0.73rem; color: var(--text-muted); line-height: 1.4; }

.app-footer { display: flex; justify-content: space-between; align-items: center; border-top: 1px solid var(--border); padding-top: 0.85rem; margin-top: 1.6rem; font-family: 'JetBrains Mono', monospace; font-size: 0.62rem; letter-spacing: 0.08em; color: var(--text-muted); text-transform: uppercase; flex-wrap: wrap; gap: 0.5rem; }
details[data-testid="stExpander"] { background: var(--bg-card); border: 1px solid var(--border); border-radius: 9px; }
details[data-testid="stExpander"] summary { color: var(--text-sec); font-size: 0.8rem; font-weight: 600; }

@media (max-width: 1000px) { .kpi-grid-4, .kpi-grid-5, .stack-grid, .diag-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
</style>
"""
st.markdown(CONSOLE_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sample Emails & Callbacks
# ---------------------------------------------------------------------------
SAMPLE_EMAILS = [
    (
        "Lottery Spam",
        "spam",
        "CONGRATULATIONS!! You Won $500,000 Cash Prize!",
        "Dear Winner, Your email address has been selected to claim a FREE cash prize of $500,000 USD! "
        "Click here immediately http://claim-free-prize.example.com and send your bank account details "
        "to process your urgent transfer. Limited time offer — act NOW!!!",
    ),
    (
        "Promo Spam",
        "spam",
        "Lowest price meds online - 80% OFF today only",
        "Buy prescription medicine online with NO prescription needed! Fast discreet shipping worldwide. "
        "Visit our online store now and save big. Unsubscribe anytime.",
    ),
    (
        "Work Meeting (Ham)",
        "ham",
        "Project status meeting moved to Thursday 2:00 PM",
        "Hi team, Please note that our weekly product review meeting has been rescheduled from "
        "Wednesday to Thursday at 2:00 PM in Room 304. I have attached the updated slides and dataset "
        "notes. Let me know if you have any questions before the meeting. Best regards, Sarah.",
    ),
    (
        "Invoice Note (Ham)",
        "ham",
        "Re: Monthly gas delivery schedule for November",
        "Thanks for sending over the meter readings. I checked the updated volume nomination table and "
        "confirmed the numbers match last month's contract. Please let me know when the final report is ready.",
    ),
]


def _load_sample(subj: str, body: str) -> None:
    st.session_state["email_subject"] = subj
    st.session_state["email_body"] = body


def _clear_email() -> None:
    st.session_state["email_subject"] = ""
    st.session_state["email_body"] = ""


# ---------------------------------------------------------------------------
# Matplotlib Theme & Core Model Logic (Unchanged)
# ---------------------------------------------------------------------------
def apply_dark_mpl_style() -> None:
    """Apply consistent dark console theme to Matplotlib figures."""
    plt.rcParams.update(
        {
            "figure.facecolor": INNER_BG,
            "axes.facecolor": INNER_BG,
            "axes.edgecolor": "#223244",
            "axes.labelcolor": TEXT_MUTED,
            "axes.titlecolor": TEXT_MAIN,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "grid.color": GRID_COLOR,
            "grid.alpha": 0.75,
            "text.color": TEXT_MAIN,
            "legend.facecolor": CARD_BG,
            "legend.edgecolor": BORDER_COLOR,
            "savefig.facecolor": INNER_BG,
            "font.family": "sans-serif",
        }
    )


apply_dark_mpl_style()


@st.cache_resource(show_spinner="Loading Naive Bayes model...")
def load_model_and_metrics():
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        from train_model import train_and_save

        train_and_save()
    model = joblib.load(MODEL_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return model, metrics


def explain_prediction(pipeline, cleaned_text: str, top_k: int = 10) -> pd.DataFrame:
    """Compute per-token Naive Bayes log-odds contributions for an email."""
    vectorizer = pipeline.named_steps["vectorizer"]
    classifier = pipeline.named_steps["classifier"]

    X_vec = vectorizer.transform([cleaned_text])
    feature_names = np.array(vectorizer.get_feature_names_out())
    nonzero_idx = X_vec.nonzero()[1]

    if len(nonzero_idx) == 0 or not hasattr(classifier, "feature_log_prob_"):
        return pd.DataFrame(columns=["token", "weight", "contribution", "direction"])

    log_prob = classifier.feature_log_prob_
    if isinstance(classifier, ComplementNB):
        log_odds = log_prob[0] - log_prob[1]
    else:
        log_odds = log_prob[1] - log_prob[0]

    weights = X_vec[0, nonzero_idx].toarray().ravel()
    contributions = weights * log_odds[nonzero_idx]
    tokens = feature_names[nonzero_idx]

    df_exp = pd.DataFrame(
        {
            "token": tokens,
            "weight": np.round(weights, 3),
            "contribution": np.round(contributions, 4),
        }
    )
    df_exp["abs_contrib"] = df_exp["contribution"].abs()
    df_exp["direction"] = np.where(df_exp["contribution"] > 0, "Spam", "Legitimate (Ham)")
    df_exp = (
        df_exp.sort_values("abs_contrib", ascending=False)
        .head(top_k)
        .drop(columns=["abs_contrib"])
        .reset_index(drop=True)
    )
    return df_exp


def highlight_email_html(raw_text: str, exp_df: pd.DataFrame) -> str:
    """Highlight influential spam/ham unigrams inside escaped email text."""
    escaped = html.escape(raw_text).replace("\n", "<br>")
    if exp_df.empty:
        return f'<div class="email-preview">{escaped}</div>'

    token_map = {}
    for _, row in exp_df.iterrows():
        tok = str(row["token"]).strip()
        if " " not in tok and len(tok) >= 3:
            token_map[tok.lower()] = "hl-spam" if row["contribution"] > 0 else "hl-ham"

    if not token_map:
        return f'<div class="email-preview">{escaped}</div>'

    pattern = re.compile(
        r"\b(" + "|".join(re.escape(k) for k in sorted(token_map, key=len, reverse=True)) + r")\b",
        re.IGNORECASE,
    )

    def _replace(match: re.Match) -> str:
        word = match.group(0)
        cls = token_map.get(word.lower(), "")
        return f'<span class="{cls}">{word}</span>' if cls else word

    parts = escaped.split("<br>")
    highlighted_parts = [pattern.sub(_replace, p) for p in parts]
    return f'<div class="email-preview">{"<br>".join(highlighted_parts)}</div>'


# ---------------------------------------------------------------------------
# SVG Visualizations & Chrome Helpers
# ---------------------------------------------------------------------------
def build_risk_gauge_svg(spam_prob: float | None, threshold: float) -> str:
    """Render semi-circular SVG gauge matching the dark console mockup."""
    thresh = max(0.05, min(0.95, float(threshold)))
    r = 66
    cx, cy = 90, 82
    circumference = np.pi * r
    angle = np.pi * (1.0 - thresh)
    tx1, ty1 = cx + (r - 10) * np.cos(angle), cy - (r - 10) * np.sin(angle)
    tx2, ty2 = cx + (r + 10) * np.cos(angle), cy - (r + 10) * np.sin(angle)
    seg_len = circumference / 3.0
    gap = 4.0

    if spam_prob is None:
        val_txt, val_fill, active_arc = "— %", "#EEF2F7", ""
    else:
        pct = max(0.0, min(1.0, float(spam_prob)))
        dash_offset = circumference * (1.0 - pct)
        stroke_col = ACCENT_SPAM if pct >= thresh else (ACCENT_WARN if pct >= thresh * 0.65 else ACCENT_HAM)
        val_txt, val_fill = f"{pct * 100:.1f}%", stroke_col
        active_arc = (
            f'<path d="M {cx - r} {cy} A {r} {r} 0 0 1 {cx + r} {cy}" '
            f'fill="none" stroke="{stroke_col}" stroke-width="11" stroke-linecap="round" '
            f'stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{dash_offset:.2f}" '
            f'filter="url(#gGlow)"/>'
        )

    return (
        f'<div class="gv-gauge">'
        f'<svg width="180" height="98" viewBox="0 0 180 98">'
        f'<defs><filter id="gGlow"><feGaussianBlur stdDeviation="2.2" result="b"/>'
        f'<feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs>'
        f'<path d="M {cx - r} {cy} A {r} {r} 0 0 1 {cx + r} {cy}" fill="none" stroke="#1F4A43" stroke-width="10" stroke-linecap="round" stroke-dasharray="{seg_len - gap:.2f} {circumference:.2f}" stroke-dashoffset="0"/>'
        f'<path d="M {cx - r} {cy} A {r} {r} 0 0 1 {cx + r} {cy}" fill="none" stroke="#51432A" stroke-width="10" stroke-linecap="round" stroke-dasharray="{seg_len - gap:.2f} {circumference:.2f}" stroke-dashoffset="-{seg_len:.2f}"/>'
        f'<path d="M {cx - r} {cy} A {r} {r} 0 0 1 {cx + r} {cy}" fill="none" stroke="#542F37" stroke-width="10" stroke-linecap="round" stroke-dasharray="{seg_len - gap:.2f} {circumference:.2f}" stroke-dashoffset="-{seg_len * 2:.2f}"/>'
        f"{active_arc}"
        f'<line x1="{tx1:.1f}" y1="{ty1:.1f}" x2="{tx2:.1f}" y2="{ty2:.1f}" stroke="#EEF2F7" stroke-width="2" stroke-linecap="round"/>'
        f'<text x="{cx}" y="{cy - 18}" text-anchor="middle" fill="{val_fill}" font-family="JetBrains Mono, monospace" font-size="22" font-weight="700">{val_txt}</text>'
        f'<text x="{cx}" y="{cy - 1}" text-anchor="middle" fill="#607286" font-family="JetBrains Mono, monospace" font-size="7.5" letter-spacing="1.2">PROBABILITY</text>'
        f'<line x1="20" y1="{cy + 4}" x2="160" y2="{cy + 4}" stroke="#1E2B3A" stroke-width="1" stroke-dasharray="2 4"/>'
        f"</svg>"
        f'<div class="gv-legend"><span style="color:#2ECC9A;">LOW</span><span style="color:#D9A441;">MEDIUM</span><span style="color:#E26D7A;">HIGH</span></div>'
        f"</div>"
    )


def build_donut_svg(ham_n: int | None, spam_n: int | None, center_label: str = "EMAILS", size: int = 128) -> str:
    """Render a thin-ring SVG donut chart with an empty idle state."""
    r = 46
    cx = cy = 64
    circ = 2 * np.pi * r

    if ham_n is None or spam_n is None or (ham_n + spam_n) == 0:
        center_val = "—"
        rings = (
            f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="#1E2A38" stroke-width="14"/>'
            f'<circle cx="{cx}" cy="{cy}" r="{r - 9}" fill="none" stroke="#182230" stroke-width="1" stroke-dasharray="2 3"/>'
        )
    else:
        total = ham_n + spam_n
        center_val = f"{total:,}"
        spam_len = circ * (spam_n / total)
        ham_len = circ * (ham_n / total)
        rings = (
            f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="#162230" stroke-width="14"/>'
            f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{ACCENT_HAM}" stroke-width="14" stroke-dasharray="{ham_len:.2f} {circ:.2f}" stroke-dashoffset="0" transform="rotate(-90 {cx} {cy})"/>'
            f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{ACCENT_SPAM}" stroke-width="14" stroke-dasharray="{spam_len:.2f} {circ:.2f}" stroke-dashoffset="-{ham_len:.2f}" transform="rotate(-90 {cx} {cy})"/>'
        )

    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 128 128">'
        f"{rings}"
        f'<text x="{cx}" y="{cy + 2}" text-anchor="middle" fill="#EEF2F7" font-family="JetBrains Mono, monospace" font-size="16" font-weight="700">{center_val}</text>'
        f'<text x="{cx}" y="{cy + 16}" text-anchor="middle" fill="#607286" font-family="JetBrains Mono, monospace" font-size="7.5" letter-spacing="1.0">{center_label}</text>'
        f"</svg>"
    )


def render_shell_top(page_name: str, metrics: dict) -> None:
    model_short = html.escape(metrics["best_model"])
    _render_html(
        f"""
        <div class="topbar">
          <div class="topbar-crumb"><span>Security workspace</span><span style="color:#334559;">/</span><strong>{html.escape(page_name)}</strong></div>
          <div class="topbar-right">
            <div class="online-pill"><span class="dot dot-green"></span>Model Online</div>
            <div class="icon-btn-box" title="Active pipeline: {model_short}">{BELL_SVG}</div>
          </div>
        </div>
        """
    )


def render_page_header(num: str, eyebrow: str, title: str, subtitle: str, tag_icon: str, tag_label: str) -> None:
    _render_html(
        f"""
        <div class="page-hdr">
          <div>
            <div class="page-eyebrow"><span>{num}</span> &nbsp;/&nbsp; {html.escape(eyebrow)}</div>
            <h1 class="page-title">{html.escape(title)}</h1>
            <p class="page-subtitle">{html.escape(subtitle)}</p>
          </div>
          <div class="page-tag">{tag_icon}{html.escape(tag_label)}</div>
        </div>
        """
    )


def render_footer(metrics: dict) -> None:
    short_name = html.escape(metrics["best_model"].split("(")[0].strip())
    _render_html(
        f"""
        <div class="app-footer">
          <span>Spam Shield AI &nbsp;/&nbsp; Email Security Intelligence</span>
          <span>Live Model Connected &nbsp;·&nbsp; {short_name}</span>
        </div>
        """
    )


# ---------------------------------------------------------------------------
# Page 1: Real-Time Classifier
# ---------------------------------------------------------------------------
def page_classifier(model, metrics):
    bm, ds = metrics["best_metrics"], metrics["dataset"]
    render_shell_top("Real-Time Classifier", metrics)
    render_page_header(
        "01",
        "EMAIL INSPECTION",
        "Real-Time Classifier",
        "Inspect an individual email and review the signals behind its classification.",
        ICON_SCAN,
        "SINGLE EMAIL",
    )
    _render_html(
        f"""
        <div class="kpi-grid-4">
          <div class="kpi-card"><div class="kpi-top"><span class="kpi-lbl">Test Accuracy</span>{ICON_TARGET_CYAN}</div><div class="kpi-val">{bm['accuracy'] * 100:.2f}%</div><div class="kpi-sub"><span class="dot dot-cyan"></span>Held-out test set</div></div>
          <div class="kpi-card"><div class="kpi-top"><span class="kpi-lbl">F1-Score</span>{ICON_PULSE_GREEN}</div><div class="kpi-val">{bm['f1_score'] * 100:.2f}%</div><div class="kpi-sub"><span class="dot dot-green"></span>Precision-recall balance</div></div>
          <div class="kpi-card"><div class="kpi-top"><span class="kpi-lbl">ROC-AUC</span>{ICON_TREND_CYAN}</div><div class="kpi-val">{bm['roc_auc']:.4f}</div><div class="kpi-sub"><span class="dot dot-cyan"></span>Class separation</div></div>
          <div class="kpi-card"><div class="kpi-top"><span class="kpi-lbl">Trained Emails</span>{ICON_DB_AMBER}</div><div class="kpi-val">{ds['total_emails']:,}</div><div class="kpi-sub"><span class="dot dot-amber"></span>Training corpus</div></div>
        </div>
        """
    )

    col_left, col_right = st.columns([1.0, 1.08], gap="medium")

    with col_left:
        with st.container(border=True):
            _render_html(
                f"""
                <div class="panel-hdr">
                  <div class="panel-hdr-left">
                    <div class="panel-icon">{ICON_MAIL_TEAL}</div>
                    <div><div class="panel-title">Email Analysis</div><div class="panel-sub">Enter the message you want to inspect.</div></div>
                  </div>
                </div>
                """
            )
            subject = st.text_input("Email Subject", key="email_subject", placeholder="Enter or paste a subject line")
            body = st.text_area("Email Body", key="email_body", height=210, placeholder="Paste the full email body here...")

            cur_thresh = st.session_state.get("clf_threshold", 0.50)
            thresh_tag = "DEFAULT" if abs(cur_thresh - 0.50) < 1e-9 else "CUSTOM"
            _render_html(
                f'<div class="thresh-hdr"><span class="thresh-lbl">Spam Decision Threshold</span>'
                f'<span class="status-pill pill-cyan"><span class="dot dot-cyan"></span>{cur_thresh:.2f} {thresh_tag}</span></div>'
            )
            threshold = st.slider(
                "Spam Decision Threshold",
                min_value=0.10,
                max_value=0.90,
                value=0.50,
                step=0.05,
                key="clf_threshold",
                label_visibility="collapsed",
                help="Emails with predicted spam probability ≥ threshold are flagged as SPAM.",
            )
            _render_html('<div class="thresh-meta"><span>0.10 &nbsp; More sensitive</span><span>0.90 &nbsp; Less sensitive</span></div>')

            b1, b2 = st.columns([3.0, 1.0], gap="small")
            analyze_clicked = b1.button("Analyze Email", type="primary", width="stretch")
            b2.button("Clear", width="stretch", on_click=_clear_email)

            _render_html('<div class="sample-lbl">Sample Emails</div>')
            r1 = st.columns(2, gap="small")
            r2 = st.columns(2, gap="small")
            for idx, (slot, (label, kind, s_subj, s_body)) in enumerate(zip([r1[0], r1[1], r2[0], r2[1]], SAMPLE_EMAILS)):
                slot.button(label, key=f"sample_{kind}_{idx}", width="stretch", on_click=_load_sample, args=(s_subj, s_body))

    with col_right:
        raw_email = combine_email(subject, body)
        has_input = bool(raw_email.strip())
        cleaned = clean_email_text(raw_email) if has_input else ""

        with st.container(border=True):
            if not has_input:
                status_html = '<span class="status-pill pill-idle"><span class="dot dot-muted"></span>Awaiting Input</span>'
                verdict_ready, is_spam, spam_prob = False, False, None
            elif not cleaned:
                status_html = '<span class="status-pill pill-idle"><span class="dot dot-amber"></span>No Tokens</span>'
                verdict_ready, is_spam, spam_prob = False, False, None
            else:
                spam_prob = float(model.predict_proba([cleaned])[0][1])
                is_spam = spam_prob >= threshold
                verdict_ready = True
                status_html = (
                    '<span class="status-pill pill-spam"><span class="dot dot-red"></span>Spam Detected</span>'
                    if is_spam
                    else '<span class="status-pill pill-ham"><span class="dot dot-green"></span>Legitimate Email</span>'
                )

            _render_html(
                f"""
                <div class="panel-hdr">
                  <div class="panel-hdr-left">
                    <div class="panel-icon">{ICON_TARGET_CYAN}</div>
                    <div><div class="panel-title">Threat Analysis Results</div><div class="panel-sub">Review the classification and contributing signals.</div></div>
                  </div>
                  {status_html}
                </div>
                """
            )

            if analyze_clicked and not has_input:
                st.info("Enter an email subject or body — or select one of the sample emails on the left.")
            if has_input and not cleaned:
                st.warning("No analyzable text tokens found after cleaning. Please enter a valid message.")

            if verdict_ready and spam_prob is not None:
                if is_spam:
                    v_title, v_sub = "Spam Detected", "High threat pattern detected — route this message to the Spam Folder."
                    v_risk, v_risk_col, v_badge = "HIGH", "#E26D7A", '<span class="status-pill pill-spam">QUARANTINE</span>'
                else:
                    v_title, v_sub = "Legitimate Email", "Safe message pattern — clear to deliver to the Inbox."
                    v_risk = "MODERATE" if spam_prob >= threshold * 0.65 else "LOW"
                    v_risk_col = "#D9A441" if v_risk == "MODERATE" else "#2ECC9A"
                    v_badge = '<span class="status-pill pill-ham">VERIFIED SAFE</span>'
                meta_html = f'RISK <strong style="color:{v_risk_col};">{v_risk}</strong> &nbsp;/&nbsp; THRESHOLD <strong>{threshold:.2f}</strong>'
            else:
                v_title, v_sub, v_badge = "No email analyzed", "Enter an email or select a sample to begin scanning.", ""
                meta_html = f'RISK <strong>—</strong> &nbsp;/&nbsp; THRESHOLD <strong>{threshold:.2f}</strong>'

            _render_html(
                f"""
                <div class="gv-card">
                  {build_risk_gauge_svg(spam_prob, threshold)}
                  <div class="gv-info">
                    <div style="display:flex;align-items:center;gap:0.65rem;flex-wrap:wrap;"><h3 class="gv-title">{v_title}</h3>{v_badge}</div>
                    <p class="gv-sub">{v_sub}</p>
                    <div class="gv-meta">{meta_html}</div>
                  </div>
                </div>
                """
            )

            if verdict_ready:
                stats = extract_email_stats(raw_email)
                w_val, u_val, e_val, c_val = f"{stats['words']:,}", f"{stats['urls']:,}", f"{stats['exclamations']:,}", f"{stats['uppercase_ratio'] * 100:.0f}%"
            else:
                w_val = u_val = e_val = "—"
                c_val = "— %"

            _render_html(
                f"""
                <div class="diag-grid">
                  <div class="diag-tile"><div class="diag-lbl">Word count</div><div class="diag-val">{w_val}</div></div>
                  <div class="diag-tile"><div class="diag-lbl">URL count</div><div class="diag-val">{u_val}</div></div>
                  <div class="diag-tile"><div class="diag-lbl">Exclamation marks</div><div class="diag-val">{e_val}</div></div>
                  <div class="diag-tile"><div class="diag-lbl">Capitalization</div><div class="diag-val">{c_val}</div></div>
                </div>
                """
            )

            if verdict_ready:
                exp_df = explain_prediction(model, cleaned, top_k=10)
                _render_html('<div class="inner-hdr" style="margin:0.2rem 0 0.1rem 0;"><span class="inner-title">Word Impact Chart</span><span class="inner-tag">Model Contribution</span></div>')
                if not exp_df.empty:
                    fig, ax = plt.subplots(figsize=(6.0, 2.75))
                    plot_df = exp_df.sort_values("contribution", ascending=True)
                    colors = [ACCENT_SPAM if v > 0 else ACCENT_HAM for v in plot_df["contribution"]]
                    ax.barh(plot_df["token"], plot_df["contribution"], color=colors, height=0.62)
                    ax.axvline(0, color="#334559", linewidth=1.0)
                    ax.set_xlabel("Log-Odds Contribution (← Legitimate | Spam →)", fontsize=8.5)
                    ax.grid(axis="x", linestyle="--", alpha=0.45)
                    ax.spines["top"].set_visible(False)
                    ax.spines["right"].set_visible(False)
                    ax.spines["left"].set_color("#1C2938")
                    ax.spines["bottom"].set_color("#1C2938")
                    ax.tick_params(axis="both", labelsize=8)
                    fig.tight_layout(pad=0.9)
                    st.pyplot(fig)
                    plt.close(fig)
                else:
                    _render_html('<div class="inner-card"><div style="font-size:0.78rem;color:#607286;">None of the entered words appeared in the trained vocabulary.</div></div>')

                _render_html(
                    f'<div class="inner-card"><div class="inner-hdr"><span class="inner-title">Highlighted suspicious words</span><span class="inner-tag">Token Evidence</span></div>{highlight_email_html(raw_email, exp_df)}</div>'
                )
            else:
                _render_html(
                    """
                    <div class="inner-card">
                      <div class="inner-hdr"><span class="inner-title">Word Impact Chart</span><span class="inner-tag">Model Contribution</span></div>
                      <div class="chart-empty"></div>
                      <div class="chart-axis-row"><span style="color:#2ECC9A;">← Legitimate</span><span style="color:#607286;">Contributions appear after analysis</span><span style="color:#E26D7A;">Spam →</span></div>
                    </div>
                    <div class="inner-card">
                      <div class="inner-hdr" style="margin-bottom:0.2rem;"><span class="inner-title">Highlighted suspicious words</span></div>
                      <div style="font-size:0.77rem;color:#607286;">Flagged terms will be highlighted in the analyzed email.</div>
                    </div>
                    """
                )

            _render_html(
                '<div class="legend-row">'
                '<span style="color:#E26D7A;display:inline-flex;align-items:center;gap:0.38rem;"><span class="dot dot-red"></span>Spam Detected</span>'
                '<span style="color:#2ECC9A;display:inline-flex;align-items:center;gap:0.38rem;"><span class="dot dot-green"></span>Legitimate Email</span>'
                '</div>'
            )

    render_footer(metrics)


# ---------------------------------------------------------------------------
# Page 2: Batch CSV Tester
# ---------------------------------------------------------------------------
def page_batch(model, metrics):
    render_shell_top("Batch CSV Tester", metrics)
    render_page_header(
        "02",
        "BULK INSPECTION",
        "Batch CSV Tester",
        "Upload a CSV, classify emails in bulk, and export the results.",
        ICON_FILE,
        "CSV WORKFLOW",
    )

    sample_template = pd.DataFrame(
        {
            "subject": [
                "WIN FREE CASH NOW!!!",
                "Q4 roadmap sync for tomorrow",
                "Urgent: verify your account immediately",
                "Updated client proposal & review deadline",
            ],
            "body": [
                "Click http://win-now.example.com to claim your $10,000 prize today!",
                "Hi everyone, let's meet at 10 AM in Conference Room B to review the Q4 metrics.",
                "Your mailbox is suspended. Reply with your password to restore access immediately.",
                "Please share your feedback on the attached proposal before Friday 5 PM.",
            ],
        }
    )

    top_l, top_r = st.columns([1.05, 1.0], gap="medium")
    df_up = None

    with top_l:
        with st.container(border=True):
            h1, h2 = st.columns([1.2, 1.0])
            with h1:
                _render_html('<div class="panel-hdr-left" style="padding-top:0.2rem;"><span class="step-badge">01</span><span class="panel-title">CSV Upload</span></div>')
            with h2:
                st.download_button(
                    "Download sample template",
                    data=sample_template.to_csv(index=False).encode("utf-8"),
                    file_name="sample_emails_template.csv",
                    mime="text/csv",
                    width="stretch",
                )

            uploaded = st.file_uploader("Drag and drop a CSV file", type=["csv"], label_visibility="collapsed")
            if uploaded is not None:
                try:
                    df_up = pd.read_csv(uploaded)
                    file_sig = (uploaded.name, uploaded.size, tuple(df_up.columns))
                    if st.session_state.get("batch_file_sig") != file_sig:
                        st.session_state["batch_file_sig"] = file_sig
                        st.session_state.pop("batch_out_df", None)
                    _render_html(
                        f'<div style="font-size:0.78rem;color:#4AD9AA;padding:0.2rem 0.1rem;">'
                        f'Loaded <strong>{len(df_up):,}</strong> emails · columns: '
                        f'<code>{html.escape(", ".join(map(str, df_up.columns)))}</code></div>'
                    )
                except Exception as exc:
                    st.error(f"Could not read CSV file: {exc}")
                    df_up = None
            else:
                st.session_state.pop("batch_file_sig", None)
                st.session_state.pop("batch_out_df", None)
                _render_html(
                    '<div style="font-size:0.73rem;color:#607286;text-align:center;">'
                    'Supports a single text column (<code>text</code>, <code>email</code>, <code>message</code>) '
                    'or separate <code>subject</code> + <code>body</code> columns.</div>'
                )

    with top_r:
        with st.container(border=True):
            _render_html(
                '<div class="panel-hdr-plain"><div class="panel-hdr-left"><span class="step-badge">02</span><span class="panel-title">Column Selection</span></div></div>'
                '<div class="panel-sub" style="margin-top:-0.35rem;margin-bottom:0.35rem;">Map your CSV columns before running batch classification.</div>'
            )
            sc1, sc2 = st.columns(2, gap="small")
            if df_up is not None and len(df_up.columns) > 0:
                cols_list = list(df_up.columns)
                default_body = next((c for c in ["body", "text", "email", "message"] if c in cols_list), cols_list[0])
                body_col = sc1.selectbox("Email body column", cols_list, index=cols_list.index(default_body), key="batch_body_col")
                subj_options = ["(None — single column)"] + cols_list
                default_subj_idx = (cols_list.index("subject") + 1) if ("subject" in cols_list and "subject" != body_col) else 0
                subj_col = sc2.selectbox("Email subject column", subj_options, index=default_subj_idx, key="batch_subj_col")
                raw_texts = (
                    [combine_email(str(s), str(b)) for s, b in zip(df_up[subj_col].fillna(""), df_up[body_col].fillna(""))]
                    if subj_col != "(None — single column)"
                    else df_up[body_col].fillna("").astype(str).tolist()
                )
                controls_disabled = False
            else:
                sc1.selectbox("Email body column", ["Select a column"], disabled=True, key="batch_body_col_idle")
                sc2.selectbox("Email subject column", ["Optional"], disabled=True, key="batch_subj_col_idle")
                raw_texts, controls_disabled = [], True

            cur_b_thresh = st.session_state.get("batch_thresh", 0.50)
            b_tag = "DEFAULT" if abs(cur_b_thresh - 0.50) < 1e-9 else "CUSTOM"
            _render_html(
                f'<div class="thresh-hdr"><span class="thresh-lbl">Spam probability threshold</span>'
                f'<span style="font-family:\'JetBrains Mono\',monospace;font-size:0.65rem;color:#38C6D6;font-weight:600;">{cur_b_thresh:.2f} {b_tag}</span></div>'
            )
            threshold = st.slider("Spam probability threshold", 0.10, 0.90, 0.50, 0.05, key="batch_thresh", label_visibility="collapsed", disabled=controls_disabled)
            _render_html('<div class="thresh-meta"><span>0.10 &nbsp; More sensitive</span><span>0.90 &nbsp; Less sensitive</span></div>')

            cb1, cb2 = st.columns([1.2, 1.4], gap="small")
            run_batch = cb1.button("Classify All Emails", type="primary" if not controls_disabled else "secondary", disabled=controls_disabled, width="stretch")
            if controls_disabled:
                cb2.markdown('<div style="font-size:0.74rem;color:#607286;padding-top:0.55rem;">Upload a CSV to enable classification.</div>', unsafe_allow_html=True)

            if run_batch and df_up is not None:
                cleaned_list = [clean_email_text(t) for t in raw_texts]
                probs = model.predict_proba(cleaned_list)[:, 1]
                preds = np.where(probs >= threshold, "Spam", "Legitimate (Ham)")
                out_df = df_up.copy()
                out_df["predicted_label"] = preds
                out_df["spam_probability"] = np.round(probs, 4)
                st.session_state["batch_out_df"] = out_df

    out_df = st.session_state.get("batch_out_df")
    if out_df is not None:
        total_n = len(out_df)
        spam_n = int((out_df["predicted_label"] == "Spam").sum())
        ham_n = total_n - spam_n
        spam_rate = (spam_n / total_n * 100.0) if total_n else 0.0
        v_total, v_spam, v_ham, v_rate = f"{total_n:,}", f"{spam_n:,}", f"{ham_n:,}", f"{spam_rate:.1f}%"
    else:
        spam_n = ham_n = None
        v_total = v_spam = v_ham = "—"
        v_rate = "— %"

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    _render_html(
        f"""
        <div class="kpi-grid-4">
          <div class="kpi-card"><div class="kpi-lbl" style="color:#38C6D6;">Emails Classified</div><div class="kpi-val" style="margin-top:0.3rem;">{v_total}</div><div class="kpi-sub">Across this batch</div></div>
          <div class="kpi-card"><div class="kpi-lbl" style="color:#E26D7A;">Spam Detected</div><div class="kpi-val" style="margin-top:0.3rem;">{v_spam}</div><div class="kpi-sub">Above the decision threshold</div></div>
          <div class="kpi-card"><div class="kpi-lbl" style="color:#2ECC9A;">Legitimate Emails</div><div class="kpi-val" style="margin-top:0.3rem;">{v_ham}</div><div class="kpi-sub">Below the decision threshold</div></div>
          <div class="kpi-card"><div class="kpi-lbl" style="color:#38C6D6;">Spam Rate</div><div class="kpi-val" style="margin-top:0.3rem;">{v_rate}</div><div class="kpi-sub">Share classified as spam</div></div>
        </div>
        """
    )

    bot_l, bot_r = st.columns([2.0, 1.0], gap="medium")
    with bot_l:
        with st.container(border=True):
            rh1, rh2 = st.columns([1.8, 1.0])
            with rh1:
                _render_html('<div class="panel-hdr-left" style="padding-top:0.2rem;"><span class="step-badge">03</span><span class="panel-title">Classification Results</span></div>')
            with rh2:
                st.download_button(
                    "Download Predictions CSV",
                    data=out_df.to_csv(index=False).encode("utf-8") if out_df is not None else b"",
                    file_name="spam_predictions.csv",
                    mime="text/csv",
                    disabled=out_df is None,
                    width="stretch",
                )

            if out_df is not None:
                st.dataframe(out_df, width="stretch", height=260)
                _render_html(f'<div class="table-footer"><span>{len(out_df):,} ROWS</span><span>COMPLETE</span></div>')
            else:
                _render_html(
                    f"""
                    <div class="empty-table-wrap">
                      <div class="empty-table-hdr"><span>Row</span><span>Email / Subject</span><span>Prediction</span><span>Spam Probability</span></div>
                      <div class="empty-table-body">{ICON_EMPTY_DOC}<div class="empty-table-title">No batch results yet</div><div class="empty-table-sub">Upload a CSV and classify its rows to see predictions here.</div></div>
                    </div>
                    <div class="table-footer"><span>0 ROWS</span><span>NOT RUN</span></div>
                    """
                )

    with bot_r:
        with st.container(border=True):
            spam_txt = f"{spam_n:,} ({spam_n / (ham_n + spam_n) * 100:.1f}%)" if out_df is not None and (ham_n + spam_n) else "—"
            ham_txt = f"{ham_n:,} ({ham_n / (ham_n + spam_n) * 100:.1f}%)" if out_df is not None and (ham_n + spam_n) else "—"
            _render_html(
                f"""
                <div class="panel-hdr-plain"><div><div class="panel-title" style="display:flex;align-items:center;gap:0.45rem;">{ICON_BAR_CHART} Email Distribution</div><div class="panel-sub">Spam versus legitimate emails</div></div></div>
                <div style="display:flex;justify-content:center;padding:0.9rem 0 0.75rem 0;">{build_donut_svg(ham_n, spam_n, center_label="EMAILS", size=144)}</div>
                <div class="donut-leg-row"><span class="donut-leg-left"><span class="dot dot-red"></span>Spam</span><span class="donut-leg-val">{spam_txt}</span></div>
                <div class="donut-leg-row"><span class="donut-leg-left"><span class="dot dot-green"></span>Legitimate</span><span class="donut-leg-val">{ham_txt}</span></div>
                """
            )

    render_footer(metrics)


# ---------------------------------------------------------------------------
# Page 3: Model Performance
# ---------------------------------------------------------------------------
def page_performance(metrics):
    ds, bm = metrics["dataset"], metrics["best_metrics"]
    cm = np.array(metrics["confusion_matrix"])
    roc, top_w = metrics["roc_curve"], metrics["top_words"]

    render_shell_top("Model Performance", metrics)
    render_page_header(
        "03",
        "MODEL ANALYTICS",
        "Model Performance",
        "Review test-set metrics, classification behavior, and the signals learned by the model.",
        ICON_BAR_CHART,
        "TEST SET",
    )

    _render_html(
        f"""
        <div class="kpi-grid-5">
          <div class="kpi-card"><div class="kpi-top"><span class="kpi-lbl">Accuracy</span><span class="dot dot-cyan"></span></div><div class="kpi-val">{bm['accuracy'] * 100:.2f}%</div><div class="kpi-sub">Correct predictions</div></div>
          <div class="kpi-card"><div class="kpi-top"><span class="kpi-lbl">Precision</span><span class="dot dot-cyan"></span></div><div class="kpi-val">{bm['precision'] * 100:.2f}%</div><div class="kpi-sub">Correct spam flags</div></div>
          <div class="kpi-card"><div class="kpi-top"><span class="kpi-lbl">Recall</span><span class="dot dot-amber"></span></div><div class="kpi-val">{bm['recall'] * 100:.2f}%</div><div class="kpi-sub">Spam captured</div></div>
          <div class="kpi-card"><div class="kpi-top"><span class="kpi-lbl">F1-Score</span><span class="dot dot-green"></span></div><div class="kpi-val">{bm['f1_score'] * 100:.2f}%</div><div class="kpi-sub">Precision-recall balance</div></div>
          <div class="kpi-card"><div class="kpi-top"><span class="kpi-lbl">ROC-AUC</span><span class="dot dot-cyan"></span></div><div class="kpi-val">{bm['roc_auc']:.4f}</div><div class="kpi-sub">Class separation</div></div>
        </div>
        """
    )

    r1c1, r1c2, r1c3 = st.columns([1.0, 1.08, 1.05], gap="medium")
    with r1c1:
        with st.container(border=True):
            tn, fp, fn, tp = int(cm[0][0]), int(cm[0][1]), int(cm[1][0]), int(cm[1][1])
            _render_html(
                f"""
                <div class="panel-hdr-plain"><div><div class="panel-title">Confusion Matrix</div><div class="panel-sub">Actual vs. predicted email class</div></div></div>
                <div class="cm-grid">
                  <div class="cm-axis-top" style="text-align:left;">Actual ↓</div><div class="cm-axis-top">Legitimate</div><div class="cm-axis-top">Spam</div>
                  <div class="cm-axis-side">Legitimate</div><div class="cm-cell cm-good"><div class="cm-num cm-num-good">{tn:,}</div><div class="cm-lbl">True negative</div></div><div class="cm-cell cm-bad"><div class="cm-num cm-num-bad">{fp:,}</div><div class="cm-lbl">False positive</div></div>
                  <div class="cm-axis-side">Spam</div><div class="cm-cell cm-bad"><div class="cm-num cm-num-bad">{fn:,}</div><div class="cm-lbl">False negative</div></div><div class="cm-cell cm-good"><div class="cm-num cm-num-good">{tp:,}</div><div class="cm-lbl">True positive</div></div>
                </div>
                <div style="font-family:'JetBrains Mono',monospace;font-size:0.61rem;color:#607286;letter-spacing:0.08em;text-transform:uppercase;margin-top:0.6rem;">Counts from test set ({ds['test_emails']:,} emails)</div>
                """
            )

    with r1c2:
        with st.container(border=True):
            _render_html(f'<div class="panel-hdr-plain"><div><div class="panel-title">ROC Curve</div><div class="panel-sub">True positive rate vs. false positive rate</div></div><span class="status-pill pill-cyan">AUC {bm["roc_auc"]:.4f}</span></div>')
            fig, ax = plt.subplots(figsize=(4.8, 2.55))
            ax.plot(roc["fpr"], roc["tpr"], color=ACCENT_CYAN, lw=2.2)
            ax.plot([0, 1], [0, 1], color="#475569", lw=1.1, linestyle="--")
            ax.fill_between(roc["fpr"], roc["tpr"], alpha=0.14, color=ACCENT_CYAN)
            ax.set_xlim(-0.01, 1.01)
            ax.set_ylim(-0.01, 1.02)
            ax.set_xticks([0.0, 0.5, 1.0])
            ax.set_yticks([0.0, 0.5, 1.0])
            ax.grid(True, linestyle=":", alpha=0.55)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#1C2938")
            ax.spines["bottom"].set_color("#1C2938")
            ax.tick_params(labelsize=8)
            fig.tight_layout(pad=0.6)
            st.pyplot(fig)
            plt.close(fig)
            _render_html('<div style="font-family:\'JetBrains Mono\',monospace;font-size:0.6rem;color:#607286;letter-spacing:0.07em;text-transform:uppercase;">Dashed: Random baseline</div>')

    with r1c3:
        with st.container(border=True):
            comp_df = pd.DataFrame(metrics["model_comparison"])
            best_acc = float(comp_df["accuracy"].max()) if not comp_df.empty else 0.0
            rows_html = []
            for idx, row in comp_df.iterrows():
                acc_pct = float(row["accuracy"]) * 100.0
                fill_cls = "comp-fill-best" if idx == 0 else "comp-fill"
                short_model = html.escape(str(row["model"]).replace(" + CountVectorizer", " · Count").replace(" + TF-IDF", " · TF-IDF"))
                rows_html.append(
                    f'<div><div class="comp-row-top"><span class="comp-name">{short_model}</span><span class="comp-val">{acc_pct:.2f}%</span></div>'
                    f'<div class="comp-track"><div class="{fill_cls}" style="width:{min(100.0, max(0.0, acc_pct)):.1f}%;"></div></div></div>'
                )
            _render_html(
                f"""
                <div class="panel-hdr-plain"><div><div class="panel-title">Model Comparison</div><div class="panel-sub">Test accuracy by model</div></div></div>
                <div class="comp-list">{"".join(rows_html)}<div class="comp-ticks"><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></div></div>
                <div style="font-size:0.71rem;color:#607286;margin-top:0.45rem;">Best tuned accuracy: <strong style="color:#EEF2F7;">{best_acc * 100:.2f}%</strong> (80/20 stratified split)</div>
                """
            )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    def _kw_table_html(words_list: list[dict], bar_cls: str) -> str:
        subset = words_list[:14]
        if not subset:
            return '<div style="padding:1rem;font-size:0.78rem;color:#607286;">No feature weights available.</div>'
        max_s = max(abs(float(w["score"])) for w in subset) or 1.0
        rows = [
            f'<div class="kw-row"><span class="kw-word">{html.escape(str(w["word"]))}</span>'
            f'<div class="kw-bar-track"><div class="{bar_cls}" style="width:{min(100.0, abs(float(w["score"])) / max_s * 100.0):.1f}%;"></div></div>'
            f'<span class="kw-score">{float(w["score"]):.2f}</span></div>'
            for w in subset
        ]
        return f'<div class="kw-list">{"".join(rows)}</div>'

    r2c1, r2c2, r2c3 = st.columns([1.05, 1.05, 0.95], gap="medium")
    with r2c1:
        with st.container(border=True):
            _render_html(
                f'<div class="panel-hdr-plain"><div><div class="panel-title">Top Spam Indicator Keywords</div><div class="panel-sub">Terms most associated with spam predictions</div></div></div>'
                f'<div class="kw-box"><div class="kw-hdr"><span>Keyword</span><span>Model Weight (Log-Odds)</span></div>{_kw_table_html(top_w["spam_words"], "kw-bar-spam")}</div>'
            )
    with r2c2:
        with st.container(border=True):
            _render_html(
                f'<div class="panel-hdr-plain"><div><div class="panel-title">Top Legitimate Email Keywords</div><div class="panel-sub">Terms most associated with legitimate mail</div></div></div>'
                f'<div class="kw-box"><div class="kw-hdr"><span>Keyword</span><span>Model Weight (Log-Odds)</span></div>{_kw_table_html(top_w["ham_words"], "kw-bar-ham")}</div>'
            )
    with r2c3:
        with st.container(border=True):
            _render_html(
                f"""
                <div class="panel-hdr-plain"><div><div class="panel-title">Dataset Distribution</div><div class="panel-sub">Training corpus and class balance</div></div></div>
                <div style="display:flex;align-items:center;gap:1.1rem;padding:0.9rem 0.25rem;flex-wrap:wrap;">
                  {build_donut_svg(int(ds['ham_count']), int(ds['spam_count']), center_label="CORPUS", size=124)}
                  <div>
                    <div style="font-family:'JetBrains Mono',monospace;font-size:1.55rem;font-weight:700;color:#EEF2F7;line-height:1.1;">{ds['total_emails']:,}</div>
                    <div style="font-family:'JetBrains Mono',monospace;font-size:0.62rem;letter-spacing:0.08em;color:#607286;text-transform:uppercase;margin:0.2rem 0 0.55rem 0;">Trained Emails</div>
                    <div style="font-size:0.75rem;color:#8FA0B5;line-height:1.6;">
                      <div><span class="dot dot-red" style="margin-right:0.38rem;"></span>Spam: <strong style="color:#EEF2F7;">{ds['spam_count']:,}</strong> ({ds['spam_pct']:.1f}%)</div>
                      <div><span class="dot dot-green" style="margin-right:0.38rem;"></span>Legitimate: <strong style="color:#EEF2F7;">{ds['ham_count']:,}</strong> ({ds['ham_pct']:.1f}%)</div>
                      <div style="margin-top:0.25rem;font-size:0.7rem;color:#607286;">Vocab: {metrics['vocabulary_size']:,} n-grams · {ds['train_emails']:,}/{ds['test_emails']:,} split</div>
                    </div>
                  </div>
                </div>
                """
            )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        rep = metrics["classification_report"]
        overall_acc = float(rep.get("accuracy", bm["accuracy"]))

        def _fmt_row(cls_label: str, key: str, is_overall: bool = False) -> str:
            d = rep.get(key, {})
            if not isinstance(d, dict):
                return ""
            tr_cls = ' class="rep-overall"' if is_overall else ""
            hl = ' class="rep-highlight"' if is_overall else ""
            acc_cell = f"{overall_acc * 100:.2f}%" if is_overall else "—"
            return (
                f'<tr{tr_cls}><td class="rep-cls">{html.escape(cls_label)}</td>'
                f'<td>{float(d.get("precision", 0)) * 100:.2f}%</td>'
                f'<td>{float(d.get("recall", 0)) * 100:.2f}%</td>'
                f'<td{hl}>{float(d.get("f1-score", 0)) * 100:.2f}%</td>'
                f'<td>{int(round(float(d.get("support", 0)))):,}</td>'
                f'<td{hl}>{acc_cell}</td></tr>'
            )

        class_keys = [k for k in rep.keys() if k not in ("accuracy", "macro avg", "weighted avg")]
        table_rows = "".join(_fmt_row(k.replace(" (Ham)", ""), k) for k in class_keys) + _fmt_row("Overall (Weighted Avg)", "weighted avg", is_overall=True)
        _render_html(
            f"""
            <div class="panel-hdr-plain"><div><div class="panel-title">Classification Report</div><div class="panel-sub">Per-class evaluation and aggregate accuracy</div></div><span class="status-pill pill-cyan">TEST SET</span></div>
            <table class="rep-table">
              <thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>Support</th><th>Accuracy</th></tr></thead>
              <tbody>{table_rows}</tbody>
            </table>
            """
        )

    st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)
    with st.expander("View full model comparison & macro averages table"):
        c_exp1, c_exp2 = st.columns([1.3, 1.0], gap="medium")
        with c_exp1:
            st.caption("Cross-validation & test-set metrics across all Naive Bayes variants")
            st.dataframe(
                pd.DataFrame(metrics["model_comparison"]).style.format(
                    {"cv_f1": "{:.4f}", "accuracy": "{:.4f}", "precision": "{:.4f}", "recall": "{:.4f}", "f1_score": "{:.4f}", "roc_auc": "{:.4f}"}
                ),
                width="stretch",
            )
        with c_exp2:
            st.caption("Raw scikit-learn classification report")
            st.dataframe(pd.DataFrame(metrics["classification_report"]).T.style.format("{:.4f}"), width="stretch")

    render_footer(metrics)


# ---------------------------------------------------------------------------
# Page 4: How It Works
# ---------------------------------------------------------------------------
def page_about(metrics):
    render_shell_top("How It Works", metrics)
    render_page_header(
        "04",
        "MODEL DOCUMENTATION",
        "How It Works",
        "Follow an email from raw text to a Naive Bayes prediction.",
        ICON_WORKFLOW,
        "PIPELINE",
    )
    _render_html(
        """
        <div class="pipe-strip">
          <div>
            <div style="font-family:'JetBrains Mono',monospace;font-size:0.62rem;letter-spacing:0.09em;color:#38C6D6;text-transform:uppercase;font-weight:600;">Model Pipeline</div>
            <div style="font-size:0.86rem;font-weight:700;color:#EEF2F7;margin-top:0.1rem;">From email to prediction</div>
          </div>
          <div class="pipe-steps">
            <div class="pipe-pill"><span>01</span>Raw email</div><span class="pipe-arrow">→</span>
            <div class="pipe-pill"><span>02</span>Text features</div><span class="pipe-arrow">→</span>
            <div class="pipe-pill"><span>03</span>Class probabilities</div><span class="pipe-arrow">→</span>
            <div class="pipe-pill"><span>04</span>Spam verdict</div>
          </div>
        </div>
        """
    )

    s1, s2, s3 = st.columns(3, gap="medium")
    with s1:
        _render_html(
            f'<div class="stage-card"><div><div class="stage-top"><div class="panel-icon">{ICON_FILTER_TEAL}</div><div class="stage-num">Stage 01</div></div>'
            f'<div class="stage-title">Email Preprocessing and Feature Extraction</div>'
            f'<div class="stage-desc">Turns email text into features the classifier can use — lowercasing, normalizing URLs/emails, stripping punctuation, and building unigram + bigram vectors ({metrics["vocabulary_size"]:,} features).</div></div>'
            f'<div class="stage-io"><div class="stage-io-row"><span class="stage-io-k">Input</span><span class="stage-io-v">Subject + body</span></div><div class="stage-io-row"><span class="stage-io-k">Output</span><span class="stage-io-v">Prepared text features</span></div></div></div>'
        )
    with s2:
        _render_html(
            f'<div class="stage-card"><div><div class="stage-top"><div class="panel-icon">{ICON_NODES_TEAL}</div><div class="stage-num">Stage 02</div></div>'
            f'<div class="stage-title">Naive Bayes Pattern Recognition</div>'
            f'<div class="stage-desc">Scores the evidence for spam and legitimate email using conditional word probabilities <code>P(word | Spam)</code> vs <code>P(word | Ham)</code> with Laplace smoothing so unseen words never zero out predictions.</div></div>'
            f'<div class="stage-io"><div class="stage-io-row"><span class="stage-io-k">Input</span><span class="stage-io-v">Prepared text features</span></div><div class="stage-io-row"><span class="stage-io-k">Output</span><span class="stage-io-v">Class probabilities</span></div></div></div>'
        )
    with s3:
        _render_html(
            f'<div class="stage-card"><div><div class="stage-top"><div class="panel-icon">{ICON_TARGET_CYAN}</div><div class="stage-num">Stage 03</div></div>'
            f'<div class="stage-title">Real-Time Spam Prediction</div>'
            f'<div class="stage-desc">Compares the predicted spam probability against the selected decision threshold, highlights trigger terms via per-word log-odds, and recommends Inbox or Spam Folder routing.</div></div>'
            f'<div class="stage-io"><div class="stage-io-row"><span class="stage-io-k">Input</span><span class="stage-io-v">Class probabilities + threshold</span></div><div class="stage-io-row"><span class="stage-io-k">Output</span><span class="stage-io-v">Verdict and contributing words</span></div></div></div>'
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    m_l, m_r = st.columns([1.65, 1.0], gap="medium")
    with m_l:
        with st.container(border=True):
            _render_html(
                """
                <div class="panel-hdr-plain"><div><div class="panel-title">Bayes’ Theorem</div><div class="panel-sub">Updates the probability of a class when evidence is observed.</div></div><span class="status-pill pill-cyan">MODEL MATH</span></div>
                <div class="eq-box">P(Spam | X) = P(X | Spam) × P(Spam) / P(X)</div>
                <div class="eq-term-row"><span class="eq-term-k">P(Spam)</span><span>Prior probability of spam before seeing the email.</span></div>
                <div class="eq-term-row"><span class="eq-term-k">P(X | Spam)</span><span>Likelihood of the observed features in spam.</span></div>
                <div class="eq-term-row"><span class="eq-term-k">P(X)</span><span>Probability of those features across the possible classes.</span></div>
                <div style="font-size:0.74rem;color:#607286;margin-top:0.55rem;">Naive Bayes assumes features are conditionally independent given the class — making it fast, sparse-text friendly, and explainable through per-word log-odds scores.</div>
                """
            )
    with m_r:
        with st.container(border=True):
            _render_html(
                """
                <div class="panel-hdr-plain"><div><div class="panel-title">Decision &amp; Explanation</div><div class="panel-sub">How the score becomes an analyst-facing result.</div></div></div>
                <div class="dec-step"><div class="dec-step-title" style="color:#38C6D6;">01 &nbsp;Probability</div><div class="dec-step-desc">Estimate the probability that the email is spam.</div></div>
                <div class="dec-step"><div class="dec-step-title" style="color:#D9A441;">02 &nbsp;Threshold</div><div class="dec-step-desc">Compare the score with the selected decision threshold.</div></div>
                <div class="dec-step"><div class="dec-step-title" style="color:#2ECC9A;">03 &nbsp;Interpretation</div><div class="dec-step-desc">Show the risk gauge, word impacts, and highlighted terms.</div></div>
                """
            )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        _render_html(
            f"""
            <div class="panel-hdr-plain"><div class="panel-title">Technology Stack</div><span class="status-pill pill-idle">APPLICATION LAYERS</span></div>
            <div class="stack-grid">
              <div class="stack-tile"><div class="stack-k">Input</div><div class="stack-t">Email &amp; CSV</div><div class="stack-d">Individual messages and batch datasets</div></div>
              <div class="stack-tile"><div class="stack-k">Features</div><div class="stack-t">Text preprocessing</div><div class="stack-d">CountVectorizer &amp; TF-IDF (unigrams + bigrams)</div></div>
              <div class="stack-tile"><div class="stack-k">Model</div><div class="stack-t">Trained Naive Bayes</div><div class="stack-d">{html.escape(metrics['best_model'])}</div></div>
              <div class="stack-tile"><div class="stack-k">Output</div><div class="stack-t">Prediction CSV</div><div class="stack-d">Exportable batch classification results</div></div>
            </div>
            """
        )

    render_footer(metrics)


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
def main():
    model, metrics = load_model_and_metrics()
    bm, ds = metrics["best_metrics"], metrics["dataset"]
    model_short = html.escape(metrics["best_model"].split("(")[0].strip())

    with st.sidebar:
        _render_html(
            f"""
            <div class="sb-brand">
              <div class="sb-brand-icon">{SHIELD_SVG}</div>
              <div><div class="sb-brand-title">Spam Shield AI</div><div class="sb-brand-sub">Email Security Intelligence</div></div>
            </div>
            <div class="sb-section-lbl">Workspace</div>
            """
        )
        page = st.radio(
            "Navigation",
            ["Real-Time Classifier", "Batch CSV Tester", "Model Performance", "How It Works"],
            label_visibility="collapsed",
        )
        _render_html(
            f"""
            <div class="sb-telemetry-spacer"></div>
            <div class="sb-telemetry">
              <div class="sb-tele-hdr"><span class="dot dot-cyan"></span>Model Telemetry</div>
              <div class="sb-tele-row"><span class="sb-tele-k">Accuracy</span><span class="sb-tele-v">{bm['accuracy'] * 100:.2f}%</span></div>
              <div class="sb-tele-row"><span class="sb-tele-k">F1-Score</span><span class="sb-tele-v">{bm['f1_score'] * 100:.2f}%</span></div>
              <div class="sb-tele-row"><span class="sb-tele-k">ROC-AUC</span><span class="sb-tele-v">{bm['roc_auc']:.4f}</span></div>
              <div class="sb-tele-row"><span class="sb-tele-k">Trained emails</span><span class="sb-tele-v">{ds['total_emails']:,}</span></div>
            </div>
            <div class="sb-footer-note" title="Active pipeline: {html.escape(metrics['best_model'])}">{SHIELD_MINI_SVG}<span>{model_short}</span></div>
            """
        )

    if page == "Real-Time Classifier":
        page_classifier(model, metrics)
    elif page == "Batch CSV Tester":
        page_batch(model, metrics)
    elif page == "Model Performance":
        page_performance(metrics)
    else:
        page_about(metrics)


if __name__ == "__main__":
    main()
