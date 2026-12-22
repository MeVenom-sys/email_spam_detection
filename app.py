"""Deployable Streamlit Web Application for the Email Spam Detection System.

Redesigned with a modern dark glassmorphism AI security dashboard aesthetic.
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
import seaborn as sns
import streamlit as st
from sklearn.naive_bayes import ComplementNB

from text_utils import clean_email_text, combine_email, extract_email_stats

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "spam_classifier.joblib"
METRICS_PATH = BASE_DIR / "model" / "metrics.json"

# Dashboard palette matching .streamlit/config.toml
BG_DARK = "#060B18"
CARD_BG = "#0D1526"
GRID_COLOR = "#1E293B"
TEXT_MAIN = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
ACCENT_BLUE = "#38BDF8"
ACCENT_INDIGO = "#818CF8"
ACCENT_SPAM = "#F43F5E"
ACCENT_HAM = "#10B981"
ACCENT_WARN = "#F59E0B"

st.set_page_config(
    page_title="Spam Shield AI | Email Spam Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@600;700&family=JetBrains+Mono:wght@500;600&display=swap');

    /* Global Font & Ambient Midnight Mesh Background */
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #F1F5F9;
    }
    .stApp {
        background:
            radial-gradient(circle at 12% 8%, rgba(99, 102, 241, 0.20) 0%, transparent 38%),
            radial-gradient(circle at 88% 12%, rgba(56, 189, 248, 0.14) 0%, transparent 34%),
            radial-gradient(circle at 50% 92%, rgba(16, 185, 129, 0.08) 0%, transparent 40%),
            #060B18;
    }
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }
    /* Clean subtle header & hide default clutter */
    header[data-testid="stHeader"] {
        background: transparent;
    }
    #MainMenu, footer { visibility: hidden; }

    /* Sidebar Glass Styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(11, 18, 36, 0.96) 0%, rgba(6, 11, 24, 0.98) 100%);
        border-right: 1px solid rgba(148, 163, 184, 0.12);
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.2rem;
    }

    /* Brand Header in Sidebar */
    .brand-box {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        padding: 0.7rem 0.8rem;
        background: rgba(99, 102, 241, 0.10);
        border: 1px solid rgba(99, 102, 241, 0.28);
        border-radius: 14px;
        margin-bottom: 1rem;
    }
    .brand-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.15rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.15;
    }
    .brand-sub {
        font-size: 0.72rem;
        color: #94A3B8;
        letter-spacing: 0.02em;
    }
    .live-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.35);
        color: #6EE7B7;
        font-size: 0.72rem;
        font-weight: 600;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }
    .live-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #10B981;
        box-shadow: 0 0 8px #10B981;
        display: inline-block;
    }

    /* Pill Radio Navigation in Sidebar */
    section[data-testid="stSidebar"] div[role="radiogroup"] {
        gap: 0.35rem;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        background: rgba(15, 23, 42, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.10);
        border-radius: 11px;
        padding: 0.58rem 0.85rem;
        margin: 0;
        transition: all 0.18s ease;
        cursor: pointer;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: rgba(99, 102, 241, 0.14);
        border-color: rgba(129, 140, 248, 0.38);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"],
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(90deg, rgba(99, 102, 241, 0.30) 0%, rgba(56, 189, 248, 0.18) 100%);
        border-color: rgba(129, 140, 248, 0.65);
        box-shadow: 0 0 18px rgba(99, 102, 241, 0.18);
    }
    /* Hide radio dot circles */
    section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
        display: none;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label p {
        font-weight: 500;
        font-size: 0.9rem;
        color: #E2E8F0;
    }

    /* Sidebar Mini KPI Grid */
    .sb-kpi-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.5rem;
        margin-top: 0.6rem;
    }
    .sb-kpi {
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.12);
        border-radius: 10px;
        padding: 0.55rem 0.65rem;
    }
    .sb-kpi-label {
        font-size: 0.67rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .sb-kpi-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.98rem;
        font-weight: 600;
        color: #F8FAFC;
        margin-top: 0.1rem;
    }

    /* Hero Banner */
    .hero-card {
        background:
            radial-gradient(circle at 90% 15%, rgba(56, 189, 248, 0.22) 0%, transparent 45%),
            radial-gradient(circle at 12% 85%, rgba(99, 102, 241, 0.25) 0%, transparent 50%),
            linear-gradient(135deg, rgba(13, 21, 38, 0.92) 0%, rgba(15, 23, 42, 0.88) 100%);
        border: 1px solid rgba(129, 140, 248, 0.28);
        border-radius: 18px;
        padding: 1.55rem 1.85rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 12px 40px rgba(2, 6, 23, 0.50);
    }
    .hero-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.75rem;
    }
    .hero-title-wrap {
        display: flex;
        align-items: center;
        gap: 0.9rem;
    }
    .hero-icon-badge {
        width: 52px;
        height: 52px;
        border-radius: 14px;
        background: linear-gradient(135deg, #4F46E5 0%, #0EA5E9 100%);
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 0 24px rgba(56, 189, 248, 0.35);
        flex-shrink: 0;
    }
    .hero-heading {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.85rem;
        font-weight: 700;
        margin: 0;
        background: linear-gradient(90deg, #F8FAFC 0%, #BAE6FD 55%, #C7D2FE 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.15;
    }
    .hero-sub {
        margin: 0.25rem 0 0 0;
        color: #94A3B8;
        font-size: 0.92rem;
    }

    /* Glass KPI Tiles */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.85rem;
        margin: 0.9rem 0 1.25rem 0;
    }
    .kpi-grid-5 {
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 0.8rem;
        margin: 0.85rem 0 1.25rem 0;
    }
    .kpi-card {
        background: rgba(13, 21, 38, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 14px;
        padding: 0.95rem 1.05rem;
        backdrop-filter: blur(10px);
        transition: transform 0.18s ease, border-color 0.18s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        border-color: rgba(129, 140, 248, 0.42);
    }
    .kpi-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        font-weight: 600;
    }
    .kpi-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.48rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-top: 0.2rem;
    }
    .kpi-accent-indigo { border-top: 2px solid #818CF8; }
    .kpi-accent-cyan   { border-top: 2px solid #38BDF8; }
    .kpi-accent-green  { border-top: 2px solid #10B981; }
    .kpi-accent-rose   { border-top: 2px solid #F43F5E; }
    .kpi-accent-amber  { border-top: 2px solid #F59E0B; }

    /* Section Headers */
    .sec-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.12rem;
        font-weight: 700;
        color: #F1F5F9;
        margin: 0.4rem 0 0.65rem 0;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .sec-num {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 700;
        color: #38BDF8;
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.30);
        border-radius: 6px;
        padding: 0.14rem 0.44rem;
    }

    /* Buttons */
    div.stButton > button {
        border-radius: 10px;
        border: 1px solid rgba(148, 163, 184, 0.22);
        background: rgba(15, 23, 42, 0.80);
        color: #E2E8F0;
        font-weight: 500;
        font-size: 0.86rem;
        padding: 0.52rem 0.85rem;
        transition: all 0.18s ease;
    }
    div.stButton > button:hover {
        border-color: rgba(56, 189, 248, 0.55);
        background: rgba(30, 41, 59, 0.90);
        color: #F8FAFC;
        transform: translateY(-1px);
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #4F46E5 0%, #2563EB 55%, #0284C7 100%);
        border: 1px solid rgba(129, 140, 248, 0.55);
        color: #FFFFFF;
        font-weight: 600;
        box-shadow: 0 4px 20px rgba(79, 70, 229, 0.38);
    }
    div.stButton > button[kind="primary"]:hover {
        box-shadow: 0 6px 26px rgba(56, 189, 248, 0.45);
        transform: translateY(-1px);
    }

    /* Inputs & Textareas */
    div[data-baseweb="input"] > div,
    div[data-baseweb="textarea"] > div,
    div[data-baseweb="select"] > div {
        background: rgba(13, 21, 38, 0.85) !important;
        border: 1px solid rgba(148, 163, 184, 0.22) !important;
        border-radius: 11px !important;
        color: #F1F5F9 !important;
    }
    div[data-baseweb="input"] > div:focus-within,
    div[data-baseweb="textarea"] > div:focus-within {
        border-color: #6366F1 !important;
        box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.22) !important;
    }
    input, textarea {
        color: #F1F5F9 !important;
    }
    label[data-testid="stWidgetLabel"] p {
        color: #CBD5E1 !important;
        font-size: 0.85rem !important;
        font-weight: 600 !important;
    }

    /* Verdict Banners */
    .verdict-card {
        border-radius: 16px;
        padding: 1.2rem 1.35rem;
        margin-bottom: 0.85rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        backdrop-filter: blur(12px);
    }
    .verdict-spam {
        background: linear-gradient(135deg, rgba(244, 63, 94, 0.20) 0%, rgba(127, 29, 29, 0.28) 100%);
        border: 1px solid rgba(244, 63, 94, 0.55);
        box-shadow: 0 0 30px rgba(244, 63, 94, 0.16);
    }
    .verdict-ham {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.18) 0%, rgba(6, 78, 59, 0.28) 100%);
        border: 1px solid rgba(16, 185, 129, 0.55);
        box-shadow: 0 0 30px rgba(16, 185, 129, 0.15);
    }
    .verdict-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.45rem;
        font-weight: 700;
        margin: 0;
        color: #F8FAFC;
    }
    .verdict-sub {
        font-size: 0.86rem;
        color: #CBD5E1;
        margin-top: 0.2rem;
    }
    .verdict-badge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        font-weight: 700;
        padding: 0.35rem 0.75rem;
        border-radius: 999px;
        white-space: nowrap;
    }
    .badge-spam {
        background: rgba(244, 63, 94, 0.24);
        border: 1px solid rgba(244, 63, 94, 0.6);
        color: #FECDD3;
    }
    .badge-ham {
        background: rgba(16, 185, 129, 0.24);
        border: 1px solid rgba(16, 185, 129, 0.6);
        color: #A7F3D0;
    }

    /* Idle Preview Card */
    .idle-card {
        background: rgba(13, 21, 38, 0.72);
        border: 1px dashed rgba(129, 140, 248, 0.35);
        border-radius: 16px;
        padding: 2rem 1.6rem;
        text-align: center;
    }
    .idle-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.2rem;
        font-weight: 700;
        color: #F1F5F9;
        margin-top: 0.75rem;
    }
    .idle-sub {
        color: #94A3B8;
        font-size: 0.88rem;
        max-width: 380px;
        margin: 0.35rem auto 1.1rem auto;
        line-height: 1.5;
    }
    .idle-steps {
        display: flex;
        justify-content: center;
        gap: 0.55rem;
        flex-wrap: wrap;
    }
    .idle-step {
        font-size: 0.74rem;
        color: #CBD5E1;
        background: rgba(30, 41, 59, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 999px;
        padding: 0.25rem 0.65rem;
    }

    /* Gauge Wrapper */
    .gauge-card {
        background: rgba(13, 21, 38, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 14px;
        padding: 0.9rem 1rem 0.6rem 1rem;
        text-align: center;
        margin-bottom: 0.85rem;
    }

    /* Highlighted Email Preview */
    .email-preview {
        background: rgba(10, 16, 30, 0.88);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 12px;
        padding: 0.95rem 1.05rem;
        font-size: 0.88rem;
        line-height: 1.65;
        color: #CBD5E1;
        max-height: 210px;
        overflow-y: auto;
    }
    .hl-spam {
        background: rgba(244, 63, 94, 0.26);
        color: #FFE4E6;
        border-bottom: 2px solid #F43F5E;
        padding: 0.05rem 0.25rem;
        border-radius: 4px;
        font-weight: 600;
    }
    .hl-ham {
        background: rgba(16, 185, 129, 0.22);
        color: #D1FAE5;
        border-bottom: 2px solid #10B981;
        padding: 0.05rem 0.25rem;
        border-radius: 4px;
        font-weight: 600;
    }

    /* Diagnostic Mini Row */
    .diag-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 0.55rem;
        margin-bottom: 0.9rem;
    }
    .diag-tile {
        background: rgba(13, 21, 38, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 11px;
        padding: 0.65rem 0.55rem;
        text-align: center;
    }
    .diag-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.15rem;
        font-weight: 700;
        color: #F8FAFC;
    }
    .diag-lbl {
        font-size: 0.68rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-top: 0.1rem;
    }

    /* Glass Container Panel */
    .glass-panel {
        background: rgba(13, 21, 38, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 16px;
        padding: 1.2rem 1.35rem;
        backdrop-filter: blur(10px);
    }

    /* Keyword Chips */
    .chip-wrap { margin: 0.45rem 0 0.9rem 0; }
    .chip-spam {
        display: inline-block;
        background: rgba(244, 63, 94, 0.14);
        border: 1px solid rgba(244, 63, 94, 0.42);
        color: #FDA4AF;
        padding: 0.24rem 0.65rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 500;
        margin: 0.18rem;
        font-family: 'JetBrains Mono', monospace;
    }
    .chip-ham {
        display: inline-block;
        background: rgba(16, 185, 129, 0.13);
        border: 1px solid rgba(16, 185, 129, 0.40);
        color: #6EE7B7;
        padding: 0.24rem 0.65rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 500;
        margin: 0.18rem;
        font-family: 'JetBrains Mono', monospace;
    }

    /* 3-Stage Pipeline Cards (How It Works) */
    .stage-card {
        background:
            radial-gradient(circle at 90% 10%, rgba(99, 102, 241, 0.14) 0%, transparent 50%),
            rgba(13, 21, 38, 0.86);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-top: 3px solid #6366F1;
        border-radius: 16px;
        padding: 1.35rem 1.3rem;
        height: 100%;
        min-height: 220px;
    }
    .stage-num {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        font-weight: 700;
        color: #38BDF8;
        letter-spacing: 0.08em;
    }
    .stage-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.12rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0.35rem 0 0.5rem 0;
    }
    .stage-desc {
        font-size: 0.88rem;
        color: #94A3B8;
        line-height: 1.55;
    }
    .equation-card, div[data-testid="stLatex"] {
        background: rgba(13, 21, 38, 0.82);
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 16px;
        padding: 1.15rem 1.5rem;
        margin: 0.65rem 0 1.1rem 0;
    }

    /* Tabs Styling */
    button[data-baseweb="tab"] {
        background: transparent !important;
        color: #94A3B8 !important;
        font-weight: 600 !important;
        border-radius: 8px 8px 0 0 !important;
        padding: 0.6rem 1rem !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #38BDF8 !important;
        border-bottom-color: #38BDF8 !important;
    }

    /* File Uploader */
    section[data-testid="stFileUploaderDropzone"] {
        background: rgba(13, 21, 38, 0.72);
        border: 1.5px dashed rgba(129, 140, 248, 0.40);
        border-radius: 14px;
    }

    /* Responsive KPI grids */
    @media (max-width: 900px) {
        .kpi-grid, .kpi-grid-5 { grid-template-columns: repeat(2, 1fr); }
        .diag-grid { grid-template-columns: repeat(2, 1fr); }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


SHIELD_SVG = """
<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2"
     stroke-linecap="round" stroke-linejoin="round">
  <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
  <path d="m9 12 2 2 4-4"/>
</svg>
"""

SCANNER_SVG = """
<svg width="74" height="74" viewBox="0 0 80 80" fill="none">
  <circle cx="40" cy="40" r="36" stroke="rgba(99,102,241,0.28)" stroke-width="2" stroke-dasharray="6 5"/>
  <circle cx="40" cy="40" r="26" fill="rgba(99,102,241,0.10)" stroke="rgba(56,189,248,0.45)" stroke-width="1.5"/>
  <path d="M40 22l14 5.5v11.5c0 9.5-6 17-14 19.5-8-2.5-14-10-14-19.5V27.5L40 22z"
        fill="rgba(56,189,248,0.14)" stroke="#38BDF8" stroke-width="2" stroke-linejoin="round"/>
  <path d="m34 40 4 4 8-8" stroke="#10B981" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
</svg>
"""

SAMPLE_EMAILS = {
    "🎰 Lottery Spam": (
        "CONGRATULATIONS!! You Won $500,000 Cash Prize!",
        "Dear Winner, Your email address has been selected to claim a FREE cash prize of $500,000 USD! "
        "Click here immediately http://claim-free-prize.example.com and send your bank account details "
        "to process your urgent transfer. Limited time offer — act NOW!!!",
    ),
    "💊 Promo Spam": (
        "Lowest price meds online - 80% OFF today only",
        "Buy prescription medicine online with NO prescription needed! Fast discreet shipping worldwide. "
        "Visit our online store now and save big. Unsubscribe anytime.",
    ),
    "📅 Work Meeting (Ham)": (
        "Project status meeting moved to Thursday 2:00 PM",
        "Hi team, Please note that our weekly AI lab project review meeting has been rescheduled from "
        "Wednesday to Thursday at 2:00 PM in Room 304. I have attached the updated slides and dataset "
        "notes. Let me know if you have any questions before the meeting. Best regards, Sarah.",
    ),
    "🧾 Invoice Note (Ham)": (
        "Re: Monthly gas delivery schedule for November",
        "Thanks for sending over the meter readings. I checked the updated volume nomination table and "
        "confirmed the numbers match last month's contract. Please let me know when the final report is ready.",
    ),
}


def apply_dark_mpl_style() -> None:
    """Apply consistent dark glass theme to Matplotlib/Seaborn figures."""
    plt.rcParams.update(
        {
            "figure.facecolor": CARD_BG,
            "axes.facecolor": CARD_BG,
            "axes.edgecolor": "#334155",
            "axes.labelcolor": TEXT_MUTED,
            "axes.titlecolor": TEXT_MAIN,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "grid.color": GRID_COLOR,
            "grid.alpha": 0.7,
            "text.color": TEXT_MAIN,
            "legend.facecolor": "#0F172A",
            "legend.edgecolor": "#334155",
            "savefig.facecolor": CARD_BG,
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


def build_risk_gauge_svg(spam_prob: float, threshold: float) -> str:
    """Render a crisp semi-circular SVG risk gauge with dynamic color & threshold marker."""
    pct = max(0.0, min(1.0, spam_prob))
    thresh = max(0.05, min(0.95, threshold))
    radius = 84
    cx, cy = 110, 102
    circumference = np.pi * radius
    dash_offset = circumference * (1.0 - pct)

    if pct >= thresh:
        stroke_color = ACCENT_SPAM
        risk_label = "HIGH SPAM RISK"
        label_color = "#FDA4AF"
    elif pct >= thresh * 0.65:
        stroke_color = ACCENT_WARN
        risk_label = "MODERATE RISK"
        label_color = "#FCD34D"
    else:
        stroke_color = ACCENT_HAM
        risk_label = "LOW RISK · SAFE"
        label_color = "#6EE7B7"

    # Compute threshold marker dot on the arc
    angle = np.pi * (1.0 - thresh)
    tx = cx + radius * np.cos(angle)
    ty = cy - radius * np.sin(angle)

    return f"""
    <div class="gauge-card">
      <svg width="220" height="122" viewBox="0 0 220 122">
        <defs>
          <filter id="glow">
            <feGaussianBlur stdDeviation="2.5" result="coloredBlur"/>
            <feMerge>
              <feMergeNode in="coloredBlur"/>
              <feMergeNode in="SourceGraphic"/>
            </feMerge>
          </filter>
        </defs>
        <path d="M {cx - radius} {cy} A {radius} {radius} 0 0 1 {cx + radius} {cy}"
              fill="none" stroke="rgba(148,163,184,0.16)" stroke-width="14" stroke-linecap="round"/>
        <path d="M {cx - radius} {cy} A {radius} {radius} 0 0 1 {cx + radius} {cy}"
              fill="none" stroke="{stroke_color}" stroke-width="14" stroke-linecap="round"
              stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{dash_offset:.2f}" filter="url(#glow)"/>
        <circle cx="{tx:.1f}" cy="{ty:.1f}" r="5.5" fill="#F8FAFC" stroke="#060B18" stroke-width="2"/>
        <text x="{cx}" y="{cy - 22}" text-anchor="middle" fill="#F8FAFC"
              font-family="JetBrains Mono, monospace" font-size="28" font-weight="700">{pct * 100:.1f}%</text>
        <text x="{cx}" y="{cy - 2}" text-anchor="middle" fill="{label_color}"
              font-family="Inter, sans-serif" font-size="10.5" font-weight="700" letter-spacing="1.2">{risk_label}</text>
        <text x="26" y="118" text-anchor="middle" fill="#64748B" font-size="9.5">0%</text>
        <text x="194" y="118" text-anchor="middle" fill="#64748B" font-size="9.5">100%</text>
      </svg>
      <div style="font-size:0.75rem;color:#94A3B8;margin-top:-4px;">
        White marker = decision threshold (<strong>{thresh * 100:.0f}%</strong>)
      </div>
    </div>
    """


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

    pattern = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(token_map, key=len, reverse=True)) + r")\b", re.IGNORECASE)

    def _replace(match: re.Match) -> str:
        word = match.group(0)
        cls = token_map.get(word.lower(), "")
        return f'<span class="{cls}">{word}</span>' if cls else word

    # Protect <br> tags from matching
    parts = escaped.split("<br>")
    highlighted_parts = [pattern.sub(_replace, p) for p in parts]
    return f'<div class="email-preview">{"<br>".join(highlighted_parts)}</div>'


def render_hero(metrics: dict, subtitle: str | None = None) -> None:
    sub = subtitle or "Naive Bayes Classifier · Text Features &amp; Word Frequencies · Real-Time Threat Detection"
    st.markdown(
        f"""
        <div class="hero-card">
          <div class="hero-top">
            <div class="hero-title-wrap">
              <div class="hero-icon-badge">{SHIELD_SVG}</div>
              <div>
                <h1 class="hero-heading">Spam Shield AI</h1>
                <p class="hero-sub">{sub}</p>
              </div>
            </div>
            <div class="live-pill"><span class="live-dot"></span>Model Online · {html.escape(metrics['best_model'].split('(')[0].strip())}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_classifier(model, metrics):
    render_hero(metrics)
    bm = metrics["best_metrics"]
    ds = metrics["dataset"]

    st.markdown(
        f"""
        <div class="kpi-grid">
          <div class="kpi-card kpi-accent-indigo">
            <div class="kpi-label">Test Accuracy</div>
            <div class="kpi-value">{bm['accuracy'] * 100:.2f}%</div>
          </div>
          <div class="kpi-card kpi-accent-cyan">
            <div class="kpi-label">F1-Score</div>
            <div class="kpi-value">{bm['f1_score'] * 100:.2f}%</div>
          </div>
          <div class="kpi-card kpi-accent-green">
            <div class="kpi-label">ROC-AUC</div>
            <div class="kpi-value">{bm['roc_auc']:.4f}</div>
          </div>
          <div class="kpi-card kpi-accent-amber">
            <div class="kpi-label">Trained Emails</div>
            <div class="kpi-value">{ds['total_emails']:,}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sec-title"><span class="sec-num">01</span> Quick Sample Emails</div>', unsafe_allow_html=True)
    sample_cols = st.columns(len(SAMPLE_EMAILS))
    for col, (label, (subj, body)) in zip(sample_cols, SAMPLE_EMAILS.items()):
        if col.button(label, width="stretch"):
            st.session_state["email_subject"] = subj
            st.session_state["email_body"] = body

    st.markdown('<div class="sec-title" style="margin-top:0.9rem;"><span class="sec-num">02</span> Analyze an Email in Real Time</div>', unsafe_allow_html=True)
    col_input, col_output = st.columns([1.08, 1.0], gap="large")

    with col_input:
        subject = st.text_input(
            "Email Subject",
            key="email_subject",
            placeholder="e.g., Congratulations! Claim your free reward",
        )
        body = st.text_area(
            "Email Body",
            key="email_body",
            height=225,
            placeholder="Paste the email content here to inspect word frequencies and spam risk...",
        )
        threshold = st.slider(
            "Spam Decision Threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help="Emails with predicted spam probability ≥ threshold are flagged as SPAM.",
        )
        c1, c2 = st.columns([2.2, 1])
        analyze_clicked = c1.button("🔍 Scan Email Now", type="primary", width="stretch")
        if c2.button("Clear", width="stretch"):
            st.session_state["email_subject"] = ""
            st.session_state["email_body"] = ""
            st.rerun()

    with col_output:
        raw_email = combine_email(subject, body)
        if analyze_clicked or raw_email.strip():
            if not raw_email.strip():
                st.info("Enter an email subject or body — or click one of the sample buttons above.")
                return

            cleaned = clean_email_text(raw_email)
            if not cleaned:
                st.warning("No analyzable text tokens found after cleaning. Please enter a valid message.")
                return

            spam_prob = float(model.predict_proba([cleaned])[0][1])
            is_spam = spam_prob >= threshold

            if is_spam:
                st.markdown(
                    """
                    <div class="verdict-card verdict-spam">
                      <div>
                        <div class="verdict-title">🚫 SPAM DETECTED</div>
                        <div class="verdict-sub">High threat pattern — route to <strong>Spam Folder</strong>.</div>
                      </div>
                      <div class="verdict-badge badge-spam">QUARANTINE</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    """
                    <div class="verdict-card verdict-ham">
                      <div>
                        <div class="verdict-title">✅ LEGITIMATE (HAM)</div>
                        <div class="verdict-sub">Safe message — deliver to <strong>Inbox</strong>.</div>
                      </div>
                      <div class="verdict-badge badge-ham">VERIFIED SAFE</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown(build_risk_gauge_svg(spam_prob, threshold), unsafe_allow_html=True)

            stats = extract_email_stats(raw_email)
            st.markdown(
                f"""
                <div class="diag-grid">
                  <div class="diag-tile"><div class="diag-val">{stats['words']}</div><div class="diag-lbl">Words</div></div>
                  <div class="diag-tile"><div class="diag-val">{stats['urls']}</div><div class="diag-lbl">URLs</div></div>
                  <div class="diag-tile"><div class="diag-val">{stats['exclamations']}</div><div class="diag-lbl">Exclam (!)</div></div>
                  <div class="diag-tile"><div class="diag-val">{stats['uppercase_ratio'] * 100:.0f}%</div><div class="diag-lbl">Caps</div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            exp_df = explain_prediction(model, cleaned, top_k=10)
            tab_chart, tab_highlight = st.tabs(["📊 Word Impact Chart", "🖍️ Highlighted Text"])

            with tab_chart:
                if not exp_df.empty:
                    fig, ax = plt.subplots(figsize=(6.0, 3.3))
                    plot_df = exp_df.sort_values("contribution", ascending=True)
                    colors = [ACCENT_SPAM if v > 0 else ACCENT_HAM for v in plot_df["contribution"]]
                    ax.barh(plot_df["token"], plot_df["contribution"], color=colors, height=0.68)
                    ax.axvline(0, color="#64748B", linewidth=1.0)
                    ax.set_xlabel("Log-Odds Contribution (← Ham | Spam →)", fontsize=9)
                    ax.set_title("Top Words Driving This Prediction", fontsize=11, fontweight="bold", pad=10)
                    ax.grid(axis="x", linestyle="--", alpha=0.45)
                    ax.spines["top"].set_visible(False)
                    ax.spines["right"].set_visible(False)
                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)
                else:
                    st.caption("None of the entered words appeared in the trained vocabulary.")

            with tab_highlight:
                st.caption("Highlighted tokens show words pushing toward **Spam** (red) vs **Legitimate** (green).")
                st.markdown(highlight_email_html(raw_email, exp_df), unsafe_allow_html=True)
        else:
            st.markdown(
                f"""
                <div class="idle-card">
                  {SCANNER_SVG}
                  <div class="idle-title">Ready to Scan</div>
                  <div class="idle-sub">
                    Click a sample email above or paste any message on the left to inspect its
                    spam risk gauge, surface features, and word-level Naive Bayes explanation.
                  </div>
                  <div class="idle-steps">
                    <span class="idle-step">1. Tokenize</span>
                    <span class="idle-step">2. Count N-Grams</span>
                    <span class="idle-step">3. Bayes Score</span>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def page_batch(model, metrics):
    render_hero(metrics, "Upload a CSV of emails to classify them in bulk and download labeled predictions.")

    sample_template = pd.DataFrame(
        {
            "subject": [
                "WIN FREE CASH NOW!!!",
                "Lab meeting agenda for tomorrow",
                "Urgent: verify your account immediately",
                "Updated syllabus and assignment deadline",
            ],
            "body": [
                "Click http://win-now.example.com to claim your $10,000 prize today!",
                "Hi everyone, let's meet at 10 AM in Lab 2 to discuss our Naive Bayes results.",
                "Your mailbox is suspended. Reply with your password to restore access immediately.",
                "Please submit the Jupyter notebook before Friday 5 PM.",
            ],
        }
    )

    c_info, c_btn = st.columns([3, 1])
    with c_info:
        st.markdown('<div class="sec-title"><span class="sec-num">01</span> Upload Your Email CSV</div>', unsafe_allow_html=True)
        st.caption("Supports a single text column (`text`, `email`, `message`) or separate `subject` + `body` columns.")
    with c_btn:
        st.download_button(
            "⬇️ Sample Template CSV",
            data=sample_template.to_csv(index=False).encode("utf-8"),
            file_name="sample_emails_template.csv",
            mime="text/csv",
            width="stretch",
        )

    uploaded = st.file_uploader("Drop your CSV file here", type=["csv"], label_visibility="collapsed")
    if uploaded is None:
        return

    try:
        df_up = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read CSV file: {exc}")
        return

    st.success(f"Loaded **{len(df_up):,}** emails · columns: `{list(df_up.columns)}`")

    if {"subject", "body"}.issubset(df_up.columns):
        mode = st.radio(
            "Input column mode",
            ["Combine 'subject' + 'body'", "Select a single text column"],
            horizontal=True,
        )
    else:
        mode = "Select a single text column"

    if mode == "Combine 'subject' + 'body'":
        raw_texts = [combine_email(s, b) for s, b in zip(df_up["subject"].fillna(""), df_up["body"].fillna(""))]
    else:
        default_col = next((c for c in ["text", "email", "message", "body"] if c in df_up.columns), df_up.columns[0])
        text_col = st.selectbox("Choose the email text column", df_up.columns, index=list(df_up.columns).index(default_col))
        raw_texts = df_up[text_col].fillna("").astype(str).tolist()

    threshold = st.slider("Spam probability threshold", 0.10, 0.90, 0.50, 0.05, key="batch_thresh")

    if st.button("🚀 Classify All Emails", type="primary"):
        cleaned_list = [clean_email_text(t) for t in raw_texts]
        probs = model.predict_proba(cleaned_list)[:, 1]
        preds = np.where(probs >= threshold, "Spam", "Legitimate (Ham)")

        out_df = df_up.copy()
        out_df["predicted_label"] = preds
        out_df["spam_probability"] = np.round(probs, 4)

        spam_n = int((preds == "Spam").sum())
        ham_n = len(out_df) - spam_n
        spam_rate = spam_n / len(out_df) * 100 if len(out_df) else 0.0

        st.markdown(
            f"""
            <div class="kpi-grid">
              <div class="kpi-card kpi-accent-indigo"><div class="kpi-label">Total Emails</div><div class="kpi-value">{len(out_df):,}</div></div>
              <div class="kpi-card kpi-accent-rose"><div class="kpi-label">Detected Spam</div><div class="kpi-value">{spam_n:,}</div></div>
              <div class="kpi-card kpi-accent-green"><div class="kpi-label">Legitimate (Ham)</div><div class="kpi-value">{ham_n:,}</div></div>
              <div class="kpi-card kpi-accent-amber"><div class="kpi-label">Spam Rate</div><div class="kpi-value">{spam_rate:.1f}%</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_tbl, col_pie = st.columns([2.2, 1], gap="medium")
        with col_tbl:
            st.dataframe(out_df, width="stretch")
        with col_pie:
            fig, ax = plt.subplots(figsize=(3.8, 3.2))
            vals = [max(ham_n, 0), max(spam_n, 0)]
            if sum(vals) > 0:
                ax.pie(
                    vals,
                    labels=["Ham", "Spam"],
                    colors=[ACCENT_HAM, ACCENT_SPAM],
                    autopct="%1.1f%%",
                    startangle=90,
                    wedgeprops={"width": 0.44, "edgecolor": CARD_BG, "linewidth": 2},
                    textprops={"color": TEXT_MAIN, "fontsize": 10, "fontweight": "bold"},
                )
            ax.set_title("Batch Breakdown", fontsize=11, fontweight="bold")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        st.download_button(
            "⬇️ Download Predictions CSV",
            data=out_df.to_csv(index=False).encode("utf-8"),
            file_name="spam_predictions.csv",
            mime="text/csv",
        )


def page_performance(metrics):
    render_hero(metrics, f"Evaluation metrics &amp; diagnostics · Best model: {html.escape(metrics['best_model'])}")
    ds = metrics["dataset"]
    bm = metrics["best_metrics"]

    st.markdown(
        f"""
        <div class="kpi-grid-5">
          <div class="kpi-card kpi-accent-indigo"><div class="kpi-label">Accuracy</div><div class="kpi-value">{bm['accuracy'] * 100:.2f}%</div></div>
          <div class="kpi-card kpi-accent-cyan"><div class="kpi-label">Precision</div><div class="kpi-value">{bm['precision'] * 100:.2f}%</div></div>
          <div class="kpi-card kpi-accent-amber"><div class="kpi-label">Recall</div><div class="kpi-value">{bm['recall'] * 100:.2f}%</div></div>
          <div class="kpi-card kpi-accent-green"><div class="kpi-label">F1-Score</div><div class="kpi-value">{bm['f1_score'] * 100:.2f}%</div></div>
          <div class="kpi-card kpi-accent-rose"><div class="kpi-label">ROC-AUC</div><div class="kpi-value">{bm['roc_auc']:.4f}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(
        f"Dataset: **{ds['total_emails']:,}** unique labeled emails ({ds['ham_count']:,} Ham / {ds['spam_count']:,} Spam) · "
        f"Split: **{ds['train_emails']:,} Train / {ds['test_emails']:,} Test** (80/20 stratified) · "
        f"Vocabulary: **{metrics['vocabulary_size']:,}** n-grams"
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📊 Confusion Matrix & ROC", "⚖️ Model Comparison", "🔤 Top Keywords", "📋 Detailed Report"]
    )

    with tab1:
        col_a, col_b = st.columns(2, gap="large")
        with col_a:
            cm = np.array(metrics["confusion_matrix"])
            fig, ax = plt.subplots(figsize=(5.2, 4.1))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap=sns.light_palette("#6366F1", as_cmap=True),
                xticklabels=["Predicted Ham", "Predicted Spam"],
                yticklabels=["Actual Ham", "Actual Spam"],
                cbar=False,
                linewidths=2,
                linecolor=CARD_BG,
                annot_kws={"size": 15, "weight": "bold", "color": "#0F172A"},
                ax=ax,
            )
            ax.set_title("Confusion Matrix (Test Set)", fontsize=12, fontweight="bold", pad=12)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with col_b:
            roc = metrics["roc_curve"]
            fig, ax = plt.subplots(figsize=(5.4, 4.1))
            ax.plot(roc["fpr"], roc["tpr"], color=ACCENT_BLUE, lw=2.6, label=f"AUC = {bm['roc_auc']:.4f}")
            ax.plot([0, 1], [0, 1], color="#475569", lw=1.2, linestyle="--", label="Random Baseline")
            ax.fill_between(roc["fpr"], roc["tpr"], alpha=0.16, color=ACCENT_BLUE)
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.set_title("ROC Curve", fontsize=12, fontweight="bold", pad=12)
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.legend(loc="lower right")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with tab2:
        comp_df = pd.DataFrame(metrics["model_comparison"])
        st.dataframe(
            comp_df.style.format(
                {
                    "cv_f1": "{:.4f}",
                    "accuracy": "{:.4f}",
                    "precision": "{:.4f}",
                    "recall": "{:.4f}",
                    "f1_score": "{:.4f}",
                    "roc_auc": "{:.4f}",
                }
            ),
            width="stretch",
        )

        melted = comp_df.melt(
            id_vars="model",
            value_vars=["accuracy", "precision", "recall", "f1_score"],
            var_name="metric",
            value_name="score",
        )
        melted["metric"] = melted["metric"].map(
            {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1_score": "F1-Score"}
        )
        fig, ax = plt.subplots(figsize=(9.5, 4.3))
        sns.barplot(
            data=melted,
            x="model",
            y="score",
            hue="metric",
            palette=[ACCENT_INDIGO, ACCENT_BLUE, ACCENT_WARN, ACCENT_HAM],
            ax=ax,
        )
        ax.set_ylim(0.85, 1.01)
        ax.set_xlabel("")
        ax.set_ylabel("Score")
        ax.set_title("Naive Bayes Variants Comparison", fontsize=12, fontweight="bold", pad=10)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="x", rotation=10)
        ax.legend(loc="lower right", ncol=4)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with tab3:
        top_w = metrics["top_words"]
        col_s, col_h = st.columns(2, gap="large")
        with col_s:
            st.markdown("#### 🚫 Top Spam Indicator Words")
            chips = "".join(f"<span class='chip-spam'>{html.escape(w['word'])}</span>" for w in top_w["spam_words"][:20])
            st.markdown(f'<div class="chip-wrap">{chips}</div>', unsafe_allow_html=True)
            spam_df = pd.DataFrame(top_w["spam_words"][:14]).sort_values("score", ascending=True)
            fig, ax = plt.subplots(figsize=(5.5, 4.1))
            ax.barh(spam_df["word"], spam_df["score"], color=ACCENT_SPAM, height=0.68)
            ax.set_xlabel("Log-Odds Score")
            ax.set_title("Strongest Spam Features", fontsize=11, fontweight="bold", pad=10)
            ax.grid(axis="x", linestyle="--", alpha=0.4)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with col_h:
            st.markdown("#### ✅ Top Legitimate (Ham) Words")
            chips = "".join(f"<span class='chip-ham'>{html.escape(w['word'])}</span>" for w in top_w["ham_words"][:20])
            st.markdown(f'<div class="chip-wrap">{chips}</div>', unsafe_allow_html=True)
            ham_df = pd.DataFrame(top_w["ham_words"][:14]).sort_values("score", ascending=True)
            fig, ax = plt.subplots(figsize=(5.5, 4.1))
            ax.barh(ham_df["word"], ham_df["score"], color=ACCENT_HAM, height=0.68)
            ax.set_xlabel("Log-Odds Score")
            ax.set_title("Strongest Legitimate Features", fontsize=11, fontweight="bold", pad=10)
            ax.grid(axis="x", linestyle="--", alpha=0.4)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with tab4:
        col_r1, col_r2 = st.columns([1.8, 1], gap="large")
        with col_r1:
            rep_df = pd.DataFrame(metrics["classification_report"]).T
            st.dataframe(rep_df.style.format("{:.4f}"), width="stretch")
        with col_r2:
            fig, ax = plt.subplots(figsize=(4.2, 3.6))
            ax.pie(
                [ds["ham_count"], ds["spam_count"]],
                labels=[f"Ham\n({ds['ham_pct']:.1f}%)", f"Spam\n({ds['spam_pct']:.1f}%)"],
                colors=[ACCENT_HAM, ACCENT_SPAM],
                startangle=90,
                wedgeprops={"width": 0.44, "edgecolor": CARD_BG, "linewidth": 2.5},
                textprops={"color": TEXT_MAIN, "fontsize": 10, "fontweight": "bold"},
            )
            ax.set_title("Class Distribution", fontsize=11, fontweight="bold", pad=8)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)


def page_about(metrics):
    render_hero(metrics, "Architecture &amp; mathematical intuition behind Naive Bayes spam filtering.")

    st.markdown('<div class="sec-title"><span class="sec-num">PIPELINE</span> 3-Stage Detection Workflow</div>', unsafe_allow_html=True)
    s1, s2, s3 = st.columns(3, gap="medium")
    with s1:
        st.markdown(
            """
            <div class="stage-card" style="border-top-color:#38BDF8;">
              <div class="stage-num">STAGE 01</div>
              <div class="stage-title">Training Data &amp; Feature Extraction</div>
              <div class="stage-desc">
                Labeled emails (<strong>Spam</strong> vs <strong>Ham</strong>) are lowercased, URLs/emails are
                tokenized, punctuation is stripped, and text is transformed into unigram + bigram word-frequency
                vectors (15,000 features).
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            """
            <div class="stage-card" style="border-top-color:#818CF8;">
              <div class="stage-num">STAGE 02</div>
              <div class="stage-title">Pattern Recognition (Naive Bayes)</div>
              <div class="stage-desc">
                Learns conditional word probabilities <code>P(word | Spam)</code> vs <code>P(word | Ham)</code>
                using Laplace smoothing (<code>α = 0.05</code>) so unseen vocabulary words never collapse
                predictions to zero.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            """
            <div class="stage-card" style="border-top-color:#10B981;">
              <div class="stage-num">STAGE 03</div>
              <div class="stage-title">Real-Time Prediction</div>
              <div class="stage-desc">
                Incoming unseen emails pass through the exact same vectorizer and trained Naive Bayes model
                to compute spam risk, highlight trigger words, and route messages to
                <strong>Inbox</strong> or <strong>Spam Folder</strong>.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="sec-title" style="margin-top:1.3rem;"><span class="sec-num">MATH</span> Bayes\' Theorem Applied to Email Filtering</div>', unsafe_allow_html=True)
    st.latex(
        r"P(\text{Spam} \mid x_1, x_2, \dots, x_n) = \frac{P(\text{Spam}) \prod_{i=1}^{n} P(x_i \mid \text{Spam})}{P(x_1, x_2, \dots, x_n)}"
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(
            """
            <div class="glass-panel">
              <h4 style="margin-top:0;color:#BAE6FD;">Why Naive Bayes?</h4>
              <ul style="color:#CBD5E1;font-size:0.9rem;line-height:1.7;">
                <li><strong>Blazing fast</strong> training and sub-millisecond prediction.</li>
                <li><strong>Built for sparse text</strong> with thousands of word features.</li>
                <li><strong>Transparent &amp; explainable</strong> via per-word log-odds scores.</li>
                <li><strong>Strong baseline accuracy</strong> (~98%) on labeled email corpora.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="glass-panel">
              <h4 style="margin-top:0;color:#C7D2FE;">Project Tech Stack</h4>
              <ul style="color:#CBD5E1;font-size:0.9rem;line-height:1.7;">
                <li><strong>Algorithm:</strong> {html.escape(metrics['best_model'])}</li>
                <li><strong>Features:</strong> CountVectorizer &amp; TF-IDF (unigrams + bigrams)</li>
                <li><strong>Lab Notebook:</strong> Jupyter (<code>email_spam_detection.ipynb</code>)</li>
                <li><strong>Deployment:</strong> Streamlit Community Cloud (<code>app.py</code>)</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main():
    model, metrics = load_model_and_metrics()
    bm = metrics["best_metrics"]
    ds = metrics["dataset"]

    with st.sidebar:
        st.markdown(
            f"""
            <div class="brand-box">
              <div class="hero-icon-badge" style="width:40px;height:40px;border-radius:11px;">{SHIELD_SVG}</div>
              <div>
                <div class="brand-title">Spam Shield AI</div>
                <div class="brand-sub">Project 8 · AI Lab Course</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div style="font-size:0.72rem;color:#64748B;text-transform:uppercase;letter-spacing:0.08em;font-weight:700;margin-bottom:0.35rem;">Workspace</div>', unsafe_allow_html=True)
        page = st.radio(
            "Navigation",
            [
                "🔍 Real-Time Classifier",
                "📂 Batch CSV Tester",
                "📊 Model Performance",
                "🧠 How It Works",
            ],
            label_visibility="collapsed",
        )

        st.markdown("<hr style='border-color:rgba(148,163,184,0.14);margin:1rem 0 0.8rem 0;'>", unsafe_allow_html=True)
        st.markdown('<div style="font-size:0.72rem;color:#64748B;text-transform:uppercase;letter-spacing:0.08em;font-weight:700;">Live Metrics</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="sb-kpi-grid">
              <div class="sb-kpi"><div class="sb-kpi-label">Accuracy</div><div class="sb-kpi-val" style="color:#6EE7B7;">{bm['accuracy'] * 100:.1f}%</div></div>
              <div class="sb-kpi"><div class="sb-kpi-label">F1-Score</div><div class="sb-kpi-val" style="color:#7DD3FC;">{bm['f1_score'] * 100:.1f}%</div></div>
              <div class="sb-kpi"><div class="sb-kpi-label">ROC-AUC</div><div class="sb-kpi-val" style="color:#C7D2FE;">{bm['roc_auc']:.3f}</div></div>
              <div class="sb-kpi"><div class="sb-kpi-label">Emails</div><div class="sb-kpi-val">{ds['total_emails']:,}</div></div>
            </div>
            <div style="margin-top:0.85rem;font-size:0.73rem;color:#64748B;line-height:1.45;">
              Active pipeline:<br>
              <code style="color:#CBD5E1;background:rgba(15,23,42,0.8);padding:0.12rem 0.35rem;border-radius:5px;">{html.escape(metrics['best_model'])}</code>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if page == "🔍 Real-Time Classifier":
        page_classifier(model, metrics)
    elif page == "📂 Batch CSV Tester":
        page_batch(model, metrics)
    elif page == "📊 Model Performance":
        page_performance(metrics)
    else:
        page_about(metrics)


if __name__ == "__main__":
    main()
