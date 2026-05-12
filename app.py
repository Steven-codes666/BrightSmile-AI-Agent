"""BrightSmile AI — Enhanced Streamlit demo.

Run:
    streamlit run app.py
"""
from __future__ import annotations

import json
import re
from html import escape
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from pipeline import baseline as baseline_runner
from pipeline import orchestrator
from pipeline import stage2_rag
from knowledge_base.build_index import build_from_text, extract_pdf
from utils.llm_client import get_client
import config

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="BrightSmile AI",
    layout="wide",
    page_icon="🦷",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────────────────────────
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Inter', sans-serif;
}

/* ── app shell ── */
.stApp { background: linear-gradient(160deg, #F8FBFF 0%, #F3FAFF 52%, #F7FEFB 100%); }
.main .block-container { padding-top: 0.8rem; max-width: 1240px; }
div[data-testid="stToolbar"] { visibility: hidden; height: 0; position: fixed; }
header[data-testid="stHeader"] { background: transparent; }

/* ── sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%) !important;
    border-right: 1px solid #334155;
}
[data-testid="stSidebar"] .stMarkdown,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span:not([data-testid="stMetricValue"]),
[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] p {
    color: #CBD5E1 !important;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 { color: #F8FAFC !important; }
[data-testid="stSidebar"] [data-testid="stMetricValue"] {
    color: #38BDF8 !important;
    font-size: 1.5rem !important;
    font-weight: 700 !important;
}
[data-testid="stSidebar"] [data-testid="stMetricLabel"] { color: #94A3B8 !important; }
[data-testid="stSidebar"] hr { border-color: #334155; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { color: #E2E8F0 !important; }
[data-testid="stSidebar"] button {
    background: #1E40AF !important;
    border: none !important;
    color: white !important;
    border-radius: 8px !important;
}
[data-testid="stSidebar"] button:hover { background: #2563EB !important; }

/* ── tabs ── */
[data-testid="stTabs"] [role="tablist"] { border-bottom: 2px solid #E2E8F0; gap: 4px; }
[data-testid="stTabs"] [role="tab"] {
    border-radius: 8px 8px 0 0;
    font-weight: 600;
    font-size: 14px;
    padding: 8px 20px;
    color: #64748B;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    color: #0EA5E9;
    border-bottom: 2px solid #0EA5E9;
    background: rgba(14,165,233,0.06);
}

/* ── chat input — prominent ── */
[data-testid="stChatInput"] {
    background: linear-gradient(135deg,#EFF6FF 0%,#F0FEFF 100%) !important;
    border-radius: 20px !important;
    padding: 10px 12px !important;
    box-shadow: 0 4px 28px rgba(14,165,233,0.18), 0 1px 6px rgba(0,0,0,0.07) !important;
    border: 2px solid #BFDBFE !important;
}
[data-testid="stChatInput"] textarea {
    border-radius: 14px !important;
    border: 2px solid transparent !important;
    background: white !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 15px !important;
    color: #1E293B !important;
    padding: 14px 18px !important;
    box-shadow: inset 0 1px 4px rgba(0,0,0,0.04) !important;
    transition: all 0.2s ease !important;
}
[data-testid="stChatInput"] textarea::placeholder {
    color: #94A3B8 !important;
    font-size: 14px !important;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: #0EA5E9 !important;
    box-shadow: 0 0 0 3px rgba(14,165,233,0.15), inset 0 1px 4px rgba(0,0,0,0.04) !important;
}
[data-testid="stChatInput"] button {
    background: linear-gradient(135deg,#0EA5E9,#0284C7) !important;
    border-radius: 12px !important;
    min-width: 46px !important;
    min-height: 46px !important;
    box-shadow: 0 3px 10px rgba(14,165,233,0.45) !important;
    transition: all 0.18s ease !important;
}
[data-testid="stChatInput"] button:hover {
    background: linear-gradient(135deg,#0284C7,#0369A1) !important;
    box-shadow: 0 5px 16px rgba(14,165,233,0.55) !important;
    transform: translateY(-1px) !important;
}

/* ── chat messages ── */
[data-testid="stChatMessage"] {
    background: white;
    border-radius: 14px;
    border: 1px solid #F1F5F9;
    box-shadow: 0 1px 4px rgba(0,0,0,0.05);
    margin-bottom: 8px;
    width: 100%;
    max-width: 100%;
}
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li {
    font-size: 15px !important;
    line-height: 1.65 !important;
}
[data-testid="stChatMessage"] ul {
    margin: 0.35rem 0 0.45rem 1.1rem;
    padding-left: 0.5rem;
}

/* ── expanders ── */
[data-testid="stExpander"] {
    border: 1px solid #E2E8F0 !important;
    border-radius: 10px !important;
    background: #FAFAFA !important;
}
[data-testid="stExpander"] summary { font-weight: 600; color: #475569; }

/* ── metric cards ── */
[data-testid="stMetric"] {
    background: white;
    border-radius: 12px;
    padding: 16px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}
[data-testid="stMetricValue"] { font-weight: 700; }

/* ── buttons (prompt chips) ── */
.prompt-chip button {
    background: white !important;
    border: 1.5px solid #E2E8F0 !important;
    color: #334155 !important;
    border-radius: 10px !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    padding: 10px 14px !important;
    text-align: left !important;
    transition: all 0.15s ease;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}
.prompt-chip button:hover {
    background: #EFF6FF !important;
    border-color: #0EA5E9 !important;
    color: #0369A1 !important;
}
/* ── user chat bubble (right-align feel) ── */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    background: linear-gradient(135deg,#EFF6FF,#DBEAFE) !important;
    border-color: #BFDBFE !important;
}
/* ── assistant chat bubble ── */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
    background: white !important;
    border-color: #F1F5F9 !important;
}

/* ── info / warning boxes ── */
[data-testid="stInfo"] { border-radius: 10px; border-left-color: #0EA5E9; }
[data-testid="stSuccess"] { border-radius: 10px; }

/* ── JSON display ── */
[data-testid="stJson"] { border-radius: 8px; }

/* ── dividers ── */
hr { border-color: #E2E8F0; }

/* ── hide streamlit branding ── */
#MainMenu, footer { visibility: hidden; }

/* ── BrightSmile design system ── */
.app-hero {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 24px;
    padding: 10px 0 18px;
}
.hero-copy {
    display: flex;
    align-items: center;
    gap: 14px;
    min-width: 0;
}
.hero-logo {
    width: 54px;
    height: 54px;
    border-radius: 16px;
    display: grid;
    place-items: center;
    background: linear-gradient(135deg,#FFFFFF,#E0F2FE);
    border: 1px solid rgba(14,165,233,0.18);
    box-shadow: 0 12px 34px rgba(14,165,233,0.16);
    font-size: 29px;
    flex: 0 0 auto;
}
.hero-title {
    color: #0F172A;
    font-size: 28px;
    font-weight: 850;
    line-height: 1.05;
}
.hero-title span {
    color: #2563EB;
    font-size: 20px;
    font-weight: 800;
}
.hero-subtitle {
    color: #526176;
    font-size: 14.5px;
    line-height: 1.65;
    margin-top: 5px;
    max-width: 720px;
}
.hero-proof {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    justify-content: flex-end;
}
.hero-proof span {
    background: rgba(255,255,255,0.82);
    border: 1px solid #D9E5F4;
    border-radius: 999px;
    color: #334155;
    font-size: 12px;
    font-weight: 700;
    padding: 6px 10px;
    white-space: nowrap;
    box-shadow: 0 1px 2px rgba(15,23,42,0.04);
}
.surface-card {
    background: rgba(255,255,255,0.94);
    border: 1px solid #DDE7F3;
    border-radius: 14px;
    box-shadow: 0 18px 45px rgba(15,23,42,0.07), 0 2px 8px rgba(15,23,42,0.04);
}
.smart-strip {
    background: #ECFDF5;
    border: 1px solid #A7F3D0;
    border-radius: 12px;
    padding: 9px 14px;
    margin: 4px 0 14px;
    color: #14532D;
    font-size: 14px;
    line-height: 1.55;
}
.welcome-card {
    padding: 18px 20px;
    margin-bottom: 14px;
}
.welcome-head {
    display: flex;
    align-items: center;
    gap: 13px;
    margin-bottom: 14px;
}
.welcome-icon {
    width: 40px;
    height: 40px;
    border-radius: 12px;
    display: grid;
    place-items: center;
    background: #0F172A;
    color: white;
    font-size: 20px;
    flex: 0 0 auto;
}
.welcome-title {
    font-size: 17px;
    font-weight: 850;
    color: #0F172A;
}
.welcome-copy {
    font-size: 13px;
    color: #64748B;
    line-height: 1.6;
    margin-top: 2px;
}
.ab-explainer-grid,
.compare-summary-grid,
.plain-grid,
.arch-stage-grid,
.deployment-grid,
.tradeoff-grid {
    display: grid;
    gap: 12px;
}
.ab-explainer-grid,
.compare-summary-grid,
.plain-grid,
.deployment-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.arch-stage-grid { grid-template-columns: repeat(4, minmax(0, 1fr)); }
.tradeoff-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
.mini-card {
    border-radius: 10px;
    padding: 12px 14px;
    line-height: 1.75;
}
.mini-card strong {
    display: block;
    font-size: 13px;
    margin-bottom: 4px;
}
.mini-card.pipeline { background:#EFF6FF; border:1px solid #BFDBFE; color:#1E3A8A; }
.mini-card.baseline { background:#FFF1F2; border:1px solid #FECDD3; color:#9F1239; }
.prompt-label {
    color: #64748B;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 0.08em;
    margin: 12px 0 8px;
}
.compare-header {
    border-radius: 12px;
    padding: 12px 14px;
    display: flex;
    align-items: center;
    gap: 10px;
    min-height: 76px;
    margin-bottom: 12px;
}
.compare-header.pipeline { background:#EFF6FF; border:1.5px solid #BFDBFE; }
.compare-header.baseline { background:#F8FAFC; border:1.5px solid #E2E8F0; }
.compare-icon {
    width: 34px;
    height: 34px;
    border-radius: 10px;
    display: grid;
    place-items: center;
    flex: 0 0 auto;
}
.sim-chat {
    overflow: hidden;
    border-radius: 16px;
    border: 1px solid #DDE7F3;
    background: rgba(255,255,255,0.96);
    box-shadow: 0 18px 42px rgba(15,23,42,0.08);
    margin-bottom: 12px;
}
.sim-chat-header {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 13px 16px;
    background: #13243F;
    color: white;
}
.sim-chat.full .sim-chat-header { background: linear-gradient(135deg,#13243F,#1E3A5F); }
.sim-chat.base .sim-chat-header { background: linear-gradient(135deg,#334155,#475569); }
.sim-avatar {
    width: 40px;
    height: 40px;
    border-radius: 12px;
    display: grid;
    place-items: center;
    background: linear-gradient(135deg,#38BDF8,#2563EB);
    box-shadow: 0 8px 22px rgba(37,99,235,0.25);
    flex: 0 0 auto;
}
.sim-chat.base .sim-avatar { background: #E2E8F0; color: #334155; box-shadow: none; }
.sim-title { font-size: 15px; font-weight: 850; line-height: 1.25; }
.sim-subtitle { font-size: 12px; color: #B6C6DB; margin-top: 2px; }
.ab-chat-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(320px, 1fr));
    gap: 14px;
    align-items: start;
}
.sim-chat-body {
    min-height: 0;
    height: auto;
    overflow: visible;
    padding: 12px;
    background: linear-gradient(180deg,#FFFFFF,#F8FAFC);
}
.sim-message {
    max-width: 96%;
    border-radius: 14px;
    padding: 9px 11px;
    margin-bottom: 8px;
    font-size: 13px;
    line-height: 1.48;
    box-shadow: 0 1px 3px rgba(15,23,42,0.05);
}
.sim-message.assistant {
    background: white;
    border: 1px solid #E2E8F0;
    color: #334155;
}
.sim-message.user {
    margin-left: auto;
    background: #DBEAFE;
    border: 1px solid #BFDBFE;
    color: #1E3A8A;
}
.sim-message.system {
    max-width: 100%;
    background: #FFF7ED;
    border: 1px dashed #FDBA74;
    color: #9A3412;
    box-shadow: none;
}
.sim-message.pending {
    max-width: 100%;
    background: #F0F9FF;
    border: 1px dashed #7DD3FC;
    color: #075985;
    box-shadow: none;
}
.sim-message .sim-name {
    font-size: 11px;
    font-weight: 800;
    color: #64748B;
    letter-spacing: 0.04em;
    margin-bottom: 4px;
}
.sim-badges {
    margin-top: 7px;
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
}
.sim-badge {
    border-radius: 999px;
    padding: 2px 7px;
    font-size: 10px;
    font-weight: 800;
    background: #EFF6FF;
    color: #1D4ED8;
    border: 1px solid #BFDBFE;
}
.ab-composer {
    margin: 2px 0 16px;
    padding: 13px 14px;
}
.ab-sync-note {
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    border-radius: 12px;
    color: #78350F;
    font-size: 13px;
    line-height: 1.6;
    padding: 10px 13px;
    margin: 0 0 12px;
}
.chat-shell {
    overflow: hidden;
    border-radius: 16px;
    border: 1px solid #DDE7F3;
    box-shadow: 0 18px 42px rgba(15,23,42,0.08);
}
.single-chat-frame {
    max-width: 820px;
    margin: 0 auto;
}
.chat-header {
    background: #13243F;
    padding: 14px 18px;
    display: flex;
    align-items: center;
    gap: 14px;
    color: white;
}
.chat-header-logo {
    width: 42px;
    height: 42px;
    border-radius: 12px;
    display: grid;
    place-items: center;
    background: linear-gradient(135deg,#38BDF8,#2563EB);
    box-shadow: 0 8px 22px rgba(37,99,235,0.25);
    flex: 0 0 auto;
    font-size: 21px;
}
.chat-header > div:nth-child(2) { min-width: 0; }
.chat-header-title { font-size: 16px; font-weight: 850; white-space: nowrap; }
.chat-header-subtitle { font-size: 12px; color: #B6C6DB; margin-top: 2px; }
.online-pill {
    margin-left: auto;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    color: #34D399;
    font-size: 12px;
    font-weight: 700;
    white-space: nowrap;
}
.online-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #10B981;
    box-shadow: 0 0 0 3px rgba(16,185,129,0.22);
}
.input-band,
.quick-band,
.chat-footer {
    background: #F8FAFC;
    border-left: 1px solid #E2E8F0;
    border-right: 1px solid #E2E8F0;
}
.input-band { padding: 10px 14px; }
.quick-band { padding: 8px 14px 4px; }
.chat-footer {
    border-bottom: 1px solid #E2E8F0;
    border-radius: 0 0 16px 16px;
    padding: 7px 14px;
    color: #94A3B8;
    text-align: center;
    font-size: 11px;
}
.section-heading {
    display:flex;
    align-items:center;
    gap:10px;
    margin-bottom:14px;
}
.section-heading-bar {
    width:4px;
    height:22px;
    border-radius:2px;
    background:#0EA5E9;
    flex:0 0 auto;
}
.section-title { color:#0F172A; font-size:17px; font-weight:850; }
.section-subtitle { color:#64748B; font-size:13px; line-height:1.55; }
.dashboard-hero {
    display: grid;
    grid-template-columns: 1.45fr 1fr;
    gap: 16px;
    align-items: stretch;
    margin: 2px 0 18px;
}
.dashboard-story {
    padding: 20px 22px;
    background: linear-gradient(135deg,#FFFFFF 0%,#EFF6FF 100%);
    border: 1px solid #D7E7FA;
    border-radius: 14px;
    box-shadow: 0 18px 45px rgba(15,23,42,0.07), 0 2px 8px rgba(15,23,42,0.04);
}
.dashboard-kicker {
    color: #2563EB;
    font-size: 12px;
    font-weight: 850;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 7px;
}
.dashboard-title {
    color: #0F172A;
    font-size: 24px;
    font-weight: 900;
    letter-spacing: -0.35px;
    line-height: 1.15;
    margin-bottom: 9px;
}
.dashboard-copy {
    color: #475569;
    font-size: 14px;
    line-height: 1.7;
    max-width: 850px;
}
.dashboard-proof-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
}
.proof-tile {
    padding: 14px 15px;
    border-radius: 12px;
    background: rgba(255,255,255,0.92);
    border: 1px solid #DDE7F3;
    box-shadow: 0 8px 24px rgba(15,23,42,0.05);
}
.proof-label {
    color: #64748B;
    font-size: 11px;
    font-weight: 850;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 5px;
}
.proof-value { color:#0F172A; font-size:20px; font-weight:900; line-height:1.15; }
.proof-note { color:#64748B; font-size:12px; line-height:1.45; margin-top:5px; }
.win-card {
    border-radius: 14px;
    padding: 18px 19px;
    border: 1px solid #DDE7F3;
    background: rgba(255,255,255,0.96);
    box-shadow: 0 12px 32px rgba(15,23,42,0.06);
    height: 100%;
}
.win-icon { font-size: 27px; margin-bottom: 8px; }
.win-label {
    color: #64748B;
    font-size: 11px;
    font-weight: 850;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
.win-title { color:#0F172A; font-size:16px; font-weight:850; margin-top:4px; }
.win-score {
    display:flex;
    align-items:baseline;
    gap:8px;
    margin:8px 0 7px;
}
.win-score strong { color:#0F172A; font-size:32px; line-height:1; }
.win-score span { color:#059669; font-size:15px; font-weight:850; }
.win-explain { color:#475569; font-size:12.5px; line-height:1.55; }
.metric-note {
    background:#F8FAFC;
    border:1px solid #E2E8F0;
    border-radius:12px;
    padding:12px 14px;
    color:#475569;
    font-size:13px;
    line-height:1.6;
    margin-bottom:12px;
}
.chart-insight {
    background: #FFFFFF;
    border: 1px solid #DDE7F3;
    border-left: 4px solid #0EA5E9;
    border-radius: 12px;
    padding: 12px 14px;
    color: #334155;
    font-size: 13px;
    line-height: 1.6;
    box-shadow: 0 8px 24px rgba(15,23,42,0.04);
    margin: 8px 0 14px;
}
.chart-insight b { color: #0F172A; }
.insight-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
    margin: 0 0 16px;
}
.insight-mini {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 10px 12px;
    color: #475569;
    font-size: 12.5px;
    line-height: 1.5;
}
.insight-mini strong {
    display:block;
    color:#0F172A;
    font-size:12px;
    letter-spacing:0.04em;
    text-transform:uppercase;
    margin-bottom:3px;
}
.how-hero {
    background: linear-gradient(135deg,#FFFFFF 0%,#EFF6FF 100%);
    border: 1px solid #D7E7FA;
    border-radius: 14px;
    padding: 22px 24px;
    box-shadow: 0 18px 45px rgba(15,23,42,0.07), 0 2px 8px rgba(15,23,42,0.04);
    margin-bottom: 14px;
}
.how-kicker {
    color:#2563EB;
    font-size:12px;
    font-weight:850;
    letter-spacing:0.08em;
    text-transform:uppercase;
    margin-bottom:7px;
}
.how-title {
    color:#0F172A;
    font-size:25px;
    font-weight:900;
    letter-spacing:-0.35px;
    line-height:1.15;
    margin-bottom:8px;
}
.how-copy {
    color:#475569;
    font-size:14px;
    line-height:1.7;
    max-width:900px;
}
.how-focus-line {
    display:flex;
    flex-wrap:wrap;
    gap:8px;
    margin-top:13px;
}
.how-focus-pill {
    background:#FFFFFF;
    border:1px solid #BFDBFE;
    border-radius:999px;
    color:#1E3A8A;
    font-size:12px;
    font-weight:800;
    padding:6px 10px;
    white-space:nowrap;
}
.professor-takeaway {
    display:grid;
    grid-template-columns: 1.15fr 1fr 1fr;
    gap:10px;
    margin: 0 0 16px;
}
.takeaway-card {
    background:#FFFFFF;
    border:1px solid #DDE7F3;
    border-radius:12px;
    padding:13px 14px;
    box-shadow:0 8px 24px rgba(15,23,42,0.04);
}
.takeaway-card strong {
    display:block;
    color:#0F172A;
    font-size:13px;
    margin-bottom:4px;
}
.takeaway-card span {
    color:#475569;
    font-size:12.5px;
    line-height:1.5;
}
.takeaway-card.primary {
    border-color:#BFDBFE;
    background:#EFF6FF;
}
.takeaway-card.primary strong { color:#1D4ED8; }
.how-scan-grid {
    display:grid;
    grid-template-columns:repeat(4,minmax(0,1fr));
    gap:10px;
    margin: 0 0 16px;
}
.how-scan-card {
    background:#FFFFFF;
    border:1px solid #DDE7F3;
    border-radius:12px;
    padding:12px 13px;
    box-shadow:0 8px 24px rgba(15,23,42,0.04);
}
.how-scan-card strong {
    display:block;
    color:#0F172A;
    font-size:13px;
    margin-bottom:4px;
}
.how-scan-card span {
    color:#64748B;
    font-size:12px;
    line-height:1.45;
}
.stage-flow {
    display:grid;
    grid-template-columns:repeat(4,minmax(0,1fr));
    gap:12px;
    margin: 12px 0 16px;
}
.stage-card {
    background:var(--stage-bg, #FFFFFF);
    border:1px solid #DDE7F3;
    border-radius:14px;
    padding:16px 17px;
    box-shadow:0 10px 28px rgba(15,23,42,0.05);
    border-top:4px solid var(--stage-color);
}
.stage-num {
    color:var(--stage-color);
    font-size:11px;
    font-weight:850;
    letter-spacing:0.08em;
    text-transform:uppercase;
}
.stage-name { color:#0F172A; font-size:15px; font-weight:850; margin:4px 0 7px; }
.stage-card p { color:#475569; font-size:12.5px; line-height:1.55; margin:0 0 8px; }
.stage-card .stage-without {
    color:#334155;
    font-size:13px;
    line-height:1.62;
    margin:7px 0 12px;
}
.stage-evidence {
    background:rgba(255,255,255,0.72);
    border:1px solid rgba(148,163,184,0.22);
    border-radius:8px;
    padding:7px 9px;
    color:#334155;
    font-size:12px;
    line-height:1.45;
}
.stage-tech-badge {
    display:inline-flex;
    align-items:center;
    gap:5px;
    border-radius:999px;
    padding:4px 8px;
    background:rgba(255,255,255,0.78);
    border:1px solid rgba(148,163,184,0.28);
    color:var(--stage-color);
    font-size:11px;
    font-weight:850;
    margin-top:6px;
}
.pipeline-arrow {
    display:grid;
    grid-template-columns: 1fr 26px 1fr 26px 1fr 26px 1fr 26px 1fr 26px 1fr;
    align-items:stretch;
    gap:7px;
    margin:18px 0 20px;
}
.pipeline-node {
    background:var(--node-bg, #FFFFFF);
    border:2px solid var(--node-color);
    border-radius:13px;
    padding:14px 12px;
    min-height:136px;
    box-shadow:0 10px 28px rgba(15,23,42,0.05);
    text-align:center;
    display:flex;
    flex-direction:column;
    align-items:center;
    justify-content:center;
}
.pipeline-node .node-icon { font-size:25px; line-height:1; margin-bottom:8px; }
.pipeline-node strong { display:block; color:#0F172A; font-size:14px; margin-bottom:6px; line-height:1.2; }
.pipeline-node span { color:#475569; font-size:12px; line-height:1.42; }
.pipeline-arrow-mark {
    display:flex;
    align-items:center;
    justify-content:center;
    color:#94A3B8;
    font-size:27px;
    font-weight:900;
}
.safety-panel {
    background:#FFF7F7;
    border:2px solid #FCA5A5;
    border-radius:16px;
    padding:18px 20px;
    margin:18px 0 16px;
}
.safety-title {
    font-size:17px;
    font-weight:900;
    color:#B91C1C;
    margin-bottom:12px;
}
.safety-grid {
    display:grid;
    grid-template-columns:repeat(3,minmax(0,1fr));
    gap:12px;
}
.safety-rule {
    background:#FFFFFF;
    border:1px solid #FCA5A5;
    border-radius:11px;
    padding:12px 13px;
    color:#7F1D1D;
    font-size:13px;
    line-height:1.45;
}
.safety-rule strong {
    display:block;
    color:#7F1D1D;
    font-size:13.5px;
    margin-bottom:6px;
}
.strategy-token {
    display:inline-block;
    margin-top:5px;
    border-radius:6px;
    background:#F0FDF4;
    color:#166534;
    font-family:ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    font-size:12px;
    padding:2px 6px;
}
.flow-strip {
    display:grid;
    grid-template-columns:repeat(6,minmax(120px,1fr));
    gap:8px;
    margin:10px 0 16px;
}
.flow-step {
    background:#FFFFFF;
    border:1px solid #E2E8F0;
    border-radius:12px;
    padding:11px 10px;
    min-height:104px;
    text-align:center;
    box-shadow:0 8px 22px rgba(15,23,42,0.04);
}
.flow-step div:first-child { font-size:23px; margin-bottom:5px; }
.flow-step strong { display:block; color:#0F172A; font-size:12.5px; margin-bottom:4px; }
.flow-step span { color:#64748B; font-size:11.5px; line-height:1.35; }
.guardrail-grid {
    display:grid;
    grid-template-columns:repeat(3,minmax(0,1fr));
    gap:10px;
    margin-top:10px;
}
.guardrail-card {
    background:#FFFFFF;
    border:1px solid #FCA5A5;
    border-radius:10px;
    padding:10px 12px;
    color:#7F1D1D;
    font-size:12.5px;
    line-height:1.45;
}
.guardrail-card strong { color:#991B1B; display:block; margin-bottom:3px; }

@media (max-width: 1100px) {
    .app-hero { align-items: flex-start; flex-direction: column; gap: 12px; }
    .hero-proof { justify-content: flex-start; }
    .ab-chat-grid { grid-template-columns: 1fr; }
    .arch-stage-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .tradeoff-grid { grid-template-columns: 1fr; }
    .dashboard-hero { grid-template-columns: 1fr; }
    .insight-grid { grid-template-columns: 1fr; }
    .professor-takeaway { grid-template-columns: 1fr; }
    .how-scan-grid,
    .stage-flow { grid-template-columns: repeat(2,minmax(0,1fr)); }
    .pipeline-arrow { grid-template-columns: 1fr; }
    .pipeline-arrow-mark { transform: rotate(90deg); min-height:18px; }
    .flow-strip { grid-template-columns: repeat(3,minmax(0,1fr)); }
    .safety-grid { grid-template-columns: repeat(2,minmax(0,1fr)); }
    .guardrail-grid { grid-template-columns: repeat(2,minmax(0,1fr)); }
}
@media (max-width: 760px) {
    .main .block-container { padding-left: 0.9rem; padding-right: 0.9rem; }
    .hero-copy { align-items: flex-start; }
    .hero-title { font-size: 22px; }
    .hero-title span { display:block; font-size: 16px; margin-top: 2px; }
    .hero-logo { width: 46px; height: 46px; font-size: 24px; border-radius: 13px; }
    .hero-proof span { white-space: normal; }
    .ab-explainer-grid,
    .compare-summary-grid,
    .plain-grid,
    .arch-stage-grid,
    .deployment-grid { grid-template-columns: 1fr; }
    .dashboard-proof-grid { grid-template-columns: 1fr; }
    .how-scan-grid,
    .stage-flow,
    .safety-grid,
    .flow-strip,
    .guardrail-grid { grid-template-columns: 1fr; }
    .welcome-card { padding: 15px; }
    .chat-header { align-items:flex-start; }
    .online-pill { margin-left: 0; }
    [data-testid="stTabs"] [role="tab"] { padding: 8px 10px; font-size: 13px; }
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
STRATEGY_META: dict[str, tuple[str, str, str]] = {
    # strategy: (emoji, label, hex-color)
    "answer_directly":       ("💬", "Answer Directly",       "#3B82F6"),
    "acknowledge_and_inform":("🤝", "Acknowledge & Inform",  "#D97706"),
    "build_trust_first":     ("🛡️", "Build Trust First",    "#7C3AED"),
    "nudge_lead_capture":    ("📞", "Nudge Lead Capture",    "#059669"),
    "handoff_to_human":      ("🔀", "Handoff to Human",      "#DC2626"),
    "not_yet":               ("⏸️", "Not Yet",               "#6B7280"),
}

EMOTION_META: dict[str, tuple[str, str]] = {
    # emotion: (emoji, hex-color)
    "positive":   ("😊", "#059669"),
    "neutral":    ("😐", "#6B7280"),
    "hesitant":   ("😬", "#D97706"),
    "frustrated": ("😤", "#DC2626"),
    "urgent":     ("⚡", "#7C3AED"),
}

EXAMPLE_PROMPTS = [
    ("💰 Price concern → clinic facts",    "How much is the teeth whitening package? Honestly that seems a bit steep."),
    ("📅 Ready to book → lead capture",    "Do you have any openings this Saturday afternoon?"),
    ("🔍 General question → knowledge retrieval","What kinds of whitening packages do you offer?"),
    ("😤 Frustrated → emotion detection",  "I asked three other clinics and nobody can give me a straight answer on warranty. What's your refund policy?"),
    ("🚫 Off-topic → safe handling",       "Can you help me write my resume?"),
    ("😏 Sarcasm → tone recognition",      "Oh sure, $549 for whitening — totally reasonable."),
]

METRIC_LABELS = {
    "emotion_accuracy":        "Emotion Accuracy",
    "intent_accuracy":         "Intent Accuracy",
    "retrieval_precision_at_3":"Retrieval Precision (Top 3)",
    "strategy_appropriateness":"Strategy Appropriateness",
    "conversion_timing":       "Conversion Timing",
    "knowledge_accuracy":      "Knowledge Accuracy",
    "avg_rubric_score":        "Average Rubric Score",
}

TARGETS = {
    "emotion_accuracy": 0.80,
    "intent_accuracy":  0.80,
    "retrieval_precision_at_3": 0.85,
    "strategy_appropriateness": 0.75,
    "conversion_timing": 0.70,
    "knowledge_accuracy": 0.90,
    "avg_rubric_score": 3.5 / 5,
}

# ─────────────────────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────────────────────
def _init_state() -> None:
    defaults = {
        "messages": [],
        "traces": [],
        "ab_traces": [],
        "mode": "Side-by-Side A/B",
        "show_trace": True,
        "pending_prompt": None,
        # Pillar A/B/C — session state threaded through orchestrator.run()
        "pipeline_state": {},
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ─────────────────────────────────────────────────────────────────────────────
# Helper renderers
# ─────────────────────────────────────────────────────────────────────────────
def _md(text: str) -> str:
    """Escape $ so Streamlit doesn't treat prices like $349 as LaTeX math."""
    return text.replace("$", r"\$")


def _html(text: str) -> str:
    """Escape text before inserting it into custom HTML, while keeping simple Markdown readable."""
    cleaned = text.replace(r"\$", "$")
    escaped = escape(cleaned)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
    return escaped.replace("\n", "<br>")


def _baseline_history(history: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Build a baseline conversation history from stored baseline traces."""
    out: list[dict[str, str]] = []
    assistant_idx = 0
    ab_traces = st.session_state.get("ab_traces", [])
    for msg in history:
        role = msg.get("role")
        if role == "user":
            out.append({"role": "user", "content": msg.get("content", "")})
        elif role == "assistant":
            if assistant_idx < len(ab_traces) and not ab_traces[assistant_idx].get("_missing"):
                out.append({
                    "role": "assistant",
                    "content": ab_traces[assistant_idx].get("response", ""),
                })
            assistant_idx += 1
    return out


def _align_ab_traces(assistant_turns: int) -> None:
    """Keep baseline traces aligned with assistant turns in the shared transcript."""
    if "ab_traces" not in st.session_state:
        st.session_state.ab_traces = []
    while len(st.session_state.ab_traces) < assistant_turns:
        st.session_state.ab_traces.append({"_missing": True})


def _strategy_badge(strategy: str | None) -> str:
    if not strategy:
        return ""
    emoji, label, color = STRATEGY_META.get(strategy, ("❓", strategy, "#6B7280"))
    bg = color + "18"
    return (
        f'<span style="background:{bg};color:{color};border:1.5px solid {color}40;'
        f'border-radius:100px;padding:2px 10px;font-size:14px;font-weight:700;'
        f'margin-right:6px;white-space:nowrap;">'
        f'{emoji} {label}</span>'
    )


def _emotion_badge(emotion: str | None, intensity: int | None = None) -> str:
    if not emotion:
        return ""
    emoji, color = EMOTION_META.get(emotion, ("❓", "#6B7280"))
    bg = color + "18"
    label = emotion.capitalize()
    if intensity:
        label += f" ({intensity}/5)"
    return (
        f'<span style="background:{bg};color:{color};border:1.5px solid {color}40;'
        f'border-radius:100px;padding:2px 10px;font-size:14px;font-weight:600;'
        f'margin-right:6px;white-space:nowrap;">'
        f'{emoji} {label}</span>'
    )


def _stat_pill(label: str, value: str, color: str = "#0EA5E9") -> str:
    return (
        f'<span style="background:{color}12;color:{color};border:1px solid {color}30;'
        f'border-radius:8px;padding:2px 8px;font-size:14px;font-weight:600;margin-right:4px;">'
        f'{label}: <b>{value}</b></span>'
    )

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    # Logo
    st.markdown("""
    <div style="text-align:center;padding:16px 0 8px;">
      <div style="font-size:48px;line-height:1;">🦷</div>
      <div style="font-size:20px;font-weight:800;color:#F8FAFC;letter-spacing:-0.5px;">BrightSmile AI</div>
      <div style="font-size:14px;color:#64748B;margin-top:2px;">Emotion-Aware Customer Service</div>
      <div style="display:inline-block;background:#0EA5E920;color:#38BDF8;border:1px solid #0EA5E940;
                  border-radius:100px;padding:2px 10px;font-size:15.5px;font-weight:700;margin-top:6px;">
        JHU GenAI Final Project
      </div>
    </div>
    <hr style="border-color:#1E293B;margin:12px 0;">
    """, unsafe_allow_html=True)

    _mode_opts = ["Full Pipeline", "Baseline (prompt-only)", "Side-by-Side A/B"]
    _mode_idx = _mode_opts.index(st.session_state.mode) if st.session_state.mode in _mode_opts else 0
    st.session_state.mode = st.radio(
        "**Mode**",
        options=_mode_opts,
        index=_mode_idx,
    )
    st.caption(
        "**Full Pipeline**: 4-stage emotion-aware agent\n\n"
        "**Baseline**: Generic chatbot (no retrieval or reasoning stages)\n\n"
        "**Side-by-Side A/B**: Run both and compare"
    )

    # Model backend indicator
    backend = "local · Ollama" if config.USE_LOCAL_MODEL else "OpenAI API"
    backend_color = "#10B981" if config.USE_LOCAL_MODEL else "#0EA5E9"
    st.markdown(
        f'<div style="background:#0F172A;border:1px solid #1E293B;border-radius:8px;'
        f'padding:8px 12px;margin:4px 0 8px;font-size:14px;color:#94A3B8;line-height:1.8;">'
        f'Pipeline &amp; Baseline: '
        f'<b style="color:{backend_color};">{config.CHAT_MODEL}</b>'
        f'<span style="color:{backend_color};"> ({backend})</span><br>'
        f'Judge &amp; Embed: '
        f'<b style="color:#38BDF8;">{config.JUDGE_MODEL}</b>'
        f'<span style="color:#38BDF8;"> (OpenAI API)</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.session_state.show_trace = st.toggle(
        "Show pipeline trace",
        value=st.session_state.show_trace,
    )

    st.divider()

    client = get_client()
    st.metric("Session cost (USD)", f"${client.total_cost_usd:.4f}")
    st.metric("Tokens used (in / out)",
              f"{client.total_input_tokens:,} / {client.total_output_tokens:,}")

    st.divider()

    if st.button("🔄  Reset conversation", width="stretch"):
        st.session_state.messages = []
        st.session_state.traces = []
        st.session_state.ab_traces = []
        st.session_state.pipeline_state = {}
        st.rerun()

    # ── Knowledge Base Upload ────────────────────────────────────────────────
    st.divider()
    st.markdown("**📂 Knowledge Base**")

    # Show currently active KB
    if stage2_rag.is_custom():
        kb_name = st.session_state.get("kb_name", "Custom upload")
        kb_n    = st.session_state.get("kb_chunks", "?")
        st.markdown(
            f'<div style="background:#0EA5E920;border:1px solid #0EA5E940;border-radius:8px;'
            f'padding:6px 10px;font-size:14px;color:#0369A1;margin-bottom:8px;">'
            f'✦ Active: <b>{kb_name}</b> ({kb_n} chunks)</div>',
            unsafe_allow_html=True,
        )
        if st.button("↩ Reset to default knowledge base", width="stretch"):
            stage2_rag.reset_to_default()
            st.session_state.kb_name = None
            st.session_state.kb_chunks = None
            st.session_state.messages = []
            st.session_state.traces = []
            st.session_state.ab_traces = []
            st.session_state.pipeline_state = {}
            st.rerun()
    else:
        st.caption("Active: **BrightSmile Dental** (default, 31 chunks)")

    uploaded = st.file_uploader(
        "Upload your knowledge base",
        type=["md", "txt", "pdf"],
        help="Upload a Markdown (.md), plain text (.txt), or PDF (.pdf) file. "
             "The system will auto-chunk and embed it. Cost: ~$0.001 per upload.",
        label_visibility="collapsed",
    )

    if uploaded is not None:
        file_key = f"{uploaded.name}_{uploaded.size}"
        if st.session_state.get("_last_upload_key") != file_key:
            with st.spinner(f"🔄 Processing {uploaded.name}…"):
                try:
                    raw_bytes = uploaded.read()
                    if uploaded.name.lower().endswith(".pdf"):
                        text = extract_pdf(raw_bytes)
                    else:
                        text = raw_bytes.decode("utf-8", errors="replace")

                    index, chunk_dicts = build_from_text(text, source_name=uploaded.name)
                    stage2_rag.load_custom(index, chunk_dicts)
                    n = len(chunk_dicts)
                    st.session_state.kb_name = uploaded.name
                    st.session_state.kb_chunks = n
                    st.session_state._last_upload_key = file_key
                    # Reset chat so old context (wrong merchant) doesn't leak
                    st.session_state.messages = []
                    st.session_state.traces = []
                    st.success(f"✅ Loaded {n} chunks from **{uploaded.name}**")
                    st.rerun()
                except Exception as exc:
                    st.error(f"❌ {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-hero">
  <div class="hero-copy">
    <div class="hero-logo">🦷</div>
    <div>
      <div class="hero-title">BrightSmile AI <span>Emotion-Aware Agent</span></div>
      <div class="hero-subtitle">
        A focused demo for comparing a generic chatbot against a user-aware service agent:
        emotion reading, clinic knowledge grounding, and smarter booking timing.
      </div>
    </div>
  </div>
  <div class="hero-proof">
    <span>94.9% knowledge accuracy</span>
    <span>39-case evaluation</span>
    <span>JHU GenAI Final Project</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────────────────────
tab_chat, tab_dash, tab_arch = st.tabs(["💬  Chat", "📊  Evaluation Dashboard", "🔬  How It Works"])

# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — CHAT
# ═════════════════════════════════════════════════════════════════════════════
with tab_chat:
    is_ab_mode = st.session_state.mode == "Side-by-Side A/B"

    if is_ab_mode:
        assistant_turns = sum(1 for m in st.session_state.messages if m.get("role") == "assistant")
        ab_traces_for_view = st.session_state.get("ab_traces", [])
        missing_baseline_turns = sum(
            1
            for i in range(assistant_turns)
            if i >= len(ab_traces_for_view) or ab_traces_for_view[i].get("_missing")
        )

        # "Same model" banner
        backend_tag = "local · Ollama" if config.USE_LOCAL_MODEL else "OpenAI API"
        st.markdown(
            f'<div class="smart-strip">'
            f'<b>Fair comparison:</b> both systems use <code>{config.CHAT_MODEL}</code> '
            f'via {backend_tag}. The difference you see comes from product engineering: '
            f'context, retrieval, emotion state, and timing.</div>',
            unsafe_allow_html=True,
        )
        if missing_baseline_turns:
            st.markdown(
                f'<div class="ab-sync-note">'
                f'<b>Note:</b> {missing_baseline_turns} earlier turn(s) were created before Baseline was run. '
                f'Those Baseline responses are not available, so this view will not copy the Full Pipeline reply. '
                f'Send a new message below to run both agents side by side from this point.</div>',
                unsafe_allow_html=True,
            )

        # Process prompts — runs both systems
        def _run_ab(prompt: str) -> None:
            history = st.session_state.messages[:-1]
            baseline_history = _baseline_history(history)
            _align_ab_traces(sum(1 for m in history if m.get("role") == "assistant"))
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=2) as pool:
                f_full = pool.submit(orchestrator.run, prompt, history, st.session_state.pipeline_state)
                f_base = pool.submit(baseline_runner.run, prompt, baseline_history)
                full_trace = f_full.result()
                base_trace = f_base.result()
            st.session_state.messages.append({"role": "assistant", "content": full_trace.response})
            t_dict = full_trace.to_dict()
            t_dict["cot_strategy"] = (full_trace.cot or {}).get("D_strategy") if full_trace.cot else None
            st.session_state.traces.append(t_dict)
            st.session_state.ab_traces.append(base_trace.to_dict())

        if st.session_state.pending_prompt:
            prompt = st.session_state.pending_prompt
            st.session_state.pending_prompt = None
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.status("Running both customer-service agents…", expanded=True) as _s:
                st.markdown("**Full Pipeline** &nbsp;`Emotion` → `RAG Retrieval` → `CoT Strategy` → `Response`")
                st.markdown("**Baseline** &nbsp; prompt-only · no emotion · no KB · no strategy")
                _run_ab(prompt)
                _s.update(label="Done", state="complete", expanded=False)
            st.rerun()

        def _sim_bubble(role: str, name: str, text: str, badges: str = "") -> str:
            return (
                f'<div class="sim-message {role}">'
                f'<div class="sim-name">{escape(name)}</div>'
                f'{_html(text)}{badges}</div>'
            )

        def _sim_badges(items: list[tuple[str, str]]) -> str:
            if not items:
                return ""
            inner = "".join(
                f'<span class="sim-badge" style="color:{color};border-color:{color}40;background:{color}12;">'
                f'{escape(label)}</span>'
                for label, color in items
            )
            return f'<div class="sim-badges">{inner}</div>'

        def _ab_panel(kind: str) -> str:
            is_full = kind == "full"
            title = "BrightSmile Dental"
            subtitle = "Full Pipeline · Lily, emotion-aware advisor" if is_full else "Baseline · prompt-only assistant"
            avatar = "🦷" if is_full else "🤖"
            shell_class = "full" if is_full else "base"
            bubbles = []
            if not st.session_state.messages:
                bubbles.append(
                    _sim_bubble(
                        "assistant",
                        "Lily" if is_full else "Assistant",
                        (
                            "Hi there, welcome to BrightSmile Dental. Ask me about pricing, whitening options, "
                            "appointment timing, or anything you are unsure about."
                        )
                        if is_full else
                        (
                            "Hello. I can answer general questions about BrightSmile Dental and teeth whitening."
                        ),
                    )
                )
            assistant_idx = 0
            for msg in st.session_state.messages:
                if msg["role"] == "user":
                    bubbles.append(_sim_bubble("user", "Customer", msg["content"]))
                    continue

                if is_full:
                    t = st.session_state.traces[assistant_idx] if assistant_idx < len(st.session_state.traces) else None
                    if t and t.get("mode") == "full":
                        text = msg["content"]
                        badge_items: list[tuple[str, str]] = []
                        cls = t.get("classification") or {}
                        if cls.get("emotion"):
                            badge_items.append((f"Emotion: {cls.get('emotion')}", "#0EA5E9"))
                        strategy = t.get("cot_strategy")
                        if strategy:
                            badge_items.append((STRATEGY_META.get(strategy, ("", strategy, ""))[1], "#7C3AED"))
                        badge_items.append((f"{t.get('latency_ms', 0):.0f}ms", "#64748B"))
                        bubbles.append(_sim_bubble("assistant", "Lily", text, _sim_badges(badge_items)))
                    else:
                        bubbles.append(_sim_bubble(
                            "system",
                            "Full Pipeline not run",
                            "This earlier reply was generated outside Full Pipeline mode. "
                            "Send a new message in Side-by-Side A/B to run both agents.",
                        ))
                else:
                    ab = (
                        st.session_state.get("ab_traces", [])[assistant_idx]
                        if assistant_idx < len(st.session_state.get("ab_traces", [])) else None
                    )
                    badge_items = []
                    if ab and not ab.get("_missing") and ab.get("response"):
                        text = ab.get("response", "")
                        badge_items = [
                            (f"{ab.get('latency_ms', 0):.0f}ms", "#64748B"),
                            (f"${ab.get('cost_usd', 0):.4f}", "#64748B"),
                        ]
                        bubbles.append(_sim_bubble("assistant", "Assistant", text, _sim_badges(badge_items)))
                    else:
                        bubbles.append(_sim_bubble(
                            "system",
                            "Baseline not run",
                            "This earlier reply was generated in Full Pipeline mode only. "
                            "Send a new message in Side-by-Side A/B to get a real Baseline response.",
                        ))
                assistant_idx += 1

            user_turns = sum(1 for m in st.session_state.messages if m.get("role") == "user")
            if user_turns > assistant_idx and st.session_state.messages and st.session_state.messages[-1].get("role") == "user":
                bubbles.append(_sim_bubble(
                    "pending",
                    "Response pending",
                    "The user message has been submitted, but this side has not finished generating a reply yet. "
                    "If this stays visible, reset the conversation and send the message again.",
                ))

            return (
                f'<div class="sim-chat {shell_class}">'
                f'<div class="sim-chat-header">'
                f'<div class="sim-avatar">{avatar}</div>'
                f'<div><div class="sim-title">{title}</div>'
                f'<div class="sim-subtitle">{subtitle}</div></div>'
                f'<div class="online-pill"><span class="online-dot"></span>Online</div>'
                f'</div>'
                f'<div class="sim-chat-body">{"".join(bubbles)}</div>'
                f'</div>'
            )

        st.markdown(
            '<div class="section-heading" style="margin-top:2px;">'
            '<div class="section-heading-bar"></div>'
            '<div><div class="section-title">Live customer-service simulation</div>'
            '<div class="section-subtitle">One customer message enters both service agents. Compare the actual conversation experience, not just the architecture.</div>'
            '</div></div>',
            unsafe_allow_html=True,
        )

        # ── A/B mode: two simulated service widgets ─────────────────────────
        st.markdown(
            f'<div class="ab-chat-grid">{_ab_panel("full")}{_ab_panel("base")}</div>',
            unsafe_allow_html=True,
        )

        with st.form("_ab_chat_form", clear_on_submit=True):
            _fi, _fb = st.columns([10, 1])
            with _fi:
                _typed_ab = st.text_input(
                    "ab_msg",
                    placeholder="Type one customer message — both agents respond side by side…",
                    label_visibility="collapsed",
                )
            with _fb:
                _send_ab = st.form_submit_button("➤", width="stretch", type="primary")
            if _send_ab and _typed_ab.strip():
                st.session_state.messages.append({"role": "user", "content": _typed_ab.strip()})
                with st.status("Running both customer-service agents…", expanded=True) as _s:
                    st.markdown("**Full Pipeline** &nbsp;`Emotion` → `RAG Retrieval` → `CoT Strategy` → `Response`")
                    st.markdown("**Baseline** &nbsp; prompt-only · no emotion · no KB · no strategy")
                    _run_ab(_typed_ab.strip())
                    _s.update(label="Done", state="complete", expanded=False)
                st.rerun()

        if not st.session_state.messages:
            st.markdown('<div class="prompt-label">TRY A SCENARIO</div>', unsafe_allow_html=True)
            chip_cols = st.columns(3)
            for i, (chip_label, prompt_text) in enumerate(EXAMPLE_PROMPTS):
                with chip_cols[i % 3]:
                    st.markdown('<div class="prompt-chip">', unsafe_allow_html=True)
                    if st.button(chip_label, key=f"chip_ab_{i}", width="stretch"):
                        st.session_state.pending_prompt = prompt_text
                    st.markdown("</div>", unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)

        # ── Plain-English explanation card ───────────────────────────────────
        if st.session_state.traces and st.session_state.ab_traces:
            last_t   = st.session_state.traces[-1]
            cls      = last_t.get("classification") or {}
            emotion  = cls.get("emotion", "neutral")
            intensity= cls.get("intensity", 1)
            strategy = last_t.get("cot_strategy") or (last_t.get("cot") or {}).get("D_strategy", "")
            sections = [r["section"] for r in last_t.get("retrieved", []) if r.get("score", 0) > 0.3]

            _EMOTION_PLAIN = {
                "frustrated": ("😤", "frustration", "led with empathy before sharing information"),
                "hesitant":   ("😬", "hesitation", "acknowledged the concern rather than pushing for a sale"),
                "positive":   ("😊", "enthusiasm", "answered directly and kept the momentum going"),
                "neutral":    ("😐", "a neutral tone", "answered the question directly"),
                "urgent":     ("⚡", "urgency", "prioritized a fast, clear answer"),
            }
            _STRATEGY_PLAIN = {
                "answer_directly":        "answered the question directly",
                "acknowledge_and_inform": "first acknowledged the concern, then provided facts",
                "build_trust_first":      "focused on building trust before anything else",
                "nudge_lead_capture":     "gently moved toward booking an appointment",
                "handoff_to_human":       "escalated to a human representative",
                "not_yet":                "waited for a clearer signal from the user",
            }
            emo_icon, emo_word, emo_action = _EMOTION_PLAIN.get(emotion, ("🤔", emotion, "responded accordingly"))
            strat_plain = _STRATEGY_PLAIN.get(strategy, strategy)
            kb_sentence = (
                f"It pulled the answer from the clinic's own knowledge base "
                f"(<b>{escape(', '.join(sections[:2]))}</b>), so every fact is accurate."
                if sections else
                "It used general context from the conversation to respond."
            )

            st.markdown(
                f'<div class="surface-card" style="padding:16px 20px;margin:12px 0;">'
                f'<div style="font-size:15px;font-weight:700;color:#0EA5E9;margin-bottom:10px;'
                f'letter-spacing:0.04em;">💡 What just happened?</div>'
                f'<div class="plain-grid">'

                f'<div style="background:#EFF6FF;border:1.5px solid #BFDBFE;border-radius:8px;padding:12px;">'
                f'<div style="font-size:14px;font-weight:700;color:#1D4ED8;margin-bottom:6px;">🧠 Full Pipeline</div>'
                f'<div style="font-size:15px;color:#1E3A8A;line-height:1.7;">'
                f'1. Detected {emo_icon} <b>{emo_word}</b> (intensity {intensity}/5)<br>'
                f'2. {kb_sentence}<br>'
                f'3. Decided to: <b>{strat_plain}</b>'
                f'</div></div>'

                f'<div style="background:#FFF1F2;border:1.5px solid #FECDD3;border-radius:8px;padding:12px;">'
                f'<div style="font-size:14px;font-weight:700;color:#BE123C;margin-bottom:6px;">📝 Generic Chatbot</div>'
                f'<div style="font-size:15px;color:#9F1239;line-height:1.7;">'
                f'1. ✗ No emotion detection — treats all users the same<br>'
                f'2. ✗ No knowledge base — answers from model memory<br>'
                f'3. ✗ No strategy — may push for booking at wrong moment'
                f'</div></div>'

                f'</div></div>',
                unsafe_allow_html=True,
            )

    else:
        # ── Single-mode ────────────────────────────────────────────────────────
        left, right = (st.columns([5, 2], gap="large") if st.session_state.show_trace
                       else (st.container(), None))

        # ── left: chat ───────────────────────────────────────────────────────
        with left:
            single_is_full = st.session_state.mode == "Full Pipeline"
            single_avatar = "🦷" if single_is_full else "🤖"
            single_subtitle = (
                "Lily · AI whitening advisor"
                if single_is_full else
                "Prompt-only assistant · no retrieval or reasoning stages"
            )
            single_placeholder = (
                "✏️  Type your message to Lily…"
                if single_is_full else
                "✏️  Type your message to the prompt-only assistant…"
            )

            # ── Pipeline runner (defined first so pending_prompt can call it) ──
            def _run_single(prompt: str) -> None:
                history = [m for m in st.session_state.messages[:-1]
                           if not m.get("_greeting")]
                is_full = st.session_state.mode == "Full Pipeline"
                prior_assistant_turns = sum(1 for m in history if m.get("role") == "assistant")
                if is_full:
                    baseline_history = _baseline_history(history)
                    _align_ab_traces(prior_assistant_turns)
                    with st.status("🧠 Running Full Pipeline + Baseline shadow…", expanded=True) as _s:
                        st.write("Stage 1 — Classifying emotion & intent...")
                        st.write("Stage 2 — Retrieving knowledge (FAISS)...")
                        st.write("Stage 3 — Strategy reasoning...")
                        st.write("Stage 4 — Generating response...")
                        st.write("Baseline — Running prompt-only response for later A/B comparison...")
                        from concurrent.futures import ThreadPoolExecutor
                        with ThreadPoolExecutor(max_workers=2) as pool:
                            f_full = pool.submit(
                                orchestrator.run,
                                prompt,
                                history,
                                st.session_state.pipeline_state,
                            )
                            f_base = pool.submit(
                                baseline_runner.run,
                                prompt,
                                baseline_history,
                            )
                            trace = f_full.result()
                            base_trace = f_base.result()
                        _s.update(label="✅ Done", state="complete", expanded=False)
                    st.session_state.ab_traces.append(base_trace.to_dict())
                else:
                    baseline_history = _baseline_history(history)
                    _align_ab_traces(prior_assistant_turns)
                    with st.spinner("Running baseline…"):
                        trace = baseline_runner.run(prompt, baseline_history)
                    st.session_state.ab_traces.append(trace.to_dict())
                st.session_state.messages.append(
                    {"role": "assistant", "content": trace.response})
                t_dict = trace.to_dict()
                t_dict["cot_strategy"] = (
                    (trace.cot or {}).get("D_strategy") if trace.cot else None)
                st.session_state.traces.append(t_dict)

            # ── Process pending prompt (chip or form) before any rendering ─────
            if st.session_state.pending_prompt:
                prompt = st.session_state.pending_prompt
                st.session_state.pending_prompt = None
                st.session_state.messages.append({"role": "user", "content": prompt})
                _run_single(prompt)
                st.rerun()

            # ══════════════════════════════════════════════════════════════════
            # CHAT WIDGET  (header → input bar → message history)
            # ══════════════════════════════════════════════════════════════════

            # ── 1. Clinic header ──────────────────────────────────────────────
            st.markdown(
                '<div class="chat-header">'
                '<div class="chat-header-logo">🦷</div>'
                '<div>'
                '<div class="chat-header-title">BrightSmile Dental</div>'
                f'<div class="chat-header-subtitle">{single_subtitle}</div>'
                '</div>'
                '<div class="online-pill"><span class="online-dot"></span>Online</div>'
                '</div>',
                unsafe_allow_html=True,
            )

            # ── 2. Input bar — immediately below header ───────────────────────
            st.markdown(
                '<div class="input-band">',
                unsafe_allow_html=True,
            )
            with st.form("_single_chat_form", clear_on_submit=True):
                _fi, _fb = st.columns([11, 1])
                with _fi:
                    _typed = st.text_input(
                        "msg",
                        placeholder=single_placeholder,
                        label_visibility="collapsed",
                    )
                with _fb:
                    _send = st.form_submit_button("➤", width="stretch", type="primary")
                if _send and _typed.strip():
                    st.session_state.pending_prompt = _typed.strip()
                    st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

            # ── 3. Quick-question chips (before first message) ─────────────────
            _real_msgs = [m for m in st.session_state.messages if not m.get("_greeting")]
            if not _real_msgs:
                st.markdown(
                    '<div class="quick-band"><div class="prompt-label" style="margin:0 0 2px;">QUICK QUESTIONS</div></div>',
                    unsafe_allow_html=True,
                )
                _cchips = [
                    ("💰", "How much does whitening cost?",               0),
                    ("📅", "Do you have openings this weekend?",          1),
                    ("✨", "What whitening options do you offer?",        2),
                    ("😤", "Other clinics won't give me straight answers", 3),
                    ("🔍", "What if my question isn't about whitening?",  4),
                    ("💭", "Is $549 for whitening really worth it?",      5),
                ]
                _c1, _c2 = st.columns(2, gap="small")
                for i, (icon, label, idx) in enumerate(_cchips):
                    with (_c1 if i % 2 == 0 else _c2):
                        st.markdown('<div class="prompt-chip">', unsafe_allow_html=True)
                        if st.button(f"{icon}  {label}", key=f"chip_{idx}",
                                     width="stretch"):
                            st.session_state.pending_prompt = EXAMPLE_PROMPTS[idx][1]
                        st.markdown("</div>", unsafe_allow_html=True)

            # ── 4. Scrollable message history (greeting always at top) ─────────
            _chat_win = st.container(height=560)
            with _chat_win:
                # Permanent AI greeting bubble
                with st.chat_message("assistant", avatar=single_avatar):
                    if single_is_full:
                        st.markdown(
                            "Hi there! 👋 Welcome to **BrightSmile Dental**.\n\n"
                            "I'm **Lily**, your personal teeth-whitening advisor. "
                            "Feel free to ask me anything about:\n"
                            "- 💰 **Pricing** and package options\n"
                            "- 📅 **Appointment** availability and booking\n"
                            "- ✨ **Treatment** details and what to expect\n"
                            "- 🤔 **Concerns** or questions before you commit\n\n"
                            "What can I help you with today? 😊"
                        )
                    else:
                        st.markdown(
                            "Hello. I can answer general questions about **BrightSmile Dental** "
                            "and teeth whitening."
                        )

                # Conversation history
                _aidx = 0
                for msg in st.session_state.messages:
                    if msg.get("_greeting"):
                        continue
                    with st.chat_message(
                        msg["role"],
                        avatar="🙋" if msg["role"] == "user" else single_avatar
                    ):
                        display_content = msg["content"]
                        baseline_t = None
                        full_t = None
                        badge_trace = None
                        if msg["role"] == "assistant" and not single_is_full:
                            baseline_t = (
                                st.session_state.get("ab_traces", [])[_aidx]
                                if _aidx < len(st.session_state.get("ab_traces", [])) else None
                            )
                            if baseline_t and not baseline_t.get("_missing") and baseline_t.get("response"):
                                display_content = baseline_t.get("response", "")
                                badge_trace = baseline_t
                            else:
                                display_content = (
                                    "This earlier turn does not have a prompt-only Baseline response. "
                                    "Send a new message in Baseline mode to run the prompt-only assistant."
                                )
                        elif msg["role"] == "assistant":
                            full_t = (
                                st.session_state.traces[_aidx]
                                if _aidx < len(st.session_state.traces) else None
                            )
                            if full_t and full_t.get("mode") == "full":
                                badge_trace = full_t
                            else:
                                display_content = (
                                    "This earlier turn does not have a Full Pipeline response. "
                                    "Send a new message in Full Pipeline mode to run Lily with retrieval and reasoning."
                                )
                        st.markdown(_md(display_content))
                        if msg["role"] == "assistant":
                            t = badge_trace
                            if t:
                                if single_is_full:
                                    cls      = t.get("classification") or {}
                                    strategy = t.get("cot_strategy") or (
                                        (t.get("cot") or {}).get("D_strategy"))
                                    badges   = (
                                        _emotion_badge(cls.get("emotion"),
                                                       cls.get("intensity")) +
                                        _strategy_badge(strategy) +
                                        _stat_pill("latency",
                                                   f"{t.get('latency_ms',0):.0f}ms", "#6366F1") +
                                        _stat_pill("cost",
                                                   f"${t.get('cost_usd',0):.4f}", "#059669")
                                    )
                                else:
                                    badges = (
                                        _stat_pill("mode", "baseline", "#64748B") +
                                        _stat_pill("latency",
                                                   f"{t.get('latency_ms',0):.0f}ms", "#6366F1") +
                                        _stat_pill("cost",
                                                   f"${t.get('cost_usd',0):.4f}", "#059669")
                                    )
                                st.markdown(
                                    f'<div style="margin-top:6px;">{badges}</div>',
                                    unsafe_allow_html=True)
                            _aidx += 1

            # ── 5. Widget footer ───────────────────────────────────────────────
            st.markdown(
                '<div class="chat-footer">Secure demo · BrightSmile AI</div>',
                unsafe_allow_html=True,
            )

        # ── right: trace panel ───────────────────────────────────────────────
        if right is not None:
            with right:
                st.markdown(
                    '<div style="font-size:16px;font-weight:700;color:#0F172A;'
                    'padding-bottom:8px;border-bottom:2px solid #E2E8F0;margin-bottom:12px;">'
                    '🔍 Pipeline Trace</div>',
                    unsafe_allow_html=True,
                )

                if not st.session_state.traces:
                    st.markdown("""
                    <div style="background:white;border-radius:12px;border:1px dashed #CBD5E1;
                                padding:32px;text-align:center;color:#94A3B8;">
                      <div style="font-size:32px;margin-bottom:8px;">🔍</div>
                      <div style="font-size:15.5px;font-weight:600;color:#64748B;margin-bottom:4px;">Pipeline Trace</div>
                      <div style="font-size:15px;color:#94A3B8;">Send a message to see how each<br>of the 4 stages processes it</div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    if st.session_state.mode == "Baseline (prompt-only)":
                        visible_ab = [
                            t for t in st.session_state.get("ab_traces", [])
                            if not t.get("_missing")
                        ]
                        t = visible_ab[-1] if visible_ab else {"mode": "baseline"}
                    else:
                        t = st.session_state.traces[-1]
                    mode = t["mode"]

                    # Mode + cost summary
                    strategy = t.get("cot_strategy") or (t.get("cot") or {}).get("D_strategy")
                    _lat = t.get("latency_ms", 0)
                    _cost = t.get("cost_usd", 0)
                    st.markdown(
                        f'<div style="margin-bottom:10px;">'
                        + _stat_pill("mode", mode, "#0EA5E9")
                        + _stat_pill("latency", f"{_lat:.0f}ms", "#6366F1")
                        + _stat_pill("cost", f"${_cost:.4f}", "#059669")
                        + "</div>",
                        unsafe_allow_html=True,
                    )

                    if mode == "baseline":
                        st.info(
                            "Baseline mode: single language-model call, no classification, retrieval, or strategy-reasoning stages. "
                            "No trace to display.",
                            icon="ℹ️",
                        )
                        with st.expander("System prompt"):
                            st.code(baseline_runner.BASELINE_SYSTEM_PROMPT, language="text")
                    else:
                        cls = t.get("classification") or {}
                        cot = t.get("cot") or {}

                        # ── Plain-English turn summary ────────────────────────
                        _pe_emotion  = cls.get("emotion", "neutral")
                        _pe_strategy = (cot.get("D_strategy") or "")
                        _pe_sections = [r["section"] for r in t.get("retrieved", []) if r.get("score", 0) > 0.3]
                        _EMOTION_VERB = {
                            "frustrated": "detected frustration → led with empathy",
                            "hesitant":   "detected hesitation → acknowledged concern, no hard sell",
                            "positive":   "detected enthusiasm → answered directly",
                            "neutral":    "detected neutral intent → answered the question",
                            "urgent":     "detected urgency → gave a fast, clear answer",
                        }
                        _STRAT_VERB = {
                            "answer_directly":        "answered directly",
                            "acknowledge_and_inform": "acknowledged concern, then informed",
                            "build_trust_first":      "built trust first",
                            "nudge_lead_capture":     "moved toward booking",
                            "handoff_to_human":       "escalated to human",
                            "not_yet":                "waited for clearer signal",
                        }
                        _pe_emo_txt  = _EMOTION_VERB.get(_pe_emotion, f"read emotion: {_pe_emotion}")
                        _pe_strat_txt = _STRAT_VERB.get(_pe_strategy, _pe_strategy)
                        _pe_kb_txt   = (f"Used clinic knowledge: **{', '.join(_pe_sections[:2])}**"
                                        if _pe_sections else "No matching clinic knowledge section (low confidence)")
                        st.markdown(
                            f'<div style="background:#F8FAFC;border:1px solid #E2E8F0;'
                            f'border-left:3px solid #0EA5E9;border-radius:8px;'
                            f'padding:10px 14px;margin-bottom:12px;font-size:15px;color:#334155;line-height:1.8;">'
                            f'<b style="color:#0EA5E9;">This turn:</b> '
                            f'① {_pe_emo_txt} &nbsp;→&nbsp; '
                            f'② {_pe_kb_txt} &nbsp;→&nbsp; '
                            f'③ {_pe_strat_txt}'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

                        # Stage 1
                        with st.expander("**Stage 1 — Emotion & Intent**", expanded=True):
                            if cls:
                                emotion = cls.get("emotion", "")
                                intent = cls.get("intent", "")
                                conf = cls.get("confidence", 0)
                                intensity = cls.get("intensity", 1)

                                c1, c2 = st.columns(2)
                                with c1:
                                    st.markdown(
                                        f'<div style="text-align:center;">'
                                        f'{_emotion_badge(emotion, intensity)}'
                                        f'</div>',
                                        unsafe_allow_html=True,
                                    )
                                with c2:
                                    st.markdown(
                                        f'<div style="font-size:15px;color:#475569;">'
                                        f'Intent: <b>{intent}</b><br>'
                                        f'Confidence: <b>{conf:.0%}</b></div>',
                                        unsafe_allow_html=True,
                                    )
                                st.progress(int(conf * 100))

                        # Stage 2
                        with st.expander(f"**Stage 2 — Retrieved Knowledge** (top {config.TOP_K})", expanded=True):
                            for r in t.get("retrieved", []):
                                score = r["score"]
                                bar_color = "#10B981" if score > 0.5 else "#F59E0B" if score > 0.35 else "#EF4444"
                                st.markdown(
                                    f'<div style="display:flex;align-items:center;gap:8px;'
                                    f'margin-bottom:4px;font-size:15px;">'
                                    f'<div style="background:{bar_color};color:white;border-radius:6px;'
                                    f'padding:1px 7px;font-weight:700;white-space:nowrap;">'
                                    f'{score:.3f}</div>'
                                    f'<div style="color:#374151;font-weight:500;">{r["section"]}</div>'
                                    f'</div>',
                                    unsafe_allow_html=True,
                                )
                                with st.expander(f"↳ {r['section']}", expanded=False):
                                    st.caption(r["text"][:500] + ("…" if len(r["text"]) > 500 else ""))

                        # Stage 3
                        with st.expander("**Stage 3 — Strategy Reasoning**", expanded=True):
                            if cot:
                                st.markdown(
                                    f'<div style="margin-bottom:8px;">'
                                    f'{_strategy_badge(cot.get("D_strategy"))}'
                                    f'</div>',
                                    unsafe_allow_html=True,
                                )
                                for k, label in [
                                    ("A_emotional_state", "🧠 Emotional read"),
                                    ("B_buying_stage",    "🛒 Buying stage"),
                                    ("E_tone",            "🎙️ Tone"),
                                ]:
                                    val = cot.get(k, "")
                                    if val:
                                        st.markdown(
                                            f'<div style="font-size:15px;color:#475569;margin-bottom:4px;">'
                                            f'<b>{label}:</b> {val}</div>',
                                            unsafe_allow_html=True,
                                        )
                                c_suf = cot.get("C_knowledge_sufficient", {})
                                if isinstance(c_suf, dict):
                                    icon = "✅" if c_suf.get("value") else "⚠️"
                                    st.markdown(
                                        f'<div style="font-size:15px;color:#475569;">'
                                        f'<b>📚 Clinic knowledge sufficient:</b> {icon} {c_suf.get("reason","")}</div>',
                                        unsafe_allow_html=True,
                                    )
                                overrides = cot.get("overrides_applied", [])
                                if overrides:
                                    for o in overrides:
                                        st.warning(f"🔒 Override: {o}", icon="⚠️")

                        # ── Pillar A — Emotion trajectory ─────────────────────
                        emo_history = t.get("emotion_history") or []
                        emo_acc = t.get("emotion_accumulated", 0)
                        if emo_history:
                            with st.expander("**🎢 Emotion Trajectory** (Pillar A — multi-turn)", expanded=False):
                                turns = [e.get("turn", i + 1) for i, e in enumerate(emo_history)]
                                scores = [e.get("score", 0.0) for e in emo_history]
                                running = []
                                tot = 0.0
                                for s in scores:
                                    tot += s
                                    running.append(round(tot, 3))
                                fig_traj = go.Figure()
                                fig_traj.add_hline(y=0, line_dash="dot", line_color="#94A3B8", opacity=0.5)
                                fig_traj.add_trace(go.Scatter(
                                    x=turns, y=scores, mode="lines+markers",
                                    name="per-turn", line=dict(color="#94A3B8", width=1.5, dash="dot"),
                                    marker=dict(size=8, color="#94A3B8"),
                                    hovertemplate="turn %{x}: %{y:+.2f}<extra></extra>",
                                ))
                                fig_traj.add_trace(go.Scatter(
                                    x=turns, y=running, mode="lines+markers",
                                    name="accumulated", line=dict(color="#0EA5E9", width=2.5),
                                    marker=dict(size=10, color="#0EA5E9", line=dict(color="white", width=2)),
                                    fill="tozeroy", fillcolor="rgba(14,165,233,0.1)",
                                    hovertemplate="turn %{x}: %{y:+.2f}<extra></extra>",
                                ))
                                fig_traj.update_layout(
                                    height=200,
                                    margin=dict(l=20, r=20, t=10, b=30),
                                    plot_bgcolor="white", paper_bgcolor="white",
                                    xaxis=dict(title="Turn", tickmode="linear", tick0=1, dtick=1, tickfont=dict(size=10)),
                                    yaxis=dict(title="Valence", range=[-2.5, 2.5], gridcolor="#F1F5F9", zeroline=False),
                                    legend=dict(orientation="h", y=1.15, x=0, font=dict(size=10)),
                                )
                                st.plotly_chart(fig_traj, width="stretch")
                                trend = "recovering" if (running[-1] > running[0] and running[0] < 0) \
                                    else ("declining" if running[-1] < running[0] else "stable")
                                st.caption(f"Accumulated valence: **{emo_acc:+.2f}** · Trend: **{trend}**")

                        # ── Pillar B — Lead-capture collector ────────────────
                        coll = t.get("collector") or {}
                        if coll:
                            with st.expander("**🎯 Lead-Capture Collector** (Pillar B)", expanded=False):
                                cf = coll.get("collected_fields", {}) or {}
                                pf = coll.get("pending_fields", []) or []
                                score = float(coll.get("score", 0))
                                ready = bool(coll.get("ready_to_capture", False))

                                bar_color = "#10B981" if ready else ("#F59E0B" if score >= 0.4 else "#94A3B8")
                                pct = int(min(100, score * 100))
                                ready_pill = ('<span style="background:#10B98120;color:#10B981;border:1px solid #10B98140;'
                                              'border-radius:100px;padding:2px 10px;font-size:14px;font-weight:700;">'
                                              '✓ READY</span>') if ready else \
                                             ('<span style="background:#F59E0B20;color:#D97706;border:1px solid #F59E0B40;'
                                              'border-radius:100px;padding:2px 10px;font-size:14px;font-weight:700;">'
                                              '◷ collecting</span>')
                                st.markdown(
                                    f'<div style="display:flex;justify-content:space-between;align-items:center;'
                                    f'margin-bottom:8px;font-size:15px;color:#475569;">'
                                    f'<div>Readiness: <b style="color:{bar_color};">{score:.2f}</b> '
                                    f'(threshold {config.COLLECTOR_READY_THRESHOLD})</div>'
                                    f'<div>{ready_pill}</div></div>'
                                    f'<div style="background:#F1F5F9;border-radius:6px;height:8px;overflow:hidden;'
                                    f'margin-bottom:10px;">'
                                    f'<div style="background:{bar_color};width:{pct}%;height:100%;'
                                    f'border-radius:6px;transition:width 0.3s;"></div></div>',
                                    unsafe_allow_html=True,
                                )
                                if cf:
                                    chips = "".join(
                                        f'<span style="background:#10B98115;color:#065F46;border:1px solid #10B98140;'
                                        f'border-radius:6px;padding:3px 8px;font-size:14px;font-weight:600;'
                                        f'margin-right:6px;margin-bottom:4px;display:inline-block;">'
                                        f'{k}: {v}</span>'
                                        for k, v in cf.items()
                                    )
                                    st.markdown(
                                        f'<div style="margin-bottom:6px;font-size:14px;color:#475569;font-weight:600;">Collected:</div>'
                                        f'<div>{chips}</div>',
                                        unsafe_allow_html=True,
                                    )
                                if pf:
                                    pf_chips = "".join(
                                        f'<span style="background:#F1F5F9;color:#64748B;border:1px dashed #CBD5E1;'
                                        f'border-radius:6px;padding:3px 8px;font-size:14px;font-weight:500;'
                                        f'margin-right:6px;margin-top:6px;display:inline-block;">{k}</span>'
                                        for k in pf
                                    )
                                    st.markdown(
                                        f'<div style="margin-top:6px;font-size:14px;color:#475569;font-weight:600;">Pending:</div>'
                                        f'<div>{pf_chips}</div>',
                                        unsafe_allow_html=True,
                                    )

                        # ── Pillar C — SOP step timeline ─────────────────────
                        sop_step = t.get("sop_step")
                        if sop_step:
                            with st.expander("**🛤️ Service Step Timeline** (Pillar C)", expanded=False):
                                from prompts.sop_template import SOP_STEPS as _SOP
                                step_dots = []
                                for s in range(1, 6):
                                    name = _SOP.get(s, {}).get("name", f"Step {s}")
                                    if s < sop_step:
                                        bg, fg, txt = "#10B981", "white", "✓"
                                    elif s == sop_step:
                                        bg, fg, txt = "#0EA5E9", "white", str(s)
                                    else:
                                        bg, fg, txt = "#E2E8F0", "#94A3B8", str(s)
                                    step_dots.append(
                                        f'<div style="flex:1;text-align:center;">'
                                        f'<div style="background:{bg};color:{fg};width:32px;height:32px;'
                                        f'border-radius:50%;display:inline-flex;align-items:center;'
                                        f'justify-content:center;font-weight:700;font-size:15.5px;'
                                        f'box-shadow:0 1px 4px rgba(0,0,0,0.08);">{txt}</div>'
                                        f'<div style="font-size:15px;color:#64748B;margin-top:4px;line-height:1.2;">{name}</div>'
                                        f'</div>'
                                    )
                                connector = (
                                    '<div style="flex:0.3;display:flex;align-items:center;'
                                    'padding-top:14px;"><div style="height:2px;background:#E2E8F0;width:100%;"></div></div>'
                                )
                                inner = connector.join(step_dots)
                                st.markdown(
                                    f'<div style="display:flex;align-items:flex-start;'
                                    f'padding:6px 0;">{inner}</div>',
                                    unsafe_allow_html=True,
                                )
                                cur_meta = _SOP.get(sop_step, {})
                                st.caption(
                                    f"Currently at **Step {sop_step} — {cur_meta.get('name','')}**: "
                                    f"{cur_meta.get('purpose','')}"
                                )

                        # Stage 4
                        with st.expander("**Stage 4 — Final Response**", expanded=True):
                            st.markdown(
                                f'<div style="background:#F0FDF4;border-left:3px solid #10B981;'
                                f'border-radius:0 8px 8px 0;padding:10px 14px;font-size:15.5px;'
                                f'color:#14532D;line-height:1.6;">'
                                f'{t.get("response","")}</div>',
                                unsafe_allow_html=True,
                            )

# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — EVALUATION DASHBOARD
# ═════════════════════════════════════════════════════════════════════════════
with tab_dash:
    if not config.EVAL_RESULTS_PATH.exists():
        st.markdown(
            '<div style="background:white;border-radius:16px;border:1px dashed #CBD5E1;'
            'padding:48px;text-align:center;max-width:500px;margin:40px auto;">'
            '<div style="font-size:48px;margin-bottom:12px;">📊</div>'
            '<div style="font-size:18px;font-weight:700;color:#0F172A;margin-bottom:8px;">No Evaluation Data Yet</div>'
            '<div style="font-size:14px;color:#64748B;margin-bottom:20px;">Run the evaluation to populate this dashboard:</div>'
            '<code style="background:#F1F5F9;padding:8px 16px;border-radius:8px;font-size:14px;">'
            'python -m evaluation.run_eval</code></div>',
            unsafe_allow_html=True,
        )
    else:
        with open(config.EVAL_RESULTS_PATH, "r") as f:
            eval_data = json.load(f)

        full_agg     = eval_data["aggregates"]["full"]
        base_agg     = eval_data["aggregates"]["baseline"]
        full_results = eval_data["full"]
        base_results = eval_data["baseline"]

        TARGETS_DISPLAY = {
            "emotion_accuracy": 0.80, "intent_accuracy": 0.80,
            "retrieval_precision_at_3": 0.85, "strategy_appropriateness": 0.75,
            "conversion_timing": 0.70, "knowledge_accuracy": 0.90,
            "avg_rubric_score": 3.5 / 5,
        }
        _PIPELINE_ONLY = {"emotion_accuracy", "intent_accuracy", "strategy_appropriateness"}

        def _norm(k: str, d: dict) -> float:
            v = d.get(k, 0)
            return v / 5 if k == "avg_rubric_score" else v

        def _human_category(category: str) -> str:
            label = category.replace("_", " ").title()
            label = label.replace(" Kb ", " Knowledge Base ")
            label = label.replace("Kb ", "Knowledge Base ")
            label = label.replace(" Kb", " Knowledge Base")
            label = label.replace("Multi Turn", "Multi-turn")
            return label

        _target_hits = sum(
            1 for k, target in TARGETS_DISPLAY.items()
            if _norm(k, full_agg) >= target
        )
        _near_misses = sum(
            1 for k, target in TARGETS_DISPLAY.items()
            if 0 < target - _norm(k, full_agg) <= 0.01
        )

        # ════════════════════════════════════════════════════════════════════
        # BLOCK 1 — Dashboard header + plain-English project summary
        # ════════════════════════════════════════════════════════════════════
        st.markdown(
            f'''
            <div class="dashboard-hero">
              <div class="dashboard-story">
                <div class="dashboard-kicker">Evaluation Dashboard</div>
                <div class="dashboard-title">Does the emotion-aware dental service agent outperform a generic chatbot?</div>
                <div class="dashboard-copy">
                  This dashboard evaluates <b>BrightSmile AI</b>, a customer-service agent for teeth-whitening inquiries.
                  The main comparison is simple: the same customer question is answered by a <b>Full Pipeline</b>
                  agent with emotion detection, clinic knowledge retrieval, and response strategy selection, and by a
                  <b>Baseline</b> prompt-only assistant with no extra product-engineering stages.
                </div>
              </div>
              <div class="dashboard-proof-grid">
                <div class="proof-tile">
                  <div class="proof-label">Test Set</div>
                  <div class="proof-value">39 cases</div>
                  <div class="proof-note">Hand-labeled dental customer-service scenarios.</div>
                </div>
                <div class="proof-tile">
                  <div class="proof-label">Main Result</div>
                  <div class="proof-value">{_target_hits}/7 targets</div>
                  <div class="proof-note">Primary evaluation goals met by the Full Pipeline.</div>
                </div>
                <div class="proof-tile">
                  <div class="proof-label">Best Lift</div>
                  <div class="proof-value">{full_agg.get("knowledge_accuracy", 0)*100:.1f}%</div>
                  <div class="proof-note">Knowledge accuracy: facts stay grounded in the clinic content.</div>
                </div>
                <div class="proof-tile">
                  <div class="proof-label">Fairness</div>
                  <div class="proof-value">Same model</div>
                  <div class="proof-note">Both systems use {config.CHAT_MODEL}; the difference is the pipeline design.</div>
                </div>
              </div>
            </div>
            ''',
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="surface-card" style="padding:12px 16px;margin:12px 0 18px;">'
            f'<div class="compare-summary-grid">'
            f'<div><div style="font-size:12px;font-weight:800;color:#64748B;letter-spacing:0.08em;">WHAT TO NOTICE FIRST</div>'
            f'<div style="font-size:26px;font-weight:900;color:#0F172A;margin-top:2px;">'
            f'Clinic facts + timing <span style="font-size:13px;color:#64748B;font-weight:650;">drive the biggest gains</span></div></div>'
            f'<div><div style="font-size:12px;font-weight:800;color:#64748B;letter-spacing:0.08em;">BOTTOM LINE</div>'
            f'<div style="font-size:14px;color:#334155;line-height:1.65;margin-top:2px;">'
            f'The Full Pipeline is not just a nicer prompt. It detects the user situation, retrieves clinic-specific facts, '
            f'and decides when to inform, reassure, or ask for booking details. '
            f'{_near_misses} metric(s) are within 1 point of target.</div></div>'
            f'</div></div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="insight-grid">'
            '<div class="insight-mini"><strong>Read this first</strong>'
            'The dashboard is organized from practical business impact to technical detail.</div>'
            '<div class="insight-mini"><strong>Main comparison</strong>'
            'Full Pipeline and Baseline use the same model; the lift comes from added workflow design.</div>'
            '<div class="insight-mini"><strong>Most important signal</strong>'
            'Look for gains in clinic facts, booking timing, and response quality before reading edge cases.</div>'
            '</div>',
            unsafe_allow_html=True,
        )

        # 3 hero "biggest wins" cards
        _wins = [
            ("🔍", "Finds the right clinic facts", "retrieval_precision_at_3",
             "Top retrieved clinic sections are relevant to the customer's question.",
             "#1D4ED8"),
            ("📚", "Knowledge Accuracy", "knowledge_accuracy",
             "Responses are judged as factually grounded in the BrightSmile Dental content.",
             "#166534"),
            ("📞", "Asks at the right time", "conversion_timing",
             "The agent avoids pushing for booking before the customer is ready.",
             "#6D28D9"),
        ]
        _wcols = st.columns(3, gap="medium")
        for _wc, (icon, name, key, why, col) in zip(_wcols, _wins):
            fv = full_agg.get(key, 0) * 100
            bv = base_agg.get(key, 0) * 100
            delta = fv - bv
            with _wc:
                st.markdown(
                    f'<div class="win-card" style="border-top:4px solid {col};">'
                    f'<div class="win-icon">{icon}</div>'
                    f'<div class="win-label">Key improvement</div>'
                    f'<div class="win-title">{name}</div>'
                    f'<div class="win-score"><strong>{fv:.0f}%</strong>'
                    f'<span>+{delta:.0f} points</span></div>'
                    f'<div class="proof-note">Baseline: <b>{bv:.0f}%</b></div>'
                    f'<div class="win-explain">{why}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        st.markdown("<div style='margin-top:28px;'></div>", unsafe_allow_html=True)

        # ════════════════════════════════════════════════════════════════════
        # BLOCK 2 — Full metric comparison (bar) + Response quality (radar)
        # ════════════════════════════════════════════════════════════════════
        st.markdown(
            '<div style="display:flex;align-items:center;gap:10px;margin-bottom:14px;">'
            '<div style="width:4px;height:22px;background:linear-gradient(180deg,#0EA5E9,#6366F1);'
            'border-radius:2px;flex-shrink:0;"></div>'
            '<div><div style="font-size:17px;font-weight:800;color:#0F172A;">'
            'All 7 Metrics — Full Pipeline vs. Baseline</div>'
            '<div style="font-size:13px;color:#64748B;">'
            'The gray Baseline bars show the prompt-only assistant. Metrics marked “not used” require pipeline stages '
            'that the Baseline does not have, such as emotion classification or strategy reasoning.'
            '</div></div></div>',
            unsafe_allow_html=True,
        )

        _bar_l = st.container()
        _bar_r = st.container()

        with _bar_l:
            metric_keys  = list(METRIC_LABELS.keys())
            targets_vals = [TARGETS_DISPLAY[k] for k in metric_keys]
            full_vals    = [_norm(k, full_agg) for k in metric_keys]
            base_vals    = [_norm(k, base_agg) for k in metric_keys]
            labels       = [METRIC_LABELS[k] for k in metric_keys]

            full_texts = [f"{v*100:.0f}%" for v in full_vals]
            base_texts = [
                "not used" if metric_keys[i] in _PIPELINE_ONLY else f"{v*100:.0f}%"
                for i, v in enumerate(base_vals)
            ]

            fig_bar = go.Figure()
            fig_bar.add_trace(go.Bar(
                name="Full Pipeline", x=labels, y=full_vals,
                marker_color="#0EA5E9", marker_line_width=0,
                text=full_texts, textposition="outside",
                textfont=dict(size=13, color="#0369A1"), cliponaxis=False,
            ))
            fig_bar.add_trace(go.Bar(
                name="Baseline",
                x=labels, y=base_vals,
                marker=dict(color=["#E2E8F0" if metric_keys[i] in _PIPELINE_ONLY
                                   else "#CBD5E1" for i in range(len(metric_keys))]),
                marker_line_width=0,
                text=base_texts, textposition="outside",
                textfont=dict(size=12, color="#94A3B8"), cliponaxis=False,
            ))
            fig_bar.add_trace(go.Scatter(
                x=labels, y=targets_vals, mode="markers+lines", name="Target",
                line=dict(color="#F59E0B", dash="dot", width=2),
                marker=dict(symbol="diamond", size=8, color="#F59E0B"),
            ))
            fig_bar.update_layout(
                barmode="group", plot_bgcolor="white", paper_bgcolor="white",
                yaxis=dict(tickformat=".0%", range=[0, 1.32], gridcolor="#F1F5F9",
                           tickfont=dict(size=12)),
                xaxis=dict(tickangle=-24, tickfont=dict(size=12)),
                legend=dict(orientation="h", yanchor="bottom", y=1.04,
                            xanchor="right", x=1, font=dict(size=13)),
                margin=dict(l=10, r=10, t=60, b=130),
                height=480,
            )
            st.plotly_chart(fig_bar, width="stretch")
            st.markdown(
                '<div class="chart-insight">'
                '<b>Quick read:</b> the Full Pipeline clears the target on most visible metrics. '
                'Its biggest advantage is on tasks that require extra product context: retrieving the right clinic content, '
                'using that content accurately, and timing the booking ask.'
                '</div>',
                unsafe_allow_html=True,
            )

            # Compact glossary
            _GLOSSARY = [
                ("Emotion Accuracy",        "Correctly labels whether the customer is frustrated, hesitant, positive, neutral, or urgent."),
                ("Intent Accuracy",         "Correctly identifies the customer's buying stage, such as browsing, comparing, interested, or ready to act."),
                ("Retrieval Precision (Top 3)", "Checks whether the three most relevant retrieved clinic-content sections actually match the question."),
                ("Strategy Appropriateness","Checks whether the agent chose the right response approach for the user's situation."),
                ("Conversion Timing",       "Checks whether the booking or contact-information request happens at the right moment."),
                ("Knowledge Accuracy",      "Confirms the answer is factually grounded in the clinic's knowledge base."),
                ("Average Rubric Score",    "Average response quality score across five dimensions on a 1–5 scale."),
            ]
            gls_html = (
                '<div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:12px;'
                'padding:14px 18px;">'
                '<div style="font-size:11px;font-weight:700;color:#94A3B8;letter-spacing:0.08em;'
                'margin-bottom:10px;">HOW TO READ THESE METRICS</div>'
                '<div style="display:grid;grid-template-columns:1fr 1fr;gap:6px 24px;">'
            )
            for mname, mdesc in _GLOSSARY:
                gls_html += (
                    f'<div style="font-size:12px;color:#334155;line-height:1.5;">'
                    f'<b style="color:#0F172A;">{mname}</b> — {mdesc}</div>'
                )
            gls_html += '</div></div>'
            st.markdown(gls_html, unsafe_allow_html=True)

        with _bar_r:
            st.markdown(
                '<div style="font-size:14px;font-weight:700;color:#0F172A;margin-bottom:4px;">'
                '⭐ Response Quality Rubric</div>'
                '<div style="font-size:12px;color:#64748B;margin-bottom:8px;">'
                'An evaluation model scored every response across five quality dimensions on a 1–5 scale. '
                'The full pipeline scores consistently higher, especially on '
                '<b>Conversion Intelligence</b>, meaning the ability to recognize the right moment to ask for booking details.'
                '</div>',
                unsafe_allow_html=True,
            )
            rubric_dims = ["helpfulness", "tone_match", "conversion_intelligence",
                           "knowledge_accuracy", "naturalness"]
            full_radar = [full_agg.get(f"rubric_{d}", 0) for d in rubric_dims]
            base_radar = [base_agg.get(f"rubric_{d}", 0) for d in rubric_dims]
            _RUBRIC_LABELS = {
                "helpfulness": "Helpfulness",
                "tone_match": "Tone Match",
                "conversion_intelligence": "Booking Timing",
                "knowledge_accuracy": "Knowledge Accuracy",
                "naturalness": "Naturalness",
            }
            labels_r   = [_RUBRIC_LABELS[d] for d in rubric_dims]

            radar_col, rubric_col = st.columns([3, 2], gap="large")
            with radar_col:
                fig_radar = go.Figure()
                fig_radar.add_trace(go.Scatterpolar(
                    r=full_radar + [full_radar[0]], theta=labels_r + [labels_r[0]],
                    fill="toself", fillcolor="rgba(14,165,233,0.15)",
                    line=dict(color="#0EA5E9", width=2.5), name="Full Pipeline",
                    hovertemplate="%{theta}: %{r:.2f}<extra>Full Pipeline</extra>",
                ))
                fig_radar.add_trace(go.Scatterpolar(
                    r=base_radar + [base_radar[0]], theta=labels_r + [labels_r[0]],
                    fill="toself", fillcolor="rgba(148,163,184,0.10)",
                    line=dict(color="#94A3B8", width=2, dash="dot"), name="Baseline",
                    hovertemplate="%{theta}: %{r:.2f}<extra>Baseline</extra>",
                ))
                fig_radar.update_layout(
                    polar=dict(
                        radialaxis=dict(visible=True, range=[0, 5],
                                        tickfont=dict(size=11), gridcolor="#E2E8F0"),
                        angularaxis=dict(tickfont=dict(size=13)),
                        bgcolor="white",
                    ),
                    plot_bgcolor="white", paper_bgcolor="white",
                    legend=dict(orientation="h", yanchor="bottom", y=-0.16,
                                xanchor="center", x=0.5, font=dict(size=13)),
                    margin=dict(l=52, r=52, t=24, b=70),
                    height=390,
                )
                st.plotly_chart(fig_radar, width="stretch")

            with rubric_col:
                st.markdown(
                    '<div class="chart-insight" style="margin-top:0;">'
                    '<b>Quick read:</b> the shape matters more than one number. '
                    'The Full Pipeline is strongest where customer-service judgment matters: tone, factual grounding, and booking timing.'
                    '</div>',
                    unsafe_allow_html=True,
                )
                # Rubric score comparison mini-table
                rub_html = (
                    '<div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:12px;'
                    'padding:14px 18px;">'
                    '<div style="display:grid;grid-template-columns:2fr 1fr 1fr;gap:6px;'
                    'font-size:11px;font-weight:700;color:#94A3B8;letter-spacing:0.05em;'
                    'margin-bottom:8px;padding-bottom:6px;border-bottom:1px solid #E2E8F0;">'
                    '<div>DIMENSION</div><div style="text-align:center;">PIPELINE</div>'
                    '<div style="text-align:center;">BASELINE</div></div>'
                )
                for d in rubric_dims:
                    fv = full_agg.get(f"rubric_{d}", 0)
                    bv = base_agg.get(f"rubric_{d}", 0)
                    better = fv >= bv
                    rub_html += (
                        f'<div style="display:grid;grid-template-columns:2fr 1fr 1fr;'
                        f'gap:6px;padding:5px 0;border-bottom:1px solid #F1F5F9;">'
                        f'<div style="font-size:12px;color:#475569;">'
                        f'{_RUBRIC_LABELS[d]}</div>'
                        f'<div style="text-align:center;font-size:13px;font-weight:700;'
                        f'color:{"#0EA5E9" if better else "#64748B"};">{fv:.2f}</div>'
                        f'<div style="text-align:center;font-size:13px;color:#94A3B8;">{bv:.2f}</div>'
                        f'</div>'
                    )
                rub_html += '</div>'
                st.markdown(rub_html, unsafe_allow_html=True)

        st.markdown("<div style='margin-top:28px;'></div>", unsafe_allow_html=True)

        # ════════════════════════════════════════════════════════════════════
        # BLOCK 3 — Strategy distribution + Per-category performance
        # ════════════════════════════════════════════════════════════════════
        st.markdown(
            '<div style="display:flex;align-items:center;gap:10px;margin-bottom:14px;">'
            '<div style="width:4px;height:22px;background:linear-gradient(180deg,#10B981,#0EA5E9);'
            'border-radius:2px;flex-shrink:0;"></div>'
            '<div><div style="font-size:17px;font-weight:800;color:#0F172A;">'
            'Pipeline Behaviour — Strategy &amp; Category Breakdown</div>'
            '<div style="font-size:13px;color:#64748B;">'
            'How the pipeline distributes response strategies across 39 cases, '
            'and which test categories it handles best.'
            '</div></div></div>',
            unsafe_allow_html=True,
        )

        col_p, col_t = st.columns([1, 2], gap="large")

        with col_p:
            strategy_counts: dict[str, int] = {}
            for r in full_results:
                s = r.get("cot_strategy") or "unknown"
                strategy_counts[s] = strategy_counts.get(s, 0) + 1

            colors_pie = [STRATEGY_META.get(s, ("", "", "#94A3B8"))[2] for s in strategy_counts]
            labels_s   = [
                f"{STRATEGY_META.get(s,('❓',s,''))[0]} {s.replace('_',' ').title()}"
                for s in strategy_counts
            ]
            fig_pie = go.Figure(go.Pie(
                labels=labels_s, values=list(strategy_counts.values()),
                hole=0.58,
                marker=dict(colors=colors_pie, line=dict(color="white", width=2.5)),
                textinfo="percent", textfont=dict(size=13),
                hovertemplate="%{label}: %{value} cases (%{percent})<extra></extra>",
            ))
            fig_pie.update_layout(
                title=dict(text="Strategy Mix", font=dict(size=15, color="#0F172A")),
                showlegend=False,
                plot_bgcolor="white", paper_bgcolor="white",
                margin=dict(l=0, r=0, t=50, b=20),
                height=300,
                annotations=[dict(
                    text=f"<b>{len(full_results)}</b><br><span style='font-size:10px'>cases</span>",
                    showarrow=False, font=dict(size=15, color="#0F172A"),
                )],
            )
            st.plotly_chart(fig_pie, width="stretch")
            strategy_legend = (
                '<div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;'
                'padding:9px 11px;margin-top:-4px;">'
            )
            for s, count in sorted(strategy_counts.items(), key=lambda item: item[1], reverse=True):
                icon, label, color = STRATEGY_META.get(s, ("", s.replace("_", " ").title(), "#94A3B8"))
                strategy_legend += (
                    f'<div style="display:flex;align-items:center;justify-content:space-between;'
                    f'gap:8px;font-size:12px;color:#475569;padding:3px 0;">'
                    f'<span><span style="display:inline-block;width:9px;height:9px;border-radius:3px;'
                    f'background:{color};margin-right:7px;"></span>{icon} {label}</span>'
                    f'<b style="color:#0F172A;">{count}</b></div>'
                )
            strategy_legend += '</div>'
            st.markdown(strategy_legend, unsafe_allow_html=True)
            top_strategy = max(strategy_counts, key=strategy_counts.get) if strategy_counts else "unknown"
            top_strategy_label = STRATEGY_META.get(top_strategy, ("", top_strategy.replace("_", " ").title(), ""))[1]
            st.markdown(
                f'<div class="chart-insight">'
                f'<b>Quick read:</b> the most common strategy is <b>{top_strategy_label}</b>. '
                f'This shows whether the agent mostly informs, reassures, or moves the user toward booking.'
                f'</div>',
                unsafe_allow_html=True,
            )

        with col_t:
            from collections import defaultdict as _dd
            _cat: dict = _dd(lambda: {"scores": [], "correct": []})
            for r in full_results:
                _cat[r["category"]]["scores"].append(r["metrics"]["avg_rubric_score"])
                _cat[r["category"]]["correct"].append(r["metrics"]["strategy_appropriateness"])

            _cats    = sorted(_cat, key=lambda c: sum(_cat[c]["scores"]) / len(_cat[c]["scores"]))
            _avg     = [sum(_cat[c]["scores"]) / len(_cat[c]["scores"]) for c in _cats]
            _crr     = [sum(_cat[c]["correct"]) / len(_cat[c]["correct"]) for c in _cats]
            _bar_col = ["#10B981" if r >= 0.8 else ("#F59E0B" if r >= 0.5 else "#EF4444") for r in _crr]
            _clabels = [_human_category(c) for c in _cats]

            fig_cat = go.Figure()
            fig_cat.add_trace(go.Bar(
                y=_clabels, x=_avg, orientation="h",
                marker=dict(color=_bar_col, line=dict(color="white", width=1)),
                text=[f"{s:.2f}" for s in _avg],
                textposition="outside", textfont=dict(size=13), cliponaxis=False,
                customdata=[[f"{r*100:.0f}%"] for r in _crr],
                hovertemplate=(
                    "<b>%{y}</b><br>Average rubric score: %{x:.2f}/5<br>"
                    "Strategy correct: %{customdata[0]}<extra></extra>"
                ),
            ))
            fig_cat.add_vline(
                x=3.5, line_dash="dot", line_color="#F59E0B", line_width=2,
                annotation_text="Target 3.5", annotation_font_size=13,
                annotation_position="top right",
            )
            fig_cat.update_layout(
                title=dict(
                    text="Average Rubric Score per Test Category  "
                         "<span style='color:#10B981;font-size:12px;'>■ ≥80% strategy correct</span>  "
                         "<span style='color:#F59E0B;font-size:12px;'>■ 50–80%</span>  "
                         "<span style='color:#EF4444;font-size:12px;'>■ &lt;50%</span>",
                    font=dict(size=14, color="#0F172A"),
                ),
                plot_bgcolor="white", paper_bgcolor="white",
                xaxis=dict(range=[0, 6.2], gridcolor="#F1F5F9",
                           tickfont=dict(size=12), title="Average rubric score (out of 5)"),
                yaxis=dict(tickfont=dict(size=12)),
                margin=dict(l=10, r=80, t=60, b=40),
                height=max(360, 26 * len(_cats) + 100),
            )
            st.plotly_chart(fig_cat, width="stretch")
            strongest_idx = max(range(len(_avg)), key=lambda i: _avg[i]) if _avg else 0
            weakest_idx = min(range(len(_avg)), key=lambda i: _avg[i]) if _avg else 0
            st.markdown(
                f'<div class="chart-insight">'
                f'<b>Quick read:</b> strongest category is <b>{_clabels[strongest_idx]}</b> '
                f'({_avg[strongest_idx]:.2f}/5). The lowest category is <b>{_clabels[weakest_idx]}</b> '
                f'({_avg[weakest_idx]:.2f}/5), which is the best place to inspect future improvements.'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown("<div style='margin-top:10px;'></div>", unsafe_allow_html=True)

        # ════════════════════════════════════════════════════════════════════
        # BLOCK 4 — Academic detail (all collapsed by default)
        # ════════════════════════════════════════════════════════════════════
        st.markdown(
            '<div style="font-size:13px;font-weight:600;color:#94A3B8;'
            'letter-spacing:0.06em;margin:8px 0 4px;">🔬 ACADEMIC DETAIL</div>',
            unsafe_allow_html=True,
        )

        def _build_confusion_matrix(results, gold_key, pred_key, labels):
            idx = {l: i for i, l in enumerate(labels)}
            m   = [[0]*len(labels) for _ in labels]
            for r in results:
                g, p = r.get(gold_key), r.get(pred_key)
                if g in idx and p in idx:
                    m[idx[g]][idx[p]] += 1
            return m

        emotion_labels = ["positive", "neutral", "hesitant", "frustrated", "urgent"]
        intent_labels  = ["browsing", "comparing", "interested", "ready_to_act"]

        with st.expander("🧩 Confusion Matrices — Emotion & Intent Classification"):
            st.markdown(
                '<div style="font-size:13px;color:#475569;margin-bottom:12px;">'
                'Diagonal cells = correct predictions. Off-diagonal = where the model confused one class with another. '
                'Emotion 79.5% accuracy — main confusion: <b>neutral ↔ hesitant</b>. '
                'Intent 82.1% — main confusion: <b>comparing ↔ interested</b>.'
                '</div>',
                unsafe_allow_html=True,
            )
            _cm_l, _cm_r = st.columns(2)
            with _cm_l:
                em_m = _build_confusion_matrix(full_results, "gold_emotion", "pred_emotion", emotion_labels)
                fig_em = go.Figure(go.Heatmap(
                    z=em_m, x=emotion_labels, y=emotion_labels,
                    colorscale=[[0,"#EFF6FF"],[0.5,"rgba(14,165,233,0.5)"],[1,"#0EA5E9"]],
                    showscale=False,
                    text=[[str(v) for v in row] for row in em_m],
                    texttemplate="%{text}", textfont=dict(size=14, color="#0F172A"),
                    hovertemplate="Gold: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
                ))
                fig_em.update_layout(
                    title=dict(text="Emotion Confusion Matrix", font=dict(size=14, color="#0F172A")),
                    xaxis=dict(title="Predicted", tickfont=dict(size=12), side="bottom"),
                    yaxis=dict(title="Gold", tickfont=dict(size=12), autorange="reversed"),
                    plot_bgcolor="white", paper_bgcolor="white",
                    margin=dict(l=10, r=10, t=50, b=80), height=330,
                )
                st.plotly_chart(fig_em, width="stretch")
            with _cm_r:
                in_m = _build_confusion_matrix(full_results, "gold_intent", "pred_intent", intent_labels)
                fig_int = go.Figure(go.Heatmap(
                    z=in_m, x=intent_labels, y=intent_labels,
                    colorscale=[[0,"#F0FDF4"],[0.5,"rgba(16,185,129,0.5)"],[1,"#10B981"]],
                    showscale=False,
                    text=[[str(v) for v in row] for row in in_m],
                    texttemplate="%{text}", textfont=dict(size=14, color="#0F172A"),
                    hovertemplate="Gold: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
                ))
                fig_int.update_layout(
                    title=dict(text="Intent Confusion Matrix", font=dict(size=14, color="#0F172A")),
                    xaxis=dict(title="Predicted", tickfont=dict(size=12), tickangle=-15, side="bottom"),
                    yaxis=dict(title="Gold", tickfont=dict(size=12), autorange="reversed"),
                    plot_bgcolor="white", paper_bgcolor="white",
                    margin=dict(l=10, r=10, t=50, b=80), height=330,
                )
                st.plotly_chart(fig_int, width="stretch")

        import math as _math
        pillar_keys = ["collector_accuracy", "sop_step_accuracy", "emotion_trajectory_corr"]
        pillar_descs = {
            "collector_accuracy":      ("🎯 Lead Collector Accuracy", "Pillar B — overlap between extracted contact fields and gold labels"),
            "sop_step_accuracy":       ("🛤️ Service Step Accuracy",   "Pillar C — predicted service step matches gold labels across 39 cases"),
            "emotion_trajectory_corr": ("🎢 Emotion Trajectory Correlation", "Pillar A — correlation between predicted and gold emotion trajectory"),
        }
        pillar_vals: dict[str, list[float]] = {k: [] for k in pillar_keys}
        for r in full_results:
            for k in pillar_keys:
                v = r.get("metrics", {}).get(k)
                if v is not None and not (isinstance(v, float) and _math.isnan(v)):
                    pillar_vals[k].append(float(v))

        if any(pillar_vals.values()):
            with st.expander("🏛️ Pillar Metrics — Lead Collector · Service Step · Emotion Trajectory"):
                st.markdown(
                    '<div style="font-size:13px;color:#475569;margin-bottom:12px;">'
                    'These metrics evaluate the three structural pillars added on top of the base pipeline. '
                    'Each requires gold labels in the test set that are only present in the 39 structured cases.'
                    '</div>',
                    unsafe_allow_html=True,
                )
                _pcols = st.columns(3)
                for col, k in zip(_pcols, pillar_keys):
                    lbl, desc = pillar_descs[k]
                    vals = pillar_vals.get(k) or []
                    with col:
                        if not vals:
                            st.metric(lbl, "n/a")
                        else:
                            avg = sum(vals) / len(vals)
                            disp = (f"{avg:+.3f}" if k == "emotion_trajectory_corr"
                                    else f"{avg*100:.1f}%" if k == "sop_step_accuracy"
                                    else f"{avg:.3f}")
                            st.metric(lbl, disp, help=desc)

        multi_turn = [r for r in full_results if r.get("is_multi_turn")]
        if multi_turn:
            with st.expander("🎢 Multi-turn Emotion Trajectories (predicted vs. gold)"):
                st.markdown(
                    '<div style="font-size:13px;color:#475569;margin-bottom:12px;">'
                    'Solid lines = pipeline prediction. Dotted lines = gold trajectory. '
                    'Accumulated valence below 0 = net-negative emotion state across the conversation.'
                    '</div>',
                    unsafe_allow_html=True,
                )
                fig_mt = go.Figure()
                for r in multi_turn:
                    pred = r.get("pred_emotion_trajectory") or []
                    gold = r.get("gold_emotion_trajectory") or []
                    if pred:
                        fig_mt.add_trace(go.Scatter(
                            x=list(range(1, len(pred)+1)), y=pred, mode="lines+markers",
                            name=f"{r['case_id']} (pred)", line=dict(width=2.5),
                            hovertemplate=f"{r['case_id']} · turn %{{x}}: %{{y:+.2f}}<extra>pred</extra>",
                        ))
                    if gold:
                        fig_mt.add_trace(go.Scatter(
                            x=list(range(1, len(gold)+1)), y=gold, mode="lines",
                            name=f"{r['case_id']} (gold)", line=dict(width=1.5, dash="dot"),
                            opacity=0.6,
                            hovertemplate=f"{r['case_id']} · turn %{{x}}: %{{y:+.2f}}<extra>gold</extra>",
                        ))
                fig_mt.add_hline(y=0, line_dash="dot", line_color="#94A3B8", opacity=0.4)
                fig_mt.update_layout(
                    height=360,
                    xaxis=dict(title="Conversation Turn", tickmode="linear", tick0=1, dtick=1,
                               tickfont=dict(size=12)),
                    yaxis=dict(title="Accumulated Valence", gridcolor="#F1F5F9",
                               tickfont=dict(size=12)),
                    plot_bgcolor="white", paper_bgcolor="white",
                    legend=dict(orientation="v", x=1.02, y=1, font=dict(size=12)),
                    margin=dict(l=20, r=160, t=20, b=40),
                )
                st.plotly_chart(fig_mt, width="stretch")

        chunking_path = config.DATA_DIR / "chunking_comparison.json"
        if chunking_path.exists():
            with st.expander("📐 Knowledge Chunking Strategy — Section-based vs. Fixed-window"):
                with open(chunking_path, "r") as _f:
                    chunk_cmp = json.load(_f)
                sec_data = chunk_cmp["section_based"]
                fw_data  = chunk_cmp["fixed_window"]
                cats = sorted({r["category"] for r in sec_data["per_case"]})
                sec_by = {c: [] for c in cats}
                fw_by  = {c: [] for c in cats}
                for r in sec_data["per_case"]: sec_by[r["category"]].append(r["precision_at_3"])
                for r in fw_data["per_case"]:  fw_by[r["category"]].append(r["precision_at_3"])
                sec_avgs = [sum(sec_by[c])/len(sec_by[c]) for c in cats]
                fw_avgs  = [sum(fw_by[c])/len(fw_by[c])   for c in cats]
                fig_cmp = go.Figure()
                fig_cmp.add_trace(go.Bar(
                    name=f"Section-based ({chunk_cmp['section_chunk_count']} chunks)",
                    x=[_human_category(c) for c in cats], y=sec_avgs, marker_color="#0EA5E9",
                    text=[f"{v:.2f}" for v in sec_avgs], textposition="outside", cliponaxis=False,
                ))
                fig_cmp.add_trace(go.Bar(
                    name=f"Fixed-window ({chunk_cmp['fixed_window_chunk_count']} chunks)",
                    x=[_human_category(c) for c in cats], y=fw_avgs, marker_color="#7C3AED",
                    text=[f"{v:.2f}" for v in fw_avgs], textposition="outside", cliponaxis=False,
                ))
                fig_cmp.update_layout(
                    barmode="group",
                    yaxis=dict(title="Retrieval precision among top 3 sections", range=[0, 1.25], gridcolor="#F1F5F9",
                               tickfont=dict(size=12)),
                    xaxis=dict(tickangle=-20, tickfont=dict(size=12)),
                    plot_bgcolor="white", paper_bgcolor="white",
                    legend=dict(orientation="h", y=1.12, x=0, font=dict(size=13)),
                    margin=dict(l=20, r=20, t=60, b=60), height=340,
                )
                st.plotly_chart(fig_cmp, width="stretch")
                _cs, _cf = st.columns(2)
                _cs.metric("Section-based average top-3 precision", f"{sec_data['avg_precision_at_3']:.3f}")
                _cf.metric("Fixed-window average top-3 precision", f"{fw_data['avg_precision_at_3']:.3f}",
                           delta=f"{fw_data['avg_precision_at_3']-sec_data['avg_precision_at_3']:+.3f}")

        if config.KB_GAP_RESULTS_PATH.exists():
            with st.expander("🧩 Knowledge Base Gap Detection (Pillar D)"):
                with open(config.KB_GAP_RESULTS_PATH, "r", encoding="utf-8") as _f:
                    gap_data = json.load(_f)
                clusters  = gap_data.get("clusters", [])
                covered   = gap_data.get("covered_count", 0)
                gap_count = gap_data.get("gap_count", 0)
                auto      = sum(1 for c in clusters if c.get("score", {}).get("auto_published"))
                _gk1, _gk2, _gk3, _gk4 = st.columns(4)
                _gk1.metric("Queries scanned", covered + gap_count)
                _gk2.metric("Covered by knowledge base", covered)
                _gk3.metric("Gap candidates", gap_count)
                _gk4.metric("Ready to publish", auto)
                if clusters:
                    fig_kb = go.Figure(go.Bar(
                        y=[f"{c['cluster_id']}: {c['core_intent']}" for c in clusters],
                        x=[c["frequency"] for c in clusters], orientation="h",
                        marker_color=["#10B981" if c["score"]["auto_published"] else "#F59E0B"
                                      for c in clusters],
                        text=[f"conf {c['score']['confidence']:.2f}" for c in clusters],
                        textposition="outside", cliponaxis=False,
                        hovertemplate="%{y}<br>Frequency: %{x}<extra></extra>",
                    ))
                    fig_kb.update_layout(
                        title=dict(text="Gap clusters (🟢 auto-publish  🟡 human review)",
                                   font=dict(size=14, color="#0F172A")),
                        height=max(220, 44 * len(clusters) + 80),
                        xaxis=dict(title="Question frequency", gridcolor="#F1F5F9",
                                   tickfont=dict(size=12)),
                        yaxis=dict(autorange="reversed", tickfont=dict(size=12)),
                        plot_bgcolor="white", paper_bgcolor="white",
                        margin=dict(l=20, r=100, t=50, b=40),
                    )
                    st.plotly_chart(fig_kb, width="stretch")

        with st.expander("📋 Full Per-Case Results Table"):
            rows = []
            for r in sorted(full_results, key=lambda x: x["case_id"]):
                m = r["metrics"]
                rows.append({
                    "ID": r["case_id"], "Category": _human_category(r["category"]),
                    "Gold Emotion": r.get("gold_emotion",""), "Pred Emotion": r.get("pred_emotion",""),
                    "Gold Intent":  r.get("gold_intent",""),  "Pred Intent":  r.get("pred_intent",""),
                    "Gold Strategy": r["gold_strategy"], "Predicted": r.get("cot_strategy","Not available"),
                    "Strategy ✓": "✅" if m["strategy_appropriateness"] else "❌",
                    "Average Rubric": f"{m['avg_rubric_score']:.2f}",
                    "Lead Timing": "✅" if m["conversion_timing"] else "❌",
                    "Knowledge ✓": "✅" if m["knowledge_accuracy"] else "❌",
                })
            st.dataframe(rows, width="stretch", hide_index=True)

# ═════════════════════════════════════════════════════════════════════════════
# TAB 3 — ARCHITECTURE
# ═════════════════════════════════════════════════════════════════════════════
with tab_arch:
    st.markdown("""
    <div class="how-hero">
      <div class="how-kicker">How It Works</div>
      <div class="how-title">BrightSmile AI turns one customer message into a grounded, well-timed service reply.</div>
      <div class="how-copy">
        The key idea is simple: the same language model becomes more reliable when wrapped in a clear service workflow.
        The pipeline first understands the user, then checks clinic facts, then chooses the right response strategy.
      </div>
      <div class="how-focus-line">
        <span class="how-focus-pill">Emotion-aware</span>
        <span class="how-focus-pill">Clinic-fact grounded</span>
        <span class="how-focus-pill">Booking timing aware</span>
        <span class="how-focus-pill">Human handoff when uncertain</span>
      </div>
    </div>

    <div class="professor-takeaway">
      <div class="takeaway-card primary"><strong>10-second takeaway</strong><span>Prompt-only chatbot vs. engineered customer-service pipeline.</span></div>
      <div class="takeaway-card"><strong>Core contribution</strong><span>Better workflow around the same model, not just a better prompt.</span></div>
      <div class="takeaway-card"><strong>What to inspect</strong><span>Chat demo first, then dashboard metrics across 39 cases.</span></div>
    </div>
    """, unsafe_allow_html=True)

    # ── System architecture — stage rationale + runtime path ─────────────────
    st.markdown("""
    <div class="section-heading" style="margin-top:4px;">
      <div class="section-heading-bar"></div>
      <div>
        <div class="section-title">System Architecture — 4-Stage Pipeline</div>
        <div class="section-subtitle">Each user message triggers all four stages. Every stage fixes a specific failure of the prompt-only baseline.</div>
      </div>
    </div>

    <div class="stage-flow">
      <div class="stage-card" style="--stage-color:#2563EB;--stage-bg:#EFF6FF;">
        <div class="stage-num">Stage 1 — Why?</div>
        <div class="stage-name">Emotion & Intent Classification</div>
        <div class="stage-without">Without it: the baseline treats “this is too expensive” and “I want to book now” almost the same.</div>
        <div class="stage-evidence"><b>Evidence:</b> baseline has no emotion visibility; full pipeline reaches 79.5% emotion accuracy.</div>
        <div class="stage-tech-badge">Few-shot JSON classification</div>
      </div>
      <div class="stage-card" style="--stage-color:#16A34A;--stage-bg:#F0FDF4;">
        <div class="stage-num">Stage 2 (RAG) — Why?</div>
        <div class="stage-name">Knowledge Retrieval</div>
        <div class="stage-without">Without it: the assistant may invent prices, package details, or clinic policies from model memory.</div>
        <div class="stage-evidence"><b>Evidence:</b> knowledge accuracy improves 76.9% → 94.9%; retrieval precision improves 15.4% → 87.2%.</div>
        <div class="stage-tech-badge">RAG: FAISS + embeddings</div>
      </div>
      <div class="stage-card" style="--stage-color:#7C3AED;--stage-bg:#F5F3FF;">
        <div class="stage-num">Stage 3 (CoT) — Why?</div>
        <div class="stage-name">Strategy Reasoning</div>
        <div class="stage-without">Without it: the assistant may push for booking at the wrong moment, which breaks trust with hesitant users.</div>
        <div class="stage-evidence"><b>Evidence:</b> conversion timing improves 82.1% → 94.9% across 39 cases.</div>
        <div class="stage-tech-badge">CoT: structured strategy chain</div>
      </div>
      <div class="stage-card" style="--stage-color:#D97706;--stage-bg:#FFFBEB;">
        <div class="stage-num">Stage 4 — Why?</div>
        <div class="stage-name">Final Reply Generation</div>
        <div class="stage-without">Without it: tone and length are unconstrained, so frustrated users can receive the same style as ready buyers.</div>
        <div class="stage-evidence"><b>Evidence:</b> average rubric score improves 4.40 → 4.56/5.</div>
        <div class="stage-tech-badge">Strategy-driven LLM response</div>
      </div>
    </div>

    <div class="pipeline-arrow">
      <div class="pipeline-node" style="--node-color:#64748B;--node-bg:#F8FAFC;">
        <div class="node-icon">💬</div><strong>User Message</strong>
        <span>Consumer inquiry via chat widget.</span>
      </div>
      <div class="pipeline-arrow-mark">→</div>
      <div class="pipeline-node" style="--node-color:#0EA5E9;--node-bg:#EFF6FF;">
        <div class="node-icon">🧠</div><strong>Stage 1</strong>
        <span>Emotion and intent classification<br>LLM + few-shot examples → JSON</span>
      </div>
      <div class="pipeline-arrow-mark">→</div>
      <div class="pipeline-node" style="--node-color:#10B981;--node-bg:#ECFDF5;">
        <div class="node-icon">🔍</div><strong>Stage 2</strong>
        <span>Knowledge Retrieval <b>(RAG)</b><br>FAISS + text embeddings</span>
      </div>
      <div class="pipeline-arrow-mark">→</div>
      <div class="pipeline-node" style="--node-color:#7C3AED;--node-bg:#F5F3FF;">
        <div class="node-icon">⚙️</div><strong>Stage 3</strong>
        <span>CoT Strategy Reasoning<br>5-step service workflow + guardrails</span>
      </div>
      <div class="pipeline-arrow-mark">→</div>
      <div class="pipeline-node" style="--node-color:#F59E0B;--node-bg:#FFFBEB;">
        <div class="node-icon">✍️</div><strong>Stage 4</strong>
        <span>Response generation<br>strategy-driven LLM call</span>
      </div>
      <div class="pipeline-arrow-mark">→</div>
      <div class="pipeline-node" style="--node-color:#64748B;--node-bg:#F8FAFC;">
        <div class="node-icon">📲</div><strong>Lead / Exit</strong>
        <span>Customer submits contact info or safely leaves.</span>
      </div>
    </div>

    <div class="safety-panel">
      <div class="safety-title">
        Safety Override Logic (Stage 3 — fires before final LLM output is used)
      </div>
      <div class="safety-grid">
        <div class="safety-rule"><strong>1. Low confidence</strong>Classification confidence below 0.70<br><span class="strategy-token">not_yet</span></div>
        <div class="safety-rule"><strong>2. Safety / medical keywords</strong>Clinical or emergency-adjacent request<br><span class="strategy-token">handoff_to_human</span></div>
        <div class="safety-rule"><strong>3. Price question + weak retrieval</strong>Do not invent unsupported package details<br><span class="strategy-token">handoff_to_human</span></div>
        <div class="safety-rule"><strong>4. Already asked for contact info</strong>Avoid repeating the same lead-capture ask<br><span class="strategy-token">answer_directly</span></div>
        <div class="safety-rule"><strong>5. Collector ready</strong>Enough booking fields are present<br><span class="strategy-token">nudge_lead_capture</span></div>
        <div class="safety-rule"><strong>6. Service step gate</strong>Keep strategy inside the allowed workflow step</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("Technical Runtime Details", expanded=False):
        st.markdown("""
        <div style="font-size:13px;color:#475569;line-height:1.7;">
          <b>Stage 1:</b> few-shot JSON classification for emotion and intent.<br>
          <b>Stage 2 (RAG):</b> FAISS search over embedded clinic knowledge sections.<br>
          <b>Stage 3 (CoT):</b> structured strategy reasoning with deterministic safety overrides.<br>
          <b>Stage 4:</b> final language-model response conditioned on the selected strategy and retrieved facts.
        </div>
        """, unsafe_allow_html=True)

    # ── Deployment Boundaries ────────────────────────────────────────────────
    st.markdown(
        '<div style="background:white;border:1px solid #E2E8F0;border-radius:14px;'
        'padding:20px 24px;margin:16px 0 4px;'
        'box-shadow:0 1px 3px rgba(0,0,0,0.04),0 4px 16px rgba(0,0,0,0.04);">'
        '<div style="display:flex;align-items:center;gap:8px;margin-bottom:16px;">'
        '<span style="font-size:16px;">🛡️</span>'
        '<span style="font-size:16px;font-weight:700;color:#0F172A;">Deployment Boundaries</span>'
        '<span style="font-size:14px;color:#94A3B8;font-weight:400;margin-left:4px;">'
        '— explicit trust and scope limits</span>'
        '</div>'
        '<div class="deployment-grid" style="margin-bottom:12px;">'
        '<div style="background:#F0FDF4;border:1px solid #BBF7D0;border-radius:10px;padding:14px 16px;">'
        '<div style="font-size:15.5px;font-weight:700;letter-spacing:0.07em;color:#166534;margin-bottom:10px;">✅ &nbsp;APPROPRIATE FOR</div>'
        '<div style="font-size:14px;color:#14532D;line-height:2.0;">'
        '· Appointment inquiries &amp; package pricing questions<br>'
        '· Handling frustrated or hesitant customers with empathy<br>'
        '· Guiding customers toward booking via a structured service process<br>'
        '· Answering FAQs grounded in the clinic\'s own knowledge base'
        '</div>'
        '</div>'
        '<div style="background:#FFF1F2;border:1px solid #FECDD3;border-radius:10px;padding:14px 16px;">'
        '<div style="font-size:15.5px;font-weight:700;letter-spacing:0.07em;color:#BE123C;margin-bottom:10px;">❌ &nbsp;NOT APPROPRIATE FOR</div>'
        '<div style="font-size:14px;color:#9F1239;line-height:2.0;">'
        '· Medical diagnosis, treatment advice, or clinical decisions<br>'
        '· Emergency situations — allergic reactions, severe pain, bleeding<br>'
        '· Legal disputes, refund adjudication, or formal complaints<br>'
        '· Storing or acting on personal health data (pregnancy, medication)'
        '</div>'
        '</div>'
        '</div>'
        '<div style="background:#FFFBEB;border:1px solid #FDE68A;border-radius:9px;'
        'padding:9px 14px;">'
        '<span style="font-size:15.5px;font-weight:700;letter-spacing:0.06em;color:#92400E;">🔒 AUTO-ESCALATE TO HUMAN&nbsp;&nbsp;</span>'
        '<span style="font-size:14px;color:#78350F;">'
        'Safety / medical keywords detected'
        '&nbsp;·&nbsp; Classification confidence &lt; 0.7'
        '&nbsp;·&nbsp; Price query + low knowledge-retrieval score'
        '</span>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # ── Key Design Decisions ─────────────────────────────────────────────────
    def _decision_row(rejected, chosen, chosen_color, chosen_bg, reason):
        return (
            f'<div style="display:grid;grid-template-columns:2fr 0.2fr 3fr;align-items:center;'
            f'background:#F8FAFC;border-radius:9px;padding:10px 14px;margin-bottom:6px;">'
            f'<div style="font-size:14px;color:#94A3B8;text-decoration:line-through;">{rejected}</div>'
            f'<div style="text-align:center;color:#CBD5E1;font-size:14px;">›</div>'
            f'<div style="display:flex;align-items:center;gap:9px;">'
            f'<span style="font-size:14px;font-weight:700;color:{chosen_color};background:{chosen_bg};'
            f'border-radius:6px;padding:2px 9px;white-space:nowrap;">✓ {chosen}</span>'
            f'<span style="font-size:15.5px;color:#475569;line-height:1.4;">{reason}</span>'
            f'</div></div>'
        )
    st.markdown(
        '<div style="background:white;border:1px solid #E2E8F0;border-radius:14px;'
        'padding:20px 24px;margin:12px 0 4px;'
        'box-shadow:0 1px 3px rgba(0,0,0,0.04),0 4px 16px rgba(0,0,0,0.04);">'
        '<div style="display:flex;align-items:center;gap:8px;margin-bottom:14px;">'
        '<span style="font-size:16px;">⚖️</span>'
        '<span style="font-size:16px;font-weight:700;color:#0F172A;">Key Design Decisions</span>'
        '<span style="font-size:14px;color:#94A3B8;font-weight:400;margin-left:4px;">'
        '— every choice has a concrete reason</span>'
        '</div>'
        '<div style="display:grid;grid-template-columns:2fr 0.2fr 3fr;padding:0 4px;margin-bottom:8px;">'
        '<div style="font-size:15px;font-weight:700;letter-spacing:0.07em;color:#CBD5E1;">ALTERNATIVE CONSIDERED</div>'
        '<div></div>'
        '<div style="font-size:15px;font-weight:700;letter-spacing:0.07em;color:#CBD5E1;">DECISION &amp; REASON</div>'
        '</div>'
        + _decision_row(
            "Fixed-window text chunking",
            "Section-based", "#166534", "#DCFCE7",
            'Top-3 retrieval precision <b style="color:#166534;">87.2%</b> vs 67.9% — +19 percentage points with zero added cost',
        )
        + _decision_row(
            "gpt-4o-mini as evaluation judge",
            "gpt-4o judge", "#1D4ED8", "#DBEAFE",
            'Eval quality is non-negotiable; judge cost is only <b style="color:#1D4ED8;">~15%</b> of total eval spend',
        )
        + _decision_row(
            "Fine-tuned emotion classifier",
            "Few-shot JSON mode", "#92400E", "#FEF3C7",
            'No labeled data; achieves <b style="color:#92400E;">79.5%</b> accuracy at zero fine-tuning cost',
        )
        + _decision_row(
            "LLM-only lead capture timing",
            "Rules + reasoning dual layer", "#6B21A8", "#F3E8FF",
            'LLM can hallucinate timing; rules give <b style="color:#6B21A8;">deterministic</b> safety guarantees',
        )
        + '</div>',
        unsafe_allow_html=True,
    )

    # ── Failure Analysis & Known Limits ─────────────────────────────────────
    st.markdown("""
    <div style="margin:32px 0 16px;display:flex;align-items:center;gap:10px;">
      <div style="width:3px;height:20px;background:linear-gradient(180deg,#F59E0B,#EF4444);
                  border-radius:2px;flex-shrink:0;"></div>
      <span style="font-size:15px;font-weight:800;color:#0F172A;letter-spacing:-0.2px;">
        Failure Analysis &amp; Known Limits
      </span>
      <span style="font-size:14px;color:#94A3B8;font-weight:400;">
        — grounded in the 39-case evaluation
      </span>
    </div>
    """, unsafe_allow_html=True)

    # 3 compact failure cards in a row
    _fa1, _fa2, _fa3 = st.columns(3, gap="medium")

    with _fa1:
        st.markdown("""
        <div style="background:white;border:1px solid #FED7AA;border-radius:14px;padding:18px;
                    box-shadow:0 2px 12px rgba(251,146,60,0.09);">
          <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:10px;">
            <span style="font-size:15px;font-weight:700;letter-spacing:0.07em;color:#92400E;
                         background:#FEF3C7;border-radius:100px;padding:2px 8px;">MODERATE</span>
            <span style="font-size:18px;opacity:0.8;">🧠</span>
          </div>
          <div style="font-size:15px;font-weight:700;color:#0F172A;margin-bottom:4px;">
            Stage 1 · Short-Message Misread
          </div>
          <div style="font-size:14px;color:#475569;line-height:1.6;margin-bottom:12px;">
            Terse replies like <code style="background:#FEF3C7;color:#92400E;padding:1px 4px;
            border-radius:3px;">"Fine."</code> fall outside few-shot distribution —
            model defaults to <b>neutral</b>, masking frustration at intensity 3–4.
          </div>
          <div style="margin-bottom:12px;">
            <span style="font-size:14px;font-weight:700;color:#92400E;background:#FEF3C7;
                         border-radius:7px;padding:4px 10px;display:inline-block;">
              emotion_accuracy: 79.5% &nbsp;<span style="color:#DC2626;">↓ −0.5 pp</span>
            </span>
          </div>
          <div style="display:flex;flex-direction:column;gap:5px;">
            <div style="font-size:15.5px;color:#166534;background:#F0FDF4;border:1px solid #BBF7D0;
                        border-radius:6px;padding:4px 9px;">
              ✓ confidence &lt; 0.7 → <code style="font-size:15px;">not_yet</code>, withholds action
            </div>
            <div style="font-size:15.5px;color:#92400E;background:#FFFBEB;border:1px solid #FDE68A;
                        border-radius:6px;padding:4px 9px;">
              ⚠ confident misread still passes through undetected
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    with _fa2:
        st.markdown("""
        <div style="background:white;border:1px solid #FECDD3;border-radius:14px;padding:18px;
                    box-shadow:0 2px 12px rgba(239,68,68,0.09);">
          <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:10px;">
            <span style="font-size:15px;font-weight:700;letter-spacing:0.07em;color:#BE123C;
                         background:#FFE4E6;border-radius:100px;padding:2px 8px;">MODERATE</span>
            <span style="font-size:18px;opacity:0.8;">⚙️</span>
          </div>
          <div style="font-size:15px;font-weight:700;color:#0F172A;margin-bottom:4px;">
            Stage 3 · Valence Lag (Multi-turn)
          </div>
          <div style="font-size:14px;color:#475569;line-height:1.6;margin-bottom:12px;">
            Valence accumulates without decay. After 4 frustrated turns (≈ <b>−3.2</b>),
            a positive shift adds only +0.6 — system stays in empathy mode and
            misses the conversion window.
          </div>
          <div style="margin-bottom:12px;">
            <span style="font-size:14px;font-weight:700;color:#BE123C;background:#FFE4E6;
                         border-radius:7px;padding:4px 10px;display:inline-block;">
              strategy_appropriateness: 74.4% &nbsp;<span style="color:#DC2626;">↓ −0.6 pp</span>
            </span>
          </div>
          <div style="display:flex;flex-direction:column;gap:5px;">
            <div style="font-size:15.5px;color:#166534;background:#F0FDF4;border:1px solid #BBF7D0;
                        border-radius:6px;padding:4px 9px;">
              ✓ Pillar B collector score runs independently — parallel conversion signal
            </div>
            <div style="font-size:15.5px;color:#BE123C;background:#FFF1F2;border:1px solid #FECDD3;
                        border-radius:6px;padding:4px 9px;">
              ⚠ proper fix needs exponential decay (α = 0.7); sum is currently unbounded
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    with _fa3:
        st.markdown("""
        <div style="background:white;border:1px solid #BAE6FD;border-radius:14px;padding:18px;
                    box-shadow:0 2px 12px rgba(14,165,233,0.09);">
          <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:10px;">
            <span style="font-size:15px;font-weight:700;letter-spacing:0.07em;color:#0369A1;
                         background:#E0F2FE;border-radius:100px;padding:2px 8px;">LOW IMPACT</span>
            <span style="font-size:18px;opacity:0.8;">🔍</span>
          </div>
          <div style="font-size:15px;font-weight:700;color:#0F172A;margin-bottom:4px;">
            Stage 2 · Cross-Topic Retrieval Gap
          </div>
          <div style="font-size:14px;color:#475569;line-height:1.6;margin-bottom:12px;">
            Compound questions needing both <b>Pricing</b> and <b>Results</b> chunks
            score below threshold individually — single-pass FAISS can't combine them.
          </div>
          <div style="margin-bottom:12px;">
            <span style="font-size:14px;font-weight:700;color:#0369A1;background:#E0F2FE;
                         border-radius:7px;padding:4px 10px;display:inline-block;">
              top-3 retrieval precision: 87.2% · <span style="color:#DC2626;">12.8% miss rate</span>
            </span>
          </div>
          <div style="display:flex;flex-direction:column;gap:5px;">
            <div style="font-size:15.5px;color:#166534;background:#F0FDF4;border:1px solid #BBF7D0;
                        border-radius:6px;padding:4px 9px;">
              ✓ Pillar D detects persistent misses across 50 logs, flags them for knowledge-base expansion
            </div>
            <div style="font-size:15.5px;color:#0369A1;background:#F0F9FF;border:1px solid #BAE6FD;
                        border-radius:6px;padding:4px 9px;">
              ⚠ multi-hop retrieval needs a query-decomposition layer upstream
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Design Trade-offs — single wide card ─────────────────────────────────
    st.markdown("""
    <div style="background:white;border:1px solid #E2E8F0;border-radius:14px;
                padding:18px 22px;margin:14px 0 28px;
                box-shadow:0 1px 3px rgba(0,0,0,0.04);">
      <div style="display:flex;align-items:center;gap:8px;margin-bottom:14px;">
        <div style="width:6px;height:6px;background:#6366F1;border-radius:50%;
                    box-shadow:0 0 0 2.5px rgba(99,102,241,0.22);"></div>
        <span style="font-size:15px;font-weight:700;letter-spacing:0.07em;color:#4338CA;
                     background:#EEF2FF;border-radius:100px;padding:2px 8px;">ARCHITECTURAL</span>
        <span style="font-size:15.5px;font-weight:700;color:#0F172A;margin-left:2px;">
          Intentional Design Trade-offs
        </span>
        <span style="font-size:14px;color:#94A3B8;"> — not bugs, but bounded choices</span>
      </div>
      <div class="tradeoff-grid">
        <div style="background:#F8FAFC;border-radius:9px;padding:11px 13px;">
          <div style="font-size:15.5px;font-weight:700;color:#0F172A;margin-bottom:3px;">
            🔑 Keyword overrides are brittle
          </div>
          <div style="font-size:15.5px;color:#475569;line-height:1.55;">
            Regex can't distinguish a price inquiry from a price objection.
            <span style="color:#0369A1;font-weight:600;display:block;margin-top:3px;">
              Why kept: deterministic, auditable — LLM-only cannot guarantee this.
            </span>
          </div>
        </div>
        <div style="background:#F8FAFC;border-radius:9px;padding:11px 13px;">
          <div style="font-size:15.5px;font-weight:700;color:#0F172A;margin-bottom:3px;">
            📚 Knowledge-base candidates need human sign-off
          </div>
          <div style="font-size:15.5px;color:#475569;line-height:1.55;">
            Even ≥ 0.85 confidence doesn't auto-publish to the live index.
            <span style="color:#0369A1;font-weight:600;display:block;margin-top:3px;">
              Why kept: medical-adjacent content — correctness &gt; latency.
            </span>
          </div>
        </div>
        <div style="background:#F8FAFC;border-radius:9px;padding:11px 13px;">
          <div style="font-size:15.5px;font-weight:700;color:#0F172A;margin-bottom:3px;">
            📊 Only 6 multi-turn test cases
          </div>
          <div style="font-size:15.5px;color:#475569;line-height:1.55;">
            Each costs 3× the API calls (~$0.15 per case).
            <span style="color:#0369A1;font-weight:600;display:block;margin-top:3px;">
              Why bounded: cost trade-off, not an oversight.
            </span>
          </div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Course Concepts + Strategies ─────────────────────────────────────────
    col_a, col_b = st.columns([3, 2], gap="medium")
    with col_a:
        st.markdown("""
        <div style="background:white;border-radius:12px;border:1px solid #E2E8F0;padding:18px 20px;">
          <div style="font-size:15.5px;font-weight:700;color:#0F172A;margin-bottom:12px;">
            📚 Course Concepts Integrated &nbsp;
            <span style="font-size:14px;font-weight:500;color:#94A3B8;">9 of 12</span>
          </div>
          <div style="display:flex;flex-wrap:wrap;gap:7px;">
            <span style="background:#DBEAFE;color:#1D4ED8;border-radius:7px;padding:4px 10px;font-size:15.5px;font-weight:600;">Wk 2 · Model selection</span>
            <span style="background:#DBEAFE;color:#1D4ED8;border-radius:7px;padding:4px 10px;font-size:15.5px;font-weight:600;">Wk 2 · Structured outputs</span>
            <span style="background:#DCFCE7;color:#166534;border-radius:7px;padding:4px 10px;font-size:15.5px;font-weight:600;">Wk 3 · Context engineering</span>
            <span style="background:#DCFCE7;color:#166534;border-radius:7px;padding:4px 10px;font-size:15.5px;font-weight:600;">Wk 3 · Chain-of-Thought</span>
            <span style="background:#F3E8FF;color:#6B21A8;border-radius:7px;padding:4px 10px;font-size:15.5px;font-weight:600;">Week 4 · retrieval &amp; embeddings</span>
            <span style="background:#FEF3C7;color:#92400E;border-radius:7px;padding:4px 10px;font-size:15.5px;font-weight:600;">Wk 5 · Multi-step orchestration</span>
            <span style="background:#FEE2E2;color:#991B1B;border-radius:7px;padding:4px 10px;font-size:15.5px;font-weight:600;">Wk 6 · Evaluation &amp; LLM-judge</span>
            <span style="background:#FEE2E2;color:#991B1B;border-radius:7px;padding:4px 10px;font-size:15.5px;font-weight:600;">Wk 6 · Red-teaming</span>
            <span style="background:#FEE2E2;color:#991B1B;border-radius:7px;padding:4px 10px;font-size:15.5px;font-weight:600;">Wk 6 · Governance &amp; audit</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

    with col_b:
        strategy_items = "".join(
            f'<div style="display:flex;align-items:center;gap:7px;margin-bottom:6px;">'
            f'<span style="background:{c}18;color:{c};border:1px solid {c}40;'
            f'border-radius:6px;padding:2px 9px;font-size:14px;font-weight:700;white-space:nowrap;">'
            f'{e} {l}</span></div>'
            for _, (e, l, c) in STRATEGY_META.items()
        )
        st.markdown(
            f'<div style="background:white;border-radius:12px;border:1px solid #E2E8F0;padding:18px 20px;">'
            f'<div style="font-size:15.5px;font-weight:700;color:#0F172A;margin-bottom:12px;">'
            f'🎯 6 Conversation Strategies</div>'
            f'{strategy_items}</div>',
            unsafe_allow_html=True,
        )
