import importlib
import os

import streamlit as st

import ui
from config import ASSET_DIR

st.set_page_config(
    page_title=f"{ui.BRAND} | {ui.TAGLINE}",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

with open(os.path.join(ASSET_DIR, "style.css"), encoding="utf-8") as file:
    st.markdown(f"<style>{file.read()}</style>", unsafe_allow_html=True)

PAGES = {
    "Overview": "dashboard",
    "AI Inspection": "live_scan",
    "Inspection History": "history",
    "Image Gallery": "gallery",
    "Quality Analytics": "analytics",
    "Calibration & Standards": "calibration",
    "Reports": "reports",
    "Settings": "settings",
}

with st.sidebar:
    st.markdown(
        f'<div class="brand"><div class="brand-mark">ME</div><div>'
        f'<div class="brand-name">{ui.BRAND}</div><div class="brand-tag">{ui.TAGLINE}</div>'
        '</div></div><div class="nav-label">WORKSPACE</div>',
        unsafe_allow_html=True,
    )
    page = st.radio("Navigation", list(PAGES), label_visibility="collapsed", key="navigation")

st.markdown(
    f'<div class="topbar"><div class="topbar-title">{ui.BRAND.upper()} &nbsp;/&nbsp; {page.upper()}</div>'
    '<div class="topbar-status">&#9679; ONLINE</div></div>',
    unsafe_allow_html=True,
)

importlib.import_module(f"views.{PAGES[page]}").show()
