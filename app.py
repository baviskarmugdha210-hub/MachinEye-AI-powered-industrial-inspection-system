"""# Project Name : MachinEye – Smart Machine-Part Inspection System
# Project Type : AI-Powered Industrial Inspection Platform
# Company      : Crevavi Technologies
# Author       : Mugdha Sunil Baviskar
# Date         : 10-12-2026
# Technologies : Python, Streamlit, PyTorch, YOLO, OpenCV, ResNet18, Pandas, NumPy, PIL
# Description  : Detects and inspects mechanical components such as Bearings, Bolts, Gears, and Nuts using AI-based object detection
and anomaly detection to identify defects, classify inspection results, and maintain inspection records and reports."""

import importlib     # Import importlib to dynamically load the selected page module.

import os     # Import os to handle file paths and directories.

import streamlit as st    # Import Streamlit to build the web application interface.

import ui     # Import the UI configuration containing application branding details.

from config import ASSET_DIR    # Import the directory path where application assets are stored.

# Configure the Streamlit page title, icon, layout, and sidebar state.
st.set_page_config(
    page_title=f"{ui.BRAND} | {ui.TAGLINE}",  # Set the browser tab title.
    page_icon="🔎",                           # Set the application icon.
    layout="wide",                            # Use the full browser width.
    initial_sidebar_state="expanded",         # Keep the sidebar expanded initially.
)

# Load the external CSS file and apply custom styling to the application.
with open(os.path.join(ASSET_DIR, "style.css"), encoding="utf-8") as file:
    st.markdown(f"<style>{file.read()}</style>", unsafe_allow_html=True)

# Define the application navigation menu and its corresponding page modules.
PAGES = {
    "Overview": "dashboard",                         # Main application dashboard.
    "AI Inspection": "live_scan",                    # AI-powered component inspection.
    "Inspection History": "history",                 # Previously recorded inspections.
    "Image Gallery": "gallery",                      # Stored inspection images.
    "Quality Analytics": "analytics",                # Inspection statistics and trends.
    "Calibration & Standards": "calibration",        # Calibration and quality standards.
    "Reports": "reports",                            # Inspection reports.
    "Settings": "settings",                          # Application configuration.
}

# Create the sidebar containing application branding and navigation.
with st.sidebar:

    # Display the application logo, name, tagline, and navigation heading.
    st.markdown(
        f'<div class="brand"><div class="brand-mark">ME</div><div>'
        f'<div class="brand-name">{ui.BRAND}</div><div class="brand-tag">{ui.TAGLINE}</div>'
        '</div></div><div class="nav-label">WORKSPACE</div>',
        unsafe_allow_html=True,  # Allow custom HTML and CSS styling.
    )

    # Display navigation options and store the currently selected page.
    page = st.radio(
        "Navigation",
        list(PAGES),                    # Generate options from the PAGES dictionary.
        label_visibility="collapsed",   # Hide the default radio button label.
        key="navigation",               # Assign a unique Streamlit widget key.
    )

# Display the top navigation bar with the application name and selected page.
st.markdown(
    f'<div class="topbar"><div class="topbar-title">{ui.BRAND.upper()} &nbsp;/&nbsp; {page.upper()}</div>'
    '<div class="topbar-status">&#9679; ONLINE</div></div>',
    unsafe_allow_html=True,  # Render the topbar using custom HTML and CSS.
)

# Dynamically import the selected page module and execute its show() function.
importlib.import_module(f"views.{PAGES[page]}").show()