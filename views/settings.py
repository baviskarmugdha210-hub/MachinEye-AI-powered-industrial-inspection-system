import streamlit as st

import config
import ui
from common import load_settings, save_settings

RESOLUTIONS = {"640 x 480 (Standard)": "640x480", "1280 x 720 (HD)": "1280x720", "1920 x 1080 (Full HD)": "1920x1080"}
FPS_OPTIONS = [15, 20, 24, 30]


def show():
    ui.header("Settings", "Inspection defaults, camera quality, model status and decision rules")
    settings = load_settings()
    defaults_tab, camera_tab, models_tab, rules_tab = st.tabs(["Defaults", "Camera", "Models", "Decision rules"])

    with defaults_tab:
        st.subheader("Inspection defaults")
        confidence = st.slider(
            "Detection confidence", 0.10, 0.95, float(settings["confidence"]), 0.05,
            help="Detections scoring below this are ignored. Raise it to cut false detections, lower it to catch more parts.")
        save_images = st.toggle(
            "Keep inspection images", value=bool(settings["save_images"]),
            help="Store the original and annotated image with each saved record.")
        if st.button("Save defaults", type="primary"):
            save_settings({**settings, "confidence": confidence, "save_images": save_images})
            st.success("Defaults saved.")

    with camera_tab:
        st.subheader("Live tracking camera")
        st.caption("Applied when the browser starts the live stream. The camera may negotiate a lower quality.")
        labels = list(RESOLUTIONS)
        current = next((k for k, v in RESOLUTIONS.items() if v == settings["camera_resolution"]), labels[1])
        resolution = st.selectbox("Resolution", labels, index=labels.index(current))
        fps = int(settings["camera_fps"])
        fps = st.selectbox("Frame rate", FPS_OPTIONS, index=FPS_OPTIONS.index(fps) if fps in FPS_OPTIONS else 1,
                           format_func=lambda v: f"{v} FPS")
        if st.button("Save camera settings", type="primary"):
            save_settings({**settings, "camera_resolution": RESOLUTIONS[resolution], "camera_fps": fps})
            st.success("Saved. Restart live tracking to apply it.")

    with models_tab:
        st.subheader("Model status")
        for name, ready in config.model_status().items():
            with st.container(border=True):
                left, right = st.columns([4, 1])
                left.markdown(f"**{name}**")
                right.markdown(
                    ui.badge("Ready" if ready else "Not installed",
                             ui.STATUS_COLORS["Accepted"] if ready else ui.STATUS_COLORS["Review Required"]),
                    unsafe_allow_html=True)
        st.caption("Anomaly screening also needs a calibrated limit. Set it under Calibration & Standards.")

    with rules_tab:
        st.subheader("How a result is decided")
        st.markdown(
            "- **Reject** when any detected part is flagged. The defect type (rust, scratch or broken) "
            "and the reason are shown for every flagged part.\n"
            "- **Accept** only when every detected part was screened and nothing was flagged.\n"
            "- **Review required** when a part could not be screened, for example because its model "
            "is missing or its limit is not calibrated yet."
        )
        st.info("Findings are screening signals. A trained inspector should confirm every rejection.")
