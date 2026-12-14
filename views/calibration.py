import os

import pandas as pd
import streamlit as st
from PIL import Image

import config
import ui
from common import anomaly_limit, load_calibration, save_calibration

DEFAULT_DIR = os.path.join(config.ASSET_DIR, "golden_samples")
CUSTOM_DIR = os.path.join(config.DATA_DIR, "golden_samples")
SCREENED = ["Nut", "Bolt", "Bearing"]


def reference_image(component, entry):
    custom = entry.get("reference_image")
    if custom:
        full = os.path.join(config.BASE_DIR, custom)
        if os.path.isfile(full):
            return full, True
    default = os.path.join(DEFAULT_DIR, f"{component.lower()}.jpg")
    return (default, False) if os.path.isfile(default) else (None, False)


def limit_status(component, entry):
    if config.anomaly_model_path(component) is None:
        return "No model installed"
    saved = entry.get("anomaly_limit")
    if saved:
        return f"Calibrated ({saved['samples']} samples, limit {saved['limit']:.3f})"
    factory = anomaly_limit(component)
    return f"Factory limit {factory:.3f}" if factory else "Not calibrated"


def samples_tab(data):
    component = st.selectbox("Component", config.COMPONENTS)
    entry = data.get(component, {})
    path, custom = reference_image(component, entry)

    left, right = st.columns([1, 1])
    with left:
        if path:
            st.image(path, caption=f"{component} reference" + (" (your image)" if custom else " (default illustration)"),
                     width="stretch")
        else:
            st.warning("No reference image is available.")
        if entry.get("updated_at"):
            st.caption(f"Last updated {entry['updated_at']}")

    with right:
        st.markdown("**Replace the reference**")
        st.caption("Use a photo of a verified good part, taken the way you normally inspect. "
                   "The default image is an illustration, so replacing it with a real photo is recommended.")
        upload = st.file_uploader(f"Approved {component.lower()} image", type=["jpg", "jpeg", "png"],
                                  key=f"ref_{component}")
        notes = st.text_area("Notes", value=entry.get("notes", ""), max_chars=500,
                             placeholder="Optional: describe the approved condition")
        if st.button("Save reference", type="primary"):
            relative = entry.get("reference_image", "")
            if upload is not None:
                os.makedirs(CUSTOM_DIR, exist_ok=True)
                target = os.path.join(CUSTOM_DIR, f"{component.lower()}_reference.png")
                Image.open(upload).convert("RGB").save(target, format="PNG")
                relative = os.path.relpath(target, config.BASE_DIR)
            data[component] = {**entry, "reference_image": relative, "notes": notes.strip(),
                               "updated_at": pd.Timestamp.now().strftime("%d %b %Y, %H:%M")}
            save_calibration(data)
            st.success(f"{component} reference saved.")
            st.rerun()


def limits_tab(data):
    st.markdown(
        "Nut, bolt and bearing screening compares each part with what a normal part looks like. "
        "The **limit** is how different a part may be before it is flagged. It depends on your camera, "
        "lighting and background, so set it from photos of parts you know are good."
    )
    st.caption("Upload at least 5 photos of good parts (one part per photo is best). "
               "If good parts get flagged, calibrate again with more photos.")

    component = st.selectbox("Component to calibrate", SCREENED)
    entry = data.get(component, {})
    st.write(f"Current status: **{limit_status(component, entry)}**")

    files = st.file_uploader(f"Photos of good {component.lower()}s", type=["jpg", "jpeg", "png"],
                             accept_multiple_files=True, key=f"limit_{component}")

    if st.button("Calibrate limit", type="primary", disabled=not files):
        import inspection
        with st.spinner("Scoring the good samples..."):
            try:
                images = [Image.open(f).convert("RGB") for f in files]
                result = inspection.calibrate_limit(component.lower(), images)
            except Exception as error:
                st.error(f"Calibration failed: {error}")
                return
        data[component] = {**entry, "anomaly_limit": result}
        save_calibration(data)
        st.success(f"Limit set to {result['limit']:.3f} from {result['samples']} of {len(files)} photos.")
        if result["samples"] < len(files):
            st.caption("Photos where the part was not detected were skipped.")
        st.rerun()

    st.divider()
    rows = [{"Component": c, "Screening": limit_status(c, data.get(c, {}))} for c in SCREENED]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def show():
    ui.header("Calibration & Standards", "Reference samples and anomaly limits for your inspection setup")
    data = load_calibration()
    samples, limits = st.tabs(["Reference samples", "Anomaly limits"])
    with samples:
        samples_tab(data)
    with limits:
        limits_tab(data)
