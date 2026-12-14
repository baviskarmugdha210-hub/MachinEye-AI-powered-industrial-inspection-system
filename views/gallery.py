import streamlit as st

import ui
from common import load_records, get_image_path


def show():
    ui.header("Inspection Gallery", "Browse the saved images from past inspections")

    records = load_records()
    if records is None or records.empty or "Image Path" not in records.columns:
        st.info("No inspection images saved yet.")
        return

    df = ui.prepare(records)
    df["Image File"] = df["Image Path"].map(get_image_path)
    df = df[df["Image File"].notna()]
    if df.empty:
        st.info("No saved image files were found on disk.")
        return

    c1, c2, c3 = st.columns(3)
    part = c1.selectbox("Component", ["All"] + sorted(df["Part Type"].unique()))
    status = c2.selectbox("Outcome", ["All"] + list(ui.STATUS_COLORS))
    limit = c3.selectbox("Show", [12, 24, 48, "All"])

    if part != "All":
        df = df[df["Part Type"] == part]
    if status != "All":
        df = df[df["Status"] == status]
    df = df.sort_values("Date & Time", ascending=False, na_position="last")
    st.caption(f"{len(df)} image(s)")
    if limit != "All":
        df = df.head(limit)
    if df.empty:
        st.info("No images match those filters.")
        return

    for start in range(0, len(df), 3):
        for col, (_, rec) in zip(st.columns(3), df.iloc[start:start + 3].iterrows()):
            with col, st.container(border=True):
                st.image(rec["Image File"], width="stretch")
                st.markdown(ui.badge(rec["Status"]), unsafe_allow_html=True)
                st.markdown(f"**{rec['Part Type']}**")
                when = rec["Date & Time"]
                st.caption(f"{rec['Inspection ID']}  \n" + (f"{when:%d %b %Y, %H:%M}" if when == when else ""))
                annotated = get_image_path(rec.get("Annotated Image Path"))
                if annotated:
                    with st.expander("Annotated"):
                        st.image(annotated, width="stretch")
