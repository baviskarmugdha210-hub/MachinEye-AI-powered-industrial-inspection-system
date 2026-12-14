import json

import streamlit as st

import ui
from common import load_records


def show():
    records = load_records()
    has_data = records is not None and not records.empty and "Result" in records.columns
    df = ui.prepare(records) if has_data else None

    ui.hero(ui.summary(df) if has_data else None)

    if not has_data:
        ui.steps([
            (1, "Identify", "The detector finds every bearing, bolt, gear and nut in the image."),
            (2, "Screen", "Each part is checked for rust, scratches and breakage."),
            (3, "Decide and record", "The part is accepted, rejected or sent for review, and the result is saved."),
        ])
        st.write("")
        st.info("No inspections saved yet. Run one from AI Inspection and this page will fill in.")
        return

    ui.summary_cards(df)
    st.write("")

    left, right = st.columns([1, 2])
    with left, st.container(border=True):
        st.subheader("Outcome split")
        ui.donut(df)
    with right, st.container(border=True):
        st.subheader("Daily outcomes")
        ui.daily_outcomes(df)

    parts = ui.component_rows(df)
    left, middle, right = st.columns(3)
    with left, st.container(border=True):
        st.subheader("Quality by component")
        ui.by_component(df)
    with middle, st.container(border=True):
        st.subheader("Defects by type")
        if parts.empty:
            st.info("No component findings saved yet.")
        else:
            ui.defect_counts(parts, "Defect Type")
    with right, st.container(border=True):
        st.subheader("Latest inspections")
        latest = df.sort_values("Date & Time", ascending=False, na_position="last").head(6)
        st.dataframe(
            latest[["Inspection ID", "Part Type", "Result"]],
            hide_index=True, width="stretch",
        )
