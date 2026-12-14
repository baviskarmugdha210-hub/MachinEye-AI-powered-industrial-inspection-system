import streamlit as st

import ui
from common import load_records


def show():
    ui.header("Quality Analytics", "How quality is moving and what the screening is finding")

    records = load_records()
    if records is None or records.empty or "Result" not in records.columns:
        st.info("Analytics will appear once inspections have been saved.")
        return

    df = ui.prepare(records)
    parts = ui.component_rows(df)
    ui.summary_cards(df)
    st.write("")

    trend_tab, defect_tab, component_tab = st.tabs(["Quality trend", "Defects", "Components"])

    with trend_tab:
        left, right = st.columns(2)
        with left, st.container(border=True):
            st.subheader("Daily outcomes")
            ui.daily_outcomes(df)
        with right, st.container(border=True):
            st.subheader("Daily defect rate")
            st.caption("Rejected share of assessed inspections. Review-required results are left out.")
            ui.defect_rate_trend(df)

    with defect_tab:
        if parts.empty:
            st.info("Component-level findings are not available in the saved records yet.")
        else:
            left, right = st.columns(2)
            with left, st.container(border=True):
                st.subheader("Defects by type")
                st.caption("Rust, scratch and broken findings across all inspections.")
                ui.defect_counts(parts, "Defect Type")
            with right, st.container(border=True):
                st.subheader("Defects by component")
                ui.defect_counts(parts, "Component")

            with st.container(border=True):
                st.subheader("Anomaly scores")
                st.caption("Each bar counts parts at that score. Everything right of the dashed line was flagged.")
                ui.score_distribution(parts)

    with component_tab:
        left, right = st.columns(2)
        with left, st.container(border=True):
            st.subheader("Outcome mix by component")
            ui.by_component(df, share=True)
        with right, st.container(border=True):
            st.subheader("Detection confidence")
            st.caption("Average confidence of the component detector.")
            if parts.empty:
                st.info("No detection details saved yet.")
            else:
                ui.confidence_by_component(parts)
