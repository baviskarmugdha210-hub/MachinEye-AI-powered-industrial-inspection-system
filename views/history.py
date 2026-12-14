import json

import streamlit as st

import ui
from common import load_records, get_image_path


def show():
    ui.header("Inspection History", "Search and review every recorded inspection")

    records = load_records()
    if records is None or records.empty or "Result" not in records.columns:
        st.info("No inspection records yet.")
        return

    df = ui.prepare(records)
    ui.summary_cards(df)
    st.write("")

    c1, c2, c3 = st.columns([2, 1, 1])
    search = c1.text_input("Search", placeholder="Inspection ID, component or finding")
    part = c2.selectbox("Component", ["All"] + sorted(df["Part Type"].unique()))
    status = c3.selectbox("Outcome", ["All"] + list(ui.STATUS_COLORS))

    dates = df["Date & Time"].dropna()
    if not dates.empty:
        picked = st.date_input("Date range", value=(dates.min().date(), dates.max().date()))
        if len(picked) == 2:
            df = df[df["Date & Time"].dt.date.between(*picked) | df["Date & Time"].isna()]

    if part != "All":
        df = df[df["Part Type"] == part]
    if status != "All":
        df = df[df["Status"] == status]
    if search:
        text = df[["Inspection ID", "Part Type", "Fault", "Result"]].fillna("").astype(str).agg(" ".join, axis=1)
        df = df[text.str.contains(search, case=False, regex=False)]

    if df.empty:
        st.info("Nothing matches those filters.")
        return

    df = df.sort_values("Date & Time", ascending=False, na_position="last")
    st.caption(f"{len(df):,} record(s)")
    st.dataframe(
        df[["Inspection ID", "Date & Time", "Part Type", "Result", "Fault"]],
        hide_index=True, width="stretch",
        column_config={
            "Date & Time": st.column_config.DatetimeColumn(format="DD MMM YYYY, HH:mm"),
            "Fault": st.column_config.TextColumn(width="large"),
        },
    )

    st.divider()
    st.subheader("Inspection detail")
    chosen = st.selectbox("Choose an inspection", df["Inspection ID"].astype(str).tolist())
    rec = df[df["Inspection ID"].astype(str) == chosen].iloc[0]

    ui.verdict_banner(rec["Result"], rec.get("Fault") or "No description recorded.")

    when = rec["Date & Time"]
    st.caption(f"{rec['Inspection ID']}  |  {when:%d %b %Y, %H:%M}" if when == when else rec["Inspection ID"])

    try:
        details = json.loads(rec.get("Detection Details") or "{}")
    except (ValueError, TypeError):
        details = {}
    items = details.get("Components", []) if isinstance(details, dict) else []

    st.markdown("**Analysis by component**")
    if items:
        st.dataframe(ui.analysis_table(items), hide_index=True, width="stretch")
    else:
        st.caption("No component-level analysis was saved with this inspection.")

    original, annotated = get_image_path(rec.get("Image Path")), get_image_path(rec.get("Annotated Image Path"))
    if original or annotated:
        a, b = st.columns(2)
        if original:
            a.image(original, caption="Original", width="stretch")
        if annotated:
            b.image(annotated, caption="Annotated", width="stretch")
